"""Single-use original baseline capture. No automatic retry, training or scoring."""
import os
import resource
import subprocess
import sys
import time

import numpy as np
from scope21 import (HERE, ROOT, RUN, MODEL, PROCESSOR, BASE, VRAM, LIMIT, SCOPE, CLASSES, PROMPTS,
                     FLOOR, usage, contract, emit, load_rgb, inputs, fingerprints, specification,
                     canonical, sha, read, hashlib, ensure)
from furniture_bench.cached_pipeline import CandidateCache
from furniture_bench.detection.owlv2 import Owlv2Detector
from furniture_bench.persistence import atomic_write
from furniture_bench.runtime import environment

ENV = dict(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
           PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
           OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_CACHE_DISABLE='1')


def tensor_pins(tensors):
    return {k:dict(shape=list(t.shape),dtype=str(t.dtype),
                   sha256=hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest())
            for k,t in tensors.items()}


def fingerprint(model):
    import torch
    derived = {name+'.'+key:t for name,m in model.named_modules() for key,t in vars(m).items()
               if isinstance(t,torch.Tensor) and key not in m._parameters and key not in m._buffers}
    groups = dict(parameters=dict(model.named_parameters()),buffers=dict(model.named_buffers()),derived=derived)
    return {k:dict(count=len(v),sha256=canonical(tensor_pins(v))) for k,v in groups.items()}


def processor_contract(rows):
    from transformers import Owlv2Processor
    processor = Owlv2Processor.from_pretrained(str(BASE),local_files_only=True,use_fast=False)
    ip = processor.image_processor
    ensure(ip.do_normalize and ip.do_pad and ip.do_resize and ip.size=={'height':960,'width':960},'Processor drift')
    expected = {}
    for p in rows:
        batch = processor(images=load_rgb(p),text=[PROMPTS],return_tensors='pt')
        ensure(tuple(batch.pixel_values.shape)==(1,3,960,960) and len(batch.input_ids)==7,'Unexpected preprocessing')
        expected[p['number']] = tensor_pins(batch)
    return processor,expected


def original(model):
    from safetensors import safe_open
    import torch
    with safe_open(str(BASE/'model.safetensors'),framework='pt',device='cpu') as f:
        state = model.state_dict()
        ensure(set(state)==set(f.keys()),'Mismatched model keys')
        for k,v in state.items():
            ensure(torch.equal(v.detach().cpu(),f.get_tensor(k)), 'Changed tensor '+k)
        return len(state)


def arrays(out,dims):
    import torch
    z,b = out.logits,out.pred_boxes
    ensure(z.dtype==b.dtype==torch.float32 and z.shape==(1,3600,7) and b.shape==(1,3600,4),'Unexpected query output')
    corners = torch.cat((b[0,:,:2]-b[0,:,2:]/2,b[0,:,:2]+b[0,:,2:]/2),dim=1)
    normalized = corners/corners.new_tensor([x/max(dims) for x in dims]*2)
    raw = dict(query=np.arange(3600,dtype=np.int32),logits=z[0].cpu().numpy(),
               scores=z[0].sigmoid().cpu().numpy(),square_cxcywh=b[0].cpu().numpy(),
               raw_pixels=(corners*max(dims)).cpu().numpy(),
               normalized_clipped=normalized.clamp(0,1).cpu().numpy())
    ensure(all(np.isfinite(x).all() for x in raw.values()),'Nonfinite output')
    return raw


def store(path,values):
    ensure(sum(a.nbytes for a in values.values())<2**20,'Unexpected query storage')
    def validate(tmp):
        with np.load(tmp,allow_pickle=False) as saved:
            ensure(set(saved.files)==set(values) and all(np.array_equal(saved[n],v) for n,v in values.items()),'Array mismatch')
    atomic_write(path,lambda stream:np.savez(stream,**values),validator=validate,overwrite=False)


def admit(completed,attempted,count,number):
    ensure(completed==attempted==count and count<8 and list(SCOPE)[count]==number,'Unauthorized forward')


def worker():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(5*2**20,5*2**20))
    launch = read(RUN/'launch.json')
    ensure(os.environ.get('E21_START')==str(launch['start']),'Launcher required')
    emit('worker.json',dict(pid=os.getpid()))
    import torch
    from transformers import Owlv2ForObjectDetection
    torch.set_num_threads(2)
    torch.manual_seed(6106)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    rows,pins = inputs(),fingerprints()
    proc,expected = processor_contract(rows)
    ensure(canonical(expected)=='27ca77493529bbe2958009ff16ac82548b0863cf003c782c1a5b8def7e08587c','CPU preflight mismatch')
    spec = specification(pins)
    detector = Owlv2Detector(str(BASE),'cuda',threshold=FLOOR,nms_iou=.5,categories=CLASSES)
    adapter = CandidateCache(RUN/'v2',detector,spec,MODEL,PROCESSOR)
    model = Owlv2ForObjectDetection.from_pretrained(str(BASE),local_files_only=True,use_safetensors=True)
    model.eval().requires_grad_(False)
    before = fingerprint(model)
    tensors = original(model)
    emit('preflight.json',dict(rows=rows,pins=pins,spec=spec,environment=environment(),state=before,
                               verified_tensors=tensors,preprocessing=expected))
    records = []
    state = dict(attempted=0,forwards=0,completed=0,backwards=0,updates=0)
    start = time.monotonic()
    def telemetry():
        d = dict(state,seconds=time.monotonic()-start,storage=usage())
        if torch.cuda.is_initialized():
            d.update(allocated_peak=torch.cuda.max_memory_allocated(0),reserved_peak=torch.cuda.max_memory_reserved(0))
        return d
    def guard():
        t = telemetry()
        ensure(t.get('allocated_peak',0)<VRAM and t['storage']+12*2**20<LIMIT and
               time.monotonic()-launch['start']<166 and not (RUN/'STOP').exists(),'Resource or stop boundary')
    def pre(mod,args,kwargs):
        ensure(state['attempted']==state['forwards']+1 and state['forwards']<8 and not torch.is_grad_enabled()
               and not torch.is_autocast_enabled() and not mod.training and not args,'Invalid forward')
        ensure(tensor_pins(kwargs)==expected[row['number']], 'Preprocessing differs')
        guard()
        state['forwards']+=1
        state['forward_start']=time.monotonic()
    def post(mod,args,out):
        torch.cuda.synchronize()
        state['last_forward_seconds']=time.monotonic()-state.pop('forward_start')
        guard()
        store(path,arrays(out,row['dims']))
    try:
        ensure(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'Expected RTX 4070')
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction((VRAM-256*2**20)/torch.cuda.get_device_properties(0).total_memory,0)
        torch.cuda.reset_peak_memory_stats(0)
        detector.device=torch.device('cuda:0')
        detector.processor=proc
        detector.model=model.to(detector.device)
        ensure(fingerprint(model)==before,'Transfer changed model')
        model.register_forward_pre_hook(pre,with_kwargs=True)
        model.register_forward_hook(post)
        for number,row in enumerate(rows,1):
            guard()
            admit(len(records),state['attempted'],state['forwards'],row['number'])
            request = contract(row,spec)
            path = RUN/f"{row['number']}.npz"
            state.update(attempted=number,photo=row['number'])
            emit(f'{number}.intent.json',dict(telemetry(),key=request['full_key']))
            payload = adapter.predict(load_rgb(row),request)
            ensure(state['forwards']==number and adapter.read(request)==payload,'Missing forward or adapter mismatch')
            state['completed']=number
            guard()
            result = dict(telemetry(),query_sha256=sha(path),contract_key=request['full_key'],
                          candidate_count=len(payload['detections']),v2_sha256=canonical(payload))
            emit(f'{number}.receipt.json',result)
            records.append(result)
        after=fingerprint(model)
        ensure(after==before and original(model)==tensors and all(p.grad is None and not p.requires_grad for p in model.parameters()),
               'State drift')
        torch.cuda.synchronize()
        guard()
        emit('complete.json',dict(telemetry(),device=torch.cuda.get_device_name(0),before=before,after=after,
             records=records,preflight_sha256=sha(RUN/'preflight.json')))
    finally:
        emit('exit.json',telemetry())


def launch():
    RUN.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    emit('launch.json',dict(start=started,forwards=8,retry=False))
    env=dict(os.environ,**ENV,E21_START=str(started))
    proc=subprocess.Popen([sys.executable,'-B',str(HERE/'capture21.py'),'worker'],cwd=ROOT,env=env)
    try:
        proc.wait(timeout=175)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        emit('status.json',dict(code=proc.returncode,wall_seconds=time.monotonic()-started))
    ensure(proc.returncode==0 and read(RUN/'complete.json')['completed']==8,'Stopped, no automatic retry')


if __name__=='__main__':
    if sys.argv[1:]==['launch-once']:
        launch()
    elif sys.argv[1:]==['worker']:
        worker()
    elif sys.argv[1:]==['cpu-preflight']:
        os.environ.update(ENV)
        rows=inputs()
        detector=Owlv2Detector(str(BASE),'cuda',threshold=FLOOR,nms_iou=.5,categories=CLASSES)
        CandidateCache(RUN/'v2',detector,specification(fingerprints()),MODEL,PROCESSOR)
        _,expected=processor_contract(rows)
        print('CPU preprocessing OK',len(expected),canonical(expected))
    else:
        raise SystemExit('No automatic launch')
