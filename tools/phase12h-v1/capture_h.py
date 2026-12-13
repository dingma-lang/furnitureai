"""One exclusive FP32 capture. First diagnostic photo is the only smoke test."""
import os
import resource
import time
import numpy as np
import torch
from furniture_bench.persistence import atomic_write
from acquire_h import OUT,sha,must,read,write,usage
from prepare_h import files,load,fingerprint,processor,phrases,prepare_image,tensor_pins,pins,budget
from map_h import PLAN,decode,postprocess

DEST=OUT/'capture'


def save(path,data):
    must(sum(x.nbytes for x in data.values())<5*2**20,'Unexpected payload')
    def verify(tmp):
        with np.load(tmp,allow_pickle=False) as f:
            must(set(f.files)==set(data) and all(np.array_equal(f[k],v) for k,v in data.items()),
                 'Incomplete array')
    atomic_write(path,lambda f:np.savez(f,**data),validator=verify,overwrite=False)


@torch.inference_mode()
def capture():
    files()
    config=read(OUT/'lock.json')
    doc=read(OUT/'inputs.json')
    rows=doc['rows']
    req=sha(OUT/'inputs.json')
    must(config['code']==pins() and doc['lock']==sha(OUT/'lock.json')
         and [r['cohort'] for r in rows]==['diagnostic']*13+['exposed']*19
         and len({r['sha256'] for r in rows})==PLAN['forwards']==32,'Input drift')
    DEST.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    p=processor()
    spec=phrases(p)
    model=load()
    must(spec==config['phrases'] and fingerprint(model)==config['model_state'],'State drift')
    count=0
    records=[]
    start=time.monotonic()
    def stats():
        initialized=torch.cuda.is_initialized()
        return dict(forwards=count,completed=len(records),seconds=time.monotonic()-start,
                    peak_allocated=torch.cuda.max_memory_allocated(0) if initialized else 0,
                    peak_reserved=torch.cuda.max_memory_reserved(0) if initialized else 0,updates=0)
    def guard():
        state=stats()
        must(state['seconds']<PLAN['gpu_seconds']-30 and state['peak_allocated']<PLAN['allocated']
             and count<=PLAN['forwards'],'Resource guard')
        budget()
    def before(m,args):
        nonlocal count
        guard()
        must(count==len(records)<32 and not m.training and not torch.is_grad_enabled(),'Forward limit')
        count+=1
    try:
        must(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'GPU')
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction((PLAN['allocated']-256*2**20)/
                                                   torch.cuda.get_device_properties(0).total_memory,0)
        torch.cuda.reset_peak_memory_stats(0)
        model.to('cuda:0')
        model.register_forward_pre_hook(before)
        must(fingerprint(model)==config['model_state'],'GPU conversion drift')
        for i,row in enumerate(rows):
            guard()
            write(DEST/f'intent-{i:02}.json',dict(inputs=req,index=i,source=row['sha256'],state=stats()))
            t=time.monotonic()
            batch=prepare_image(p,spec,row)
            prep=time.monotonic()-t
            must(tensor_pins(batch)==row['preprocessing'],'Tensor fingerprint')
            t=time.monotonic()
            inputs={k:v.to('cuda:0') for k,v in batch.items()}
            torch.cuda.synchronize()
            t1=time.monotonic()
            out=model(**inputs)
            torch.cuda.synchronize()
            t2=time.monotonic()
            logits=out.logits.detach().cpu()
            boxes=out.pred_boxes[0].detach().cpu()
            must(logits.dtype==boxes.dtype==torch.float32 and logits.shape==(1,900,256) and
                 boxes.shape==(900,4) and count==i+1,'Detector schema')
            del inputs,out
            arrays,text,error=decode(p,spec,batch.input_ids,logits,boxes,row['dims'])
            must(arrays['valid'].any() and len(arrays['query'])==900,'Box registration')
            _,summary=postprocess(arrays,spec)
            elapsed=time.monotonic()-t
            guard()
            path=DEST/f'{i:02}.npz'
            save(path,arrays)
            r=dict(index=i,source=row['sha256'],input_digest=req,cache=sha(path),preprocess_s=prep,
                   detector_s=t2-t1,processing_s=prep+elapsed,summary=summary,native_text=text,
                   max_pixel_error=error,peak_allocated=stats()['peak_allocated'])
            write(DEST/f'{i:02}.json',r)
            records.append(r)
            if i==0:
                must(row['cohort']=='diagnostic' and row['index']==0 and count==1,'Smoke order')
                guard()
                write(DEST/'smoke.json',dict(state=stats(),receipt=sha(DEST/'00.json')))
                print('GPU smoke passed',stats(),flush=True)
            if (i+1)%4==0 or i==12:
                print('Completed',stats(),flush=True)
        torch.cuda.synchronize()
        after=fingerprint(model)
        must(count==len(records)==32 and config['model_state']==after and sha(OUT/'inputs.json')==req,
             'Post-run preservation')
        guard()
        write(DEST/'done.json',dict(inputs=req,receipts=records,device=torch.cuda.get_device_name(0),
                                    state_hash=after,stats=stats()))
    finally:
        write(DEST/'exit.json',stats())
        print(stats(),flush=True)


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    capture()
