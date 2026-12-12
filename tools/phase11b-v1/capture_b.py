"""One detector pass per photograph. Additional text is encoded once, without pixels."""
import time
import torch
import numpy as np
from common_b import (C,CLASSES,PREP,ROOT,RUN,PRIOR,check,digest,read,sha,usage,emit)
from chair_b import features
from probe11 import available
from capture21 import (CandidateCache,Owlv2Detector,atomic_write,fingerprint,original,processor_contract,
                       tensor_pins,environment,store)
from scope21 import (BASE,MODEL,PROCESSOR,specification,load_rgb,fingerprints,WEIGHTS)
from furniture_bench.cache import make_contract,validate_contract

state=dict(forwards=0,completed=0,updates=0,epochs=0)
start=None


def resources():
    return dict(state,seconds=time.monotonic()-start if start else 0,
                allocated=torch.cuda.max_memory_allocated(0) if torch.cuda.is_initialized() else 0,
                reserved=torch.cuda.max_memory_reserved(0) if torch.cuda.is_initialized() else 0,private_bytes=usage())


def guard():
    t=resources()
    check(t['seconds']<580 and t['allocated']<C['max_allocated'] and t['private_bytes']+32*2**20<C['max_storage']
          and t['updates']<=75 and t['epochs']<=5 and t['forwards']<=87 and not (RUN/'STOP').exists(),'Budget or stop')


def references(rows,dev,raw):
    known=available(rows[:68])
    path=PRIOR/'208995.npz'
    with np.load(path,allow_pickle=False) as f:
        known['coco2017:000000208995']=(torch.from_numpy(f['logits']),torch.from_numpy(f['square_cxcywh']),sha(path))
    check({k:v[2] for k,v in known.items()}==read(PRIOR/'preflight.json')['cache_digests'],'Cache drift')
    for r,a in zip(dev,raw,strict=True):
        known[r['image_id']]=(torch.from_numpy(a['logits']),torch.from_numpy(a['square_cxcywh']),r['sha256'])
    return known


def aligned(z,b,ref):
    check(z.shape==(3600,7) and b.shape==(3600,4) and torch.isfinite(z).all().item() and
          torch.isfinite(b).all().item(),'Malformed output')
    err=(z-ref[0]).abs().max().item()
    check(torch.equal(b,ref[1]) and err<=C['original_abs_tolerance'],f'Original geometry/logit drift {err}')
    return err


def save(path,values):
    check(sum(a.nbytes for a in values.values())<5*2**20 and all(np.isfinite(v).all() for v in values.values()),
          'Semantic outputs invalid')
    def validate(tmp):
        with np.load(tmp,allow_pickle=False) as f:
            check(set(f.files)==set(values) and all(np.array_equal(f[k],a) for k,a in values.items()),'Partial cache')
    atomic_write(path,lambda stream:np.savez(stream,**values),validator=validate,overwrite=False)


def request_for(p,spec):
    """Build directly from the inference spec. Serialized keys are not constructor kwargs."""
    request=make_contract(image_id=p['image_id'],image_sha256=p['sha256'],model=spec['model'],
        preprocessing=dict(spec['preprocessing'],dimensions=p['dims']),categories=CLASSES,
        prompts=C['original_prompts'],query_categories=CLASSES,inference_settings=spec['settings'],
        supervision=dict(annotations=p.get('targets',[]),ignore_regions=p.get('restricted',[]),
                         source_group_id=p['group'],completeness=p.get('coverage',{}),
                         taxonomy_version='phase10e15-v1',cohort=p['role'],
                         context_digest=digest([p['role'],p.get('context',[])])))
    return validate_contract(request,image_id=p['image_id'],image_sha256=p['sha256'],model=spec['model'])


def cache_spec(pins,amp,text_hash):
    spec=specification(pins)
    spec['settings'].update(precision='fp16-autocast' if amp else 'float32',chair_aliases=C['chair_only'],
                            semantic_schema='11b-v1',alias_text_sha256=text_hash)
    return spec


def initialize():
    global start
    from transformers import Owlv2ForObjectDetection,Owlv2Processor
    pins=fingerprints()
    check(WEIGHTS==C['base_sha256'],'Wrong base')
    proc=Owlv2Processor.from_pretrained(str(BASE),local_files_only=True,use_fast=False)
    tokens=proc(text=[C['chair_only']],return_tensors='pt')
    check(tokens.input_ids.shape==(9,16) and len(set(map(tuple,tokens.input_ids.tolist())))==9,'Prompt tokens')
    model=Owlv2ForObjectDetection.from_pretrained(str(BASE),local_files_only=True,use_safetensors=True)
    model.eval().requires_grad_(False)
    before=fingerprint(model)
    check(before==read(PRIOR/'complete.json')['frozen'] and original(model)==418,'Original state')
    start=time.monotonic()
    check(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'Expected GPU')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction((C['max_allocated']-256*2**20)/torch.cuda.get_device_properties(0).total_memory,0)
    torch.cuda.reset_peak_memory_stats(0)
    model.to('cuda:0')
    check(fingerprint(model)==before,'Transfer drift')
    with torch.inference_mode():
        text=model.owlv2.get_text_features(**{k:v.cuda() for k,v in tokens.items()})
        text=text/torch.linalg.vector_norm(text,dim=-1,keepdim=True)
        text=text/(torch.linalg.vector_norm(text,dim=-1,keepdim=True)+1e-6)
        check(text.shape==(9,512) and torch.isfinite(text).all().item(),'Alias text')
    detector=Owlv2Detector(str(BASE),'cuda',threshold=.001,nms_iou=.5,categories=CLASSES)
    detector.processor=proc
    detector.model=model
    detector.device=torch.device('cuda:0')
    adapters={}
    for amp in (True,False):
        spec=cache_spec(pins,amp,tensor_pins(dict(text=text))['text']['sha256'])
        adapters[bool(amp)]=CandidateCache(RUN/'v2',detector,spec,MODEL,PROCESSOR)
    emit('model.json',dict(device=torch.cuda.get_device_name(0),frozen=before,pins=pins,
         tokens=tensor_pins(tokens),text=tensor_pins(dict(text=text)),environment=environment()))
    return model,before,text,adapters


def capture(p,ref,amp,model,text,adapters):
    guard()
    i=state['forwards']
    check(i==state['completed'] and i<87 and (i<55 if p['role']=='train' else
          (RUN/'adapter.pt').exists() and state['updates']==70),'Capture sequence')
    adapter=adapters[bool(amp)]
    ident=p['image_id']
    request=request_for(p,adapter.spec)
    image=load_rgb(p)
    expected=adapter.detector.processor(text=[C['original_prompts']],images=image,return_tensors='pt')
    expected=tensor_pins(expected)
    check(expected['pixel_values']['shape']==[1,3,960,960],'Preprocessing frame')
    if amp:
        check(expected==amp['reconstructed_processor_tensors'],'Historical tensor identity')
    out={}
    def pre(mod,args,kwargs):
        guard()
        check(not mod.training and not torch.is_grad_enabled() and torch.is_autocast_enabled()==bool(amp)
              and not args and tensor_pins(kwargs)==expected and state['forwards']==i,'Unauthorized forward')
        state['forwards']+=1
        emit(f'intent/{i:02}.json',dict(key=request['full_key'],photo=ident,resources=resources()))
    def post(mod,args,result):
        z=result.logits[0].float().cpu()
        b=result.pred_boxes[0].float().cpu()
        out['error']=aligned(z,b,ref)
        # Same normalized class embedding and learned per-query calibration as the native head.
        with torch.autocast('cuda',enabled=False):
            visual=result.class_embeds[0].float()
            shift=out.pop('shift')[0].float()
            scale=mod.class_head.elu(out.pop('scale')[0].float())+1
            alias=(visual@text.T+shift)*scale
            check(visual.shape==(3600,512) and alias.shape==(3600,9),'Alias contraction')
            out['arrays']=dict(query=np.arange(3600,dtype=np.int32),logits=z.numpy(),square_cxcywh=b.numpy(),
                               aliases=alias.cpu().numpy(),visual=visual.half().cpu().numpy())
        guard()
    def hook(name):
        def record(mod,args,x):
            out[name]=x
        return record
    handles=[model.register_forward_pre_hook(pre,with_kwargs=True),model.register_forward_hook(post),
             model.class_head.logit_shift.register_forward_hook(hook('shift')),
             model.class_head.logit_scale.register_forward_hook(hook('scale'))]
    try:
        with torch.inference_mode(),torch.autocast('cuda',enabled=bool(amp),dtype=torch.float16):
            payload=adapter.predict(image,request)
    finally:
        for h in handles:
            h.remove()
    check(state['forwards']==i+1 and adapter.read(request)==payload,'V2 mismatch')
    file=f'semantic/{i:02}.npz'
    save(RUN/file,out['arrays'])
    rec=dict(file=file,image_id=ident,role=p['role'],sha256=sha(RUN/file),key=request['full_key'],
             raw=request['inference_key'],v2=digest(payload),precision=adapter.spec['settings']['precision'],
             ref=ref[2],max_error=out['error'],preprocessing=expected)
    emit(f'receipts/{i:02}.json',rec)
    state['completed']+=1
    guard()
    return rec,out['arrays']
