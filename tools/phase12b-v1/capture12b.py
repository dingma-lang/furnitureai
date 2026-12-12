"""Exactly one exclusive GPU capture. No cached real data scored by this process."""
import time,os
import torch
import numpy as np
from PIL import Image
from binding import anchor,C,R
from common12b import PLAN,DIR as HERE,OUT,read,write,require,sha,disk
from capture_b import fingerprint,original,BASE,save,tensor_pins
from chair_b import features,checked,from_square,cxcywh_to_xyxy
from render import W,H
from transformers import Owlv2Processor,Owlv2ForObjectDetection

RUN=OUT/'synthetic-cache'
state=dict(start=None,forwards=0,completed=0,updates=0)


def telemetry():
    return dict(forwards=state['forwards'],completed=state['completed'],updates=0,
        seconds=time.monotonic()-state['start'] if state['start'] else 0,
        allocated=torch.cuda.max_memory_allocated(0) if torch.cuda.is_initialized() else 0,
        reserved=torch.cuda.max_memory_reserved(0) if torch.cuda.is_initialized() else 0,storage=disk())


def guard():
    t=telemetry()
    require(t['seconds']<550 and t['allocated']<PLAN['max_vram'] and t['forwards']<=64
            and t['storage']+32*2**20<PLAN['max_bytes'],'Resource stop')


@torch.inference_mode()
def run():
    pre=read(OUT/'preflight.json')
    require(pre['scene_hash']==sha(OUT/'render.json') and pre['experiment']==sha(HERE/'plan.json')
            and pre['capture']==sha(HERE/'capture12b.py') and pre['registration']==sha(OUT/'registration.json') and pre['quality']==sha(OUT/'quality.json'),'Preflight')
    require(os.environ['HF_HUB_OFFLINE']=='1' and os.environ['TRANSFORMERS_OFFLINE']=='1','Offline only')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(PLAN['seed'])
    adapter=anchor()
    old=read(R/'model.json')
    proc=Owlv2Processor.from_pretrained(str(BASE),local_files_only=True,use_fast=False)
    model=Owlv2ForObjectDetection.from_pretrained(str(BASE),local_files_only=True,use_safetensors=True)
    model.eval().requires_grad_(False)
    before=fingerprint(model)
    require(before==old['frozen'] and original(model)==418,'Original model')
    tokens=proc(text=[C['chair_only']],return_tensors='pt')
    require(tensor_pins(tokens)==old['tokens'],'Alias token drift')
    state['start']=time.monotonic()
    require(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'GPU')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction((PLAN['max_vram']-256*2**20)/torch.cuda.get_device_properties(0).total_memory,0)
    torch.cuda.reset_peak_memory_stats(0)
    model.to('cuda:0')
    text=model.owlv2.get_text_features(**{k:v.cuda() for k,v in tokens.items()})
    text=text/torch.linalg.vector_norm(text,dim=-1,keepdim=True)
    text=text/(torch.linalg.vector_norm(text,dim=-1,keepdim=True)+1e-6)
    require(tensor_pins(dict(text=text))==old['text'] and fingerprint(model)==before,'Frozen features')
    signals={}
    def record(name):
        def hook(module,args,value):
            signals[name]=value[0]
        return hook
    def count(module,args):
        guard()
        i=state['forwards']
        require(i==state['completed'] and i<64 and not module.training and not torch.is_grad_enabled(),'Forward guard')
        write(RUN/f'intent-{i:02}.json',telemetry())
        state['forwards']+=1
    model.register_forward_pre_hook(count)
    model.class_head.logit_shift.register_forward_hook(record('shift'))
    model.class_head.logit_scale.register_forward_hook(record('scale'))
    receipts=[]
    for i,h in enumerate(read(OUT/'render.json')['records']):
        room=OUT/f'rooms/{i:02}'
        require(sha(room/'scene.json')==h and sha(room/'rgb.png')==read(room/'scene.json')['files']['rgb.png'],'input')
        img=Image.open(room/'rgb.png').convert('RGB')
        bat=proc(text=[C['original_prompts']],images=img,return_tensors='pt')
        require(list(bat.pixel_values.shape)==[1,3,960,960] and img.size==(W,H),'Processor dimensions')
        result=model(**{k:v.cuda() for k,v in bat.items()})
        z=result.logits[0].float()
        b=result.pred_boxes[0].float()
        v=result.class_embeds[0].float()
        q=result.text_embeds[0].float()
        q=q/(torch.linalg.vector_norm(q,dim=-1,keepdim=True)+1e-6)
        shift=signals.pop('shift')
        scale=model.class_head.elu(signals.pop('scale'))+1
        err=((v@q.T+shift)*scale-z).abs().max().item()
        require(z.shape==(3600,7) and b.shape==(3600,4) and v.shape==(3600,512)
                and err<1e-5 and state['forwards']==i+1,'Query alignment')
        aliases=(v@text.T+shift)*scale
        vis=v.half().cpu()
        z,b,aliases=z.cpu(),b.cpu(),aliases.cpu()
        x=features(z,aliases,vis)
        y=checked(adapter,z,x)
        boxes=from_square(cxcywh_to_xyxy(b),W,H).clamp(0,1)
        arrays=dict(query=np.arange(3600,dtype=np.int32),logits=z.numpy(),square_cxcywh=b.numpy(),
                    aliases=aliases.numpy(),visual=vis.numpy(),boxes=boxes.numpy(),scores=z.sigmoid().numpy(),
                    adapted=y.numpy(),adapted_scores=y.sigmoid().numpy())
        guard()
        path=RUN/f'{i:02}.npz'
        save(path,arrays)
        state['completed']+=1
        rec=dict(scene_sha256=h,cache=sha(path),processor=tensor_pins(bat),max_logit_error=err)
        write(RUN/f'{i:02}.json',rec)
        receipts.append(rec)
    torch.cuda.synchronize()
    require(state['completed']==state['forwards']==64 and original(model)==418 and fingerprint(model)==before
        and all(not p.requires_grad and p.grad is None for p in model.parameters()) and
        torch.equal(adapter.w,anchor().w),'Post integrity')
    guard()
    write(RUN/'done.json',dict(resources=telemetry(),receipts=receipts,device=torch.cuda.get_device_name(0),
          precision='fp32 detector, fp16 cached visual, fp32 frozen adapter',frozen=before,
          model=PLAN['detector'],adapter=PLAN['adapter'],preflight=sha(OUT/'preflight.json')))
    print(telemetry())


if __name__=='__main__':
    RUN.mkdir(exist_ok=False)
    try:
        run()
    finally:
        write(RUN/'exit.json',telemetry())
