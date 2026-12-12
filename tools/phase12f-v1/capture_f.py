"""One exclusive capture per authorized stage. No fitting, alternate views or retries."""
import os,sys,time,resource
import torch
import numpy as np
from transformers import Owlv2Processor,Owlv2ForObjectDetection
from binding import anchor,C,R
from capture_b import fingerprint,original,BASE,save,tensor_pins
from chair_b import features,checked
from geometry_f import load_photo,map_boxes
from prepare_f import budget,verify_lock,ROOT
from policy_f import PLAN,OUT,write,read,sha,require


def validate_request(name):
    verify_lock()
    path=OUT/f'{name}-inputs.json'
    doc=read(path)
    previous=dict(seconds=0.,forwards=0)
    roles=['train'] if name=='pilot' else ['diagnostic','exposed']
    if name=='final':
        report=read(OUT/'pilot-report.json')
        previous=read(OUT/'pilot/exit.json')
        require(report['gate']['passed'] and doc['pilot']==sha(OUT/'pilot-report.json') and
                previous['forwards']==previous['completed']==report['resources']['forwards'],'Pilot gate')
    expected=[k for k in roles for _ in range(PLAN['photos'][k])]
    photos=doc['photos']
    require(name in ('pilot','final') and name==doc['name'] and doc['baseline']==sha(OUT/'baseline.json')
            and [p['role'] for p in photos]==expected and len({p['sha256'] for p in photos})==len(photos)
            and all(len(p['views'])<=3 for p in photos) and doc['views']==sum(len(p['views']) for p in photos)
            and doc['views']+previous['forwards']<=156,'View limits')
    return photos,previous,sha(path)


@torch.inference_mode()
def run(name):
    photos,previous,pin=validate_request(name)
    dest=OUT/name
    dest.mkdir()
    require(os.environ['HF_HUB_OFFLINE']=='1' and os.environ['TRANSFORMERS_OFFLINE']=='1','Offline')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(PLAN['seed'])
    adapter=anchor()
    old=read(R/'model.json')
    proc=Owlv2Processor.from_pretrained(str(BASE),local_files_only=True,use_fast=False)
    ip=proc.image_processor
    require(ip.do_pad and ip.do_resize and ip.do_normalize and ip.size==dict(height=960,width=960),'Processor')
    model=Owlv2ForObjectDetection.from_pretrained(str(BASE),local_files_only=True,use_safetensors=True)
    model.eval().requires_grad_(False)
    before=fingerprint(model)
    require(before==old['frozen'] and original(model)==418,'Original model')
    tokens=proc(text=[C['chair_only']],return_tensors='pt')
    require(tensor_pins(tokens)==old['tokens'],'Alias token drift')
    records=[]
    count=0
    started=time.monotonic()
    def telemetry():
        seconds=time.monotonic()-started
        return dict(seconds=seconds,cumulative_seconds=previous['seconds']+seconds,
                 forwards=count,completed=len(records),cumulative_forwards=previous['forwards']+count,
                 peak_allocated=torch.cuda.max_memory_allocated(0) if torch.cuda.is_initialized() else 0,
                 peak_reserved=torch.cuda.max_memory_reserved(0) if torch.cuda.is_initialized() else 0,updates=0)
    def guard():
        t=telemetry()
        require(t['cumulative_seconds']<PLAN['max_seconds']-30 and
                t['peak_allocated']<PLAN['max_allocated'] and
                t['cumulative_forwards']<=PLAN['max_forwards'],'Runtime limit')
        budget()
    def tick(module,args):
        nonlocal count
        require(count==len(records) and count<(60 if name=='pilot' else 96) and
                previous['forwards']+count<156 and not module.training and not torch.is_grad_enabled(),'Forward')
        count+=1
    try:
        require(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'GPU')
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction((PLAN['max_allocated']-256*2**20)/
                                                  torch.cuda.get_device_properties(0).total_memory,0)
        torch.cuda.reset_peak_memory_stats(0)
        model.to('cuda:0')
        text=model.owlv2.get_text_features(**{k:v.cuda() for k,v in tokens.items()})
        text=text/torch.linalg.vector_norm(text,dim=-1,keepdim=True)
        text=text/(torch.linalg.vector_norm(text,dim=-1,keepdim=True)+1e-6)
        require(tensor_pins(dict(text=text))==old['text'] and fingerprint(model)==before,'Frozen features')
        signals={}
        def record(key):
            def hook(module,args,value):
                signals[key]=value[0]
            return hook
        model.register_forward_pre_hook(tick)
        model.class_head.logit_shift.register_forward_hook(record('shift'))
        model.class_head.logit_scale.register_forward_hook(record('scale'))
        for p in photos:
            photo=load_photo(ROOT/p['path'],p['sha256'],p['dims'])
            for j,view in enumerate(p['views']):
                guard()
                i=count
                region=view['crop']
                source=dict(index=i,photo=p['sha256'],crop=region,view=j,inputs=pin)
                write(dest/f'intent-{i:03}.json',dict(source,state=telemetry()))
                start=time.monotonic()
                img=photo.crop(region)
                bat=proc(text=[C['original_prompts']],images=img,return_tensors='pt')
                require(list(bat.pixel_values.shape)==[1,3,960,960] and len(bat.input_ids)==7,'Shape')
                t=time.monotonic()
                result=model(**{k:v.cuda() for k,v in bat.items()})
                torch.cuda.synchronize()
                detector=time.monotonic()-t
                z=result.logits[0].float()
                b=result.pred_boxes[0].float()
                v=result.class_embeds[0].float()
                q=result.text_embeds[0].float()
                q=q/(torch.linalg.vector_norm(q,dim=-1,keepdim=True)+1e-6)
                shift=signals.pop('shift')
                scale=model.class_head.elu(signals.pop('scale'))+1
                err=((v@q.T+shift)*scale-z).abs().max().item()
                require(z.shape==(3600,7) and b.shape==(3600,4) and v.shape==(3600,512)
                        and err<1e-5 and count==i+1,'Query alignment')
                aliases=(v@text.T+shift)*scale
                vis=v.half().cpu()
                z,b,aliases=z.cpu(),b.cpu(),aliases.cpu()
                y=checked(adapter,z,features(z,aliases,vis))
                boxes,valid,edge=map_boxes(b.numpy(),region,p['dims'])
                elapsed=time.monotonic()-start
                arrays=dict(query=np.arange(3600,dtype=np.int32),logits=z.numpy(),square_cxcywh=b.numpy(),
                            aliases=aliases.numpy(),visual=vis.numpy(),boxes=boxes,valid=valid,
                            edge=edge,adapted=y.numpy(),scores=y.sigmoid().numpy())
                guard()
                path=dest/f'{i:03}.npz'
                save(path,arrays)
                rec=dict(source,cache=sha(path),processor=tensor_pins(bat),max_logit_error=err,
                         detector_seconds=detector,inference_seconds=elapsed)
                write(dest/f'{i:03}.json',rec)
                records.append(rec)
            print(name,'completed',len(records),flush=True)
        torch.cuda.synchronize()
        require(count==len(records)==sum(len(p['views']) for p in photos) and original(model)==418 and
                fingerprint(model)==before and all(not p.requires_grad and p.grad is None for p in model.parameters())
                and torch.equal(adapter.w,anchor().w),'Post integrity')
        guard()
        write(dest/'done.json',dict(receipts=records,device=torch.cuda.get_device_name(0),inputs=pin,
                                    frozen=before,adapter=sha(R/'adapter.pt'),resources=telemetry()))
    finally:
        write(dest/'exit.json',telemetry())
        print(telemetry(),flush=True)


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    run(sys.argv[1])
