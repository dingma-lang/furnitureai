"""One single-use training-side inference run, with frozen 12H prompt and native defaults."""
import resource
import time
import torch
from prepare_i import CFG,DEST,PRIOR,lock,files,read,must,write,sha,budget
from capture_h import save
from prepare_h import load,processor,phrases,prepare_image,tensor_pins,fingerprint
from map_h import decode,postprocess,PLAN


@torch.inference_mode()
def capture():
    doc,intent,frozen=lock()
    files()
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    p=processor()
    spec=phrases(p)
    model=load()
    before=fingerprint(model)
    must(before==frozen['history']['state'] and spec==read(PRIOR/'lock.json')['phrases'],'Frozen inputs')
    DEST.mkdir()
    records=[]
    count=0
    start=time.monotonic()

    def stats():
        ready=torch.cuda.is_initialized()
        return dict(forwards=count,completed=len(records),seconds=time.monotonic()-start,updates=0,
                    peak_allocated=torch.cuda.max_memory_allocated(0) if ready else 0,
                    peak_reserved=torch.cuda.max_memory_reserved(0) if ready else 0)

    def guard():
        t=stats()
        must(t['seconds']<CFG['gpu_seconds']-20 and t['peak_allocated']<CFG['allocated'] and
             count<=CFG['forwards'],'GPU guard')
        budget()

    def tick(m,args):
        nonlocal count
        guard()
        must(count==len(records)<CFG['forwards'] and not m.training and not torch.is_grad_enabled(),'Forward guard')
        count+=1

    try:
        must(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'Expected GPU')
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction((CFG['allocated']-256*2**20)/
                                                   torch.cuda.get_device_properties(0).total_memory,0)
        torch.cuda.reset_peak_memory_stats(0)
        model.to('cuda:0')
        model.register_forward_pre_hook(tick)
        must(fingerprint(model)==before,'Frozen parameters')
        for i,r in enumerate(doc['rows']):
            guard()
            write(DEST/f'intent-{i:02}.json',dict(inputs=intent['inputs'],index=i,source=r['sha256'],state=stats()))
            start_photo=time.monotonic()
            x=prepare_image(p,spec,r)
            prep=time.monotonic()-start_photo
            must(tensor_pins(x)==r['preprocessing'],'Tensors')
            t=time.monotonic()
            cuda={k:v.to('cuda:0') for k,v in x.items()}
            torch.cuda.synchronize()
            t1=time.monotonic()
            output=model(**cuda)
            torch.cuda.synchronize()
            t2=time.monotonic()
            z=output.logits.detach().cpu()
            b=output.pred_boxes[0].detach().cpu()
            del cuda,output
            must(count==i+1 and z.shape==(1,900,256) and b.shape==(900,4)
                 and b.dtype==z.dtype==torch.float32,'Output schema')
            data,text,error=decode(p,spec,x.input_ids,z,b,r['dims'])
            proposals,summary=postprocess(data,spec)
            elapsed=prep+time.monotonic()-t
            must(data['valid'].any() and all(d['score']>.25 for d in proposals['reference']),'Result')
            guard()
            path=DEST/f'{i:02}.npz'
            save(path,data)
            rec=dict(index=i,source=r['sha256'],input_digest=intent['inputs'],cache=sha(path),
                     detector_s=t2-t1,preprocess_s=prep,processing_s=elapsed,summary=summary,
                     native_text=text,reference=proposals['reference'],max_pixel_error=error)
            write(DEST/f'{i:02}.json',rec)
            records.append(rec)
            if i==0 or (i+1)%10==0:
                print(stats(),flush=True)
        torch.cuda.synchronize()
        must(count==len(records)==55 and before==fingerprint(model) and lock()[1]==intent,'Preservation')
        guard()
        write(DEST/'done.json',dict(records=records,state_hash=before,inputs=intent['inputs'],
                                   device=torch.cuda.get_device_name(0),stats=stats()))
    finally:
        write(DEST/'exit.json',stats())
        print(stats(),flush=True)


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    capture()
