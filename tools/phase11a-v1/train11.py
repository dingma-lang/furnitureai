"""Single-use adapter experiment. No training on diagnostic or development records."""
import os
import random
import resource
import sys
import time
from collections import Counter

from setup11 import (RUN,ROOT,HERE,CLASSES,CONFIG as C,SEED,LIMIT,DEV,check,inputs,read,sha,
                     digest,usage,emit,split,dataset)
from adapter11 import Residual,features,targets,loss,torch,np
from probe11 import available
from capture21 import (CandidateCache,Owlv2Detector,atomic_write,fingerprint,original,processor_contract,
                       store,arrays,tensor_pins,environment)
from scope21 import (contract,specification,MODEL,PROCESSOR,BASE,WEIGHTS,fingerprints,load_rgb,FLOOR)
from analyze21 import check_arrays, candidates

state=dict(forwards=0,updates=0,epochs=0)
start=None


def telemetry():
    return dict(state,seconds=time.monotonic()-start if start else 0,
                allocated=torch.cuda.max_memory_allocated(0) if torch.cuda.is_initialized() else 0,
                reserved=torch.cuda.max_memory_reserved(0) if torch.cuda.is_initialized() else 0,
                private_bytes=usage())


def guard():
    t=telemetry()
    check(t['seconds']<580 and t['allocated']<LIMIT and t['private_bytes']<2**30-16*2**20
          and t['updates']<=75 and t['epochs']<=5 and t['forwards']<=1 and not (RUN/'STOP').exists(),
          'Resource or stop boundary')


def frozen(model):
    check(not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters()),
          'Frozen state changed')


def capture(p,pins):
    from transformers import Owlv2ForObjectDetection
    check(p['image_id']=='coco2017:000000208995' and p['role']=='train','Wrong capture')
    row=dict(p,number=208995,sha256=p['photo']['image_sha256'],group=p['source_group'],context_digest=digest(p['context']))
    proc,expected=processor_contract([row])
    spec=specification(pins)
    detector=Owlv2Detector(str(BASE),'cuda',threshold=FLOOR,nms_iou=.5,categories=CLASSES)
    cache=CandidateCache(RUN/'v2',detector,spec,MODEL,PROCESSOR)
    model=Owlv2ForObjectDetection.from_pretrained(str(BASE),local_files_only=True,use_safetensors=True)
    model.eval().requires_grad_(False)
    before=fingerprint(model)
    check(before==read(HERE.parent/'phase10e21-v1/results.json')['state'],'Historical original state')
    count=original(model)
    detector.processor=proc
    detector.device=torch.device('cuda:0')
    detector.model=model.to(detector.device)
    frozen(model)
    check(fingerprint(model)==before,'Transfer drift')
    request=contract(row,spec)
    path=RUN/'208995.npz'
    def pre(mod,args,kwargs):
        guard()
        check(not state['forwards'] and not torch.is_grad_enabled() and not torch.is_autocast_enabled()
              and tensor_pins(kwargs)==expected[208995],'Forward or processor gate')
        state['forwards']=1
        emit('intent.json',dict(key=request['full_key'],state=telemetry()))
    def post(mod,args,out):
        torch.cuda.synchronize()
        guard()
        store(path,arrays(out,row['dims']))
    model.register_forward_pre_hook(pre,with_kwargs=True)
    model.register_forward_hook(post)
    with torch.no_grad():
        payload=cache.predict(load_rgb(row),request)
    check(cache.read(request)==payload and state['forwards']==1,'V2 capture')
    with np.load(path,allow_pickle=False) as stream:
        data=dict(stream)
    z,b=check_arrays(data,row['dims'])
    candidates(data,row['dims'],payload)
    check(original(model)==count and fingerprint(model)==before,'Detector changed')
    emit('capture.json',dict(contract=request,preprocessing=expected,frozen=before,tensors=count,
                             file_sha256=sha(path),v2=digest(payload)))
    return model,before,(z,b,sha(path))


def checked_out(net,z,x):
    out=net(z,x)
    d=out-z
    check(torch.isfinite(out).all().item() and d.abs().max().item()<=.5 and
          d.mean(-1).abs().max().item()<1e-5,'Nonfinite or unbounded correction')
    return out


def parameters(net,opt):
    names={k:tuple(p.shape) for k,p in net.named_parameters() if p.requires_grad}
    check(names=={'hidden.weight':(32,20),'out.weight':(7,32)} and
          [id(x) for group in opt.param_groups for x in group['params']]==[id(x) for x in net.parameters()]
          and all(p.dtype==torch.float32 for p in net.parameters()),'Optimizer isolation')


def finite(net):
    check(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in net.parameters()),'Gradient failure')


def drift(delta):
    return dict(mean=float(delta.mean()),class_mean=delta.mean(0).tolist(),maximum=float(delta.abs().max()),
                max_shared=float(delta.mean(1).abs().max()),saturated=int((delta.abs()>=.495).sum()))


def run():
    global start
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(16*2**20,16*2**20))
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ctx,dev,base=inputs()
    rows=dataset(ctx)
    protocol=split(rows)
    check(protocol==read(HERE/'protocol.json') and read(RUN/'baseline.json')['passed'],'Protocol or baseline drift')
    pins=fingerprints()
    known=available(rows)
    train=[p for p in rows if p['role']=='train']
    groups=Counter(p['source_group'] for p in train)
    emit('frozen.json',dict(protocol=protocol,pins=pins,environment=environment(),
         code={p.name:sha(p) for p in HERE.glob('*.py')},manifest=rows,baseline=sha(DEV/'raw-complete.json')))
    start=time.monotonic()
    check(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'GPU unavailable')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction((LIMIT-256*2**20)/torch.cuda.get_device_properties(0).total_memory,0)
    torch.cuda.reset_peak_memory_stats(0)
    missing,=[p for p in rows if p['image_id'] not in known]
    model,before,new=capture(missing,pins)
    known[missing['image_id']]=new
    torch.manual_seed(SEED)
    net=Residual().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=C['lr'],betas=tuple(C['betas']),eps=C['eps'],
                          weight_decay=C['weight_decay'],foreach=False,fused=False)
    parameters(net,opt)
    initial=tensor_pins(net.state_dict())
    matches={}
    batch={}
    # Compare every initial output to the original cached tensors. No diagnostic metrics.
    for p in rows:
        ident=p['image_id']
        z,b,h=known[ident]
        if p['role']=='train':
            matches[ident]=targets(p,z,b)
        batch[ident]=(z.cuda(),features(z,b).cuda())
    for r,a in zip(dev,base,strict=True):
        z,b=(torch.from_numpy(a[k]) for k in ('logits','square_cxcywh'))
        batch[r['image_id']]=(z.cuda(),features(z,b).cuda())
    check(len(batch)==87,'Cache identity overlap')
    with torch.no_grad():
        for z,x in batch.values():
            check(torch.equal(z,checked_out(net,z,x)) and torch.equal(z,net(z,x,False)),'Initialization')
        for r,a in zip(dev,base):
            s,l=batch[r['image_id']][0].sigmoid().max(-1)
            check(np.array_equal(l.cpu().numpy(),a['labels']) and np.array_equal(s.cpu().numpy(),a['scores']),
                  'Historical GPU scores or class identity')
    coverage=Counter(CLASSES[c] for t in matches.values() for q,c in t['pos'])
    terms={key:sum(len(t[key]) for t in matches.values()) for key in ('rank','negative','competition','omitted')}
    check(set(coverage)==set(CLASSES) and all(terms[k]>0 for k in ('negative','rank','competition')),'Incomplete supervision')
    def compute(p):
        check(p['role']=='train','Forbidden role')
        ident=p['image_id']
        z,x=batch[ident]
        out=checked_out(net,z,x)
        total,parts=loss(out,z,matches[ident])
        check(torch.isfinite(total).item(),'Nonfinite loss')
        return total*(len(train)/len(groups))/groups[p['source_group']],parts
    opt.zero_grad(set_to_none=True)
    for p in train:
        guard()
        (compute(p)[0]/len(train)).backward()
    finite(net)
    frozen(model)
    check(net.out.weight.grad.norm().item()>0 and fingerprint(model)==before and not opt.state
          and tensor_pins(net.state_dict())==initial,'Gradient gate')
    emit('preflight.json',dict(telemetry=telemetry(),trainable=initial,matches=matches,terms=terms,
         coverage=coverage,cache_digests={k:v[2] for k,v in known.items()},exact_initial=87,
         gradients={k:float(v.grad.norm()) for k,v in net.named_parameters()}))
    print('Preflight passed',coverage,terms,flush=True)
    records=[]
    for epoch in range(1,6):
        order=list(train)
        random.Random(SEED+epoch).shuffle(order)
        logs=[]
        for i in range(0,len(order),C['batch']):
            chunk=order[i:i+C['batch']]
            guard()
            opt.zero_grad(set_to_none=True)
            values=Counter()
            for p in chunk:
                total,parts=compute(p)
                (total/len(chunk)).backward()
                values.update({k:float(x.detach()) for k,x in dict(parts,total=total).items()})
            finite(net)
            norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),C['clip'],error_if_nonfinite=True))
            frozen(model)
            parameters(net,opt)
            guard()
            check(state['updates']<75,'Update ceiling')
            opt.step()
            state['updates']+=1
            check(all(torch.isfinite(x).all().item() for x in net.parameters()) and all(torch.isfinite(v).all().item()
                  for s in opt.state.values() for v in s.values() if torch.is_tensor(v)),'Parameter or optimizer state')
            logs.append(dict(step=state['updates'],norm=norm,sums=dict(values),photos=[p['image_id'] for p in chunk]))
        state['epochs']=epoch
        with torch.no_grad():
            changes=torch.cat([checked_out(net,*batch[p['image_id']])-batch[p['image_id']][0] for p in train])
        record=dict(epoch=epoch,loss={k:sum(l['sums'][k] for l in logs)/len(train) for k in logs[0]['sums']},
                    drift=drift(changes),grad_mean=sum(l['norm'] for l in logs)/len(logs),
                    grad_max=max(l['norm'] for l in logs),resources=telemetry())
        emit(f'epoch-{epoch}.json',dict(record,steps=logs))
        records.append(record)
        print('Epoch',epoch,state['updates'],record['loss'],flush=True)
    guard()
    frozen(model)
    check(fingerprint(model)==before and original(model)>0 and state['updates']==70,'Frozen or training endpoint')
    path=RUN/'adapter.pt'
    endpoint={k:v.detach().cpu() for k,v in net.state_dict().items()}
    def validate(tmp):
        obj=torch.load(tmp,map_location='cpu',weights_only=True)
        check(tensor_pins(obj['adapter'])==tensor_pins(endpoint) and obj['base']==WEIGHTS,'Checkpoint drift')
    atomic_write(path,lambda f:torch.save(dict(adapter=endpoint,base=WEIGHTS,config=C,
                 protocol=sha(HERE/'protocol.json'),updates=state['updates']),f),validator=validate,overwrite=False)
    validate(path)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['adapter'],strict=True)
    net.eval()
    snapshots={}
    with torch.no_grad():
        for i,p in enumerate([p for p in rows if p['role']=='diagnostic']+dev):
            guard()
            ident=p['image_id']
            z,x=batch[ident]
            out=checked_out(net,z,x)
            check(torch.equal(z,net(z,x,False)),'Disable drift')
            s,l=out.sigmoid().max(-1)
            f=RUN/'final'/f'{i:02}.npz'
            store(f,dict(logits=out.cpu().numpy(),scores=s.cpu().numpy(),labels=l.cpu().numpy()))
            snapshots[ident]=dict(file=f.name,sha256=sha(f))
    torch.cuda.synchronize()
    guard()
    emit('complete.json',dict(epoch_logs=records,checkpoint=sha(path),frozen=before,trainable=tensor_pins(endpoint),
         terms=terms,positive=coverage,resources=telemetry(),snapshots=snapshots,device=torch.cuda.get_device_name(0)))


if __name__=='__main__':
    check((RUN/'baseline.json').exists(),'Launch via launch11.py')
    emit('started.json',dict(pid=os.getpid()))
    try:
        run()
    finally:
        emit('exit.json',telemetry())
