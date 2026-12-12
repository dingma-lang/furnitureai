"""One bounded 11B run, with the useful-signal gate preceding all updates."""
import random
import resource
from collections import Counter
import numpy as np
import torch
from common_b import (HERE,RUN,PRIOR,C,PREP,check,scope,read,emit,sha,CLASSES)
from capture_b import (resources,state,guard,initialize,references,capture,features,tensor_pins,
                       fingerprint,original,atomic_write,store)
from chair_b import Chair,checked,signals,training,loss,coverage,from_square,cxcywh_to_xyxy


def frozen(model):
    check(not model.training and all(x.grad is None and not x.requires_grad for x in model.parameters()),'Original scope')


def isolate(net,opt):
    check(list(net.state_dict())==['w'] and net.w.shape==(528,1) and net.w.dtype==torch.float32 and
          net.w.requires_grad and [id(x) for group in opt.param_groups for x in group['params']]==[id(net.w)],
          'Optimizer scope')


def gradient(net):
    check(net.w.grad is not None and torch.isfinite(net.w.grad).all().item(),'Gradient failure')
    return float(net.w.grad.norm())


def monitor(net,train,batch,masks):
    with torch.no_grad():
        changes=[]
        scores={'positive':[],'negative':[]}
        winners=0
        for p in train:
            ident=p['image_id']
            z,x=batch[ident]
            pred=checked(net,z,x)
            changes.append(pred[:,1]-z[:,1])
            winners+=int(((pred.argmax(1)==1)&(pred[:,1].sigmoid()>=.15)).sum())
            t=masks[ident]
            for k,qs in [('positive',[v['q'] for v in t['positive']]),('negative',list(map(int,t['negative'])))]:
                scores[k].extend(pred[qs,1].sigmoid().tolist())
        d=torch.cat(changes)
        return dict(mean=float(d.mean()),max_abs=float(d.abs().max()),saturated=int((d.abs()>=.99).sum()),
                    chair_above_015=winners,quantiles=np.quantile(d.cpu().numpy(),[0,.1,.5,.9,1]).tolist(),
                    median_scores={k:float(np.median(v)) for k,v in scores.items()})


def run():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(16*2**20,16*2**20))
    torch.set_num_threads(2)
    torch.manual_seed(C['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    rows,dev,raw=scope()
    check(read(RUN/'launch.json')['config']==C,'Config')
    refs=references(rows,dev,raw)
    train=rows[:55]
    prior=read(PRIOR/'preflight.json')['matches']
    masks={p['image_id']:training(p,*refs[p['image_id']][:2],prior[p['image_id']]) for p in train}
    check(set(masks)==set(prior) and all(sum(len(t[k]) for t in masks.values())>0
          for k in ('positive','negative','competition','rank')),'Missing terms')
    emit('masks.json',masks)
    amp={r['image_id']:r for r in read(PREP/'teacher-index.json')['records']}
    model,before,text,adapters=initialize()
    net=Chair().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=C['lr'],betas=tuple(C['betas']),eps=C['eps'],
                          weight_decay=C['weight_decay'],foreach=False,fused=False)
    isolate(net,opt)
    initial=tensor_pins(net.state_dict())
    receipts={}
    batch={}
    signal_cache={}
    def collect(p):
        ident=p['image_id']
        check(ident not in receipts,'Duplicate forward')
        rec,a=capture(p,refs[ident],amp.get(ident),model,text,adapters)
        receipts[ident]=rec
        # Historical logits and boxes are the immutable original path.
        z,b,_=refs[ident]
        aliases=torch.from_numpy(a['aliases'])
        x=features(z,aliases,torch.from_numpy(a['visual']))
        check(x.shape==(3600,528) and torch.isfinite(x).all().item() and not x.requires_grad,'Feature integrity')
        batch[ident]=(z.cuda(),x.cuda())
        if p['role']=='train':
            signal_cache[ident]=(z,aliases,from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).tolist())
        if state['completed']%10==0:
            print('Captured',state['completed'],flush=True)
    for p in train:
        collect(p)
    sem=signals(train,signal_cache,masks)
    emit('signal.json',sem)
    print('Signal',sem,flush=True)
    check(sem['passed'],'Semantic gate insufficient')
    groups=Counter(p['group'] for p in train)
    def objective(p):
        ident=p['image_id']
        check(p['role']=='train' and ident in masks,'Wrong gradient source')
        z,x=batch[ident]
        out=checked(net,z,x)
        total,parts=loss(out,z,masks[ident])
        check(torch.isfinite(total).item(),'Loss failure')
        return total*(len(train)/len(groups))/groups[p['group']],parts
    opt.zero_grad(set_to_none=True)
    for p in train:
        guard()
        z,x=batch[p['image_id']]
        check(torch.equal(net(z,x),z) and torch.equal(net(z,x,False),z),'Initial equivalence')
        (objective(p)[0]/len(train)).backward()
    frozen(model)
    norm=gradient(net)
    check(norm>0 and fingerprint(model)==before and not opt.state and initial==tensor_pins(net.state_dict()),
          'Gradient preflight failed')
    emit('gate.json',dict(initial=initial,gradient=norm,monitor=monitor(net,train,batch,masks),resources=resources()))
    logs=[]
    for epoch in range(1,C['epochs']+1):
        order=list(train)
        random.Random(C['seed']+epoch).shuffle(order)
        norms=[]
        sums=Counter()
        for i in range(0,len(order),C['batch']):
            guard()
            chunk=order[i:i+C['batch']]
            opt.zero_grad(set_to_none=True)
            for p in chunk:
                total,parts=objective(p)
                (total/len(chunk)).backward()
                sums.update({k:float(x.detach()) for k,x in dict(parts,total=total).items()})
            norms.append(gradient(net))
            torch.nn.utils.clip_grad_norm_(net.parameters(),C['clip'],error_if_nonfinite=True)
            isolate(net,opt)
            frozen(model)
            guard()
            check(state['updates']<C['max_updates'],'Update budget')
            opt.step()
            state['updates']+=1
            check(torch.isfinite(net.w).all().item() and all(torch.isfinite(x).all().item()
                  for x in opt.state[net.w].values() if torch.is_tensor(x)),'Invalid state')
        state['epochs']=epoch
        log=dict(epoch=epoch,loss={k:v/len(train) for k,v in sums.items()},norms=norms,
                 monitor=monitor(net,train,batch,masks),resources=resources())
        emit(f'epoch-{epoch}.json',dict(log,order=[p['image_id'] for p in order]))
        logs.append(log)
        print('Epoch',epoch,log['loss'],log['monitor'],flush=True)
    guard()
    frozen(model)
    check(state['updates']==70 and fingerprint(model)==before and original(model)==418,'Endpoint integrity')
    path=RUN/'adapter.pt'
    weights={'w':net.w.detach().cpu()}
    def verify(file):
        d=torch.load(file,map_location='cpu',weights_only=True)
        check(d['config']==C and torch.equal(weights['w'],d['adapter']['w']),'Weight drift')
    atomic_write(path,lambda f:torch.save(dict(config=C,adapter=weights,updates=70),f),validator=verify,overwrite=False)
    verify(path)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['adapter'])
    net.eval().requires_grad_(False)
    checkpoint=sha(path)
    emit('endpoint.json',dict(sha256=checkpoint,resources=resources(),weights=tensor_pins(weights)))
    for p in rows[55:]:
        collect(p)
    snapshots={}
    with torch.no_grad():
        for i,p in enumerate(rows):
            guard()
            ident=p['image_id']
            z,x=batch[ident]
            check(torch.equal(net(z,x,False),z),'Rollback')
            y=checked(net,z,x)
            scores,labels=y.sigmoid().max(-1)
            f=RUN/'final'/f'{i:02}.npz'
            store(f,dict(logits=y.cpu().numpy(),scores=scores.cpu().numpy(),labels=labels.cpu().numpy()))
            snapshots[ident]=dict(file=f.name,sha256=sha(f))
    frozen(model)
    check(state['completed']==state['forwards']==87 and fingerprint(model)==before and original(model)==418 and
          sha(path)==checkpoint and tensor_pins(net.state_dict())==tensor_pins(weights),'Final integrity')
    torch.cuda.synchronize()
    guard()
    emit('complete.json',dict(checkpoint=checkpoint,logs=logs,receipts=receipts,snapshots=snapshots,
                              frozen=before,resources=resources()))


if __name__=='__main__':
    emit('started.json',dict(config=C))
    try:
        run()
    finally:
        emit('exit.json',resources())
