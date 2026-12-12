"""Exclusive 12D launch. Training reads only sealed optimization tensors."""
import time
import random
import resource
from collections import Counter
import torch
from torch.nn.functional import smooth_l1_loss
import numpy as np
from furniture_bench.persistence import atomic_write
from quality_d import CFG,DIR,OUT,Quality,read,write,sha,allocated,require,adjust
from targets_d import records,summary,sufficient,baseline


def weights(keys):
    counts=Counter(tuple(k[:3]) for k in keys)
    per_group=Counter(k[0] for k in counts)
    return np.array([1./(counts[tuple(k[:3])]*per_group[k[0]]) for k in keys],np.float32)


def verify():
    gate=read(OUT/'gate.json')
    require(gate['passed'] and all(gate[k]==v for k,v in baseline().items()) and
            all(sha(DIR/k)==h for k,h in gate['code'].items()) and
            sha(OUT/'instances.json')==gate['instances'] and sha(OUT/'train.npz')==gate['tensors'],'Seal')
    data=read(OUT/'instances.json')
    require(summary(data)==gate['stats'] and sufficient(gate['stats']),'Evidence')
    with np.load(OUT/'train.npz',allow_pickle=False) as f:
        x,y,keys=f['x'],f['y'],f['keys']
    require(np.array_equal(keys,[(a['group'],a['photo'],a['object'],str(r['q'])) for a,r in records(data)])
            and y.tolist()==[r['iou'] for a,r in records(data)] and
            all(r['coverage']>=CFG['min_mask_coverage'] and r['other_iou']<.25 and
                CFG['min_iou']<=r['iou']<=1 for a,r in records(data)),'Training keys')
    groups=sorted(set(keys[:,0]))
    w=weights(keys)
    require(x.shape==(len(y),526) and x.dtype==np.float32 and np.isfinite(x).all() and
            all(abs(w[keys[:,0]==g].sum()-1)<1e-5 for g in groups),'Features and weights')
    require(np.array_equal(adjust([.4,.4,.4],[0,1,2],[0,1,0]),[.4*.75,.5,.4]),'Score bounds')
    return x,y,keys,w,groups


def launch():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    torch.set_num_threads(1)
    require(not (OUT/'intent.json').exists(),'Single authorization')
    x,y,keys,w,groups=verify()
    batches=min(CFG['max_batches_per_epoch'],len(groups))
    require(CFG['epochs']==CFG['endpoint']==5 and batches*5<=70,'Schedule')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(CFG['seed'])
    write(OUT/'intent.json',dict(gate=sha(OUT/'gate.json'),code=sha(DIR/'train_d.py'),plan=CFG))
    start=time.monotonic()
    steps=0
    def telemetry():
        return dict(seconds=time.monotonic()-start,updates=steps,allocated=torch.cuda.max_memory_allocated(0),
                    reserved=torch.cuda.max_memory_reserved(0),private_bytes=allocated(),forwards=0)
    def guard():
        t=telemetry()
        require(t['seconds']<170 and t['allocated']<CFG['max_allocated'] and steps<=70 and
                t['private_bytes']+2**23<CFG['max_private_bytes'],'Budget')
    try:
        require(torch.cuda.is_available() and 'RTX 4070' in torch.cuda.get_device_name(0),'Device')
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction((CFG['max_allocated']-256*2**20)/
                                                   torch.cuda.get_device_properties(0).total_memory,0)
        torch.cuda.reset_peak_memory_stats(0)
        X,Y,W=[torch.as_tensor(a,dtype=torch.float32,device='cuda:0') for a in (x,y,w)]
        model=Quality().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],betas=tuple(CFG['betas']),eps=CFG['eps'],
                              weight_decay=CFG['weight_decay'],foreach=False,fused=False)
        require(sum(p.numel() for p in model.parameters())==527 and
                all(p.dtype==torch.float32 for p in model.parameters()) and
                not any(a.requires_grad for a in (X,Y,W)),'Scope')
        def loss(q,t,w):
            return (smooth_l1_loss(q,t,reduction='none',beta=CFG['beta'])*w).sum()
        def backward(value):
            require(torch.isfinite(value).item(),'Nonfinite loss')
            opt.zero_grad(set_to_none=True)
            value.backward()
            return float(torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['clip'],error_if_nonfinite=True))
        initial=model(X)
        require(torch.all(initial==.5).item(),'Neutrality')
        initial_loss=loss(initial,Y,W)/len(groups)
        norm=backward(initial_loss)
        require(norm>0 and not opt.state,'Numerical gradient gate')
        write(OUT/'numerical.json',dict(loss=initial_loss.item(),gradient=norm,neutral=True,**telemetry()))
        logs=[]
        for epoch in range(1,6):
            order=groups.copy()
            random.Random(CFG['seed']+epoch).shuffle(order)
            norms=[]
            for batch in np.array_split(order,batches):
                indices=torch.tensor(np.flatnonzero(np.isin(keys[:,0],batch)),device='cuda')
                value=loss(model(X[indices]),Y[indices],W[indices])*(batches/len(groups))
                norms.append(backward(value))
                guard()
                require(steps<CFG['max_updates'],'Update budget')
                opt.step()
                steps+=1
                require(all(torch.isfinite(p).all().item() for p in model.parameters()) and
                        all(torch.isfinite(s).all().item() for entry in opt.state.values()
                            for s in entry.values() if torch.is_tensor(s)),'Optimizer state')
            with torch.no_grad():
                q=model(X)
                value=float(loss(q,Y,W)/len(groups))
                require(np.isfinite(value) and ((q>=0)&(q<=1)).all().item(),'Epoch integrity')
                log=dict(epoch=epoch,loss=value,mae=float(((q-Y).abs()*W).sum()/len(groups)),norms=norms,
                         quality=np.quantile(q.cpu().numpy(),[0,.1,.5,.9,1]).tolist(),**telemetry())
                logs.append(log)
                write(OUT/f'epoch-{epoch}.json',dict(log,groups=order))
                print(epoch,steps,value,flush=True)
        guard()
        require(steps==5*batches,'Endpoint')
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        payload=dict(head=state,config=CFG,updates=steps,epoch=5,gate=sha(OUT/'gate.json'))
        def check(path):
            ck=torch.load(path,weights_only=True,map_location='cpu')
            replica=Quality()
            replica.load_state_dict(ck['head'],strict=True)
            require(ck['config']==CFG and all(torch.equal(v,ck['head'][k]) for k,v in state.items()),'Save')
        path=OUT/'quality.pt'
        atomic_write(path,lambda f:torch.save(payload,f),validator=check,overwrite=False)
        torch.cuda.synchronize()
        guard()
        write(OUT/'complete.json',dict(checkpoint=sha(path),device=torch.cuda.get_device_name(0),
              numerical=read(OUT/'numerical.json'),logs=logs,**telemetry()))
    finally:
        write(OUT/'exit.json',telemetry())


if __name__=='__main__':
    launch()
