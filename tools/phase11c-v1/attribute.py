"""Frozen linear decomposition on CPU. Never instantiates a detector or optimizer."""
from collections import defaultdict
import numpy as np
import torch
from panel import (B,C,CLASSES,R,CUT,identity,scope,summary,publish,metric,read,sha,digest,
                   predictions,snapshot,check)
from capture_b import references,aligned,tensor_pins
from chair_b import features,coverage,cxcywh_to_xyxy,from_square

PARTS = ('visual','chair','competitors','descriptions')
CASES = ('original','frozen') + tuple('omit_'+k for k in PARTS)


def components(x,w):
    # Split after the original top-64 centering. The base Chair logit is never ablated.
    check(x.shape[1]==w.numel()==528,'Width')
    t = x.double()*w.reshape(-1).double()
    return torch.stack([t[:,:512].sum(1),t[:,513],t[:,512]+t[:,514:519].sum(1),
                        t[:,519:].sum(1)],1)


def corrected(z,terms,omit=None):
    pre = terms.sum(1)
    if omit is not None:
        pre = pre-terms[:,PARTS.index(omit)]
    y = z.clone()
    y[:,1] = (z[:,1].double()+pre.tanh()).float()
    return y


def summarize(samples):
    a = np.concatenate(samples)
    orig,new = a[:,0],a[:,1]
    d = new-orig
    def dist(v):
        return [float(x) for x in np.quantile(v,[0,.1,.5,.9,1])]
    def prob(v):
        return 1/(1+np.exp(-v))
    return dict(n=len(d),correction=dist(d),mean=float(d.mean()),mean_abs=float(abs(d).mean()),
                near={str(c):int((abs(d)>=c).sum()) for c in (.9,.95,.99)},
                original_score=dist(prob(orig)),final_score=dist(prob(new)),
                above=[int((prob(v)>=CUT).sum()) for v in (orig,new)],
                component_mean_abs={name:float(abs(a[:,2+i]).mean()) for i,name in enumerate(PARTS)})


def training_queries(t,z):
    pos = [p['q'] for p in t['positive']]
    negative = list(map(int,t['negative']))
    check(not set(pos)&set(negative),'Polarity conflict')
    return dict(positive=pos,missed_positive=[p['q'] for p in t['positive'] if p['miss']],
                scoped_negative=negative,positive_sofa_vote=[q for q in pos if z[q].argmax()==0],
                other_competitor=[q for q,c,_ in t['competition'] if c!=1],
                sofa_competitor=[q for q,c,_ in t['competition'] if c==0])


def compare_targets(p,boxes,cases):
    truth = [i for i,o in enumerate(p['targets']) if o['label']=='chair']
    cov = {k:coverage(p,y,boxes) for k,y in cases.items()}
    before,after = cov['original'][0],cov['frozen'][0]
    gained = sorted(after.keys()-before.keys())
    lost = sorted(before.keys()-after.keys())
    def gain(i):
        q = after[i]
        return dict(label=p['targets'][i]['label'],query=q,
                    old_winner=CLASSES[cases['original'][q].argmax()],
                    chair_scores=[float(cases[m][q,1].sigmoid()) for m in ('original','frozen')])
    return dict(photo=digest(p['image_id'])[:16],group=digest(p['group'])[:16],
                chairs=len(truth),gained=[gain(i) for i in gained],
                lost=[p['targets'][i]['label'] for i in lost],
                chair_hits={k:[len(set(truth)&set(v[j])) for j in (0,1)] for k,v in cov.items()},
                chair_outputs=[cov[k][2] for k in ('original','frozen')])


def fragment_pressure(p,boxes,logits):
    """Training-side prevalence only. Neither an assignment nor a negative mask."""
    check(p['role']=='train','Optimization only')
    targets = [x['norm'] for x in p['targets'] if x['label']=='chair']
    top = (logits.argmax(1)==1)&(logits[:,1].sigmoid()>=CUT)
    ps = [dict(box=boxes[q],label='chair',score=float(logits[q,1].sigmoid()))
          for q in top.nonzero().flatten().tolist() if metric.area(boxes[q])>0]
    fragments = 0
    for item in metric.nms(ps,C['nms'],C['limit']):
        b = item['box']
        if any(metric.iou(g,b)>=.5 for g in targets):
            continue
        fragments += any(metric.inter(g,b)>=.8*metric.area(b) and
                         metric.area(b)<.6*metric.area(g) for g in targets)
    return fragments


def target_summary(items):
    return dict(n=len(items),groups=len({p['group'] for p in items}),chairs=sum(p['chairs'] for p in items),
                chair_hits={k:[sum(p['chair_hits'][k][i] for p in items) for i in (0,1)] for k in CASES},
                chair_outputs=[sum(p['chair_outputs'][i] for p in items) for i in (0,1)],
                gain_groups=len({p['group'] for p in items if p['gained']}),
                loss_groups=len({p['group'] for p in items if p['lost']}))


def run():
    done = identity()
    torch.set_num_threads(1)
    rows,dev,raw = scope()
    refs = references(rows,dev,raw)
    checkpoint = torch.load(R/'adapter.pt',weights_only=True,map_location='cpu')
    check(checkpoint['config']==C and tensor_pins(checkpoint['adapter'])==read(R/'endpoint.json')['weights'],
          'Weight/config drift')
    w = checkpoint['adapter']['w']
    masks = read(R/'masks.json')
    check(set(masks)=={p['image_id'] for p in rows[:55]},'Training only')
    stored = read(B/'recovery-results.json')
    data = defaultdict(list)
    train, diagnostic, panel = [],[],defaultdict(list)
    worst = 0
    region_max = {}
    for i,p in enumerate(rows):
        uid = p['image_id']
        rec = done['receipts'][uid]
        check(rec['role']==p['role'] and sha(R/rec['file'])==rec['sha256'],'Semantic binding')
        z,b,_ = refs[uid]
        with np.load(R/rec['file'],allow_pickle=False) as s:
            aligned(torch.from_numpy(s['logits']),torch.from_numpy(s['square_cxcywh']),refs[uid])
            x = features(z,torch.from_numpy(s['aliases']),torch.from_numpy(s['visual']))
        t = components(x,w)
        final = snapshot(done,uid)
        y = torch.from_numpy(final['logits'])
        rebuilt = corrected(z,t)
        worst = max(worst,float(abs(rebuilt-y).max()))
        check(worst<=5e-6,'Full decomposition drift')
        cases = dict(original=z,frozen=y)
        for part in PARTS:
            cases['omit_'+part] = corrected(z,t,part)
        samples = torch.cat((z[:,1:2],y[:,1:2],t),dim=1).numpy()
        data[p['role']+'_all'].append(samples)
        if p['role']=='train':
            for k,idx in training_queries(masks[uid],z).items():
                if idx:
                    data[k].append(samples[idx])
            for q,rid in masks[uid]['negative'].items():
                v = samples[int(q),:2]
                region_max[uid,rid] = np.maximum(v,region_max.get((uid,rid),v))
        if p['role']!='panel':
            boxes = from_square(cxcywh_to_xyxy(b),*p['dims']).clamp(0,1).tolist()
            rec = compare_targets(p,boxes,cases)
            if p['role']=='train':
                rec['part_like'] = [fragment_pressure(p,boxes,v) for v in (z,y)]
            (train if p['role']=='train' else diagnostic).append(rec)
            continue
        top0,top1 = z.argmax(1),y.argmax(1)
        active = torch.maximum(z,y).amax(1).sigmoid()>=CUT
        for name,idx in [('sofa_to_chair',active&(top0==0)&(top1==1)),
                         ('chair_to_sofa',active&(top0==1)&(top1==0)),
                         ('original_chair_winner',active&(top0==1))]:
            if idx.any():
                data[name].append(samples[idx.numpy()])
        source = raw[i-68]
        for k,v in dict(cases,reconstructed=rebuilt).items():
            score,label = v.sigmoid().max(1)
            entry = dict(source,logits=v.numpy(),scores=score.numpy(),labels=label.numpy())
            if k=='frozen':
                entry = dict(source,**final)
            panel[k].append(source if k=='original' else entry)
    scoped = [metric.scopes(r) for r in dev]
    scores = {k:summary(scoped,predictions(a,dev),42) for k,a in panel.items()}
    for key in ('tp','fp','fn','ap50','ap75','chairs','post'):
        check(scores['frozen'][key]==scores['reconstructed'][key],'CPU control mismatch '+key)
    summaries = {k:summarize(v) for k,v in data.items()}
    for k,items in [('train',train),('diagnostic',diagnostic)]:
        result = target_summary(items)
        for model,tag in [('original','original'),('frozen','adapted')]:
            check(result['chair_hits'][model]==stored['coverage'][k]['chair'][tag],'Positive coverage drift')
    check(not torch.cuda.is_initialized(),'GPU disabled')
    maxima = 1/(1+np.exp(-np.array(list(region_max.values()))))
    report = dict(components=list(PARTS),checkpoint=done['checkpoint'],cpu_error=worst,
                  training_fragment_counts=[sum(p['part_like'][i] for p in train) for i in (0,1)],
                  training_fragment_groups=[len({p['group'] for p in train if p['part_like'][i]}) for i in (0,1)],
                  distributions=summaries,training=target_summary(train),diagnostic=target_summary(diagnostic),
                  scoped_regions=len(maxima),max_negative_scores=maxima.max(0).tolist(),
                  diagnostic_photos=diagnostic,development=scores)
    publish('attribution.json',report)
    print('training',report['training'],'diagnostic',report['diagnostic'])
    for p in diagnostic:
        if p['gained'] or p['lost']:
            print(p)
    for k,v in scores.items():
        print(k,[v[m] for m in ('tp','fp','fn','ap50','ap75','chairs','post')])
    for k,v in summaries.items():
        print(k,v['n'],v['correction'][2],v['near'],v['above'])


if __name__=='__main__':
    run()
