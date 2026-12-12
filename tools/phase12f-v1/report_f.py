"""CPU-only verification, attribution, feasibility gate and conditional evaluation."""
from collections import Counter
import time,sys
import numpy as np
import torch
from policy_f import (OUT,D,DIR,PLAN,CUT,read,write,sha,require,CLASSES,post,merge,
                      select,proposals,metric)
from prepare_f import budget,verify_lock,partitions,cached,history,R,anchor,digest
from geometry_f import map_boxes
from outcomes_f import summarize
from measure_d import annotation,labels
from adapter11 import neg_indices
from chair_b import features,checked,from_square,cxcywh_to_xyxy


def gate(rows,ps,report):
    cfg=PLAN['gate']
    a,b=report['11B'],report['12F']
    h,j=[labels(rows,ps[k])[0] for k in ('11B','12F')]
    groups={r['image_id']:r['group'] for r in rows}
    gain={groups[k[0]] for k in j.keys()-h.keys()}
    worse={groups[k[0]] for k in h.keys()-j.keys()}
    details=[]
    def material(x,y):
        return y-x>=cfg['meaningful_gain'] or (x<.75<=y and y-x>=cfg['cross75_gain'])
    for k in sorted(h.keys() & j.keys()):
        before,after=h[k][1],j[k][1]
        if material(before,after):
            gain.add(groups[k[0]])
        if material(after,before):
            worse.add(groups[k[0]])
        if abs(after-before)>1e-9:
            details.append(dict(group=groups[k[0]],category=k[1],target=int(k[2]),before=before,after=after))
    changes=report['changes']
    checks=dict(registration=report['registration'],groups=len(gain)>=cfg['improved_groups'],
        balanced=len(gain)>=len(worse),retention=len(h.keys()-j.keys())<=cfg['max_lost'],
        high_iou=b['hits75']-a['hits75']>=cfg['min_net_hits75'],
        localization=(changes['mean_shared_iou_change'] or 0)>=-cfg['max_mean_iou_drop'],
        count=b['detections']<=a['detections']*(1+cfg['max_count_growth']),
        duplication=sum(changes['duplicate_candidates_added'].values())<=cfg['max_new_duplicate_candidates'],
        fragmentation=sum(changes['fragment_candidates_added'].values())<=cfg['max_new_fragment_candidates'],
        edge=report['crop']['edge_uses']<=cfg['max_artificial_boundary_uses'],
        scoped=report['scoped']['new']<=cfg['max_new_scoped_negatives'])
    return dict(passed=all(checks.values()),checks=checks,improved=sorted(gain),
                regressed=sorted(worse),shared_changes=details)


def scoped(p,items):
    chairs=[v for v in items if v['label']=='chair' and v['score']>=CUT]
    b=np.array([d['box'] for d in chairs]).reshape(-1,4)*np.tile(p['dims'],2)
    return {(chairs[q]['q'],name) for q,name in neg_indices(p,b).items()}


def check_arrays(folder,done,p,j,index,adapter):
    rec=done['receipts'][index]
    path=folder/f'{index:03}.npz'
    crop=p['views'][j]['crop']
    require(rec['cache']==sha(path) and rec['inputs']==done['inputs'] and rec['index']==index
            and rec['photo']==p['sha256'] and rec['view']==j and rec['crop']==crop,'Provenance')
    with np.load(path,allow_pickle=False) as f:
        b=f['square_cxcywh']
        boxes,valid,dist=map_boxes(b,crop,p['dims'])
        x,y,u,v=crop
        local=from_square(cxcywh_to_xyxy(torch.from_numpy(b)),u-x,v-y).double().clamp(0,1).numpy()
        ref=local*np.array([u-x,v-y]*2)+[x,y,x,y]
        delta=float(abs(boxes*np.tile(p['dims'],2)-ref).max())
        require(delta<.001 and np.array_equal(boxes,f['boxes']) and np.array_equal(dist,f['edge'])
                and np.array_equal(valid,f['valid']) and np.array_equal(f['query'],np.arange(3600)),'Registration')
        z=torch.from_numpy(f['logits'])
        scores=checked(adapter,z,features(z,torch.from_numpy(f['aliases']),torch.from_numpy(f['visual'])))
        require((scores-torch.from_numpy(f['adapted'])).abs().max()<=5e-6 and
                np.array_equal(torch.from_numpy(f['adapted']).sigmoid().numpy(),f['scores']),'Re-score')
        crop_scores=f['scores']
        start=time.monotonic()
        proposed=proposals(boxes,dist,valid,crop_scores,crop,j)
        elapsed=time.monotonic()-start
        flips=Counter(CLASSES[int(z[q].argmax())]+'->'+item['label'] for item in proposed
                      if item['score']>=CUT for q in [item['q']%3600] if CLASSES[int(z[q].argmax())]!=item['label'])
    return proposed,delta,flips,elapsed


def cohort(name,items,folder,done,rows,raw,start):
    loc=start
    arms=['11B','12F'] if name=='train' else ['original','11B','12D','12F']
    ps={k:{} for k in arms}
    truth=[]
    private=[]
    changes=[]
    deltas=[]
    switches=Counter()
    rivals=Counter()
    scope=Counter()
    shot=[]
    adapter=anchor()
    overhead=0.
    proposal_time=0.
    for item in items:
        i=item['index']
        p=rows[i]
        uid=p['image_id']
        require(item['image_id']==uid and item['sha256']==p['sha256'] and item['group']==p['group'],'Identity')
        truth.append(annotation('exposed' if name=='exposed' else 'diagnostic',p))
        boxes,saved,original=cached(p,raw[i] if name=='exposed' else None)
        t=time.monotonic()
        require(item['views']==select(p['dims'],boxes,saved),'Selection changed')
        overhead+=time.monotonic()-t
        ps['11B'][uid]=post(boxes,saved['scores'],saved['labels'])
        if name!='train':
            ps['original'][uid]=post(boxes,*original)
            with np.load(D/'qualities.npz',allow_pickle=False) as f:
                q=f[name+'_'+str(i+(13 if name=='exposed' else 0))]
                ps['12D'][uid]=post(boxes,saved['scores'],saved['labels'],q)
        views=[]
        for j in range(len(item['views'])):
            props,diff,flips,elapsed=check_arrays(folder,done,item,j,loc,adapter)
            proposal_time+=elapsed
            loc+=1
            switches.update(flips)
            deltas.append(diff)
            views.append(props)
        t=time.monotonic()
        result,events=merge(boxes,saved,views)
        overhead+=time.monotonic()-t
        ps['12F'][uid]=result
        changes.extend(events)
        for e in events:
            if e['edge']:
                continue
            same_location=max(ps['11B'][uid],key=lambda v:metric.iou(e['box'],v['box']),default=None)
            if same_location and metric.iou(same_location['box'],e['box'])>=.5:
                rivals[same_location['label']+'->'+e['label']]+=1
        if name=='train':
            a=scoped(p,ps['11B'][uid])
            b=scoped(p,result)
            scope.update(entries=len(p['prior_local_negative_evidence']),before=len(a),after=len(b),new=len(b-a))
        shot.append(dict(photo=digest(uid)[:16],crops=len(views),added=sum(e['action']=='added' for e in events),
                         refined=sum(e['action']=='refined' for e in events)))
        private.append(dict(uid=uid,decisions=events,kept=result))
    report=summarize(name,truth,ps)
    times=done['receipts'][start:loc]
    require(max(deltas,default=0)<.001,'Mapping error')
    report['registration']=True
    pairs=[v for v in changes if not v['edge'] and v['paired_iou']>=.5]
    report['crop']=dict(photos=shot,views=len(times),frequency=dict(Counter(str(s['crops']) for s in shot)),
        seconds=sum(r['inference_seconds'] for r in times),detector_seconds=sum(r['detector_seconds'] for r in times),
        select_and_merge_seconds=overhead,proposal_seconds=proposal_time,
        seconds_per_photo=sum(r['inference_seconds'] for r in times)/len(items),
        max_pixel_error=max(deltas,default=0),votes=len(changes),actions=dict(Counter(v['action'] for v in changes)),
        edge_uses=sum(e['edge'] and e['action'] in ('added','refined') for e in changes),
        interior_score_pairs=len(pairs),median_delta=float(np.median([v['score']-v['full_score'] for v in pairs])) if pairs else None,
        adapter_switches=dict(switches),nearest_full_competition=dict(rivals),
        paired_below=sum(v['full_score']<CUT for v in pairs))
    if name=='train':
        report['scoped']=dict({k:scope[k] for k in ('entries','before','after','new')})
        report['gate']=gate(truth,ps,report)
    else:
        past=read(DIR.parent/'phase12d-v1/results.json')['comparisons'][name]
        for k in arms[:-1]:
            for field in (('hits50','hits75','detections') if name=='diagnostic' else
                          ('precision','recall','tp','fp','fn','ap50','ap75','detections','categories')):
                require(report[k][field]==past[k][field],'Reference drift '+k+' '+field)
    write(OUT/f'{name}-provenance.json',private)
    report['details_sha256']=sha(OUT/f'{name}-provenance.json')
    return report,loc


def run(stage):
    torch.set_num_threads(1)
    verify_lock()
    folder=OUT/stage
    done=read(folder/'done.json')
    resources=read(folder/'exit.json')
    manifest=OUT/f'{stage}-inputs.json'
    data=read(manifest)
    require(done['inputs']==sha(manifest) and done['frozen']==read(R/'model.json')['frozen'] and
            done['adapter']==PLAN['adapter'] and resources['completed']==resources['forwards']==data['views']
            and resources['peak_allocated']<=PLAN['max_allocated'] and resources['cumulative_seconds']<600 and
            resources['cumulative_forwards']<=156 and history()==read(OUT/'baseline.json')['prior'],'Preservation')
    parts,raw=partitions()
    loc=0
    results={}
    for name in (['train'] if stage=='pilot' else ['diagnostic','exposed']):
        items=[p for p in data['photos'] if p['role']==name]
        report,loc=cohort(name,items,folder,done,parts[name],raw,loc)
        results[name]=report
        print(name,'hits',[(k,report[k]['hits50'],report[k]['hits75'],report[k]['detections'])
              for k in report['pair_order']],report['crop']['actions'],report.get('gate'),flush=True)
    require(loc==data['views'],'Scope')
    if stage=='pilot':
        results['gate']=results['train']['gate']
    results.update(resources=resources,device=done['device'],manifest=sha(manifest),receipt=sha(folder/'done.json'),
                   lock=sha(OUT/'lock.json'),baseline=sha(OUT/'baseline.json'),bytes_before_report=budget())
    write(OUT/f'{stage}-report.json',results)
    write(DIR/f'{stage}.json',results)


if __name__=='__main__':
    run(sys.argv[1])
