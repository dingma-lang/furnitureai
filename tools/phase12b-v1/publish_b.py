"""Create public metadata from locked results. No images, features, weights or private paths."""
import numpy as np
import torch
from common12b import OUT,DIR,PLAN,CACHE,W,H,CLASSES,read,write,require,sha,disk
from verify_b12 import frame
from evidence12 import predict,hits,truth


def sofa_transitions(rows):
    changes=[]
    for i in range(48,64):
        r=rows[i]
        row=truth(r)
        row['image_id']=str(i)
        with np.load(CACHE/f'{i:02}.npz',allow_pickle=False) as a:
            boxes=a['boxes'].tolist()
            z,y=[torch.from_numpy(a[k]) for k in ('logits','adapted')]
            pp,after=[predict(t,boxes) for t in (z,y)]
            before=hits(row,pp)
            now=hits(row,after)
            for j,p in before.items():
                if p['label']!='sofa' or j in now:
                    continue
                q=p['q']
                changes.append(dict(scene=i,object=j,query=q,winner=CLASSES[y[q].argmax().item()],
                    retained=any(d['q']==q and d['score']>=.15 for d in after),
                    reassigned_tp=any(d['q']==q for d in now.values())))
    return changes


def manifest(rows,render):
    scenes=[]
    for i,r in enumerate(rows):
        c=r['config']
        a=r['objects'][2]
        scenes.append(dict(scene=i,family=c['family'],partition=c['partition'],variant=c['variant'],
            seed=c['seed'],foreground_x=c['foreground_x'],foreground=c['foreground'] if c['variant'] else None,
            target=a,scale=r['target_area_fraction'],scene_sha256=render['records'][i],
            rgb_sha256=r['files']['rgb.png']))
    return dict(size=[W,H],box='pixel xyxy, exclusive maximum',scale='solo pixels / image area',
                physical_id='family + instance id',scenes=scenes)


def main():
    torch.set_num_threads(1)
    comparison=read(OUT/'comparison.json')
    gate=read(OUT/'qualification.json')
    decision=read(OUT/'decision.json')
    require(not gate['passed'] and not decision['updates'] and decision['qualification']==sha(OUT/'qualification.json')
            and comparison['decision']==sha(OUT/'decision.json'),'Decision binding')
    gpu=read(CACHE/'done.json')
    render=read(OUT/'render.json')
    registration=read(OUT/'registration.json')
    rows=[read(frame(i)/'scene.json') for i in range(64)]
    for i,r in enumerate(gpu['receipts']):
        require(sha(frame(i)/'scene.json')==render['records'][i]==r['scene_sha256'] and
                sha(CACHE/f'{i:02}.npz')==r['cache'],'Input drift')
    edge=[abs(x['native_pixels']-x['extended_pixels']) for x in registration['clipped_native_overrides']]
    stats=dict(comparison=comparison,training=gate['report'],decision=decision,
               quality=read(OUT/'quality.json'),device=gpu['device'],precision=gpu['precision'],
               gpu=read(CACHE/'exit.json'),private_bytes=disk(),renderer=render['renderer'],
               render_seconds=render['seconds'],native_check_seconds=registration['seconds'],
               native_check=dict(clipped=len(edge),changed=sum(bool(n) for n in edge),maximum=max(edge)),
               alignment_error_max=max(x['max_logit_error'] for x in gpu['receipts']),
               diagnostic_sofa_losses=sofa_transitions(rows),
               previous_tree=read(OUT/'prior.json')['prior_sha'],
               seals={k:sha(OUT/k) for k in ('prior.json','registration.json','preflight.json',
                       'synthetic-cache/done.json','comparison.json','diagnostic.json','qualification.json')})
    require(stats['private_bytes']<PLAN['max_bytes'],'Storage')
    write(DIR/'scenes.json',manifest(rows,render))
    write(DIR/'metrics.json',stats)
    print(stats['diagnostic_sofa_losses'],stats['native_check'])


if __name__=='__main__':
    main()
