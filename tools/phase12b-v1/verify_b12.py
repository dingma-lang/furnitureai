"""Fail closed on absent visibility bands, geometry drift or loss of source isolation."""
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
from common12b import DIR,OUT,PLAN,CLASSES,sha,read,write,require,history,W,H,BANDS,disk
from rooms_b import config,build,footprints
from design import CATEGORIES
from render import bbox


def frame(i):
    return OUT/f'rooms/{i:02}'


def verify_pixels(r,ids,parts,solo):
    cfg=r['config']
    require(ids.shape==parts.shape==solo.shape==(H,W) and r['complete_visible']==dict.fromkeys(CLASSES,True),
            'Frame or scope')
    require(np.array_equal(np.array([0]+[p['instance'] for p in r['parts']])[parts],ids) and ids.min()>0,
            'Component registration')
    require([a['id'] for a in r['objects']]==list(range(1,len(r['objects'])+1)) and ids.max()<=len(r['objects']),
            'Instance indexing')
    for a in r['objects']:
        mask=ids==a['id']
        require(bbox(mask)==a['visible_xyxy'] and mask.sum()==a['visible_pixels'],'Visible bounds')
        require(a['label']==('distractor' if 'attached_to' in a else CATEGORIES[a['kind']]),'Class contradiction')
        if 'solo_pixels' in a:
            require(a['in_frame_pixels']-sum(a['occluders'].values())+a['registration_edge_pixels']==a['visible_pixels']
                    and a['solo_pixels']>=a['in_frame_pixels'] and a['registration_edge_pixels']<=max(
                        4,.001*a['in_frame_pixels']),'Visibility accounting')
    t=r['objects'][2]
    vis=ids==3
    require(t['label']=='chair' and not t['truncated'] and t['amodal_xyxy']==bbox(solo)
            and not (vis&~solo).any() and t['solo_pixels']==t['in_frame_pixels']==solo.sum(),'Target amodal drift')
    v=cfg['variant']
    lost=ids[solo&~vis]
    require(set(map(int,np.unique(lost)))==({cfg['foreground_id']} if v else set()),'Occluder mismatch')
    fraction=len(lost)/t['solo_pixels']
    lo,hi=BANDS[v]
    require(lo<=fraction<hi and fraction==t['occlusion'],'Incorrect mask occlusion')
    return fraction


def validate_all():
    report=read(OUT/'render.json')
    require(len(report['records'])==64 and report['seconds']<1800,'Render budget')
    offsets=read(OUT/'placements.json')
    rows=[]
    for i,h in enumerate(report['records']):
        folder=frame(i)
        require(sha(folder/'scene.json')==h,'Manifest drift')
        r=read(folder/'scene.json')
        f,j=divmod(i,4)
        cfg=r['config']
        if not j:
            s,v,c,m=build(f)
            base=s.conf
            base_items=s.items.copy()
            s.items=[a for a in s.items if 'attached_to' not in a]
            require(not footprints(s),'Invalid support')
            # Occluder translates only along X, wholly in front of every other footprint.
            require(v[c[:,1]==len(base_items),1].max() < v[(c[:,1]>2)&(c[:,1]<len(base_items)),1].min(),
                    'Foreground collision')
        require(all(cfg[k]==v for k,v in base.items()) and cfg['scene']==i and cfg['variant']==j and
                cfg['foreground_x']==offsets[f][j] and r['camera']==m.tolist(),'Family consistency')
        require([{k:a[k] for k in ('id','kind','label')} for a in r['objects']]==
                [{k:a[k] for k in ('id','kind','label')} for a in (base_items if j else base_items[:-1])],
                'Object omission or substitution')
        for name in ['rgb','instances','parts','solo']:
            require(sha(folder/(name+'.png'))==r['files'][name+'.png'],'Raster drift')
        rgb,ids,parts,solo=[np.asarray(Image.open(folder/(p+'.png'))) for p in ('rgb','instances','parts','solo')]
        require(rgb.shape==(H,W,3) and 25<rgb.mean()<240 and rgb.std()>12,'Unusable light')
        verify_pixels(r,ids,parts,solo.astype(bool))
        rows.append(r)
    require(len({r['files']['rgb.png'] for r in rows})==64,'Duplicate frame')
    require(len({r['files']['solo.png'] for r in rows})==16 and all(
        r['files']['solo.png']==rows[i//4*4]['files']['solo.png'] for i,r in enumerate(rows)),'Unrelated silhouettes')
    train,diag=[{r['config']['family'] for r in rows if r['config']['partition']==part}
                for part in ('train','diagnostic')]
    require(len(train)==12 and len(diag)==4 and not train&diag,'Cross-partition family')
    return rows


def summarize(rows):
    items=[a for r in rows for a in r['objects'] if a['label'] in CLASSES]
    bands=[]
    for j in range(4):
        occ=[r['objects'][2]['occlusion'] for r in rows[j::4]]
        bands.append(dict(n=len(occ),minimum=min(occ),maximum=max(occ),mean=sum(occ)/len(occ)))
    return dict(frames=len(rows),bands=bands,instances=len(items),
                visible=dict(Counter(a['label'] for a in items if a['visible_pixels'])),
                hidden=sum(not a['visible_pixels'] for a in items),
                clipped=sum(a['truncated'] for a in items),
                discrepancy=sum(a['registration_edge_pixels'] for a in items),
                target_scale_range=[fn(r['target_area_fraction'] for r in rows) for fn in (min,max)])


def run():
    rows=validate_all()
    stats=dict(train=summarize(rows[:48]),diagnostic=summarize(rows[48:]))
    print(stats,flush=True)
    gallery=Image.new('RGB',(4*226,16*191),'#172933')
    pen=ImageDraw.Draw(gallery)
    for i,r in enumerate(rows):
        x,y=(i%4)*226,(i//4)*191
        gallery.paste(Image.open(frame(i)/'rgb.png').resize((224,168)),(x,y))
        pen.text((x+4,y+170),f"{i:02}  {r['config']['family']}  {100*r['objects'][2]['occlusion']:.1f}%",
                 fill='#96e7da' if i<48 else '#f3c47d')
    with (OUT/'gallery.jpg').open('xb') as f:
        gallery.save(f,'JPEG',quality=90)
    require(history()==read(OUT/'prior.json'),'Prior changed')
    write(OUT/'quality.json',dict(stats,seal=sha(OUT/'render.json')))


if __name__=='__main__':
    run()
