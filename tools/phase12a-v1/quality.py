"""No new rendering. Validate the sealed rooms, and make the local gallery."""
from collections import Counter
import itertools
import numpy as np
from PIL import Image,ImageDraw
from render import HERE,OUT,W,H,CLASSES,sha,read,write,validate,spec,require,footprints,Builder


def split_check(rooms):
    def keys(part):
        rows=[r for r in rooms if r['config']['partition']==part]
        return ({r['config']['family'] for r in rows},{r['geometry_sha256'] for r in rows},
                {o['seed'] for r in rows for o in r['config']['objects']},
                {r['files']['rgb.png'] for r in rows})
    a,b=keys('train'),keys('diagnostic')
    require(len(a[0])==6 and len(b[0])==2 and not any(x&y for x,y in zip(a,b)),'partition leak')
    require(len(a[1]|b[1])==len(a[3]|b[3])==len(rooms)==32,'duplicate')
    require([r['config'] for r in rooms]==[spec(i) for i in range(32)],'cohort')


def rooms():
    done=read(OUT/'render.json')
    data=[]
    for i,h in enumerate(done['records']):
        path=OUT/f'room{i:02}'
        require(sha(path/'scene.json')==h,'Scene drift')
        data.append(validate(path))
    split_check(data)
    return data


def audit():
    data=rooms()
    gallery=Image.new('RGB',(4*258,8*218),'#14202c')
    pen=ImageDraw.Draw(gallery)
    thumbs=[]
    out={}
    for i,r in enumerate(data):
        require(not footprints(Builder(r['config'])),'footprint or height')
        img=Image.open(OUT/f'room{i:02}/rgb.png')
        thumbs.append(np.array(img.convert('L').resize((32,24)),float))
        x,y=i%4*258,i//4*218
        gallery.paste(img.resize((256,192)),(x,y))
        pen.text((x+6,y+195),f"{i:02}   {r['config']['family']}    {r['config']['partition']}",
                 fill='#8de1c1' if i<24 else '#f3c56d')
    near=min(float(np.abs(a-b).mean()) for a,b in itertools.combinations(thumbs,2))
    require(near>4,'near duplicate')
    for part in ('train','diagnostic'):
        rows=[r for r in data if r['config']['partition']==part]
        items=[a for r in rows for a in r['objects'] if a['label'] in CLASSES]
        chairs=[a for a in items if a['label']=='chair']
        out[part]=dict(scenes=len(rows),families=sorted({r['config']['family'] for r in rows}),
            counts=dict(Counter(a['label'] for a in items if a['visible_pixels'])),
            chair_types=dict(Counter(a['kind'] for a in chairs)),instances=len(items),
            invisible=sum(not a['visible_pixels'] for a in items),
            clipped=sum(a['truncated'] for a in items),tiny_visible=sum(0<a['visible_pixels']<256 for a in items),
            occlusion_any=sum(a['occluded_pixels']>0 for a in items),
            chair_occlusion_any=sum(a['occluded_pixels']>0 for a in chairs),
            chair_occlusion_max=max(a['occlusion'] for a in chairs),
            clipped_chairs=sum(a['truncated'] for a in chairs),
            solo_discrepancy_pixels=sum(a['registration_edge_pixels'] for a in items))
    with (OUT/'gallery.jpg').open('xb') as f:
        gallery.save(f,'JPEG',quality=90)
    write(OUT/'quality.json',dict(out,minimum_mae=near,seal=sha(OUT/'render.json')))
    print(out,near)


if __name__=='__main__':
    audit()
