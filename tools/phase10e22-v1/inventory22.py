"""CPU-only source binding and private Table/Cabinet inspection panels."""
import sys
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase10e20-v1'))
from verify20 import read, signatures, duplicate, signature
from prepare import (ROOT,OUT,sha,ensure,canonical,build,box_intersection,validate_source,
                     CATEGORIES,geometry_issues,atomic_json,checked)
from source_verify import compare_native
from furniture_bench.data import load_image_with_digest
from furniture_bench.geometry import iou

BASE = OUT.parent/'phase10e20-v1/prepared-v1'
PRIVATE = OUT.parent/'phase10e22-v1'
TABLE = {'dining table','Table','Nightstand','Kitchen & dining room table','table','coffee_table'}
CABINET = {'Cabinetry','Chest of drawers','Cupboard','Closet','Filing cabinet','Wardrobe','file_cabinet','cabinet'}


def bound():
    hashes = read(HERE.parent/'phase10e20-v1/manifest.json')['private_sha256']
    ensure(read(BASE/'checksums.json')==hashes and hashes['native-import.json']=='5102ad41849c360a399370c97865d7e7fa3ae90e4adf62843634170b61406744','Parent changed')
    for name,h in hashes.items():
        ensure(sha(BASE/name)==h,'Changed E20 '+name)
    doc=read(BASE/'native-import.json')
    ensure(not doc['active'] and not doc['training_authorized'],'Inactive parent required')
    rebuilt=build()  # E18 verifies source files, grants, content, groups and partitions before decoding.
    rows=doc['photos']
    ensure(len(rows)==len(rebuilt)==101,'Cohort drift')
    for p,old in zip(rows,rebuilt):
        ensure(all(p[k]==v for k,v in old.items() if k!='envelopes') and not p['blocked_group_overlap'],
               'Unverified scope')
    return doc


def candidates(rows):
    return [(p,a) for p in rows for a in p['context'] if a['native_label'] in TABLE|CABINET]


def locked():
    old={a['id']:a['reason'] for a in read(BASE/'evidence.json')['decisions'] if a['category']=='cabinet'}
    for a in read(HERE.parent/'phase10e18-v1/scene-inspection.json')['records']:
        old.setdefault(a['annotation_key'],a['observation'])
    return old


def check_duplicates(pairs):
    registry=signatures()
    for ident,p in {p['image_id']:p for p,a in pairs}.items():
        row,=[s for s in registry if s['image_id']==ident]
        im,_=load_image_with_digest(ROOT/p['path'],p['photo']['image_sha256'])
        sig=signature(im)
        ensure(row['sha256']==p['photo']['image_sha256'] and row['source_identity']==p['rights']['source_photo_id']
               and row['proposed_split']=='train' and all(sig[k]==row[k] for k in ('dhash64','phash63','decoded_pixel_sha256')),
               'Changed duplicate signature or scope: '+ident)
        ensure(not any((duplicate(row,b) or row['source_identity']==b['source_identity'])
                       for b in registry if b['image_id']!=ident),'Review duplicate: '+ident)
    return len(registry)


def panels(pairs):
    old=locked()
    folder=PRIVATE/'panels'
    folder.mkdir(parents=True,exist_ok=False)
    for start in range(0,len(pairs),12):
        page=Image.new('RGB',(1500,1000),'#18202b')
        for j,(p,a) in enumerate(pairs[start:start+12]):
            u,v=(j%3)*500,(j//3)*250
            ImageDraw.Draw(page).text((u,v+3),f"{start+j+1} {a['native_label']} {a['id'][:20]} {p['image_id'][-6:]}",fill='white')
            if a['id'] in old:
                continue
            im,_=load_image_with_digest(ROOT/p['path'],p['photo']['image_sha256'])
            x,y,X,Y=a['box']
            crop=im.crop((max(0,int(x)-5),max(0,int(y)-5),min(im.width,int(X)+6),min(im.height,int(Y)+6)))
            draw=ImageDraw.Draw(im)
            draw.rectangle(a['box'],outline='red',width=3)
            for poly in a['native_annotation'].get('segmentation',[]):
                points=list(zip(poly[::2],poly[1::2]))
                draw.line(points+points[:1],fill='cyan',width=2)
            page.paste(ImageOps.contain(im,(282,224)),(u,v+22))
            page.paste(ImageOps.contain(crop,(211,224)),(u+286,v+22))
        with (folder/f'{start//12}.jpg').open('xb') as stream:
            page.save(stream,'JPEG',quality=95)


if __name__=='__main__':
    rows=bound()['photos']
    pairs=candidates(rows)
    print(len(pairs),len({p['image_id'] for p,a in pairs}),flush=True)
    if sys.argv[1:]==['panels']:
        panels(pairs)
    print(check_duplicates(pairs),flush=True)
    print(compare_native(rows))
