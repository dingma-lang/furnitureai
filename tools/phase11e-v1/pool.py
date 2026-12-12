"""Select unique, previously unattempted training IDs and stream only their local annotations."""
import hashlib
import json
import re
import sqlite3
import sys

from discover import HERE,ROOT,OUT,ensure,digest
sys.path.insert(0,str(HERE.parent/'phase10c5-v1'))
from g5_inventory import json_entries
from furniture_bench.persistence import atomic_json

LV = ROOT/'data/lvis/metadata/phase7-v1'
CO = ROOT/'data/coco/metadata/phase6b-v1'
INDEX = LV/'furniture-index.sqlite'
INV = CO/'candidate-inventory.jsonl'
CFILE = CO/'extracted/annotations/instances_train2017.json'
LFILE = LV/'lvis_v1_train.json.zip'
REG = ROOT/'data/coco/rights-audits/phase10e8-v1/historical-exclusion-registry.json'
E9 = ROOT/'reports/phase10e9-v1/rights-by-ID.json'
CO_SEAT = {62}
LV_SEAT = {19,232,464,889,710,1018}
LIMIT = 750
PINS = {INDEX:'fd0fa4b605ba44277ff2e7cf1fa9c1db4a7695a0cbe59c4947614b4e36a98e84',
        INV:'efa36660364637f10a9af4b98e5f864e1c08d860abefa569f7263eaea7ac55f8',
        CFILE:'610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d',
        LFILE:'334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba'}


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,obj):
    if path.exists():
        ensure(read(path)==obj,'Drift '+path.name)
    else:
        ensure(len(json.dumps(obj))<14_000_000,'Output too large')
        atomic_json(path,obj,overwrite=False)


def exclusions():
    reg = read(REG)
    ids = set(reg['image_ids']) | set(reg['previous_attempted_or_paused_ids'])
    photos = set(reg['source_photo_ids'])
    for r in read(E9)['records']:
        ids.add(r['image_id'])
        photos.add(r['source_photo_id'])
    for audit in ('coco/rights-audits/phase6c-v1/rights-audit-v3.json',
                  'lvis/rights-audits/phase7-v1/rights-audit.json',
                  'lvis/rights-audits/phase8a-v1/rights-audit.json'):
        for r in read(ROOT/'data'/audit)['records']:
            ids.add(f"coco2017:{r['coco_image_id']:012}")
            photos.add(r.get('source_photo_id',r.get('source_identity')))
    for file in ['phase5-v1/screening-final-v1/screening.json']:
        photos.update(x['source_identity'] for x in read(ROOT/'data/open-images/image-pilots'/file)['images'])
    photos.update(x['source_identity'] for x in read(
        ROOT/'data/open-images/preparation/phase6a-v1/license-attribution-ledger.json')['records'])
    return ids,photos


def source(url):
    key=re.fullmatch(r'https?://(?:farm[0-9]+\.staticflickr\.com|live\.staticflickr\.com)/\d+/(\d+)_[\w]+\.jpg',url)
    return 'flickr-photo:'+key.group(1) if key else None


def select():
    ensure(all(sha(f)==h for f,h in PINS.items()),'Changed source')
    ids,photos=exclusions()
    seen=set()
    selected={}
    db=sqlite3.connect(INDEX.as_uri()+'?mode=ro&immutable=1',uri=True)
    db.execute('pragma temp_store=memory')
    def add(i,url):
        key=source(url)
        uid=f'coco2017:{i:012}'
        if not key or uid in ids or key in photos or key in seen:
            return
        seen.add(key)
        selected[i]=key
    # Local index filters only. No COCO validation or LVIS validation material.
    for i,url in db.execute("""SELECT c.id,c.flickr FROM coco c JOIN images l ON l.id=c.id
         WHERE c.source_split='train' AND l.split='train' AND c.license=4 AND
         EXISTS (SELECT 1 FROM facts f WHERE f.image=c.id AND f.split='train'
                 AND f.category IN (19,232,464,889) AND f.polygons>0)
         ORDER BY c.id LIMIT ?""",(LIMIT,)):
        add(i,url)
    db.close()
    indexed=len(selected)
    with INV.open() as f:
        for line in f:
            if len(selected)>=LIMIT:
                break
            r=json.loads(line)
            if (r['source_partition']=='train2017' and r['metadata_license_id']==4
                    and 62 in r['usable_category_ids'] and r['indoor_metadata_context']
                    and not r['outside_context']):
                add(r['coco_image_id'],r['original_flickr_asset_url'])
    ensure(0<len(selected)<=LIMIT and len(selected)==len(seen),'Selection scope')
    print('LVIS indexed',indexed,'total',len(selected),flush=True)
    return selected


def collect():
    ids=select()
    result={i:dict(id=i,source=key,anns=[],labels={},context={}) for i,key in ids.items()}
    db=sqlite3.connect(INDEX.as_uri()+'?mode=ro&immutable=1',uri=True)
    for i,r in result.items():
        split=db.execute('SELECT split FROM images WHERE id=?',(i,)).fetchall()
        ensure(len(split)<=1,'LVIS split conflict')
        r['lvis_split']=split[0][0] if split else None
    db.close()
    for tag,path,seats in [('COCO',CFILE,CO_SEAT),('LVIS',LFILE,LV_SEAT)]:
        names={}
        found=set()
        for kind,obj in json_entries(path,path.stem if tag=='LVIS' else None):
            if kind=='categories':
                names[obj['id']]=obj['name']
            elif kind=='images' and obj['id'] in ids:
                r=result[obj['id']]
                ensure(obj['id'] not in found,'Duplicate record')
                found.add(obj['id'])
                dims=[obj['width'],obj['height']]
                expected=f"train2017/{obj['id']:012}.jpg"
                ensure(obj['coco_url'].endswith('/'+expected) and dims==r.setdefault('dims',dims),'Source geometry')
                if tag=='COCO':
                    ensure(obj['license']==4 and source(obj['flickr_url'])==r['source'],'Identity')
                    r.update(asset=obj['flickr_url'],licence_id=4,endpoint='https://s3.amazonaws.com/images.cocodataset.org/'+expected)
                else:
                    r.update(nonexhaustive=obj['not_exhaustive_category_ids'],negative=obj['neg_category_ids'])
            elif kind=='annotations' and obj['image_id'] in ids:
                r=result[obj['image_id']]
                cat=obj['category_id']
                r['context'].setdefault(tag,set()).add(cat)
                if cat not in seats | ({63,65,67} if tag=='COCO' else {982,558,358,468,1013,1179}):
                    continue
                seg=obj.get('segmentation')
                polygons=isinstance(seg,list) and bool(seg)
                x,y,w,h=obj['bbox']
                ann=dict(native=tag,category=cat,id=obj['id'],xywh=[x,y,w,h],crowd=bool(obj.get('iscrowd')),
                         ignore=bool(obj.get('ignore')),area=obj['area'],candidate=cat in seats,
                         polygon_count=len(seg) if polygons else 0,sha256=digest(json.dumps(
                             obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()))
                if polygons and cat in seats:
                    ensure(all(len(poly)>=6 and len(poly)%2==0 for poly in seg),'Malformed polygon')
                    xs=[v for poly in seg for v in poly[0::2]]
                    ys=[v for poly in seg for v in poly[1::2]]
                    ann['extent']=[min(xs),min(ys),max(xs),max(ys)]
                r['anns'].append(ann)
        required=set(ids) if tag=='COCO' else {i for i,r in result.items() if r['lvis_split']=='train'}
        ensure(required==found,'Missing image metadata')
        for r in result.values():
            cats=sorted(r['context'].pop(tag,[]))
            r['labels'][tag]=[names[i] for i in cats]
            for a in r['anns']:
                if a['native']==tag:
                    a['label']=names[a['category']]
        print(tag,'bound',len(found),flush=True)
    for r in result.values():
        del r['context']
    save(OUT/'inventory.json',list(result.values()))


if __name__=='__main__':
    collect()
