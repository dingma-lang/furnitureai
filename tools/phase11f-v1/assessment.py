"""Offline, metadata-only assessment. Polygon extents are never detector targets."""
import math
from collections import Counter
import sys
from provider import HERE, PRIVATE, DATASET, ROOT, CAP, ROWS, require, sha, read, latest, write_once

REV='ec9d657bedb70db5f70c9d49a634ad119153b993'
VOCAB={
    'Chair':{'chair','chairs','wooden chairs','mesh chair','pool chairs','folding chairs',
             'armchair','armchairs','arm chair','arm chairs','office chair','dining chair'},
    'Sofa':{'sofa','sofas','couch','couches','loveseat'},
    'Table':{'table','tables','wooden table','dining table','coffee table','side table'},
    'Desk':{'desk','desks'},
    'Cabinet':{'cabinet','cabinets'},
    'Lamp':{'lamp','lamps','table lamp','floor lamp','desk lamp','oil lamp'},
    'Bed':{'bed','beds'},
    'StoolUnresolved':{'stool','stools','wooden stool','bar stool','bar stools'},
    'CupboardUnresolved':{'cupboard','cupboards'}
}
LABEL={v:k for k,values in VOCAB.items() for v in values}


def polygon(poly,w,h):
    if not isinstance(poly,list) or len(poly)<6 or len(poly)%2:
        return None
    if not all(type(x) in (int,float) and math.isfinite(x) for x in poly):
        return None
    x,y=poly[::2],poly[1::2]
    extent=[min(x),min(y),max(x),max(y)]
    if min(extent)<-1e-6 or max(x)>w+1e-6 or max(y)>h+1e-6:
        return None
    if abs(sum(x[i-1]*y[i]-y[i-1]*x[i] for i in range(len(x))))<1e-6:
        return None
    return extent


def seat_proxies(regions,w,h):
    # Geometric cues only. Neither this count nor a singular noun certifies an instance.
    seats=[x for x in regions if x['family'] in ('Chair','Sofa','StoolUnresolved')]
    interior=[]
    for x in seats:
        if x['family']!='Chair' or x['plural'] or not x['xyxy']:
            continue
        a,b,c,d=x['xyxy']
        if min(a,b,w-c,h-d)<=1:
            continue
        if any(y['xyxy'] is None or (
                max(a,y['xyxy'][0])<min(c,y['xyxy'][2]) and
                max(b,y['xyxy'][1])<min(d,y['xyxy'][3]))
                for y in seats if y is not x):
            continue
        interior.append(x['ordinal'])
    return interior


def inspect(r):
    w,h=r['width'],r['height']
    require(all(type(k) is int and k>0 for k in (w,h)),'Dimensions')
    require(r['image_id'] and r['truncated']==[],'Incomplete source row')
    labels,polys=r['segmented_objects'],r['segmentation_masks']
    require(isinstance(labels,list) and isinstance(polys,list) and len(labels)==len(polys),'Unpaired')
    extents=[]
    for i,(name,p) in enumerate(zip(labels,polys)):
        norm=' '.join(name.casefold().split()).rstrip('.')
        extents.append(dict(ordinal=i,native=name,family=LABEL.get(norm),
                            xyxy=polygon(p,w,h),plural=norm.endswith('s')))
    furniture=[item for item in extents if item['family']]
    evidence=Counter(x['native'] for x in furniture)
    return (dict(image_id=r['image_id'],train_row=r['index'],viewer_wh=[w,h],
                 polygon_count=len(polys),geometry_failures=sum(x['xyxy'] is None for x in extents),
                 furniture_native=dict(evidence),source_group=None,instance_identity_verified=False,
                 interior_singular_chair_ordinals=seat_proxies(extents,w,h),
                 rights='DSD commercial-use claim, contributor chain and releases unresolved',
                 flags=sorted(k for k,v in {
                    'no_target_region':not furniture,
                    'plural_region':any(x['plural'] for x in furniture),
                    'potential_chair_sofa_competition':{'Chair','Sofa'}<={x['family'] for x in furniture},
                    'stool_purpose_unknown':any(x['family']=='StoolUnresolved' for x in furniture),
                    'orientation_missing':not r.get('exif_orientation')}.items() if v),
                 admission='inactive'),extents)


def aggregate(per_image):
    counts={}
    for family in VOCAB:
        sets=[[x for x in row if x['family']==family] for row in per_image]
        counts[family]=dict(images=sum(bool(s) for s in sets),regions=sum(map(len,sets)),
             singular_images=sum(any(not x['plural'] for x in s) for s in sets),
             singular_regions=sum(not x['plural'] for s in sets for x in s),
             plural_regions=sum(x['plural'] for s in sets for x in s),
             valid_extents=sum(x['xyxy'] is not None for s in sets for x in s))
    return counts


def metadata():
    records=list(latest().values())
    require(all(x['status'] in (200,503) and x.get('revision') in (None,REV) for x in records),'Snapshot')
    require(sum(x['charged'] for x in records)<=CAP and sum(x['seen'] for x in records)<=ROWS,'Budget')
    rows={}
    docs={}
    for log in records:
        if not log.get('file'):
            require(log['seen']==0,'Unresolved response')
            continue
        path=PRIVATE/log['file']
        require(sha(path.read_bytes())==log['saved_sha256'],'Metadata drift')
        data=read(path)
        if log['kind'] in ('repo','card','info'):
            docs[log['kind']]=data
            continue
        require(log['revision']==REV and not data['partial'] and len(data['rows'])==log['seen'],'Incomplete')
        for r in data['rows']:
            require(rows.setdefault(r['image_id'],r)==r,'Conflicting record')
    require(len({r['index'] for r in rows.values()})==len(rows),'Row alias')
    info=docs['info']['dataset_info']
    require(docs['repo']['sha']==REV and 'license: apache-2.0' in docs['card'] and
            'ready for commercial/non-commercial use' in docs['card'],'Card changed')
    require(info['features']['image']['_type']=='Image' and
            info['splits']['train']['num_examples']==7010 and
            info['splits']['validation']['num_examples']==762,'Unexpected schema')
    return rows,records


def preservation():
    sys.path.insert(0,str(HERE.parent/'phase11e-v1'))
    import screen
    old=read(screen.HERE/'screening.json')
    path=screen.OUT/'rights-queue.json'
    require(screen.sha(path)==old['queue_sha256'] and screen.sha(screen.OUT/'inventory.json')==
            old['inventory_sha256'],'11E drift')
    # Only recheck the quarantined 40 and historical hashes. No prior query qualification.
    previous=read(path)['records']
    require(len(previous)==40 and all(not p['active'] for p in previous),'11E activation')
    proof=screen.preservation([dict(source=x['source'],anns=[x['target']]) for x in previous])
    require(proof==old['history'],'Historical drift')
    return dict(**proof,restricted=186,shortlist_sha256=old['queue_sha256'])


def run():
    rows,receipts=metadata()
    public=[]
    private={}
    for r in sorted(rows.values(),key=lambda v:v['index']):
        record,regions=inspect(r)
        public.append(record)
        private[r['image_id']]=regions
    write_once(PRIVATE/'extent-audit.json',private)
    base=dict(dataset=DATASET,revision=REV,split='train',authorized=False,active=False)
    for filename,purpose,entries in [
            ('A-free','No cleared training instances',[]),
            ('B-commercial','No paid offer or exact paid IDs',[]),
            ('C-unresolved','Semantic labels only. Identity and group gates open.',public),
            ('D-independent','No verified exhaustive seven-category rooms',[])]:
        write_once(HERE/(filename+'.json'),dict(**base,purpose=purpose,records=entries))
    write_once(HERE/'assessment.json',dict(**base,
        receipts=[{k:v for k,v in e.items() if k not in ('finished','file')} for e in receipts],
        bytes_read=sum(e['bytes_read'] for e in receipts),charged=sum(e['charged'] for e in receipts),
        inspected=sum(e['seen'] for e in receipts),unique=len(public),
        polygons=sum(x['polygon_count'] for x in public),bad_geometry=sum(x['geometry_failures'] for x in public),
        categories=aggregate(private.values()),history=preservation()))
    print(len(public),aggregate(private.values()))


if __name__=='__main__':
    run()
