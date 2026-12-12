"""Compare the private import back to original local publisher annotation files."""
import csv
import sys
from collections import Counter

from prepare import ROOT, canonical, ensure
sys.path.insert(0,str(ROOT/'tools/phase10c5-v1'))
from g5_inventory import json_entries


def compare_native(rows):
    counts=Counter()
    sources={a['original_source'] for p in rows for a in p['context']}
    for rel in sorted(sources):
        selected=[(p,a) for p in rows for a in p['context'] if a['original_source']==rel]
        path=ROOT/rel
        dataset=selected[0][1]['dataset']
        expected={a['id']:a for _,a in selected}
        ensure(len(expected)==len(selected),'Repeated annotation key within source')
        if dataset=='OpenImages':
            with (ROOT/'data/open-images/metadata/phase5-v1/oidv7-class-descriptions-boxable.csv').open() as stream:
                names=dict(csv.reader(stream))
            ids={p['image_id'] for p,_ in selected}
            with path.open(newline='') as stream:
                for raw in csv.DictReader(stream):
                    if raw['ImageID'] in ids:
                        h=canonical(raw)
                        a=expected.pop('OpenImages:'+h[:20])
                        ensure(h==a['native_sha256'] and names[raw['LabelName']]==a['native_label'],'OI source row mismatch')
                        counts[dataset]+=1
        else:
            photos={int(p['image_id'].split(':')[1]):p['photo'] for p,_ in selected}
            names={}
            dimensions={}
            for kind, obj in json_entries(path,path.stem if path.suffix=='.zip' else None):
                if kind=='images' and obj['id'] in photos:
                    dimensions[obj['id']]=(obj['width'],obj['height'])
                elif kind=='categories':
                    names[obj['id']]=obj['name']
                elif kind=='annotations' and obj['image_id'] in photos:
                    a=expected.pop(f"{dataset}:{obj['id']}")
                    ensure(canonical(obj)==a['native_sha256'] and obj==a['native_annotation'],'Publisher instance mismatch')
                    counts[dataset]+=1
            ensure(all(names[a['native_category_id']]==a['native_label'] for _,a in selected),'Native class name differs')
            ensure(all(dimensions[k]==(v['width'],v['height']) for k,v in photos.items()),'Source dimensions differ')
        ensure(not expected,'Native source rows missing')
    return dict(counts)
