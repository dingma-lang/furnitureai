"""Offline scope and supervision checks on existing caches, no adaptation."""
from setup11 import inputs,split,dataset,check,read,HERE,Counter,CLASSES
from adapter11 import targets,torch
from replay22 import caches


def available(rows):
    known={}
    for model,p,dims,z,b,boxes,scores,h in caches(rows):
        if model=='original':
            known[p['image_id']]=(z,b,h)
    check(set(p['image_id'] for p in rows)-known.keys()=={'coco2017:000000208995'},'Missing query inventory')
    return known


if __name__=='__main__':
    torch.set_num_threads(1)
    rows=dataset(inputs()[0])
    check(split(rows)==read(HERE/'protocol.json'),'Split drift')
    known=available(rows)
    checks=[targets(p,*known[p['image_id']][:2]) for p in rows if p['role']=='train' and p['image_id'] in known]
    print({key:sum(len(t[key]) for t in checks) for key in checks[0]})
    print(Counter(CLASSES[c] for t in checks for _,c in t['pos']))
    print([x for t in checks for x in t['omitted']])
