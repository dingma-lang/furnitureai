"""Close the fixed pool using independent native safeguards before detector support."""
import csv
import io
from collections import Counter
from furniture_bench.persistence import atomic_write
from audit_j import DIR,OUT,POLICY,must,read,sha,write,verify
from context_j import allocated


def eligibility(r,observation):
    """A second model can supply support but cannot erase an existing veto."""
    assocs=r['associations']
    if len(assocs)!=1:
        return ['ambiguous_source_identity']
    a=assocs[0]
    reasons=list(a['hard_blocks'])+a['additional_blocks']
    if a['legacy']:
        reasons.extend('legacy_'+s for s in a['legacy']['blockers'])
    if observation!='unambiguous_same_chair_fragment':
        reasons.append('visual_uncertainty')
    if not a['dino']['supports']:
        reasons.append('insufficient_corroboration')
    return reasons


def deduplicate(pairs):
    unique={}
    must(len({(x['photo'],x['part']) for x in pairs})==len(pairs),'Repeated candidate')
    for p in sorted(pairs,key=lambda x:(-x['score'],x['part'])):
        unique.setdefault((p['photo'],p['instance']),p)
    groups=len({x['group'] for x in unique.values()})
    return dict(pairs=list(unique.values()),instances=len(unique),groups=groups,
                passed=len(unique)>=POLICY['min_pairs'] and groups>=POLICY['min_groups'])


def stats(rows):
    def count(f):
        return sum(any(f(a) for a in r['associations']) for r in rows)
    def strict(k):
        return count(lambda a:a['dino'][k] and a['dino'][k]['iou']>=.75)
    ids={(r['photo'],a['instance']) for r in rows for a in r['associations']}
    return dict(queries=len(rows),photos=len({r['photo'] for r in rows}),
                groups=len({r['group'] for r in rows}),native_instances=len(ids),
                associations=sum(len(r['associations']) for r in rows),
                masked=count(lambda a:a['part']['mask'] is not None),
                purity80=count(lambda a:a['part']['mask'] and a['part']['mask']['purity']>=.8),
                raw75=strict('raw_vote'),qualified_before_nms75=strict('before_nms'),
                qualified75=strict('qualified'),qualified50=count(lambda a:'association' in a['dino']),
                beats_admitted_whole=count(lambda a:a['better_than_whole']),
                dino_support=count(lambda a:a['dino']['supports']),
                legacy=count(lambda a:a['legacy'] is not None),
                hard_survivors=count(lambda a:not a['hard_blocks']))


def trace(rows,notes):
    stream=io.StringIO()
    out=csv.writer(stream,lineterminator='\n')
    out.writerow('number photo group label query instance source whole_q admitted whole_iou part_iou part_score mask_fraction visible_coverage logit_gap dino_raw_q raw_iou raw_category_score dino_q dino_iou dino_score dino_support improves_whole legacy_id observation hard_blocks other_blocks'.split())
    for r in rows:
        for a in r['associations']:
            w,p,d=a['whole'],a['part'],a['dino']
            raw=d['raw_vote'] or {}
            post=d['qualified'] or {}
            mask=p['mask'] or {}
            out.writerow([r['number'],r['photo'],r['group'],r['category'],r['query'],a['instance'],
                          a['dataset'],w['q'],w['admitted'],w['iou'],p['iou'],p['score'],mask.get('purity'),
                          mask.get('coverage'),a['logit_gap'],raw.get('query'),raw.get('iou'),raw.get('score'),
                          post.get('query'),post.get('iou'),post.get('score'),d['supports'],a['better_than_whole'],
                          (a['legacy'] or {}).get('number'),notes[r['number']],'|'.join(a['hard_blocks']),
                          '|'.join(a['additional_blocks'])])
    return stream.getvalue().encode()


def decision(doc,observations):
    rows=doc['records']
    notes={i:flag for i,flag,_ in observations['rows']}
    must([r['number'] for r in rows]==list(range(1,53)) and set(notes)==set(range(1,53))
         and len(observations['rows'])==52 and len({(r['photo'],r['query']) for r in rows})==52,
         'Missing or duplicated query')
    pairs=[]
    for r in rows:
        if not eligibility(r,notes[r['number']]):
            a,=r['associations']
            must(r['category']=='chair' and not a['legacy'] and a['dino']['supports'],'Unresolved decision')
            pairs.append(dict(photo=r['photo'],group=r['group'],instance=a['instance'],
                              whole=a['whole']['q'],part=r['query'],score=a['part']['score']))
    stats_by_class={c:stats([r for r in rows if r['category']==c]) for c in sorted({r['category'] for r in rows})}
    summary=dict(pool=stats(rows),by_class=stats_by_class,visual_flags=dict(Counter(notes.values())),
                 previous=stats([r for r in rows if any(a['legacy'] for a in r['associations'])]),
                 gate=deduplicate(pairs),publisher=doc['publisher']['rows'],preserved=doc['preserved'],
                 evidence=observations['audit'],policy=doc['policy'])
    return summary,trace(rows,notes)


def validated():
    _,_,pilot,_=verify()
    observations=read(DIR/'observations.json')
    context=read(OUT/'context.json')
    doc=read(OUT/'audit.json')
    must(doc['policy']==sha(DIR/'policy.json') and doc['bindings']==pilot['proof']
         and sha(OUT/'audit.json')==observations['audit']==context['audit']
         and len(context['sheets'])==7 and context['associations']==53 and
         all(sha(OUT/'context'/k)==v for k,v in context['sheets'].items()),'Observation binding')
    summary,table=decision(doc,observations)
    must(allocated()+2**20<POLICY['private_bytes'],'Storage')
    summary.update(context=sha(OUT/'context.json'),observations=sha(DIR/'observations.json'),
                   private_bytes=allocated())
    return summary,table


if __name__=='__main__':
    summary,table=validated()
    atomic_write(DIR/'associations.csv',lambda f:f.write(table),overwrite=False)
    summary['trace']=sha(DIR/'associations.csv')
    write(DIR/'qualification.json',summary)
    print(summary['gate'],summary['by_class']['chair'])
