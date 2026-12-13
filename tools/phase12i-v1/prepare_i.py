"""Bind the exact 12H detector and 11B scoring protocol to optimization rows only."""
import json
from pathlib import Path
import torch
from acquire_h import DIR as H, OUT as PRIOR, read,write,must,sha
from map_h import PLAN as DINO,phrases,processor
from prepare_h import files,preservation,pins,partitions,prepare_image,tensor_pins,digest
from cache_g import full_frame,R
from report_h import results
from fusion_i import DIR,CFG,CLASSES

OUT=PRIOR.parent/CFG['phase']
DEST=OUT/'capture'


def usage():
    return sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')] if p.exists())


def budget():
    must(usage()+32*2**20<CFG['disk'],'Storage limit')


def publish(name,obj):
    budget()
    must(usage()+len(json.dumps(obj))*4+2**20<CFG['disk'],'JSON quota')
    write(OUT/name,obj)


def policy():
    return {k:sha(DIR/k) for k in ('plan.json','fusion_i.py','prepare_i.py','capture_i.py','pilot_i.py','final_i.py')}


def history():
    files()
    past=read(H/'results.json')
    must(sha(H/'results.json')==CFG['control_report'] and sha(PRIOR/'lock.json')==CFG['control_lock']
         and past['config']['code']==pins() and past['config']==read(PRIOR/'lock.json')
         and past['history']==preservation() and sha(PRIOR/'capture/done.json')==past['done']
         and sha(PRIOR/'inputs.json')==past['inputs'] and sha(H/'precision-recall.csv')==past['curves']
         and past['report_code']==sha(H/'report_h.py'),'Historical records')
    manifest=read(PRIOR/'capture/done.json')
    for r in manifest['receipts']:
        must(sha(PRIOR/'capture'/f"{r['index']:02}.npz")==r['cache'],'12H cache')
    return dict(previous=CFG['control_report'],lock=CFG['control_lock'],original=past['history'],
                dino=DINO['sha256'],state=past['config']['model_state'],receipts=past['done'])


def replay():
    past,curve=results()
    past['curves']=sha(H/'precision-recall.csv')
    must(past==read(H/'results.json') and curve==(H/'precision-recall.csv').read_bytes(),'12H replay')
    ref=past['exposed']
    methods=dict(ref['arms'],reference_raw=ref['other_reference_points']['reference_raw'])
    return {a:{k:v[k] for k in ['precision','recall','tp','fp','fn','ap50','ap75'] if k in v}
            for a,v in methods.items()}


def train():
    parts,_=partitions()
    rows=parts['train']
    masks=read(R/'masks.json')
    must(len(rows)==len({r['sha256'] for r in rows})==len({r['image_id'] for r in rows})==55
         and {r['image_id'] for r in rows}==set(masks) and all(r['role']=='train' for r in rows)
         and len({r['group'] for r in rows})==52 and sum(len(r['targets']) for r in rows)==158
         and sum(len(r['prior_local_negative_evidence']) for r in rows)==30,'Training scope')
    keys=('image_id','group','sha256')
    must(all(not {r[k] for r in rows} & {r[k] for role in CFG_ROLES for r in parts[role]} for k in keys),
         'Phase 12H overlap')
    return rows


CFG_ROLES=('exposed','diagnostic')


def identity(r):
    return dict(**{k:r[k] for k in ('image_id','group','role','sha256','path','dims')},
                annotation=digest([r[k] for k in ('targets','restricted','legacy','context','prior_local_negative_evidence')]))


def prepare():
    torch.set_num_threads(1)
    must(not OUT.exists() and not torch.cuda.is_initialized(),'Exclusive CPU preparation')
    frozen=policy()
    before=history()
    report=replay()
    p=processor()
    spec=phrases(p)
    must(spec==read(PRIOR/'lock.json')['phrases'] and CLASSES==DINO['classes'] and
         all(CFG[k]==DINO[k] for k in ('native_threshold','text_threshold','score','nms','limit')),'Policy drift')
    rows=[]
    for r in train():
        full_frame(r)
        record=identity(r)
        record['preprocessing']=tensor_pins(prepare_image(p,spec,record))
        rows.append(record)
    must(policy()==frozen and not torch.cuda.is_initialized(),'Source drift')
    OUT.mkdir()
    publish('lock.json',dict(policy=frozen,history=before,replay=report))
    publish('inputs.json',dict(rows=rows,lock=sha(OUT/'lock.json')))
    publish('intent.json',dict(inputs=sha(OUT/'inputs.json'),policy=frozen))
    print('Verified',len(rows),report,flush=True)


def lock():
    doc=read(OUT/'inputs.json')
    intent=read(OUT/'intent.json')
    frozen=read(OUT/'lock.json')
    must(sha(OUT/'inputs.json')==intent['inputs'] and intent['policy']==policy()==frozen['policy']
         and doc['lock']==sha(OUT/'lock.json') and sha(PRIOR/'lock.json')==CFG['control_lock']
         and len(doc['rows'])==CFG['forwards']==55 and all(r['role']=='train' for r in doc['rows'])
         and len({r['sha256'] for r in doc['rows']})==55,'Locked inputs')
    return doc,intent,frozen


if __name__=='__main__':
    prepare()
