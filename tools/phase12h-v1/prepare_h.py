"""Verify receipts and freeze the input order, scoring protocol and tensors offline."""
from pathlib import Path
import os
import platform
import hashlib
import numpy as np
import torch
import transformers
from transformers import GroundingDinoForObjectDetection
from acquire_h import (DIR,MODEL,OUT,REPO,REV,HASH,SMALL,WEIGHT,sha,read,must,write,
                       transfers,pinned,usage)
from map_h import PLAN,processor,phrases,CLASSES
from cache_g import seals,control,partitions,digest
from measure_d import annotation
from geometry_f import load_photo
from capture_b import tensor_pins

ROOT=DIR.parents[1]
G=DIR.parent/'phase12g-v1'
G_PRIVATE=OUT.parent/'phase12g-v1'


def budget():
    must(usage()+32*2**20<PLAN['disk'],'Private allocation limit')


def pins():
    paths=['plan.json','provenance.json','acquire_h.py','map_h.py','prepare_h.py',
           'capture_h.py','metrics_h.py','complement_h.py']
    return {k:sha(DIR/k) for k in paths}


def preservation():
    old=seals()
    g=read(G/'assessment.json')
    h=read(G/'result.json')
    must(old==g['before'] and all(sha(G/k)==v for k,v in g['code'].items()) and
         sha(G/'inventory.json')==g['inventory'] and sha(G_PRIVATE/'photos.json')==g['private'] and
         sha(G_PRIVATE/'pilot.json')==h['pilot'] and sha(G_PRIVATE/'intent.json')==h['lock'] and
         sha(G_PRIVATE/'train-decisions.json')==h['train']['decisions'],'Historical records')
    return dict(old=old,previous=sha(G/'result.json'),inputs=sha(G/'assessment.json'))


def files():
    must(os.environ['HF_HUB_OFFLINE']==os.environ['TRANSFORMERS_OFFLINE']=='1','Offline only')
    records=transfers()
    pub=read(DIR/'provenance.json')
    must(PLAN['revision']==REV and PLAN['model']==REPO and PLAN['sha256']==HASH and
         pub['transfers']==records and sum(x['body_bytes'] for x in records)==pub['transferred']<=10**9
         and set(p.name for p in MODEL.iterdir())==set(SMALL+[WEIGHT]),'File scope')
    meta=pinned()
    for r in records:
        name=r['file']
        path=(MODEL if name in meta else OUT)/name
        must(r['complete'] and path.stat().st_size==r['bytes'] and sha(path)==r['sha256'],'File mismatch')
    must(records[-1]['sha256']==HASH,'Model SHA')
    budget()


def load():
    model,info=GroundingDinoForObjectDetection.from_pretrained(MODEL,use_safetensors=True,
        local_files_only=True,dtype=torch.float32,use_kernels=False,output_loading_info=True)
    model.eval().requires_grad_(False)
    cfg=model.config
    must(not any(info.values()) and cfg.backbone_config.model_type=='swin' and cfg.text_config.model_type=='bert'
         and cfg.num_queries==900 and cfg.max_text_len==256 and not cfg.use_pretrained_backbone
         and not cfg.use_timm_backbone and sum(p.numel() for p in model.parameters())==172249090,
         'Unexpected architecture')
    return model


def fingerprint(model):
    h=hashlib.sha256()
    for k,v in [*model.named_parameters(),*model.named_buffers()]:
        must(not v.requires_grad and v.grad is None,'Gradient state')
        h.update(str((k,v.dtype,list(v.shape))).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare_image(p,spec,row):
    path=(ROOT/row['path']).resolve()
    must(path.is_relative_to(ROOT/'data'),'Path scope')
    image=load_photo(path,row['sha256'],row['dims'])
    inputs=p(images=image,text=spec['prompt'],return_tensors='pt')
    w,h=image.size
    b,c,y,x=inputs.pixel_values.shape
    must((b,c)==(1,3) and max(x,y)<=1333 and min(x,y)<=800 and
         (min(x,y)==800 or max(x,y)>=1332) and abs(x/y-w/h)<.01
         and inputs.pixel_mask.shape==(1,y,x) and inputs.pixel_mask.all()
         and inputs.attention_mask.all() and inputs.input_ids.tolist()==[spec['ids']]
         and torch.isfinite(inputs.pixel_values).all(),'Input registration')
    return inputs


def prepare():
    torch.set_num_threads(1)
    files()
    p=processor()
    spec=phrases(p)
    frozen=fingerprint(load())
    config=dict(code=pins(),model_state=frozen,phrases=spec,torch=str(torch.__version__),
                transformers=transformers.__version__,python=platform.python_version(),cuda=torch.version.cuda)
    write(OUT/'lock.json',config)
    history=preservation()
    reference=control()
    print('Control',reference,flush=True)
    parts,_=partitions()
    items=[]
    for role,n in PLAN['cohorts'].items():
        must(len(parts[role])==n,'Partition size')
        for i,row in enumerate(parts[role]):
            item={k:row[k] for k in ('image_id','path','sha256','dims','group')}
            item.update(cohort=role,index=i,scope=digest(annotation(role,row)))
            item['preprocessing']=tensor_pins(prepare_image(p,spec,item))
            items.append(item)
    must([r['cohort'] for r in items]==['diagnostic']*13+['exposed']*19 and
         all(len({r[k] for r in items})==32 for k in ('image_id','group','sha256')) and
         not {r['group'] for r in items}&{r['group'] for r in parts['train']},'Partition isolation')
    must(pins()==config['code'] and not torch.cuda.is_initialized(),'CPU preparation')
    write(OUT/'inputs.json',dict(lock=sha(OUT/'lock.json'),rows=items,history=history,control=reference))
    print('Ready',len(items),usage(),frozen)


if __name__=='__main__':
    prepare()
