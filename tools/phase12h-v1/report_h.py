"""CPU-only recovery of both cohorts, operating points, PR curves and one-to-one ceilings."""
from collections import Counter
from pathlib import Path
import csv
import io
import numpy as np
import torch
from furniture_bench.persistence import atomic_write
from acquire_h import DIR,OUT,must,write,sha,read,usage
from prepare_h import pins,files,preservation,partitions,annotation,digest,budget
from map_h import PLAN,CLASSES,processor,phrases,decode,postprocess
from cache_g import full_frame
from quality_d import OUT as D,post
from outcomes_f import _known,_details,_headline
from metrics_h import measure,_native_scores,ARMS
from complement_h import compare

DEST=OUT/'capture'


def receipts():
    doc=read(OUT/'inputs.json')
    config=read(OUT/'lock.json')
    final=read(DEST/'done.json')
    state=read(DEST/'exit.json')
    first=read(DEST/'smoke.json')
    must(config['code']==pins() and config['model_state']==final['state_hash']
         and doc['lock']==sha(OUT/'lock.json') and final['inputs']==sha(OUT/'inputs.json'),'Capture fingerprint')
    must(len(final['receipts'])==state['completed']==state['forwards']==len(doc['rows'])==32 and
         state['seconds']<600 and state['peak_allocated']<PLAN['allocated'] and state['updates']==0 and
         first['state']['forwards']==first['state']['completed']==1 and
         first['receipt']==sha(DEST/'00.json'),'Capture budget')
    return doc,config,final,state


def restore(i,spec,proc,row,r):
    path=DEST/f'{i:02}.npz'
    must(read(DEST/f'{i:02}.json')==r and r['cache']==sha(path) and r['source']==row['sha256'] and
         r['index']==i,'Raw cache mismatch')
    with np.load(path,allow_pickle=False) as f:
        data,text,error=decode(proc,spec,torch.from_numpy(f['ids'])[None],torch.from_numpy(f['logits'])[None],
                               torch.from_numpy(f['cxcywh']),row['dims'])
        must(set(data)==set(f.files) and all(np.array_equal(f[k],v) for k,v in data.items()) and
             text==r['native_text'] and error==r['max_pixel_error'],'Mapping drift')
    outputs,stats=postprocess(data,spec)
    must(stats==r['summary'],'Operating drift')
    return data,outputs


def cohort(role,parts,raw,proc,spec,doc,done):
    panel=role=='exposed'
    rows=[]
    ps={k:{} for k in ARMS}
    extra={k:{} for k in ('reference_raw','card','card_raw')}
    sources={'dino':{},'11B':{}}
    stats=Counter()
    for i,p in enumerate(parts[role]):
        j=i+13 if panel else i
        uid=p['image_id']
        truth=annotation(role,p)
        row=doc['rows'][j]
        rec=done['receipts'][j]
        must(row['cohort']==role and row['scope']==digest(truth) and row['index']==i and
             all(row[k]==p[k] for k in ('sha256','group','image_id','dims','path')),'Scope')
        rows.append(truth)
        data,outputs=restore(j,spec,proc,row,rec)
        stats.update(rec['summary'])
        for k in extra:
            extra[k][uid]=outputs[k]
        ps['dino'][uid]=outputs['dino']
        ps['reference'][uid]=outputs['reference']
        sources['dino'][uid]=dict(boxes=data['boxes'],scores=data['categories'],ambiguous=data['unresolved'])
        v=full_frame(p,raw[i] if panel else None)
        boxes=v['box']
        sources['11B'][uid]=dict(boxes=boxes,scores=v['adapted'])
        ps['original'][uid]=post(boxes,*v['original_recorded'])
        ps['11B'][uid]=post(boxes,*v['adapted_recorded'])
        with np.load(D/'qualities.npz',allow_pickle=False) as f:
            ps['12D'][uid]=post(boxes,*v['adapted_recorded'],f[role+'_'+str(j)])
    summary,curves=measure(role,rows,ps)
    summary['complement']=compare(rows,ps,sources)
    summary['raw_counts']=dict(stats)
    previous=read(DIR.parent/'phase12d-v1/results.json')['comparisons'][role]
    for name in ('original','11B','12D'):
        keys=('categories','tp','fp','fn','precision','recall','ap50','ap75','detections') if panel else (
              'hits50','hits75','detections')
        must(all(summary['arms'][name][k]==previous[name][k] for k in keys),'Historical comparison '+name)
    summary['other_reference_points']={}
    known=_known(rows)
    for name,predictions in extra.items():
        d=_details(rows,predictions,known)
        out=_headline(rows,predictions,d,known,False)
        if panel:
            _native_scores(out,d)
        summary['other_reference_points'][name]=out
    return summary,curves


def curve_bytes(curves):
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow(['arm','iou_percent','scope','inclusive_score','TP','FP','precision','recall'])
    for arm,tables in curves.items():
        for band,bylabel in tables.items():
            for label,points in bylabel.items():
                for x in points:
                    writer.writerow([arm,band,label,x['threshold'],x['tp'],x['fp'],x['precision'],x['recall']])
    return buf.getvalue().encode()


def results():
    torch.set_num_threads(1)
    doc,config,done,state=receipts()
    proc=processor()
    spec=phrases(proc)
    must(spec==config['phrases'] and CLASSES==['sofa','chair','table','bed','desk','cabinet','lamp'],'Taxonomy')
    parts,raw=partitions()
    product={}
    for role in ('diagnostic','exposed'):
        product[role],curves=cohort(role,parts,raw,proc,spec,doc,done)
    times={}
    for name in ('preprocess_s','detector_s','processing_s'):
        t=[r[name] for r in done['receipts']]
        times[name]=dict(total=sum(t),first=t[0],median=float(np.median(t)),mean=sum(t)/32,
                         warm_mean=sum(t[1:])/31,diagnostic=sum(t[:13])/13,exposed=sum(t[13:])/19)
    product.update(controls=doc['control'],config=config,history=doc['history'],lock=doc['lock'],
                   inputs=done['inputs'],done=sha(DEST/'done.json'),exit=sha(DEST/'exit.json'),
                   device=done['device'],times=times,stats=state,allocated=usage(),
                   max_pixel_error=max(r['max_pixel_error'] for r in done['receipts']),
                   report_code=sha(Path(__file__)))
    return product,curve_bytes(curves)


def run():
    files()
    budget()
    product,curve=results()
    must(product['history']==preservation() and not torch.cuda.is_initialized(),'Preservation')
    path=DIR/'precision-recall.csv'
    atomic_write(path,lambda f:f.write(curve),overwrite=False)
    product['curves']=sha(path)
    write(DIR/'results.json',product)
    for name in ('diagnostic','exposed'):
        s=product[name]
        print(name,s['targets'],s['complement']['overlap']['50']['counts'])
        for arm,h in s['arms'].items():
            print(arm,[h.get(k) for k in ('detections','hits50','hits75','fp','precision','recall','ap50','ap75')])


if __name__=='__main__':
    run()
