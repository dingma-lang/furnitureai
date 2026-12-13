"""Frozen prompt, explicit character-span mapping and two independent operating points."""
from types import SimpleNamespace
import inspect
import numpy as np
import torch
from transformers import BertTokenizerFast,GroundingDinoImageProcessor,GroundingDinoProcessor
from acquire_h import DIR,MODEL,read,must

PLAN=read(DIR/'plan.json')
CLASSES=PLAN['classes']


def processor():
    p=GroundingDinoProcessor(
        image_processor=GroundingDinoImageProcessor.from_pretrained(MODEL,local_files_only=True),
        tokenizer=BertTokenizerFast.from_pretrained(MODEL,local_files_only=True))
    params=inspect.signature(p.post_process_grounded_object_detection).parameters
    must(params['threshold'].default==PLAN['native_threshold'] and
         params['text_threshold'].default==PLAN['text_threshold'],'Native defaults')
    ip=p.image_processor
    must(ip.size==dict(shortest_edge=800,longest_edge=1333) and ip.do_resize and ip.do_pad and
         ip.do_rescale and ip.do_normalize and ip.pad_size is None,'Unexpected processor')
    return p


def phrases(p):
    words=[(w,i) for i,group in enumerate(PLAN['aliases']) for w in group]
    words.extend((w,-1) for w in PLAN['exclude'])
    prompt=' '.join(w+'.' for w,i in words)
    tok=p.tokenizer(prompt,return_offsets_mapping=True)
    ids=tok.input_ids
    offsets=tok.offset_mapping
    must(p.tokenizer.is_fast and len(ids)<256 and ids[0]==101 and ids[-1]==102
         and ids.count(1012)==len(words) and p.tokenizer.unk_token_id not in ids,'Token boundaries')
    spans=[]
    start=0
    for w,c in words:
        end=start+len(w)
        idx=[j for j,(u,v) in enumerate(offsets) if start<=u<v<=end]
        must(idx and prompt[start:end]==w and ids[idx[-1]+1]==1012
             and p.tokenizer.decode([ids[j] for j in idx])==w,'Phrase drift')
        spans.append(dict(text=w,category=c,indices=idx))
        start=end+2
    parts=[i for s in spans for i in s['indices']]
    must(sorted(parts)==[i for i,t in enumerate(ids) if t not in (101,102,1012)],'Token assignment')
    return dict(prompt=prompt,ids=ids,spans=spans,tokens=p.tokenizer.convert_ids_to_tokens(ids))


def mapping(scores,spec):
    """Map full raw token scores. A category never inherits another phrase's token."""
    n=len(scores)
    must(scores.shape==(n,256) and np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1,'Scores')
    categories=np.zeros((n,7),np.float32)
    veto=np.zeros(n,np.float32)
    partial=np.zeros(n,bool)
    for span in spec['spans']:
        s=scores[:,span['indices']]
        value=s.min(1)
        c=span['category']
        if c<0:
            veto=np.maximum(veto,value)
        else:
            categories[:,c]=np.maximum(categories[:,c],value)
        partial|=(s.max(1)>PLAN['text_threshold']) & (value<=PLAN['text_threshold'])
    maximum=categories.max(1)
    positive=categories>PLAN['text_threshold']
    excluded=(veto>PLAN['text_threshold']) | (veto>=maximum)
    ambiguous=(positive.sum(1)>1) | ((categories==maximum[:,None]).sum(1)>1)
    unresolved=excluded | ambiguous
    native_ok=(positive.sum(1)==1) & ~partial & ~excluded
    return dict(categories=categories,winner=categories.argmax(1),veto=veto,
                unresolved=unresolved,partial=partial,ambiguous=ambiguous,native_ok=native_ok)


def boxes_xyxy(cx,dims):
    must(cx.ndim==2 and cx.shape[1]==4 and np.all((cx>=0)&(cx<=1)),'Normalized CXCYWH')
    a=cx.astype(float)
    xy=np.concatenate([a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2],axis=1)
    clipped=np.clip(xy,0,1)
    valid=(clipped[:,2:]>clipped[:,:2]).all(1)
    return clipped,xy*np.tile(dims,2),valid


def decode(p,spec,ids,logits,cx,dims):
    """Cross-check 900 box conversions and native retained queries, in CPU FP32."""
    n=len(cx)
    length=len(spec['ids'])
    must(ids.tolist()==[spec['ids']] and logits.shape==(1,n,256)
         and cx.shape==(n,4) and torch.isfinite(cx).all()
         and torch.isfinite(logits[:,:,:length]).all() and torch.isneginf(logits[:,:,length:]).all(),
         'Nonfinite active output or unexpected padding')
    logits,coords=logits.contiguous(),cx.contiguous()
    prob=logits[0].sigmoid().numpy()
    must((prob[:,length:]==0).all(),'Padding contributes')
    boxes,px,valid=boxes_xyxy(coords.numpy(),dims)
    values=mapping(prob,spec)
    native=p.post_process_grounded_object_detection(SimpleNamespace(logits=logits,pred_boxes=coords[None,:]),
             input_ids=ids,target_sizes=[(dims[1],dims[0])])[0]
    best=prob.max(1)
    kept=np.flatnonzero(best>PLAN['native_threshold'])
    independent=torch.cat([coords[:,:2]-coords[:,2:]/2,coords[:,:2]+coords[:,2:]/2],dim=1)
    independent=(independent*torch.tensor(dims*2)).numpy()
    error=float(np.max(np.abs(px-independent)))
    must(error<.002 and np.allclose(native['boxes'].numpy(),px[kept],rtol=0,atol=.002)
         and np.array_equal(best[kept],native['scores'].numpy())
         and len(native['text_labels'])==len(kept),'Native box or score alignment')
    for q,text in zip(kept,native['text_labels'],strict=True):
        selected=[spec['ids'][i] for i in np.flatnonzero(prob[q,:length]>PLAN['text_threshold']) if i!=0]
        must(p.tokenizer.decode(selected)==text,'Native text extraction')
    arrays=dict(query=np.arange(n,dtype=np.int32),logits=logits[0].numpy(),prob=prob,ids=ids[0].numpy(),
                cxcywh=coords.numpy(),boxes=boxes,pixels_unclipped=px,valid=valid,native_score=best,
                native_ids=kept,**values)
    return arrays,native['text_labels'],error


def native_mask(probs,spec,threshold,text):
    """A native decoded phrase must contain only complete aliases of one class."""
    hit=np.zeros((len(probs),len(CLASSES)),bool)
    veto=np.zeros(len(probs),bool)
    for span in spec['spans']:
        active=probs[:,span['indices']]>text
        c=span['category']
        if c<0:
            veto|=active.any(1)
        else:
            hit[:,c]|=active.all(1)
            veto|=active.any(1) & ~active.all(1)
    return (probs.max(1)>threshold) & ~veto & (hit.sum(1)==1),hit.argmax(1)


def postprocess(data,spec):
    from quality_d import metric
    ok=data['valid']
    def proposals(mask,labels,confidence):
        return [dict(q=int(q),label=CLASSES[labels[q]],box=data['boxes'][q].tolist(),score=float(confidence[q]))
                for q in np.flatnonzero(ok & mask)]
    def nms(items):
        return metric.nms(items,PLAN['nms'],PLAN['limit'])
    scores=data['categories'].max(1)
    mapped=proposals(~data['unresolved'] & (scores>=PLAN['floor']),data['winner'],scores)
    result=dict(dino=nms(mapped))
    stats=dict(queries=len(scores),unresolved_at_cut=int((data['unresolved'] & (scores>=PLAN['score'])).sum()),
               mapped_at_cut=sum(x['score']>=PLAN['score'] for x in mapped))
    card=PLAN['card_example']
    for arm,level,text in [('reference',PLAN['native_threshold'],PLAN['text_threshold']),
                           ('card',card['threshold'],card['text_threshold'])]:
        keep,labels=native_mask(data['prob'],spec,level,text)
        native=proposals(keep,labels,data['native_score'])
        result[arm+'_raw']=native
        result[arm]=nms(native)
        stats[arm+'_above']=int((data['native_score']>level).sum())
        stats[arm+'_mapped']=len(native)
    return result,stats
