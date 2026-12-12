"""Bounded read-only DataSeeds metadata. No file downloads or asset URL traversal."""
import datetime
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import sys
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIVATE = ROOT / 'data/licensed-rooms/preparation/phase11f-v1'
DATASET = 'Dataseeds/DataSeeds.AI-Sample-Dataset-DSD'
SERVER = 'datasets-server.huggingface.co'
HOST = 'huggingface.co'
LOG = PRIVATE / 'requests.jsonl'
# Reserve most of the phase budget for protocol overhead, documentation and Git.
CAP = 11_000_000
ROWS = 50
TERMS = ('armchair stool sofa desk cabinet lamp dining bedroom office', 'bed sofa lamp desk cabinet', 'chair','armchair','stool','sofa','living room','office','desk','bedroom','dining','cabinet','lamp','table')


def require(test, msg):
    if not test:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write_once(p, value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    if p.exists():
        require(p.read_bytes()==raw, f'Drift in {p.name}')
        return
    with p.open('xb') as f:
        f.write(raw)


def latest():
    return {x['id']: x for x in map(json.loads, LOG.read_text().splitlines())} if LOG.exists() else {}


def log(row):
    with LOG.open('a') as stream:
        stream.write(json.dumps(row,sort_keys=True)+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def endpoint(kind, term, length):
    if kind=='repo' and not length:
        return HOST, '/api/datasets/'+DATASET
    if kind=='card' and not length:
        return HOST, '/datasets/'+DATASET+'/raw/main/README.md'
    if kind=='info' and not length:
        return SERVER, '/info?'+urlencode(dict(dataset=DATASET,config='default'))
    args = dict(dataset=DATASET,config='default',split='train')
    require(type(length) is int and 1<=length<=ROWS,'Bad slice')
    if kind=='search' and term in TERMS:
        args['query']=term
    else:
        require(kind=='rows' and term=='','Unknown endpoint')
    return SERVER, '/'+kind+'?'+urlencode(dict(**args,offset=0,length=length))


def allowance(records, length, limit):
    require(sum(r['seen'] for r in records)+length<=ROWS,'Record limit')
    require(sum(r['charged'] for r in records)+limit+32768<=CAP,'Transfer limit')


def project(data,length):
    require(isinstance(data['rows'],list) and len(data['rows'])<=length,'Oversized response')
    rows=[]
    for item in data['rows']:
        row=item['row']
        img=row['image']
        require(isinstance(img,dict) and set(img)<={'src','width','height'} and
                img['src'].startswith('https://') and 'bytes' not in row,'Expected viewer reference')
        # Keep neither signed URLs nor unrelated EXIF and contributor information.
        rows.append(dict(index=item['row_idx'],width=img.get('width'),height=img.get('height'),
                    truncated=item.get('truncated_cells'),**{k:row[k] for k in (
                        'image_id','all_labels','segmented_objects','segmentation_masks',
                        'image_title','image_description','scene_description','exif_orientation')}))
    return dict(total=data.get('num_rows_total'),partial=data.get('partial'),rows=rows)


def request(kind,term='',length=0):
    host,path=endpoint(kind,term,length)
    url='https://'+host+path
    key=sha(url.encode())[:16]
    prior=latest()
    for event in prior.values():
        if event.get('retry_after') and 'finished' in event:
            require(event['retry_after'].isdigit() and datetime.datetime.now(datetime.timezone.utc).timestamp()
                    >=event['finished']+int(event['retry_after']),'Wait for service')
    if key in prior:
        prev=prior[key]
        retry=prev.get('retry_after')
        require(prev['status']==503 and retry and retry.isdigit(),'Request already attempted')
        require(datetime.datetime.now(datetime.timezone.utc).timestamp() >=
                prev.get('finished',datetime.datetime.fromisoformat(prev['utc']).timestamp()+46)+int(retry),'Wait for provider')
        key+='-second'
        require(key not in prior,'No further attempts')
    require(not any(x['status'] in ('reserved',401,403,429) for x in prior.values()),'Blocked')
    limit=250000 if not length else min(3500000,400000+length*220000)
    allowance(prior.values(),length,limit)
    require(sum(p.stat().st_blocks*512 for p in PRIVATE.iterdir())<40*2**20,'Storage guard')
    row=dict(id=key,kind=kind,term=term,url=url,seen=length,charged=limit+32768,
             utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='reserved')
    log(row)
    c=http.client.HTTPSConnection(host,timeout=45,context=ssl.create_default_context())
    try:
        c.request('GET',path,headers={'User-Agent':'FurnitureAI/11F metadata assessment',
                                    'Accept-Encoding':'identity','Accept':'text/plain' if kind=='card' else 'application/json'})
        res=c.getresponse()
        mime=res.getheader('Content-Type','').split(';')[0]
        row.update(status=res.status,mime=mime,revision=res.getheader('X-Revision') or res.getheader('X-Repo-Commit'))
        print(kind,term,res.status,mime,res.getheader('Content-Length'),res.getheader('Retry-After'))
        if res.status!=200:
            error=res.read(2048) if mime=='application/json' else b''
            row.update(seen=0,charged=32768+len(error),bytes_read=len(error),
                       finished=datetime.datetime.now(datetime.timezone.utc).timestamp(),
                       retry_after=res.getheader('Retry-After'))
            print(error[:160])
            log(row)
            return
        require(mime in (('text/plain','text/markdown') if kind=='card' else ('application/json',)),
                'Metadata only')
        require(int(res.getheader('Content-Length','0'))<=limit and
                res.getheader('Content-Encoding','identity')=='identity','Unexpected encoding or length')
        raw=res.read(limit)
        require(len(raw)<limit and len(raw)==int(res.getheader('Content-Length',len(raw))),'Truncated metadata')
        data=raw.decode() if kind=='card' else json.loads(raw)
        if length:
            data=project(data,length)
            row.update(seen=len(data['rows']),total=data['total'])
            print(row['seen'],'rows out of',row['total'])
        dest=PRIVATE/(key+'.json')
        write_once(dest,data)
        row.update(bytes_read=len(raw),charged=len(raw)+32768,sha256=sha(raw),file=dest.name,
                   saved_sha256=sha(dest.read_bytes()))
        log(row)
    finally:
        c.close()


if __name__=='__main__':
    os.umask(0o077)
    args=sys.argv[1:]
    request(args[0],args[1] if len(args)>1 else '',int(args[2]) if len(args)>2 else 0)
