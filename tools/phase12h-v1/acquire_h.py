"""Single-request HTTPS acquisition. Use the recorded Hub blob map and reject mismatches."""
import hashlib
import http.client
import json
from pathlib import Path
import re
import ssl
import time
from urllib.parse import urlsplit,urljoin
from furniture_bench.persistence import atomic_json

DIR=Path(__file__).resolve().parent
OUT=DIR.parents[1]/'data/open-images/experiments/phase12h-v1'
MODEL=OUT/'model'
REPO='IDEA-Research/grounding-dino-tiny'
HUB='https://huggingface.co/'
API=HUB+'api/models/'+REPO+'?blobs=true'
LICENSE='https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/LICENSE'
LIMIT=10**9
DISK=2**31


def must(v,msg):
    if not v:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    atomic_json(path,obj,overwrite=False)


def usage():
    return sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')])


def transfers():
    return [read(p) for p in sorted(OUT.glob('transfer-*.json'))]


def check_url(url,source):
    u=urlsplit(url)
    allowed=(u.hostname=='raw.githubusercontent.com' and source==LICENSE and url==source or
             source.startswith(HUB) and u.hostname in {'huggingface.co','cdn-lfs.huggingface.co',
             'cdn-lfs-us-1.huggingface.co','cas-bridge.xethub.hf.co','cdn-lfs.hf.co','us.aws.cdn.hf.co'})
    must(u.scheme=='https' and not u.username and not u.password and u.port in (None,443)
         and not u.fragment and allowed,'Unexpected download host '+str(u.hostname))
    return u


def fetch(source,path,maximum,expected=None):
    """Exclusive spool, no automatic retries. Signed locations never enter receipts."""
    receipts=transfers()
    before=sum(r['body_bytes'] for r in receipts)
    must(before+maximum+5*65536+8*2**20<LIMIT and usage()+maximum+4*2**20<DISK,'Quota')
    must(not path.exists() and not any(r['source']==source for r in receipts),'Existing object')
    tmp=path.with_suffix(path.suffix+'.part')
    url=source
    info=dict(source=source,file=path.name,body_bytes=0,requests=[],complete=False)
    try:
        for _ in range(5):
            u=check_url(url,source)
            conn=http.client.HTTPSConnection(u.hostname,timeout=100,context=ssl.create_default_context())
            try:
                conn.request('GET',u.path+('?'+u.query if u.query else ''),
                             headers={'Accept-Encoding':'identity','User-Agent':'Furniture-AI-12H/1.0','Connection':'close'})
                resp=conn.getresponse()
                hop=dict(host=u.hostname,status=resp.status,body=0,date=resp.getheader('Date'))
                info['requests'].append(hop)
                redirect=resp.status in (301,302,303,307,308)
                must(redirect or resp.status==200,'HTTP status '+str(resp.status))
                must(resp.getheader('Content-Encoding','identity')=='identity','Unexpected encoding')
                length=resp.getheader('Content-Length')
                cap=65536 if redirect else maximum
                must(length is None or 0<=int(length)<=cap,'Size mismatch')
                if expected and not redirect:
                    must(length is None or int(length)==expected['size'],'Changed size')
                def stream(f):
                    while True:
                        block=resp.read1(min(1024*1024,cap-hop['body']+1))
                        if not block:
                            break
                        hop['body']+=len(block)
                        info['body_bytes']+=len(block)
                        must(hop['body']<=cap and info['body_bytes']+before<LIMIT,'Body limit')
                        if f is not None:
                            f.write(block)
                    must(length is None or hop['body']==int(length),'Short read')
                if redirect:
                    stream(None)
                    url=urljoin(url,resp.getheader('Location'))
                    continue
                with tmp.open('xb') as f:
                    stream(f)
                size=tmp.stat().st_size
                digest=sha(tmp)
                if expected:
                    must(size==expected['size'],'Length mismatch')
                    if 'lfs' in expected:
                        must(digest==expected['lfs']['sha256'] and size==expected['lfs']['size'],'LFS mismatch')
                    else:
                        git_hash=hashlib.sha1(f'blob {size}\0'.encode()+tmp.read_bytes()).hexdigest()
                        must(git_hash==expected['blobId'],'Git blob mismatch')
                must(not path.exists(),'Exclusive')
                tmp.rename(path)
                info.update(complete=True,bytes=size,sha256=digest)
                print(path.name,size,digest,flush=True)
                return
            finally:
                conn.close()
        raise ValueError('Redirect limit')
    finally:
        write(OUT/f'transfer-{len(receipts):02}.json',info)


def metadata():
    OUT.mkdir()
    MODEL.mkdir()
    fetch(API,OUT/'index.json',2**20)
    doc=read(OUT/'index.json')
    must(doc['id']==REPO and doc['author']=='IDEA-Research' and doc['cardData']['license']=='apache-2.0'
         and re.fullmatch('[0-9a-f]{40}',doc['sha']),'Hub metadata')
    print(doc['sha'],doc['siblings'],doc['config'])


REV='a2bb814dd30d776dcf7e30523b00659f4f141c71'
BASE=HUB+REPO+'/resolve/'+REV+'/'
INDEX='1f5af169364506580e8a5760912a3e41aafb0b43438476195870b08961458a0d'
SMALL=['README.md','config.json','preprocessor_config.json','tokenizer_config.json',
       'special_tokens_map.json','added_tokens.json','tokenizer.json','vocab.txt']
WEIGHT='model.safetensors'
HASH='1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3'


def pinned():
    doc=read(OUT/'index.json')
    must(sha(OUT/'index.json')==INDEX and doc['sha']==REV and doc['config']['model_type']=='grounding-dino','Pin')
    files={f['rfilename']:f for f in doc['siblings']}
    must(files[WEIGHT]['lfs']['sha256']==HASH and files[WEIGHT]['size']==689359096,'Weights')
    return files


def prepare():
    files=pinned()
    write(OUT/'selection.json',dict(repository=REPO,revision=REV,license='apache-2.0',
          files={k:files[k] for k in SMALL+[WEIGHT]}))
    fetch(LICENSE,OUT/'LICENSE',32768)
    must('Apache License' in (OUT/'LICENSE').read_text() and 'Version 2.0' in (OUT/'LICENSE').read_text(),'License')
    for name in SMALL:
        fetch(BASE+name,MODEL/name,files[name]['size'],files[name])
    print((MODEL/'config.json').read_text(),(MODEL/'preprocessor_config.json').read_text())


def weights():
    files=pinned()
    cfg=read(MODEL/'config.json')
    must('license: apache-2.0' in (MODEL/'README.md').read_text() and
         cfg['architectures']==['GroundingDinoForObjectDetection'] and
         all(x['complete'] for x in transfers()) and len(transfers())==2+len(SMALL),'Provenance')
    fetch(BASE+WEIGHT,MODEL/WEIGHT,files[WEIGHT]['size'],files[WEIGHT])
    receipts=transfers()
    write(DIR/'provenance.json',dict(repository=REPO,revision=REV,license='apache-2.0',
          index=INDEX,selection=read(OUT/'selection.json'),transfers=receipts,
          transferred=sum(r['body_bytes'] for r in receipts),allocated=usage()))


if __name__=='__main__':
    import sys
    {'metadata':metadata,'prepare':prepare,'weights':weights}[sys.argv[1]]()
