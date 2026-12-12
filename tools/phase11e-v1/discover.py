"""Small, allow-listed metadata requests only. Each exact request is single-use."""
from pathlib import Path
from urllib.parse import urlsplit
import http.client
import hashlib
import json
import ssl
import datetime
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'data/open-images/preparation/phase11e-v1'
DOC = 'https://storage.googleapis.com/openimages/web/download_v7.html'
LEDGER = OUT/'transfer.jsonl'
CAP = 31_000_000  # reserve space for headers and overhead


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def readlog():
    return [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def log(entry):
    with LEDGER.open('a') as stream:
        stream.write(json.dumps(entry,sort_keys=True)+'\n')


def links():
    raw = (OUT/'download_v7.html').read_text()
    return set(re.findall(r'https://storage.googleapis.com/[\w./-]+',raw))


def fetch(url,limit=0,*,name=None):
    u = urlsplit(url)
    ensure(u.scheme=='https' and u.netloc=='storage.googleapis.com' and (url==DOC or url in links()),'Unlisted URL')
    ensure(0<=limit<=160000 and (not limit or url==DOC or u.path=='/openimages/v7/oidv7-classes-segmentation.txt'),'Metadata only')
    method = 'GET' if limit else 'HEAD'
    guard = digest((method+url).encode())
    used = {x['key']:x['charge'] for x in readlog()}
    ensure(guard not in used and sum(used.values())+limit+16384<CAP,'Repeat or budget')
    if limit:
        ensure(name and Path(name).name==name and not (OUT/name).exists(),'Output collision')
    rec = dict(key=guard,method=method,url=url,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               charge=limit+16384)
    log(rec)
    c = http.client.HTTPSConnection(u.netloc,timeout=30,context=ssl.create_default_context())
    try:
        c.request(method,u.path,headers={'Accept-Encoding':'identity','User-Agent':'FurnitureAI/11E metadata audit'})
        r = c.getresponse()
        length = int(r.getheader('Content-Length','-1'))
        rec.update(status=r.status,length=length,etag=r.getheader('etag'),hash=r.getheader('x-goog-hash'),
                   generation=r.getheader('x-goog-generation'),content_type=r.getheader('content-type'))
        print(method,url,r.status,length,flush=True)
        ensure(r.status==200 and length>0,'Changed or unavailable source')
        if limit:
            ensure(length<=limit and r.getheader('Content-Encoding','identity')=='identity','Out of scope')
            data = r.read(length)
            ensure(len(data)==length,'Partial metadata')
            with (OUT/name).open('xb') as f:
                f.write(data)
            rec.update(file=name,sha256=digest(data))
        rec.update(bytes=length if limit else 0,charge=(length if limit else 0)+16384)
        log(rec)
    finally:
        c.close()


if __name__=='__main__':
    fetch(DOC,160000,name='download_v7.html')
    for url in sorted(links()):
        if any(k in url for k in ('segmentation','segm','train-images','train-annotations-bbox')) and not url.endswith('zip'):
            print(url)
