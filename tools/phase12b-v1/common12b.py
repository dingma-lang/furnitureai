from pathlib import Path
import hashlib
import json
from render import sha, read, write, require, ROOT, OUT as OLD, CLASSES, W, H

DIR=Path(__file__).resolve().parent
OUT=OLD.parent/'phase12b-v1'
CACHE=OUT/'synthetic-cache'
BANDS=[(0,.01),(.10,.20),(.20,.30),(.30,.40)]
PLAN=read(DIR/'plan.json')


def disk():
    return sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')])


def history():
    from binding import historical
    h=historical()
    require(h==read(OLD/'preflight.json')['history'],'Real history drift')
    report=read(DIR.parent/'phase12a-v1/metrics.json')
    require(sha(OLD/'results.json')==report['results_sha256'] and
            sha(OLD/'synthetic-cache/done.json')==report['cache_receipt_sha256'],'12A seal')
    for i,r in enumerate(read(OLD/'synthetic-cache/done.json')['receipts']):
        folder=OLD/f'room{i:02}'
        require(sha(OLD/f'synthetic-cache/{i:02}.npz')==r['cache'] and sha(folder/'scene.json')==r['scene_sha256'],
                '12A scene drift')
        for name,expected in read(folder/'scene.json')['files'].items():
            require(sha(folder/name)==expected,'12A raster drift')
    tree={str(p.relative_to(OLD)):sha(p) for p in sorted(OLD.rglob('*')) if p.is_file()}
    return dict(history=h,prior_files=len(tree),prior_sha=hashlib.sha256(json.dumps(tree,sort_keys=True).encode()).hexdigest())


if __name__=='__main__':
    current=history()
    print(current['prior_files'],current['prior_sha'])
    if OUT.exists():
        require(current==read(OUT/'prior.json'),'Preservation')
    else:
        OUT.mkdir(exist_ok=False)
        write(OUT/'prior.json',current)
