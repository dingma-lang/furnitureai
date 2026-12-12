"""Local-only E15 inspection panels. Never present excluded rows."""
import io
import sys
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'phase10e18-v1'))
from prepare import ROOT, OUT, checked, build, ensure

CLASSES = {361:'desk', 626:'lamp', 181:'cabinet'}
PRIVATE = OUT.parent/'phase10e20-v1'


def inventory():
    return [(r, a) for r in checked('combined-training-readiness.json')['source_rows']
            if r['split']=='train' and r['source'] in ('phase7_LVIS','phase8c_LVIS')
            for a in r['resolved_targets'] if a['native_id'] in CLASSES]


def panels():
    ids = {a['original_annotation']['id'] for _, a in inventory()}
    candidates = [(p,a) for p in build() for a in p['context']
                  if a['dataset']=='LVIS' and a['native_annotation']['id'] in ids]
    ensure(len(candidates)==57, 'Changed inspection set')
    folder = PRIVATE/'panels'
    folder.mkdir(parents=True, exist_ok=False)
    for offset in range(0,len(candidates),9):
        page = Image.new('RGB',(1500,825),'#17202a')
        for i,(p,a) in enumerate(candidates[offset:offset+9]):
            raw = (ROOT/p['path']).read_bytes()
            ensure(hashlib.sha256(raw).hexdigest()==p['photo']['image_sha256'],'Photo changed')
            im = Image.open(io.BytesIO(raw)).convert('RGB')
            x,y,X,Y = a['box']
            crop = im.crop((max(0,int(x)-8),max(0,int(y)-8),min(im.width,int(X)+9),min(im.height,int(Y)+9)))
            draw = ImageDraw.Draw(im)
            draw.rectangle(a['box'],outline='red',width=2)
            for poly in a['native_annotation']['segmentation']:
                points = list(zip(poly[::2],poly[1::2]))
                draw.line(points+points[:1],fill='cyan',width=2)
            u,v = i%3*500,i//3*275
            page.paste(ImageOps.contain(im,(276,246)),(u,v+22))
            page.paste(ImageOps.contain(crop,(217,246)),(u+278,v+22))
            ImageDraw.Draw(page).text((u,v+3),f"{offset+i+1}  {a['id']}   {a['native_label']}   {p['image_id']}",fill='white')
        with (folder/f'{offset//9}.jpg').open('xb') as stream:
            page.save(stream,'JPEG',quality=94)


if __name__ == '__main__':
    panels()
