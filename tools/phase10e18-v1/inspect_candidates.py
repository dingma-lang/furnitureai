"""Render candidate extents on local training-side pixels for offline inspection."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
from prepare import build, ROOT


def source_candidates(rows):
    return [(p,a) for p in rows for a in p['context']
                if a['disposition'] in ('additional_native_candidate','withheld_after_scene_inspection')]

def masked_sample(rows):
    chosen=[]
    for label in ('desk','lamp','cabinet','dining table'):
        candidates=[]
        for p in rows:
            w,h=p['photo']['width'],p['photo']['height']
            for a in p['context']:
                if (a['native_label']!=label or a['disposition']!='historically_masked' or a['mask_checks']
                    or not a['native_annotation'].get('segmentation') or p['blocked_group_overlap']):
                    continue
                x,y,X,Y=a['box']
                margin=min(x/w,y/h,1-X/w,1-Y/h)
                candidates.append(((margin>.005,(X-x)*(Y-y)/(w*h),a['id']),p,a))
        used=set()
        for _,p,a in sorted(candidates,key=lambda entry:entry[0],reverse=True):
            if p['source_group'] not in used:
                used.add(p['source_group'])
                chosen.append((p,a))
                if len(used)==2:
                    break
    return chosen


def sheet(candidates, output):
    page=Image.new('RGB',(1000,330*((len(candidates)+1)//2)),'white')
    for i,(p,a) in enumerate(candidates):
        with Image.open(ROOT/p['path']) as src:
            im=src.convert('RGB')
        draw=ImageDraw.Draw(im)
        for poly in a['native_annotation'].get('segmentation',[]):
            points=list(zip(poly[::2],poly[1::2]))
            draw.line(points+[points[0]],fill='#00ffff',width=1)
        draw.rectangle(a['box'],outline='#ff4433',width=2)
        im.thumbnail((490,295))
        x=i%2*500;y=i//2*330
        page.paste(im,(x,y+22))
        ImageDraw.Draw(page).text((x+4,y+3),p['image_id']+'   '+a['id']+'   '+a['native_label'],fill='black')
    with output.open('xb') as f:
        page.save(f,'JPEG',quality=93)


if __name__=='__main__':
    rows=build()
    sheet(masked_sample(rows) if '--masked' in sys.argv else source_candidates(rows),Path(sys.argv[1]))
