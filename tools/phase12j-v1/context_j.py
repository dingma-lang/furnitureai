"""Local-only review boards. One line per source association, no model execution."""
from PIL import Image,ImageDraw,ImageFont,ImageOps
from audit_j import (OUT,ROOT,POLICY,DEST,train,full_frame,read,sha,write,load_photo,
                     _photo,must,source_mask,np)
from furniture_bench.persistence import atomic_write


def allocated():
    return sum(p.stat().st_blocks*512 for p in [OUT,*OUT.rglob('*')])


def layout():
    audit=read(OUT/'audit.json')
    rows={_photo(p['image_id']):(i,p) for i,p in enumerate(train())}
    folder=OUT/'context'
    folder.mkdir(mode=0o700)
    tiles=[]
    font=ImageFont.load_default(size=15)
    for r in audit['records']:
        i,p=rows[r['photo']]
        must(p['role']=='train' and _photo(p['group'])==r['group'],'Group drift')
        im=load_photo(ROOT/p['path'],p['sha256'],p['dims'])
        v=full_frame(p)
        wh=np.asarray(p['dims']*2)
        part=v['box'][r['query']]*wh
        for a in r['associations']:
            g=p['targets'][a['target_index']]
            native,=[x for x in p['context'] if x['id']==g['id']]
            mask=source_mask(p,g,native)
            target=np.asarray(g['box'])
            whole=v['box'][a['whole']['q']]*wh
            dino=a['dino']['qualified']
            boxes=[(target,'cyan'),(whole,'#ef83ff')]
            if dino and dino['iou']>=.5:
                with np.load(DEST/f'{i:02}.npz',allow_pickle=False) as raw:
                    boxes.append((raw['boxes'][dino['query']]*wh,'#95ff50'))
            boxes.append((part,'#ffb229'))
            x,y,X,Y=target
            m=max(X-x,Y-y)*.22
            region=(max(0,int(x-m)),max(0,int(y-m)),min(im.width,int(X+m+1)),min(im.height,int(Y+m+1)))
            tile=Image.new('RGB',(624,242),'#141b26')
            scene=ImageOps.contain(im,(260,215))
            tile.paste(scene,(0,25))
            canvas=ImageDraw.Draw(tile)
            canvas.rectangle(tuple(target*np.array(scene.size*2)/wh+[0,25,0,25]),outline='cyan',width=1)
            clip=im.crop(region)
            if mask is not None:
                tint=Image.fromarray(mask.astype('uint8')*45).crop(region)
                clip.paste((40,215,255),(0,0,*clip.size),tint)
            zoom=ImageOps.contain(clip,(356,215))
            tile.paste(zoom,(264,25))
            for b,color in boxes:
                coords=(b-np.array(region[:2]*2))*np.array(zoom.size*2)/np.array(clip.size*2)
                ImageDraw.Draw(zoom).rectangle(tuple(coords),outline=color,width=2)
            tile.paste(zoom,(264,25))
            info=f"{r['number']:02}  {r['category']}   q{r['query']}   {a['dataset']}   "
            if a['part']['mask']:
                info+=f"inside {a['part']['mask']['purity']:.0%}   visible {a['part']['mask']['coverage']:.0%}"
            canvas.text((4,2),info,fill='white',font=font)
            tiles.append(tile)
    receipts={}
    for first in range(0,len(tiles),8):
        sheet=Image.new('RGB',(1248,968),'#141b26')
        for j,tile in enumerate(tiles[first:first+8]):
            sheet.paste(tile,(624*(j%2),242*(j//2)))
        path=folder/f'{first//8:02}.jpg'
        must(allocated()+8*2**20<POLICY['private_bytes'],'Private limit')
        atomic_write(path,lambda f:sheet.save(f,'JPEG',quality=91),overwrite=False)
        receipts[path.name]=sha(path)
    write(OUT/'context.json',dict(sheets=receipts,associations=len(tiles),audit=sha(OUT/'audit.json')))
    print(len(tiles),allocated())


if __name__=='__main__':
    layout()
