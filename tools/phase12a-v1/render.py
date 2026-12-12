"""CPU-only G-buffer and exact visible labels from the same triangle sample."""
from pathlib import Path
import os,time,json,hashlib
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from mesa import draw,view,require,setup,unit
from checks import footprints
from design import Builder,W,H,spec,CATEGORIES
from furniture_bench.persistence import atomic_json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'data/open-images/experiments/phase12a-v1'
CLASSES=['sofa','chair','table','bed','desk','cabinet','lamp']
BUDGET=2**31


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def used():
    return sum(f.stat().st_blocks*512 for f in [OUT,*OUT.rglob('*')])


def write(path,data):
    atomic_json(path,data,overwrite=False)


def read(path):
    return json.loads(path.read_bytes())


def bbox(mask):
    y,x=np.where(mask)
    if len(x):
        return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def texture(points,ids,scene):
    params=[[0,0,0]]+[list(bytes.fromhex(p['color'])) for p in scene.parts]
    color=np.array(params,np.float32)[ids]/255
    X,Y,Z=points.T
    material=np.array(['']+[p['material'] for p in scene.parts])[ids]
    rng=np.random.default_rng(scene.conf['seed'])
    noise=rng.standard_normal(len(X)).astype('f')
    gain=1+.009*noise
    wood=(material=='oak')|(material=='wood')
    line=np.floor(Y*5)
    board=np.floor(X*.67+line*.4)
    grain=np.sin(104*Y+1.2*np.sin(X*5)+np.sin(25*Y+X*3))
    gain[wood]+=(.029*grain+.032*np.sin(board*49+line*75)+.015*noise)[wood]
    joint=(Y*5%1<.018)|((X*.67+line*.4)%1<.002)
    gain[joint&(material=='oak')]*=.63
    rug=(material=='oak')&(abs(X)<1.86)&(abs(Y-.31)<1.43)
    color[rug]=np.array(list(bytes.fromhex(scene.conf['rug'])))/255
    stripe=(np.minimum(1.86-abs(X),1.43-abs(Y-.31)))
    gain[rug]*=(.91+.053*noise+.04*np.cos((X+Y)*45))[rug]
    color[rug&(((stripe>.043)&(stripe<.091))|((stripe>.139)&(stripe<.153)))]=[.84,.78,.67]
    gain[material=='cloth']+=.035*noise[material=='cloth']
    sky=material=='sky'
    color[sky]=np.stack([.82+.055*Z,.91+.026*Z,.97+.012*Z],1)[sky]
    art=material=='print'
    curve=np.sin(7*X+scene.conf['index'])+.5*np.cos(18*X)
    color[art&(Z<1.9+.11*curve)]*=.57
    color[art&(np.cos(7.5*X)+np.sin(Z*9)>1.53)]=[.93,.76,.48]
    return color*gain[:,None],sky


def shade(s,m,vertices,colors,part):
    depth=draw(vertices,colors,m,W,H,True)
    require((depth<1).all() and (part>0).all(),'uncovered sensor')
    normal=np.concatenate([a[1] for a in s.mesh])
    n=unit(draw(vertices,((normal+1)*127.5).round().clip(0,255).astype('uint8'),m,W,H)
           .reshape(-1,3).astype('f')/127.5-1).astype('f')
    y,x=np.indices((H,W),dtype='f')
    q=np.stack([(x+.5)*2/W-1,1-(y+.5)*2/H,depth*2-1,np.ones_like(depth)],-1)
    xyz=q.reshape(-1,4)@np.linalg.inv(m).T.astype('f')
    pos=xyz[:,:3]/xyz[:,3:]
    base,sky=texture(pos,part.ravel(),s)
    look=unit(np.array(s.conf['eye'],'f')-pos)
    n[(n*look).sum(1)<0]*=-1
    # Stratified area emitter. The open front of the room supplies diffuse daylight.
    visibility=np.zeros(len(pos),np.float32)
    idx=colors[:,1]>2
    v,c=vertices[idx],colors[idx]
    sun=unit(s.conf['sun']).astype('f')
    for j in range(12):
        a=j*2.4
        d=unit(sun+np.array([np.sin(a),np.cos(a),0])*.167*np.sqrt(j/12))
        center=np.array([0,.6,.53])
        lm=view(center+10*d,center,1)
        dep=draw(v,c,lm,1152,1152,True)
        pt=(pos+n*.006)@lm[:3,:3].T.astype('f')+lm[:3,3].astype('f')
        xx=((pt[:,0]+1)*576).astype(int).clip(0,1151)
        yy=((1-pt[:,1])*576).astype(int).clip(0,1151)
        visibility+=(dep[yy,xx]+.00024>=(pt[:,2]+1)*.5)
    visibility=gaussian_filter(visibility.reshape(H,W),1.25).ravel()/12
    # Short-range screen-space ambient occlusion, restricted to nearby surfaces.
    occ=np.zeros(len(pos),np.float32)
    for step in (5,16,39):
        for dy,dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)):
            diff=np.roll(pos.reshape(H,W,3),(dy*step,dx*step),axis=(0,1)).reshape(-1,3)-pos
            dist=np.linalg.norm(diff,axis=1)
            occ+=((diff*n).sum(1)/(dist+.003)-.045).clip(0,1)*np.exp(-dist*5)
    ao=1-1.5*gaussian_filter(occ.reshape(H,W),2).ravel().clip(0,10)/24
    amb=.66+.18*n[:,2]-.072*n[:,1]
    diffuse=(n@sun).clip(0,1)*visibility
    key=.85*diffuse[:,None]*np.float32([1,.945,.846])
    lit=((amb*ao)[:,None]*[.97,1,1.04]+key)*s.conf['light']
    specular=((unit(sun+look)*n).sum(1).clip(0,1)**28)*.045*visibility
    rgb=(base.clip(0,1)**2.2*lit+specular[:,None]).clip(0,1)**(1/2.2)
    rgb[sky]=base[sky].clip(0,1)
    return np.uint8((rgb.reshape(H,W,3)*255).round())


def label(scene,colors,pos,m,parts):
    instances=np.array([0]+[p['instance'] for p in scene.parts],dtype=np.uint8)[parts]
    rows=[]
    for item in scene.items:
        i=item['id']
        visible=instances==i
        row=dict(**item,visible_pixels=int(visible.sum()),visible_xyxy=bbox(visible))
        if item['label'] in CLASSES:
            sel=colors[:,1]==i
            points=pos[sel]
            clip=points@m[:,:3].T+m[:,3]
            require(clip[:,3].min()>.25,'near-plane intersection')
            extent=np.abs(clip[:,:2]/clip[:,3:]).max()
            require(extent<3,'projection outside extended sensor')
            outside=bool(extent>1)
            k=3 if outside else 1
            padded=m.copy()
            padded[:2]/=k
            solo=draw(points,colors[sel],padded,W*k,H*k)[:,:,1]==i
            dy,dx=H*(k//2),W*(k//2)
            crop=solo[dy:dy+H,dx:dx+W]
            # Independent solo rasterization, allow subpixel tie differences at clipped boundaries.
            diff=int((visible&~crop).sum())
            full=int(solo.sum())
            on=int(crop.sum())
            require(full>0 and diff<=max(4,on*.001),'solo registration')
            row.update(amodal_xyxy=[v-t for v,t in zip(bbox(solo),[dx,dy]*2)],solo_pixels=full,
                       in_frame_pixels=on,truncated=outside,truncation_fraction=1-on/full,
                       occluded_pixels=int((crop&~visible).sum()),
                       occlusion=float((crop&~visible).sum()/on) if on else None,
                       registration_edge_pixels=diff)
        rows.append(row)
    return instances,rows


def scene_output(conf):
    s=Builder(conf)
    require(not footprints(s),'physical intersection')
    for group in (('monitor','monitor base','screen','stand'),('throw pillow',),('book',)):
        for owner in sorted({p['instance'] for p in s.parts if p['name'] in group}):
            item=dict(id=len(s.items)+1,label='distractor',kind=group[0],attached_to=owner)
            s.items.append(item)
            for p in s.parts:
                if p['instance']==owner and p['name'] in group:
                    p['instance']=item['id']
    vertices=np.concatenate([a[0] for a in s.mesh]).astype('f')
    colors=np.concatenate([np.tile(np.uint8([p['id'],p['instance'],123]),(len(mesh[0]),1))
                           for p,mesh in zip(s.parts,s.mesh)])
    m=view(conf['eye'],conf['aim'],W/H,conf['fov'])
    result=draw(vertices,colors,m,W,H)
    part=result[:,:,0]
    instances,rows=label(s,colors,vertices,m,part)
    require(np.array_equal(instances,result[:,:,1]) and (result[:,:,2]==123).all(),'ID mismatch')
    rgb=shade(s,m,vertices,colors,part)
    return rgb,part,instances,dict(config=conf,camera=m.tolist(),parts=s.parts,objects=rows,
        origin='original procedural geometry',complete_visible={k:True for k in CLASSES},
        geometry_sha256=hashlib.sha256(vertices.tobytes()).hexdigest())


def validate(path):
    ann=read(path/'scene.json')
    conf=ann['config']
    require(conf==spec(conf['index']) and ann['complete_visible']==dict.fromkeys(CLASSES,True),'scope drift')
    for name,h in ann['files'].items():
        require(sha(path/name)==h,'image changed')
    rgb,parts,ids=[np.asarray(Image.open(path/name)) for name in ('rgb.png','parts.png','instances.png')]
    require(rgb.shape==(H,W,3) and parts.shape==ids.shape==(H,W),'size')
    require(np.array_equal(np.array([0]+[p['instance'] for p in ann['parts']])[parts],ids),'parts')
    require(30<rgb.mean()<239 and rgb.std()>12 and ids.min()>0,'lighting/empty')
    for a in ann['objects']:
        mask=ids==a['id']
        require(mask.sum()==a['visible_pixels'] and bbox(mask)==a['visible_xyxy'],'box')
        if a['label'] in CLASSES:
            require(a['label']==CATEGORIES[a['kind']] and a['in_frame_pixels']-a['occluded_pixels']+
                    a['registration_edge_pixels']==a['visible_pixels'],'category or pixels')
    require(any(a['label']=='chair' and a['visible_pixels']>=800 for a in ann['objects']),'chair support')
    return ann


def generate():
    start=time.monotonic()
    OUT.mkdir(exist_ok=False)
    name=setup(W*3,H*3)
    write(OUT/'specs.json',[spec(i) for i in range(32)])
    records=[]
    for i in range(32):
        require(time.monotonic()-start<3500 and used()+64*2**20<BUDGET,'render budget')
        folder=OUT/f'room{i:02}'
        folder.mkdir()
        rgb,parts,ids,ann=scene_output(spec(i))
        files={}
        for key,array in [('rgb',rgb),('parts',parts),('instances',ids)]:
            p=folder/(key+'.png')
            with p.open('xb') as f:
                Image.fromarray(array).save(f,format='PNG')
            files[p.name]=sha(p)
        write(folder/'scene.json',dict(ann,files=files))
        print(i,round(rgb.mean()),round(rgb.std()),round(time.monotonic()-start,2),flush=True)
        records.append(sha(folder/'scene.json'))
    write(OUT/'render.json',dict(renderer=name,seconds=time.monotonic()-start,records=records))


if __name__=='__main__':
    generate()
