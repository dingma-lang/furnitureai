"""Solve occluder placement with isolated silhouettes before a single room pass per condition."""
import time
from copy import copy
import numpy as np
from PIL import Image
from common12b import OUT,BANDS,PLAN,CLASSES,W,H,sha,write,read,disk,require
from rooms_b import build,FAMILIES,footprints
from render import bbox,shade
from mesa import draw,setup


def silhouette(v,c,m):
    return draw(v,c,m,W,H)[:,:,1]>0


def solve(s,v,c,m):
    # Only single-mesh ID projections. No RGB rooms or detector calls during placement.
    chair=c[:,1]==3
    front=c[:,1]==len(s.items)
    target=silhouette(v[chair],c[chair],m)
    require(v[front,1].max()<v[chair,1].min() and target.sum()>5000,'Depth ordering')
    other=v[front].copy()
    base=other[:,0].copy()
    ids=c[front]
    def fraction(distance):
        other[:,0]=base+distance*s.conf['side']
        return float((silhouette(other,ids,m)&target).sum()/target.sum())
    # Bracket by an outward-to-inward sweep, allowing sparse leaves and legs.
    fractions=[(d/40,fraction(d/40)) for d in range(55,-1,-1)]
    offsets=[None]
    for lo,hi in BANDS[1:]:
        goal=(lo+hi)/2
        outside,inside=next((a[0],b[0]) for a,b in zip(fractions,fractions[1:]) if a[1]<=goal<=b[1])
        for _ in range(9):
            mid=(outside+inside)/2
            if fraction(mid)<goal:
                outside=mid
            else:
                inside=mid
        offsets.append(s.conf['side']*(outside+inside)/2)
    return target,offsets


def full_silhouette(v,c,m):
    coords=v@m[:,:3].T+m[:,3]
    require(coords[:,3].min()>.25,'Clipped geometry')
    r=float(np.abs(coords[:,:2]/coords[:,3:]).max())
    k=1 if r<1 else 3 if r<3 else 5
    require(r<k,'Projection too wide')
    large=m.copy()
    large[:2]/=k
    mask=draw(v,c,large,W*k,H*k)[:,:,1]>0
    dx,dy=W*(k//2),H*(k//2)
    return mask[dy:dy+H,dx:dx+W],int(mask.sum()),[q-o for q,o in zip(bbox(mask),[dx,dy]*2)],r>1


def instance_rows(scene,ids,pos,c,m):
    rows=[]
    for a in scene.items:
        j=a['id']
        vis=ids==j
        count=int(vis.sum())
        row=dict(**a,visible_pixels=count,visible_xyxy=bbox(vis))
        if a['label'] in CLASSES or j==scene.conf['foreground_id']:
            which=c[:,1]==j
            crop,total,box,clipped=full_silhouette(pos[which],c[which],m)
            pixels=int(crop.sum())
            diff=int((vis&~crop).sum())
            require(diff<=max(4,.001*pixels),'Registration drift')
            occluders={str(k):int(n) for k,n in zip(*np.unique(ids[crop&~vis],return_counts=True))}
            loss=sum(occluders.values())
            row.update(solo_pixels=total,in_frame_pixels=pixels,amodal_xyxy=box,truncated=clipped,
                       truncation_fraction=1-pixels/total,registration_edge_pixels=diff,
                       occluded_pixels=loss,occluders=occluders,occlusion=loss/pixels if pixels else None)
        rows.append(row)
    return rows


def geometry(s,v,c,offset,variant):
    scene=copy(s)
    scene.conf=dict(s.conf,variant=variant,scene=4*s.conf['f']+variant,foreground_x=offset,
                    foreground_id=len(s.items) if variant else None)
    keep=c[:,1]!=len(s.items)
    if not variant:
        scene.items=s.items[:-1]
        scene.parts=[p for p in s.parts if p['instance']!=len(s.items)]
        scene.mesh=s.mesh[:len(scene.parts)]
        return scene,v[keep],c[keep]
    points=v.copy()
    points[~keep,0]+=offset
    return scene,points,c


def render():
    start=time.monotonic()
    def guard():
        require(time.monotonic()-start<1750 and disk()+32*2**20<PLAN['max_bytes'],'Render stop')
    require(read(OUT/'prior.json')['prior_files']>0,'No baseline')
    (OUT/'rooms').mkdir()
    engine=setup(W*5,H*5)
    solutions=[]
    for f in range(16):
        guard()
        s,v,c,m=build(f)
        layout=copy(s)
        layout.items=[p for p in s.items if 'attached_to' not in p]
        require(not footprints(layout),'Invalid support or intersection')
        target,offsets=solve(s,v,c,m)
        solutions.append((target,offsets))
    write(OUT/'placements.json',[x[1] for x in solutions])
    print('16 isolated silhouette solutions',flush=True)
    receipts=[]
    for f,(solo,offsets) in enumerate(solutions):
        s,v,c,m=build(f)
        for j,offset in enumerate(offsets):
            guard()
            scene,pos,colors=geometry(s,v,c,offset,j)
            i=4*f+j
            folder=OUT/f'rooms/{i:02}'
            folder.mkdir()
            raw=draw(pos,colors,m,W,H)
            ids,parts=raw[:,:,1],raw[:,:,0]
            require((raw[:,:,2]==123).all(),'ID channels')
            rows=instance_rows(scene,ids,pos,colors,m)
            rgb=shade(scene,m,pos,colors,parts)
            files={}
            for key,array in [('rgb',rgb),('instances',ids),('parts',parts),('solo',solo.astype('uint8'))]:
                p=folder/(key+'.png')
                with p.open('xb') as stream:
                    Image.fromarray(array).save(stream,'PNG')
                files[p.name]=sha(p)
            write(folder/'scene.json',dict(config=scene.conf,camera=m.tolist(),parts=scene.parts,
                objects=rows,origin='procedural-12B',complete_visible=dict.fromkeys(CLASSES,True),
                files=files,target_id=3,target_position_xyz=[0,0,0],target_scale=scene.conf['objects'][0]['scale'],
                target_area_fraction=rows[2]['solo_pixels']/(W*H)))
            receipts.append(sha(folder/'scene.json'))
            print(i,round(rows[2]['occlusion'],4),round(time.monotonic()-start,1),flush=True)
    guard()
    write(OUT/'render.json',dict(renderer=engine,seconds=time.monotonic()-start,records=receipts))


if __name__=='__main__':
    render()
