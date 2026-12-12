"""Check native-grid silhouettes separately from the extended frustum edge convention."""
import time
import numpy as np
from PIL import Image
from mesa import setup
from common12b import OUT,W,H,read,write,require
from rooms_b import build
from generate_b import geometry,silhouette
from verify_b12 import frame


def audit():
    start=time.monotonic()
    # Reproduce the source pbuffer size as well as the viewport. Mesa clips at subpixel precision.
    setup(W*5,H*5)
    edge=[]
    for i in range(64):
        r=read(frame(i)/'scene.json')
        ids=np.asarray(Image.open(frame(i)/'instances.png'))
        if not i%4:
            family=build(i//4)
        s,v,c,m=family
        _,points,colors=geometry(s,v,c,r['config']['foreground_x'],i%4)
        for a in r['objects']:
            if not a.get('truncated'):
                continue
            chosen=colors[:,1]==a['id']
            actual=silhouette(points[chosen],colors[chosen],m)
            vis=ids==a['id']
            require(not (vis&~actual).any(),'Native crop conflict')
            if a["truncated"]:
                edge.append(dict(scene=i,instance=a['id'],native_pixels=int(actual.sum()),
                                 native_hidden=int((actual&~vis).sum()),extended_pixels=a["in_frame_pixels"],
                                 native_occluders={str(int(k)):int(n) for k,n in zip(*np.unique(ids[actual&~vis],return_counts=True))}))
    write(OUT/'registration.json',dict(seconds=time.monotonic()-start,native_discrepancies=0,
                                      clipped_native_overrides=edge))
    print('Native grid passed',len(edge),'clipped object records')


if __name__=='__main__':
    audit()
