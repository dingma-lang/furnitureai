import numpy as np
from scipy.spatial import ConvexHull
from mesa import require,view
from design import W,H,spec,Builder


def overlap(a,b):
    for poly in (a,b):
        edges=poly-np.roll(poly,1,axis=0)
        for v in np.stack([edges[:,1],-edges[:,0]],axis=1):
            if (a@v).max()<(b@v).min() or (b@v).max()<(a@v).min():
                return False
    return True


def footprints(scene):
    hulls=[]
    errors=[]
    for item in scene.items[2:]:
        i=item['id']
        meshes=[mesh[0] for p,mesh in zip(scene.parts,scene.mesh) if p['instance']==i]
        points=np.concatenate(meshes)
        lo,hi=points.min(0),points.max(0)
        if abs(lo[2])>1e-6 or hi[2]>2.1 or max(abs(lo[0]),hi[0])>3.9 or hi[1]>2.96:
            errors.append((i,'support/wall',lo.round(3),hi.round(3)))
        if item['label']=='chair' and not .46<hi[2]<1.48:
            errors.append((i,'chair height'))
        poly=points[ConvexHull(points[:,:2]).vertices,:2]
        for j,other in hulls:
            if overlap(poly,other):
                errors.append((i,j))
        hulls.append((i,poly))
    return errors


if __name__=='__main__':
    for i in range(32):
        s=Builder(spec(i))
        bad=footprints(s)
        if bad:
            print(i,bad)
