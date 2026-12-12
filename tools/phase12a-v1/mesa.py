"""Offscreen OpenGL triangle rasterization via installed Mesa CPU driver."""
import os
import ctypes as ct
import numpy as np

os.environ.update(EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',
                  GALLIUM_DRIVER='llvmpipe',MESA_SHADER_CACHE_DISABLE='true',
                  LP_NUM_THREADS='6')
P,I=ct.c_void_p,ct.c_int
egl=ct.CDLL('libEGL.so.1')
gl=ct.CDLL('libGL.so.1')


def require(ok,why):
    if not ok:
        raise ValueError(why)


def egl_call(name,args,ret=I):
    f=getattr(egl,'egl'+name)
    f.argtypes=args
    f.restype=ret
    return f


def setup(w,h):
    d=egl_call('GetDisplay',[P],P)(None)
    require(d and egl_call('Initialize',[P,P,P])(d,None,None),'CPU EGL unavailable')
    require(egl_call('BindAPI',[I])(0x30A2),'desktop GL')
    config=P()
    n=I()
    attrs=(I*13)(0x3033,1,0x3040,8,0x3024,8,0x3023,8,0x3022,8,0x3025,24,0x3038)
    require(egl_call('ChooseConfig',[P,P,P,I,P])(d,attrs,ct.byref(config),1,ct.byref(n)) and n.value,'pbuffer')
    ctx=egl_call('CreateContext',[P,P,P,P],P)(d,config,None,None)
    surface=egl_call('CreatePbufferSurface',[P,P,P],P)(d,config,(I*5)(0x3057,w,0x3056,h,0x3038))
    require(ctx and surface and egl_call('MakeCurrent',[P]*4)(d,surface,surface,ctx),'context')
    gl.glGetString.restype=ct.c_char_p
    name=gl.glGetString(0x1F01).decode()
    require('llvmpipe' in name,'CPU renderer required')
    gl.glDisable(0x0BD0)
    gl.glEnable(0x0B71)
    gl.glEnableClientState(0x8074)
    gl.glEnableClientState(0x8076)
    gl.glPixelStorei(0x0D05,1)
    return name


def unit(v):
    v=np.asarray(v,float)
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1e-12)


def view(eye,aim,aspect,fov=None):
    forward=unit(np.subtract(aim,eye))
    right=unit(np.cross(forward,[0,0,1]))
    axes=np.stack([right,np.cross(right,forward),-forward])
    m=np.eye(4)
    m[:3,:3]=axes
    m[:3,3]=-axes@eye
    if fov:
        f=1/np.tan(np.deg2rad(fov)*.5)
        a,b=.25,35
        p=np.array([[f/aspect,0,0,0],[0,f,0,0],[0,0,-(b+a)/(b-a),-2*a*b/(b-a)],[0,0,-1,0]])
    else:
        p=np.diag([1/5,1/5,-2/30,1])
        p[2,3]=-1
    return p@m


def draw(pos,colors,m,w,h,depth=False):
    m=np.ascontiguousarray(m.T,dtype='d')
    require(pos.flags.c_contiguous and pos.dtype==np.float32 and colors.flags.c_contiguous
            and colors.dtype==np.uint8 and pos.shape==colors.shape,'mesh arrays')
    gl.glViewport(0,0,w,h)
    gl.glClear(0x4100)
    gl.glLoadMatrixd(P(m.ctypes.data))
    gl.glVertexPointer(3,0x1406,0,P(pos.ctypes.data))
    gl.glColorPointer(3,0x1401,0,P(colors.ctypes.data))
    gl.glDrawArrays(4,0,len(pos))
    img=np.empty((h,w),np.float32) if depth else np.empty((h,w,3),np.uint8)
    gl.glReadPixels(0,0,w,h,0x1902 if depth else 0x1907,0x1406 if depth else 0x1401,P(img.ctypes.data))
    require(not gl.glGetError(),'GL error')
    return img[::-1].copy()


if __name__=='__main__':
    print(setup(2048,1536))
    p=np.array([[-1,-1,0],[.5,-1,0],[0,1,0]],np.float32)
    ids=np.tile(np.uint8([2,3,7]),(3,1))
    print(draw(p,ids,np.eye(4),100,100)[50,50])
