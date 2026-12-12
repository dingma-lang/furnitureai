"""Meters. Local +Z up, front faces local -Y. No acquired assets."""
import random
import numpy as np
from mesa import unit, require

FAMILIES=['bistro','studio','salon','breakfast','guest','reading','loft','suite']
# Independent footprint templates. Four camera/material realizations per template.
LAYOUTS=[
 [('dining',-1.34,.14,27),('table',0,.86,0),('dining',1.16,-.32,-43),('cabinet',-1.7,2.59,0),('sofa',.77,2.39,0),('lamp',2.41,2.4,0)],
 [('office',-.2,-.43,33),('desk',-.7,1.12,8),('armchair',1.44,.62,-22),('cabinet',-1.55,2.65,0),('lamp',.66,2.54,0),('plant',-2,1,0)],
 [('armchair',-1.42,.1,38),('armchair',1.37,.54,-32),('coffee',0,-.12,0),('sofa',-.35,2.27,0),('lamp',1.38,2.17,0),('plant',-2.16,2.31,0)],
 [('bar',-1.16,-.21,22),('bar',.04,.25,-34),('stool',1.2,-.53,12),('island',-.52,1.47,0),('cabinet',1.74,2.58,0),('plant',-2.14,1.65,0)],
 [('dining',-1.33,-.6,-25),('desk',-1.78,.67,0),('bed',.72,1.84,0),('lamp',2.22,1.76,0),('cabinet',-1.68,2.61,0),('stool',.74,-.13,0)],
 [('office',1.11,.02,-50),('armchair',-.65,-.17,16),('sofa',.92,2.29,0),('cabinet',-1.75,2.67,0),('lamp',-1.79,.86,0),('plant',2.19,1.12,0)],
 [('sofa',-1.27,1.85,12),('dining',.22,-.39,-26),('office',1.9,.79,-60),('desk',1.34,2.47,0),('bar',-1.47,-.54,24),('lamp',-2.56,1.17,0)],
 [('bed',-1.08,1.78,0),('armchair',1.11,-.42,-40),('stool',-.45,-.56,-6),('cabinet',1.75,1.8,-20),('lamp',.33,2.4,0),('plant',-2.49,1.82,0)]
]
CATEGORIES={'bar':'chair','stool':'chair','armchair':'chair','office':'chair','dining':'chair',
            'coffee':'table','table':'table','island':'table','desk':'desk','lamp':'lamp','cabinet':'cabinet',
            'bed':'bed','sofa':'sofa','plant':'distractor','shell':'background','art':'distractor'}
TEXTILES=['a24932','5d8784','30485a','e0be87','69805c','bf803b','7b5656','627397','d9cdb6','394744']
TIMBER=['855539','593925','c08b59','c59364','553629','c69e70']
PAINT=['dfded2','afc3bb','d2b9a1','849f9c','a0adb8','dccfc2','ebe3d6','888586']
W,H=768,576


def spec(i):
    seed=120100+i
    r=random.Random(seed)
    f=i//4
    x=[-1.36,.6,-.56,1.36][i%4]+r.uniform(-.18,.18)
    objs=[]
    for j,(kind,a,b,yaw) in enumerate(LAYOUTS[f]):
        objs.append(dict(kind=kind,x=a+r.uniform(-.04,.04),y=b+r.uniform(-.04,.04),
                         yaw=yaw+r.uniform(-4,4),scale=r.uniform(.93,1.02),
                         width=r.uniform(.94,1.02),seed=seed*100+j))
    return dict(index=i,seed=seed,family=FAMILIES[f],partition='train' if i<24 else 'diagnostic',
                eye=[x,r.uniform(-4.35,-3.53),r.uniform(1.17,1.91)],
                aim=[r.uniform(-.22,.22),r.uniform(.12,1.13),r.uniform(.63,.93)],
                fov=r.uniform(40,47),sun=[r.choice([-1,1])*r.uniform(.48,1.2),r.uniform(-1,-.23),r.uniform(.78,1.5)],
                wall=r.choice(PAINT),floor=r.choice(TIMBER),rug=r.choice(TEXTILES),light=r.uniform(.87,1.12),
                objects=objs)


def basis(v):
    z=unit(v)
    x=unit(np.cross(z,[0,0,1] if abs(z[2])<.9 else [0,1,0]))
    return np.stack([x,np.cross(z,x),z],1)


def rotation(deg):
    c,s=np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def grid(p,n):
    k=np.arange(p.shape[0]*p.shape[1]).reshape(p.shape[:2])
    index=np.stack([k[:-1,:-1],k[:-1,1:],k[1:,1:],k[:-1,:-1],k[1:,1:],k[1:,:-1]],-1).ravel()
    return p.reshape(-1,3)[index],n.reshape(-1,3)[index]


def rounded(size,r):
    half=np.array(size)/2
    r=min(r,min(half)*.98)
    parts=[]
    for a in range(3):
        b,c=(a+1)%3,(a+2)%3
        def cuts(t):
            end=np.linspace(t-r,t,5) if r else np.array([t])
            return np.r_[-end[::-1],end]
        g=np.meshgrid(cuts(half[b]),cuts(half[c]))
        for side in [-1,1]:
            p=np.empty((*g[0].shape,3))
            p[...,a]=side*half[a]
            p[...,b],p[...,c]=g
            if r:
                inner=p.clip(-half+r,half-r)
                n=unit(p-inner)
                p=inner+r*n
            else:
                n=np.zeros_like(p)
                n[...,a]=side
            parts.append(grid(p,n))
    return [np.concatenate(x) for x in zip(*parts)]


def lathe(bottom,top,h,ball=False):
    theta=np.linspace(0,2*np.pi,25)
    z=np.linspace(-np.pi/2,np.pi/2,15) if ball else np.array([-1,-1,1,1])
    v,u=np.meshgrid(z,theta)
    radius=bottom*np.cos(v) if ball else np.broadcast_to([0,bottom,top,0],v.shape)
    xy=np.stack([np.cos(u),np.sin(u)],-1)
    p=np.dstack([xy*radius[...,None],h*.5*(np.sin(v) if ball else v)])
    if ball:
        n=unit(p/[bottom**2,bottom**2,(h/2)**2])
    else:
        n=unit(np.dstack([xy,np.full_like(u,(bottom-top)/h)]))
        n[:,0]=[0,0,-1]
        n[:,-1]=[0,0,1]
    return grid(p,n)


class Builder:
    def __init__(self,conf):
        self.conf=conf
        self.items=[]
        self.parts=[]
        self.mesh=[]
        self.next('shell')
        self.room()
        for obj in conf['objects']:
            self.next(**obj)
            self.furniture()
        require(len(self.parts)<254,'part ID range')

    def next(self,kind,x=0,y=0,yaw=0,scale=1,width=1,seed=0):
        self.items.append(dict(id=len(self.items)+1,kind=kind,label=CATEGORIES[kind]))
        self.offset=np.array([x,y,0])
        self.scale=scale*np.array([width,1,1])
        self.rot=rotation(yaw)
        self.r=random.Random(seed or self.conf['seed'])
        self.kind=kind

    def add(self,p,n,color,name,material='matte'):
        require(np.isfinite(p).all() and np.isfinite(n).all(),'nonfinite mesh')
        self.parts.append(dict(id=len(self.parts)+1,instance=len(self.items),name=name,color=color,material=material))
        self.mesh.append(((p*self.scale)@self.rot.T+self.offset,unit(n/self.scale)@self.rot.T))

    def box(self,xyz,size,color,name,r=.016,mat='matte',yaw=0):
        p,n=rounded(size,r)
        m=rotation(yaw)
        self.add(p@m.T+xyz,n@m.T,color,name,mat)

    def rod(self,a,b,r,color,name,top=None,ball=False):
        a,b=np.array(a),np.array(b)
        m=basis(b-a)
        p,n=lathe(r,r if top is None else top,np.linalg.norm(b-a),ball)
        self.add(p@m.T+(a+b)/2,n@m.T,color,name)

    def room(self):
        c=self.conf
        b=self.box
        b((0,0,-.06),(18,18,.12),c['floor'],'floor',0,'oak')
        b((0,3.26,2),(14,.12,4),c['wall'],'wall',0)
        b((0,3.17,.068),(14,.06,.136),'efe7d9','trim',.008)
        for side in [-1,1]:
            b((side*4.06,0,2),(.12,9,4),'e6e0d4','side',0)
        b((0,0,3.68),(14,14,.12),'e8e8de','ceiling',0)
        self.next('art')
        mid=self.r.uniform(-.35,.35)
        for i in range(-1,2):
            x=mid+i*.83
            b((x,3.16,2.01),(.71,.08,.95),'392d26','frame')
            b((x,3.113,2.01),(.65,.02,.89),'fff6dc','mat',0)
            b((x,3.099,2.01),(.55,.012,.72),self.r.choice(TEXTILES),'print',0,'print')
        side=self.r.choice([1,-1])
        x=2.64*side
        b((x,3.15,1.82),(1.53,.08,2.15),'f1f6ef','glass',0,'sky')
        for u in [-.78,0,.78]:
            b((x+u,3.07,1.82),(.065,.11,2.23),'fffce9','window casing')
        for z in [.72,1.87,2.93]:
            b((x,3.07,z),(1.61,.12,.07),'fffce9','window casing')
        for i in range(8):
            b((x+side*(.62+i*.053),3.005+.027*(i%2),1.85),(.073,.062,2.45),'d7c8ab','curtain',.03,'cloth')

    def furniture(self):
        k=self.kind
        b,t,r=self.box,self.rod,self.r
        wood=r.choice(TIMBER)
        fabric=r.choice(TEXTILES)
        metal=r.choice(['282a2b','c59756','666762'])
        diag=self.conf['index']>=24
        def legs(w,d,h,spread=.035):
            for i in [-1,1]:
                for j in [-1,1]:
                    x,y=i*w/2,j*d/2
                    t((x+i*spread,y+j*spread,.014),(x,y,h),.021,wood,'leg',.034)
                    t((x+i*spread,y+j*spread,0),(x+i*spread,y+j*spread,.025),.022,'393733','foot')
        if k in ('dining','bar','stool','office'):
            h={'dining':.45,'office':.49,'bar':.73,'stool':.47}[k]
            if k=='office':
                t((0,0,.065),(0,0,h-.04),.045,metal,'gas lift')
                for a in np.linspace(0,2*np.pi,5,endpoint=False):
                    x,y=.31*np.array([np.cos(a),np.sin(a)])
                    t((0,0,.125),(x,y,.082),.026,metal,'spoke')
                    t((x,y,0),(x,y,.095),.042,'25252b','caster',ball=True)
                b((0,.183,.655),(.09,.08,.45),metal,'link')
                for i in [-1,1]:
                    b((.287*i,0,.573),(.036,.06,.222),metal,'support')
                    b((.287*i,0,.696),(.067,.32,.051),metal,'arm')
            else:
                legs(.358,.346,h-.038,.045 if not diag else .07)
                if k=='bar':
                    for side in [-1,1]:
                        t((side*.21,-.21,.28),(side*.21,.21,.28),.016,metal,'brace')
                    t((-.21,-.21,.28),(.21,-.21,.28),.02,metal,'foot rest')
            if k=='stool' or k=='bar':
                t((0,0,h-.066),(0,0,h+.016),.29,wood,'seat')
                t((0,0,h+.016),(0,0,h+.059),.279,fabric,'padded seat')
                if k=='bar' and diag:
                    b((0,.186,h+.155),(.42,.068,.32),fabric,'back',.032,'cloth')
                return
            w=.56 if k=='office' else r.uniform(.46,.52)
            b((0,0,h),(w,.51,.106),fabric,'seat',.047,'cloth')
            ht=r.uniform(.52,.68) if k=='office' else r.uniform(.42,.55)
            if k=='office' or diag or r.random()<.5:
                b((0,.218,h+ht/2),(.98*w,.107 if k=='office' else .081,ht),fabric,'back',.052,'cloth')
                if k=='office' and diag:
                    b((0,.225,h+ht+.062),(.36,.135,.16),fabric,'headrest',.06,'cloth')
            else:
                for i in range(-2,3):
                    t((i*.098,.207,h),(i*.112,.247,h+ht),.018,wood,'spindle')
                b((0,.247,h+ht),(w+.04,.07,.114),wood,'crest',.028)
        elif k in ('armchair','sofa'):
            w=.91 if k=='armchair' else 1.84
            legs(w-.23,.61,.22)
            b((0,0,.249),(w,.84,.215),fabric,'base',.07,'cloth')
            b((0,.337,.575),(w,.194,.718),fabric,'back',.09,'cloth')
            for i in [-1,1]:
                b((i*(w/2-.081),-.053,.482),(.166,.75,.407),fabric,'arm',.079,'cloth')
            count=1 if k=='armchair' else 3 if diag else 2
            unitw=(w-.33)/count
            for i in range(count):
                x=(i-.5*(count-1))*unitw
                b((x,-.096,.406),(unitw-.006,.671,.153),fabric,'seat',.068,'cloth')
                b((x,.191,.698),(unitw-.009,.173,.5 if diag else .46),fabric,'back cushion',.083,'cloth')
            if k=='sofa':
                b((-.525,.017,.644),(.366,.17,.368),r.choice(PAINT),'throw pillow',.081,'cloth',-14)
        elif k in ('table','desk','coffee','island'):
            w,d,h={'table':(1.34,.84,.77),'coffee':(.91,.59,.394),'desk':(1.49,.716,.76),
                   'island':(1.87,.734,1.02)}[k]
            legs(w-.16,d-.17,h-.024)
            b((0,0,h),(w,d,.073),wood,'top',.028,'wood')
            if k=='desk':
                b((.13,.1,h+.065),(.32,.22,.055),metal,'monitor base')
                b((.13,.119,h+.24),(.062,.055,.318),metal,'stand')
                b((.13,.11,h+.411),(.626,.055,.381),'23262c','monitor')
                b((.13,.077,h+.411),(.59,.015,.346),'57717d','screen',.004)
            for j in range(3):
                b((-.18*w,-.064,h+.052+j*.031),(.244,.19,.031),r.choice(TEXTILES),'book',.005,yaw=j*6)
        elif k=='cabinet':
            h=r.uniform(1.08,1.46) if not diag else 1.53
            b((0,0,.06),(.99,.431,.12),wood,'plinth')
            b((0,0,h/2+.057),(1.12,.5,h-.11),wood,'case',.018,'wood')
            for i in [-1,1]:
                b((i*.274,-.271,h/2+.06),(.537,.056,h-.164),wood,'door',.015,'wood')
                b((i*.074,-.312,h*.56),(.024,.04,.224),metal,'handle')
        elif k=='lamp':
            h=r.uniform(1.33,1.68)
            t((0,0,0),(0,0,.052),.217,metal,'base')
            t((0,0,.051),(0,0,h+.11),.021,metal,'stem')
            t((0,0,h-.165),(0,0,h+.188),.282,'ffdd9d','shade',.215)
        elif k=='bed':
            b((0,0,.174),(1.67,2.11,.348),wood,'frame',.043)
            b((0,.991,.613),(1.71,.107,1.22),fabric,'headboard',.052,'cloth')
            b((0,-.04,.467),(1.65,1.96,.25),'f9ecd5','mattress',.12,'cloth')
            b((0,-.336,.584),(1.71,1.49,.186),fabric,'duvet',.092,'cloth')
            for i in [-1,1]:
                b((i*.396,.664,.662),(.732,.449,.169),'f9ecd5','pillow',.084,'cloth')
        elif k=='plant':
            t((0,0,0),(0,0,.45),.177,'c48e6e','pot',.241)
            for i in range(14):
                a=i*2.4
                x,y=.378*np.array([np.cos(a),np.sin(a)])
                t((0,0,.413),(x,y,r.uniform(.75,1.438)),.076,r.choice(['446245','628049','385d40']),'leaf',ball=True)
        else:
            raise ValueError(k)
