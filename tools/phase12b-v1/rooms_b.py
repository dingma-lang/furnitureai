"""Phase 12B original foreground and seating meshes. Meters, +Z up."""
import random
import numpy as np
from design import Builder, TIMBER, TEXTILES, W,H
from mesa import view, require
from checks import footprints

# Physical objects listed after the target are all behind it.
FAMILIES=[
 ('reed','dining',-26,'sideboard',1,[]),
 ('boardroom','office',22,'planter',-1,[('desk',-.68,2.19,12),('lamp',1.24,1.96,0)]),
 ('velvet','armchair',-19,'console',1,[('sofa',.59,2.3,-5),('lamp',-1.05,1.99,0)]),
 ('terrace','bar',-36,'planter',-1,[('island',-.59,1.96,3),('cabinet',1.38,2.43,0)]),
 ('library','armchair',38,'sideboard',-1,[('cabinet',-1.25,2.13,18),('plant',.96,1.69,0)]),
 ('birch','dining',42,'console',1,[('table',.26,1.85,-4),('dining',-1.2,1.78,21)]),
 ('studio','office',-48,'console',-1,[('cabinet',1.01,2.48,0),('desk',-1.03,1.64,13)]),
 ('kitchen','stool',12,'sideboard',1,[('island',.53,2.02,-9),('bar',-1.05,1.25,15)]),
 ('lounge','armchair',6,'planter',1,[('sofa',-1.02,1.8,16),('coffee',.78,1.42,0)]),
 ('slats','dining',-8,'planter',-1,[('table',-.83,2.28,0),('lamp',.93,1.48,0)]),
 ('drafting','office',-5,'sideboard',1,[]),
 ('linen','dining',29,'sideboard',-1,[('bed',.34,1.81,0),('lamp',-1.31,1.78,0)]),
 ('workshop','office',37,'planter',1,[('desk',.78,2.36,-9),('plant',-1.46,1.82,0)]),
 ('den','armchair',-32,'sideboard',-1,[('sofa',.87,1.88,-18),('lamp',-1.64,1.45,0)]),
 ('cafe','dining',12,'console',-1,[('table',-.08,1.55,15),('bar',1.21,2.13,0)]),
 ('alcove','bar',27,'sideboard',1,[('bed',-.68,1.8,0),('cabinet',1.12,2.29,-8)])
]
PALETTE=['315562','ae5435','c79649','204e49','92555d','37527c','82624e','639092',
         'b35c42','32544a','49657a','876854','8a453c','456051','517892','a97231']
WALL=['b6c0bc','d9cfbc','abada4','d4bda9','97acaa','c3ae9e','ede5d2','899ba4']
OBSTACLE={'sideboard':'cabinet','console':'table','planter':'plant'}


def config(f):
    name,kind,angle,fore,side,background=FAMILIES[f]
    seed=120200+f
    g=random.Random(seed)
    objects=[]
    for index,(k,x,y,yaw) in enumerate([(kind,0,0,angle)]+background):
        objects.append(dict(kind=k,x=x,y=y,yaw=yaw,seed=seed*100+index,
                            scale=g.uniform(.94,1.026) if index==0 else .87+.006*f,width=g.uniform(.96,1.045)))
    z=[.99,1.19,.92,1.17,1.44,.82,1.32,.91,1.14,1.27,.91,1.07,1.26,1.17,.9,1.06][f]
    return dict(f=f,family=name,partition='train' if f<12 else 'diagnostic',seed=seed,
        objects=objects,foreground=fore,side=side,eye=[0,-g.uniform(2.36,2.89),z],
        aim=[side*g.uniform(.03,.115),0,0],sun=[(-1)**f*g.uniform(.61,1.45),-g.uniform(.62,1.3),g.uniform(.7,1.6)],
        light=g.uniform(.79,1.01),floor=g.choice(TIMBER),rug=g.choice(TEXTILES),
        wall=WALL[f%len(WALL)],index=4*f)


class Interior(Builder):
    def room(self):
        f=self.conf['f']
        super().room()
        # Individual wall treatments. Keep the structure and the material pipeline.
        b=self.box
        if f%3==1:
            for j in range(23):
                b((-1.92+j*.17,3.17,.51),(.149,.04,1.02),TIMBER[f%6],'wainscot',.01,'wood')
            b((0,3.125,1.043),(3.99,.076,.057),'634534','cap')
        if f%3==2:
            for j in range(13):
                b((-1.62+.275*j,3.105,.81),(.035,.054,1.62),'eee6d6','moulding',.008)
        if f%4==0:
            b((0,3.10,.42),(4.2,.09,.82),'668281','wall paint',0)
        if f%2:
            b((0,3.019,1.338),(2.94,.114,.04),'4c3a31','display rail',.009)
            for i in range(9):
                b((-.88+.058*i,3.018,1.433),(.055,.097,.15),self.r.choice(TEXTILES),'volume',.003)

    def furniture(self):
        if len(self.items)!=3:
            super().furniture()
            return
        f=self.conf['f']
        b,t=self.box,self.rod
        cloth=PALETTE[f]
        wood=TIMBER[f%6]
        metal=['384047','272632','b09463'][f%3]
        if self.kind=='dining':
            h=.45
            top={0:1.04,5:.99,9:1.14,11:1.06,14:1.10}[f]
            for i in [-1,1]:
                for j in [-1,1]:
                    x,y=i*.205,j*.19
                    t((1.16*x,1.2*y,.012),(x,y,.427),.016+f*.0005,wood,'leg',.032)
                    t((1.16*x,1.2*y,0),(1.16*x,1.2*y,.018),.019+f*.0005,metal,'foot')
                t((i*.218,.195,.397),(i*.253,.24,top-.036),.027,wood,'back post',.023)
                b((i*.205,0,.395),(.048,.39,.059),wood,'rail')
            b((0,0,.425),(.514,.474,.057),wood,'seat frame',.024,'wood')
            b((0,-.02,.488),(.513,.473,.095),cloth,'seat',.045,'cloth')
            if f in (5,11):
                b((0,.22,(top+.51)/2),(.484,.106,top-.49),cloth,'back',.052,'cloth')
                for i in [-1,1]:
                    for z in (.67,.855):
                        t((i*.117,.159,z),(i*.117,.179,z),.014,wood,'tuft')
            elif f in (0,14):
                n=5 if f==0 else 3
                for i in np.linspace(-.184,.184,n):
                    t((i,.181,h),(i,.24,top-.044),.016 if f==0 else .029,wood,'spindle')
            else:
                for j in range(4):
                    b((0,.21+.008*j,.62+j*.116),(.477,.053,.067),wood,'ladder',.018,'wood')
            b((0,.24,top-.035),(.568,.079,.088),wood,'crest',.029,'wood')
        elif self.kind=='armchair':
            tall=f in (2,13)
            d=.078 if tall else .025
            for i in [-1,1]:
                for j in [-1,1]:
                    t((i*.414,j*.358,.012),(i*.366,j*.307,.238),.026,wood,'leg',.047)
                    t((i*.414,j*.358,0),(i*.414,j*.358,.019),.029,metal,'foot')
            b((0,0,.267),(.923,.826,.18),cloth,'base',.082,'cloth')
            b((0,-.068,.411),(.681,.699,.176),cloth,'seat',.083,'cloth')
            b((0,-.069,.399),(.685,.703,.023),cloth,'welt',.01,'cloth')
            b((0,.309,.665+d),(.88,.222,.786+d),cloth,'back shell',.1,'cloth')
            b((0,.181,.756+d),(.689,.207,.584+d),cloth,'back',.102,'cloth')
            for i in [-1,1]:
                b((i*.423,-.043,.502),(.19,.781,.482),cloth,'arm',.094,'cloth')
                if tall:
                    b((i*.381,.21,.835),(.141,.322,.47),cloth,'wing',.068,'cloth')
                else:
                    b((i*.423,-.038,.733),(.14,.739,.042),wood,'arm cap',.021,'wood')
            for j in ([-1,0,1] if tall else [-1,1]):
                t((.171*j,.066,.816+d),(.171*j,.094,.816+d),.018,cloth,'tuft')
        else:
            super().furniture()
            if self.kind=='office':
                h=max(v[:,2].max() for v,n in self.mesh[-3:])/self.scale[2]
                b((0,.181,.696),(.425,.125,.142),cloth,'lumbar pad',.062,'cloth')
                if f in (1,10):
                    b((0,.214,h-.018),(.109,.062,.153),metal,'neck')
                    b((0,.18,h+.069),(.383,.142,.174),cloth,'headrest',.068,'cloth')
                for side in [-1,1]:
                    b((side*.263,.22,.758),(.038,.09,.402),metal,'back trim')
            if self.kind=='bar':
                # A low back keeps the seat identifiable from side views.
                if f==3:
                    for i in [-1,1]:
                        t((i*.173,.181,.74),(i*.19,.19,1.00),.02,wood,'stile')
                    b((0,.19,1.0),(.456,.079,.137),cloth,'back',.035,'cloth')
            if self.kind=='stool':
                for side in [-1,1]:
                    t((side*.202,-.204,.19),(side*.202,.204,.19),.017,wood,'brace')

    def occluder(self):
        k=self.conf['foreground']
        self.next(OBSTACLE[k],y=-1.017,seed=self.conf['seed']*100+99)
        b,t=self.box,self.rod
        wood=self.r.choice(TIMBER)
        if k=='planter':
            t((0,0,0),(0,0,.705),.222,'bf8962','urn',.302)
            t((0,0,.633),(0,0,.699),.316,'e0b392','rim')
            for j in range(19):
                a=2.4*j
                h=self.r.uniform(.934,1.265)
                t((0,0,.64),(.24*np.cos(a),.195*np.sin(a),h),.106,
                  self.r.choice(['537f51','3a6247','869962']),'leaf',ball=True)
        elif k=='console':
            for side in [-1,1]:
                b((side*.481,0,.476),(.106,.452,.952),wood,'trestle',.021,'wood')
            b((0,0,.91),(1.18,.474,.083),wood,'top',.025,'wood')
            b((0,.143,.628),(.924,.043,.498),wood,'apron',.016,'wood')
            b((0,0,.175),(1.02,.396,.059),wood,'shelf',.02,'wood')
        else:
            b((0,0,.049),(.795,.401,.098),'4a3328','plinth')
            b((0,0,.547),(.876,.455,.92),wood,'case',.03,'wood')
            for j in range(3):
                b((0,-.231,.257+.285*j),(.832,.069,.268),wood,'drawer',.022,'wood')
                b((0,-.283,.294+.285*j),(.287,.05,.035),'c3ae7c','pull')
            b((0,0,1.023),(.91,.493,.058),wood,'top',.023,'wood')


def arrays(scene):
    v=np.concatenate([a[0] for a in scene.mesh]).astype('f')
    colors=np.concatenate([np.tile(np.uint8([p['id'],p['instance'],123]),(len(mesh[0]),1))
                           for p,mesh in zip(scene.parts,scene.mesh,strict=True)])
    return v,colors


def build(f):
    c=config(f)
    scene=Interior(c)
    # The display props are independent of desk and sofa annotations.
    for group in (('monitor','monitor base','screen','stand'),('throw pillow',),('book',)):
        for owner in sorted({p['instance'] for p in scene.parts if p['name'] in group}):
            item=dict(id=len(scene.items)+1,label='distractor',kind=group[0],attached_to=owner)
            scene.items.append(item)
            for p in scene.parts:
                if p['instance']==owner and p['name'] in group:
                    p['instance']=item['id']
    scene.occluder()
    require(len(scene.parts)<255,'Part capacity')
    v,colors=arrays(scene)
    target=v[colors[:,1]==3]
    c['aim'][2]=float(target[:,2].max()*.51)
    m=view(c['eye'],c['aim'],W/H,90)
    clip=target@m[:,:3].T+m[:,3]
    q=np.abs(clip[:,:2]/clip[:,3:]).max()
    c['fov']=float(np.rad2deg(2*np.arctan(q/(.77+.023*(f%4)))))
    m=view(c['eye'],c['aim'],W/H,c['fov'])
    return scene,v,colors,m


if __name__=='__main__':
    for f in range(16):
        s,v,colors,m=build(f)
        # Independent support and footprint test, excluding only attached accessories.
        s.items=[p for p in s.items if 'attached_to' not in p]
        print(f,round(s.conf['fov'],2),footprints(s))
