"""Tailoring and anatomy. Coat surfaces use the belt line as their hinge."""
from math import sin,cos,pi,exp
import numpy as np
from geometry import *
from face import skull,SIDES
from motion import SIZES,CENTER,lower,upper,head
from hands import hand
from feet import foot
from fedora import fedora as hat

def bind(g,main,secondary,value):
    return [g.names.index(main),g.names.index(secondary),0,0,1-value,value,0,0]

def pigment(g,id,tile):return 16*id+tile

def frog(g,id):
    # The three skulls share Moss's eyelid construction. The noses and
    # bronzed irises are retained at every viewing distance.
    f=Geometry(min(2,g.level+(1 if id and g.level==0 else 0)))
    f.names=g.names
    skull(f)
    k=SIZES[id]
    offset=np.array([id%2,id//2])*.5
    for bone,data in f.parts.items():
        g.bone=bone
        for v,n,st,t in data:
            coords=st.copy()
            coords[:,:2]+=offset
            g.emit(k*(v-CENTER),t,coords,n)
    g.bone='crown'
    # Rear neck cushion. The entire throat is now integral to the jaw.
    g.lump(k*np.array([-6.,0.,-3.51]),k*np.array([10.9,12.7,7.51]),16*id+JADE,19,10,.022)

def oval(g,rows,tile,origin=(0,0,0),r=I,n=36,mod=None,caps=True):
    n=round(n*[1,.76,.55][g.level])
    a=np.arange(n)*2*pi/n
    bands=[]
    for i,(h,x,y) in enumerate(rows):
        pts=np.array([np.cos(a)*x,np.sin(a)*y,a*0+h]).T
        if mod:pts=mod(pts,a,i)
        bands.append(pts@r.T+origin)
    g.rings(bands,tile,caps=caps)

# x depth, lateral span, apron half opening and extra dip at front
UPPER=[(.3,7.1,8.2,0,0),(2.8,7.1,8.7,0,0),(4.5,7.5,9.5,2,1.35),
       (7.3,8.15,11.,5.4,2.17),(10.5,8.56,12.1,6.05,2.16),(14.6,8.29,12.86,6.8,2.65),
       (17.2,7.87,13.16,6.7,2.2),(18.9,7.41,12.92,5.5,2.1),(20.24,6.24,11.8,4.1,2.),
       (20.98,5.84,9.43,3.6,1.52)]
LOWER=[(-18.21,10.3,13.93,2.43,1.29),(-17.51,10.48,13.92,2.39,1.48),
       (-14.48,10.18,13.63,4.32,2.71),(-11.84,9.91,13.5,6.,3.35),(-8.3,9.48,13.,6.3,3.05),
       (-5.2,9.07,12.22,5.56,2.24),(-2.17,8.66,11.39,4.5,1.03),(-.1,7.41,9.46,1.5,.24),
       (1.8,7.07,9.14,0.,0.)]
def garment(profile,z,a,lift=0.):
    zz,x,y,w,d=zip(*profile)
    x,y,w,d=[np.interp(z,zz,t) for t in (x,y,w,d)]
    lower=profile is LOWER
    theta=a
    side=np.sin(theta)
    front=np.cos(theta)
    # Diagonal creases spill from the buckle. A set of heavier pleats crosses the hem.
    fold=(.17*np.sin(6*a+.19*z)+.12*np.sin(12*a-.13*z)+.13*np.sin(2.41*z+4*a))
    if lower:fold+=.47*np.cos(10*a+.3)*(abs(z)/18)
    else:fold+=.29*np.sin(2*a-.52*z)*np.sin(.66*z+3*a)
    s=lift+fold
    recess=np.exp(-np.square((y*side)/(w+.31))**2)*np.clip(front*3,0.,1.)
    if lower:z=z+.74*(np.sin(3*a+.2)+.54*np.cos(5*a))*(np.clip((-z-7)/11.,0.,1.))**2
    return np.stack([(x+s)*front-recess*d,(y+s)*side,z+0*front],axis=-1)

def shell(g,profile):
    lower=profile is LOWER
    g.bone='coat'
    n=[40,32,24][g.level]
    a=np.arange(n)*2*pi/n
    base=np.array([q[0] for q in profile])
    zs=np.sort(np.r_[base,(base[1:]+base[:-1])/2]) if g.level==0 else base
    bands=np.array([garment(profile,z,a) for z in zs])
    weights=None
    if lower:
        w=[bind(g,'coat','train',min(1,max(0.,(-z-8.)/8.4))) for z in zs]
        weights=np.repeat(np.array(w)[:,None,:],n,axis=1)
    # Lining under the open panels and dark inset behind each face.
    g.rings(bands,HIDE,capmat=LINING,weights=weights)
    # Recesses are faced with dark lining, stopping just short of the welt.
    if lower:
        liner=[(-16.8,.214),(-14.6,.39),(-11.8,.57),(-8.1,.61),(-5.2,.56),(-2.5,.45),(-.3,.18)]
    else:
        liner=[(3.5,.12),(5.3,.33),(8.4,.58),(11.,.64),(14.2,.64),(17.3,.68),(19.8,.79)]
    a=np.linspace(-1.,1.,11)
    rows=[garment(profile,z,angle*a,.34) for z,angle in liner]
    n=len(a)
    j=(np.arange(len(rows)-1)[:,None]*n+np.arange(n-1)).reshape(-1,1)
    uv=np.stack(np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,len(rows))),axis=-1)
    attrs=texture(LINING,uv.reshape(-1,2))
    if lower:
        wl=[bind(g,'coat','train',min(1,max(0.,(-z-8.)/8.4))) for z,a in liner]
        attrs=np.c_[attrs,np.repeat(wl,n,axis=0)]
    g.emit(np.vstack(rows),np.vstack([j+[0,1,n+1],j+[0,n+1,n]]),attrs)
    for s,label in SIDES:
        g.bone='coat'
        # A stitched seam follows the side of each panel.
        for a0 in ([1.41,2.6] if g.level==0 else [1.41]):
            path=[[*garment(profile,z,s*a0,.12),.105] for z in zs]
            g.tube(path,WELT,6,1,bind=(lambda f:bind(g,'coat','train',np.interp(f,np.linspace(0,1,len(w)),np.array(w)[:,5]))) if lower else None)
        if lower:
            rows=[(-18.24,.205),(-16,.266),(-14.5,.41),(-11.75,.60),(-8.1,.66),(-5.2,.59),(-2.4,.49),(.2,.1)]
        else:rows=[(2.7,.012),(4.1,.295),(7.4,.61),(10.4,.66),(14.2,.67),(17.3,.72),(20.4,.87)]
        seam=[[*garment(profile,z,s*a,.31),.28] for z,a in rows]
        def weight(f):
            z=np.interp(f,np.linspace(0.,1.,len(rows)),[r[0] for r in rows])
            return bind(g,'coat','train',min(1,max(0.,(-z-8.)/8.4)))
        g.tube(seam,WELT,9,2,bind=weight if lower else None)
        if g.level==0:
            edge=[[*garment(profile,z,s*(a+.035),.43),.068] for z,a in rows]
            g.tube(edge,STITCH,5,2,bind=weight if lower else None)
    if lower:
        g.bone='train'
        g.tube([[*garment(profile,-18.1,h,.13),.192] for h in np.linspace(0,2*pi,n+1)],WELT,8,1)
    g.bone='coat'

def patch(g,outline,normal,tile,depth=.27,border=True):
    """Slightly convex folded leather patch. Order it as seen from the outside."""
    p=np.array(outline)
    n=unit(np.array(normal))
    if np.dot(np.sum(np.cross(p,np.roll(p,-1,axis=0)),axis=0),n)<0:p=p[::-1]
    mid=p.mean(axis=0)
    f=np.array([p-depth*n,p,p+.1*n+.05*(mid-p),p+.21*n+.24*(mid-p)])
    g.rings(f,tile)
    if border and g.level<2:
        path=p+.11*n+.05*(mid-p)
        for a,b in zip(path,np.roll(path,-1,axis=0)):g.strut(a,b,.105,WELT,6)
        if g.level==0:
            path=p+.155*n+.106*(mid-p)
            for a,b in zip(path,np.roll(path,-1,axis=0)):g.strut(a,b,.049,STITCH,5)

def snap(g,center,r=.8,R=FWD):
    g.spin(center,[(-.24,.85*r),(-.05,r),(.15,.98*r),(.28,.82*r),(.285,.7*r)],BRASS,R,16)
    if g.level<2:
        g.spin(center+.269*R[:,2],[(0,.72*r),(.13,.59*r)],BRONZE,R,13)
        g.spin(center+.395*R[:,2],[(0,.32*r),(.13,.29*r)],BRASS,R,10)

def collar(g):
    g.bone='coat'
    # Standing collar curves in behind the neck, widening into two deep notches.
    a=np.linspace(.97,2*pi-.97,[39,25,17][g.level])
    rows=[]
    for h,x,y in [(17,6.,10.),(19.72,8.64,11.3),(23.3,10.52,12.59),(25.10,10.91,13.32),
                  (25.19,10.21,12.65),(22.65,9.25,11.85),(18.6,6.1,9.37)]:
        rows.append(np.c_[x*np.cos(a),y*np.sin(a),h+.81*np.cos(a)])
    # Stitch the two ends of the collar to the folded lapels.
    ring=np.array(rows)
    m,n=ring.shape[:2]
    j=np.arange(m-1)[:,None]*n+np.arange(n-1)
    j=j.reshape(-1,1)
    uv=np.stack(np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,m)),axis=-1)
    g.emit(ring.reshape(-1,3),np.vstack([j+[0,1,n+1],j+[0,n+1,n]]),texture(TRIM,uv.reshape(-1,2)))
    g.tube([[*p,.21] for p in ring[3]],WELT,8,1)
    for s,label in SIDES:
        patch(g,[[5.4,10.3*s,25.35],[7.9,8.01*s,22.8],[8.2,6.72*s,15.26],
                 [7.35,11.53*s,17.75],[6.57,13.81*s,20.14]],[1.,.27*s,.4],TRIM,1.77)
        patch(g,[[7.92,6.69*s,17.13],[6.32,12.47*s,16.41],[7.92,10.02*s,11.32],
                 [8.04,7.61*s,7.36],[8.13,1.93*s,3.86],[8.67,5.89*s,9.98]],[1.,.26*s,.18],TRIM,2.35)
        snap(g,np.array([7.79,10.51*s,15.15]),.76,rz(s*17)@FWD)
        for z,a in [(5.04,.57),(7.66,.866)]:
            snap(g,garment(UPPER,z,a*s,.38),.82,rz(s*32)@FWD)
        # shoulder flaps and the button on the back storm shield
        patch(g,[[-3.65,s*10.,19.47],[-2.56,s*15.,18.79],[.1,s*15.2,19.2],[.13,s*10.,20.24]],Z,TRIM,.34,False)
        snap(g,np.array([-2.,13.6*s,19.45]),.74,I)
        snap(g,garment(UPPER,10.6,s*2.6,.71),.72,rz(s*157)@FWD)
    # Sculpted rain guard across the back.
    a=np.linspace(1.55,2*pi-1.55,29)
    rows=[np.array([garment(UPPER,z+t*cos(h*2),h,lift) for h in a])
           for z,t,lift in [(11.,-.82,.51),(11.6,-.78,.66),(14.1,-.32,.72),(17.85,0,.73),(19.9,0,.5)]]
    j=(np.arange(len(rows)-1)[:,None]*len(a)+np.arange(len(a)-1)).reshape(-1,1)
    n=len(a)
    uv=np.stack(np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,len(rows))),axis=-1)
    g.emit(np.vstack(rows),np.vstack([j+[0,1,n+1],j+[0,n+1,n]]),texture(TRIM,uv.reshape(-1,2)))
    g.tube([[*p,.19] for p in rows[0]],WELT,7,1)


def belt(g):
    g.bone='coat'
    oval(g,[(.01,7.78,9.71),(.23,8.08,10.01),(1.1,8.19,10.17),(2.49,8.05,9.94),(2.82,7.8,9.7)],TRIM,n=44)
    for z in (.25,2.47):
        oval(g,[(z,8.15,10.1),(z+.119,8.18,10.16)],STITCH,n=44,caps=False)
    for a in (.89,-.91,2.21,-2.31,3.14):
        g.box(np.array([8.18*cos(a),10.14*sin(a),1.35]),[1.02,1.16,3.57],HIDE,rz(np.degrees(a)))
    # Buckle, brass tongue and the folded tip.
    for s in [-1,1]:
        g.box([8.49,0,1.45+s*1.55],[.7,6.8,.53],BRASS)
        g.box([8.47,s*3.13,1.45],[.67,.59,3.42],BRASS)
    g.box([8.79,-1.34,1.37],[.65,4.31,.43],BRASS,rx(4))
    for a in (.50,.68,1.12):
        snap(g,np.array([8.10*cos(a),10.09*sin(a),1.39]),.33,rz(np.degrees(a))@FWD)
    for s,label in SIDES:
        # Hip pockets, set at a slant and following the curve of the hip.
        a=.977*s
        def spot(z,offset,lift):return garment(LOWER,z,a+s*offset,lift)
        patch(g,[spot(-2.42,-.169,.38),spot(-4.5,.297,.38),spot(-6.53,.29,.42),spot(-5.54,-.07,.5),spot(-4.46,-.17,.38)],
              [.64,.76*s,.22],TRIM,.85)
        snap(g,spot(-4.61,.027,.9),.64,rz(s*52)@FWD)
        snap(g,spot(-8.62,-.19,.55),.74,rz(s*38)@FWD)
        g.bone='train'
        snap(g,spot(-14.61,-.41,.35),.79,rz(s*28)@FWD)
        g.bone='coat'


def grips(g,lower=False):
    for side,_ in SIDES:hand(g,2 if lower else 0,side)

def sleeves(g):
    for s,label in SIDES:
        arm='sleeve'+label
        cuff='cuff'+label
        g.bone=arm
        # The sleeved arms are skinned continuously past the elbow crease.
        guide=[[0.,10.*s,16.,2.7],[0.,12.91*s,16.43,3.8],[.1,14.61*s,14.59,4.02],
               [.31,15.29*s,12.22,3.84],[.29,15.56*s,10.93,4.06],[.28,15.65*s,9.68,3.58],
               [.45,15.88*s,8.21,3.61],[.94,16.*s,6.67,3.25],[1.84,16.*s,5.24,3.48],
               [3.09,16.*s,4.04,3.69],[4.18,16.*s,3.19,3.42],[5.32,16.*s,2.39,3.66],
               [6.54,16.*s,1.58,3.69],[7.91,16.*s,.83,3.97]]
        def grip(t):
            k=t*(len(guide)-1)
            return bind(g,arm,cuff,max(0.,min(1.,(k-5.)/4.)))
        g.tube(guide,HIDE,20,2,.084,Y,s,.98,bind=grip)
        g.bone=cuff
        R=ry(122)
        center=np.array([6.54,16*s,1.58])
        g.spin(center,[(-1.21,3.71),(-1.1,3.96),(.61,4.07),(.74,3.94)],TRIM,R,22,False)
        for z,r in [(-.91,3.99),(.49,4.11),(1.38,4.05)]:
            g.spin(center,[(z,r),(z+.15,r)],WELT,R,22,False)
        snap(g,center+np.array([.12,s*4.,.05]),.78,rx(-90*s))
        p=center+1.49*R[:,2]
        g.spin(p,[(-.12,4.06),(.16,4.11),(.32,3.78),(.32,3.5)],WELT,R,20,False)
        g.drum(p+.18*R[:,2],3.67,.18,LINING,R,20)
        hand(g,1,s)


def model(level):
    models={}
    for part,pose,id in [('lower',lower('TAIL',0),2),('upper',upper('TAIL',0),1),('head',head(0),0)]:
        g=Geometry(level)
        g.names=list(pose)
        frog(g,id)
        if part=='head':hat(g)
        if part=='upper':
            shell(g,UPPER)
            collar(g)
            grips(g)
            sleeves(g)
        if part=='lower':
            shell(g,LOWER)
            belt(g)
            grips(g,True)
            for side,label in SIDES:foot(g,side,label)
        models[part]=list(g.batches('alibi',g.names))
    return models
