"""Tailoring and anatomy. Coat surfaces use the belt line as their hinge."""
from math import sin,cos,pi,exp
import numpy as np
from geometry import *
import parasite
from face import skull,SIDES
from motion import SIZES,CENTER,lower,upper,head

def bind(g,main,secondary,value):
    return [g.names.index(main),g.names.index(secondary),0,0,1-value,value,0,0]

def pigment(g,id,tile):return 16*id+tile

def frog(g,id):
    # The three skulls share Moss's eyelid construction. The noses and
    # bronzed irises are retained at every viewing distance.
    f=Geometry(min(2,g.level+1) if id else g.level)
    skull(f)
    k=SIZES[id]
    offset=np.array([id%2,id//2])*.5
    for bone,data in f.parts.items():
        g.bone=(f'f{id}' if id else '')+bone
        for v,n,st,t in data:
            g.emit(k*(v-CENTER),t,st+offset,n)
    g.bone=(f'f{id}' if id else '')+'crown'
    # A roll of ventral skin descends from the underside of the jaw.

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

from fedora import fedora
def hat(g):
    # The lookout wears the same hat, scaled to a 0.646 head.
    cap=Geometry(g.level)
    fedora(cap)
    g.bone='crown'
    for pts,n,uv,t in cap.parts['crown']:
        g.emit(pts*(SIZES[0]/.633),t,uv,n)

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


from hands import hand
def grips(g):
    for s,label in SIDES:hand(g,0,s)

def model(level):
    models={}
    for part,pose in [('lower',lower('SCUTTLE',0)),('upper',upper('SCUTTLE',0)),('head',head(0))]:
        g=Geometry(level)
        g.names=list(pose)
        if part=='head':
            frog(g,0)
            hat(g)
        if part=='upper':
            shell(g,UPPER)
            collar(g)
            grips(g)
            frog(g,1)
            frog(g,2)
            parasite.torso(g)
        if part=='lower':
            parasite.legs(g)
        models[part]=list(g.batches('gutcoat',g.names))
    return models
