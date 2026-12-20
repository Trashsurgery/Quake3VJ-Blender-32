"""The field monitor is clamped in a hand-carried, half-consumed receiver."""
from math import cos,sin,pi
import numpy as np
from geometry import (I,X,Y,Z,SKIN,FAT,GUM,SCAB,MUSCLE,TOOTH,CLAW,WIRE,PLUG,RUST,
                      Geometry,FWD,PAINT,IRON,STEEL,RUBBER,BRASS,RIVET,BLACK,VENTS,NUMBER,LAMP,PLATE,
                      BLOOD,SALIVA,CASE,GRATE,SCREEN,unit,texture,rx,ry,rz)

def crown(g,rng,root,axis,out,width,length,rot=0,broken=False,hook=False):
    """Taper enamel along a bent centreline, shearing isolated cusp vertices."""
    root=np.array(root)
    tooth=unit(np.array(axis))
    front=unit(out-tooth*np.dot(out,tooth))
    across=unit(np.cross(tooth,front))
    n=[8,5,4][g.level]
    a=2*pi*np.arange(n)/n+rot
    # The next tooth must not change its length or lean on a mesh switch.
    chips=rng.uniform(-.15,.16,8)
    jagged=chips[np.floor(np.arange(n)*8/n).astype(int)]
    drift=rng.uniform(-.38,.38)*width
    points=[]
    rounds=[(0,.72,0),(.33,1,.54),(.73,.89,.89),(1.,.65,1.)]
    if hook:rounds=[(0,.82,0),(.34,1,.61),(.65,.64,.95),(1.,.175,.86)]
    if broken:rounds=[(0,.78,0),(.42,1,.6),(.83,.9,.91),(1,.83,1.)]
    for j,(h,r,b) in enumerate(rounds):
        if g.level==2 and j==1:continue
        shift=(drift*h*h)*across+front*width*b*.69
        c=root+tooth*(h*length)+shift
        rr=width*r*(1+jagged*.44)
        edge=c+(rr*.81*np.cos(a))[:,None]*front+(rr*np.sin(a))[:,None]*across
        if j==3:
            chip=jagged*(.16 if hook else .43)
            if broken:
                chip-=np.maximum(0,np.cos(a+rot*2))*.14
            edge+=(np.clip(chip,-.15,.11)*length)[:,None]*tooth
        points.append(edge)
    # An irregular chipped face gets its own normal, separate from the enamel.
    # Move the tartar / enamel transition and pits from tooth to tooth.
    u0=.06+.08*sin(3.3*rot+root[1])**2
    start=.012+.09*cos(root[2]*7)**2
    u,v=np.meshgrid(np.linspace(u0,u0+.84,n+1),np.linspace(start,.97,len(points)))
    g.rings(points,CLAW if hook else TOOTH,caps=False,uv=np.stack([u,v],axis=-1))
    uv=[(.5+.36*cos(t),.85+.1*sin(t)) for t in a]+[(.5,.85)]
    if g.level and hook and not broken:
        g.polygon(points[-1],TOOTH,uv[:-1],normal=tooth)
        return
    g.emit(np.vstack([points[-1],points[-1].mean(axis=0)]),[(n,i,(i+1)%n) for i in range(n)],
           texture(CLAW if broken else TOOTH,uv),np.tile(tooth,(n+1,1)))

def curve(t):
    return np.sign(t)*np.abs(t)**.34

def set_piece(g):
    n=[52,32,20][g.level]
    t=np.arange(n)*2*pi/n
    y,z=curve(np.cos(t)),curve(np.sin(t))
    def envelope(rows,tile):
        p=np.array([np.stack([np.full(n,x),w*y,h*z],axis=1) for x,w,h in rows])
        g.rings(p,tile,caps=False)
        return p
    case=envelope([(-9.1,6.5,5.63),(-6,10.32,7.61),(-3.61,12.56,9.79),
                   (4.42,13.57,10.43),(6.3,13.4,10.34),(7.33,12.67,9.58)],PAINT)
    g.emit(np.vstack([case[0],[-9.1,0,0]]),[(n,(i+1)%n,i) for i in range(n)],
           texture(GRATE,np.vstack([np.c_[y,z]*.45+.5,[.5,.5]])),np.tile(-X,(n+1,1)))
    envelope([(6.87,13.06,9.86),(7.6,12.74,9.43),(7.88,12.12,9.08),(7.49,11.81,8.79)],STEEL)
    envelope([(7.63,12.3,9.22),(7.96,12.02,8.99),(7.51,11.48,8.44)],WIRE)
    if g.level<2:
        envelope([(1.7,13.51,10.26),(2.02,13.65,10.54),(2.44,13.56,10.4)],RUST)
        for s in [-1,1]:
            for j in range(8):
                k=-4.86+j*.8
                g.tube([(k,s*(12.97+.155*k),-3.87,.194),
                        (k,s*(12.97+.155*k),4.88,.20)],WIRE,5,1)
    # Bowed glass uses world Y and Z for the lettering. UV corners match
    # the curvature so the text has no polar singularity or reversed axis.
    circles=[]
    tex=[]
    for r in np.linspace(1,.072,[9,6,4][g.level]):
        depth=9.29-1.36*r*r*(y*y*.73+z*z*.65)
        circles.append(np.stack([depth,11.87*r*y,8.86*r*z],axis=1))
        tex.append(np.stack([.5+.5*r*y,.5-.5*r*z],axis=1))
    uv=np.array(tex)
    g.rings(circles,SCREEN,caps=False,uv=np.concatenate([uv,uv[:,:1]],axis=1))
    # A fan about the pole keeps the tiny central facets distinct on the MD3 grid.
    g.emit(np.vstack([circles[-1],[9.29,0,0]]),[(n,i,(i+1)%n) for i in range(n)],
           texture(SCREEN,np.vstack([uv[-1],[.5,.5]])),np.tile(X,(n+1,1)))

def head(g):
    g.bone='tube'
    # Fit a short inspection monitor in a pressed-metal carrying cradle.
    tube=Geometry(g.level)
    set_piece(tube)
    scale=np.array([.77,.78,.705])
    for p,n,uv,t in tube.parts['']:
        g.emit(p*scale,t,uv,n/scale)
    g.hull((-1.,0,0),[(-8.1,6.,9.9),(-7.62,6.55,11.49),(-6.55,6.55,11.49)],PLATE)
    g.hull((-.4,0,0),[(6.87,6.22,11.36),(7.79,6.22,11.36),(8.46,5.62,10.71)],PAINT)
    g.box((6.04,0,7.33),(1.13,21.68,1.18),STEEL)
    for s in [-1,1]:
        g.box((-1,s*4.77,9.53),(1.47,1.31,2.75),IRON)
        g.box((-1,s*4.77,8.5),(3.23,2.25,.55),STEEL)
        g.box((-6.6,s*5.39,.16),(2.74,7.2,13),IRON,b=.35)
        g.box((2.65,s*10.46,0),(6.89,1.06,14.37),PAINT)
        if g.level<2:
            g.plate((2.26,11.04*s,.3),5.67,10.52,VENTS,rz(90*s)@FWD)
            for z in [-6.22,6.14]:
                g.drum((5.88,10.36*s,z),.57,.45,IRON,FWD,6)
    # Fold the chrome over the top of the CRT and set the handle into feet.
    if g.level<2:
        for y in (-4.77,4.77):
            g.box((-1.,y,8.78),(2.15,1.9,.47),RUBBER,caps='tip')
        for z in [-6.22,6.14]:
            g.trim((6.055,-10.36,z),.76,.24,.31,BRASS,FWD,10)
        g.box((6.17,-10.46,0),(.53,.87,10.41),IRON,b=.3)
        g.box((6.43,-10.43,-.45),(.19,.68,7.13),STEEL,b=.38)
        for z in (-4.76,4.46):g.drum((6.49,-10.46,z),.36,.25,BRASS,FWD,7)
    g.box((-1.,0,11.06),(1.48,10.88,1.25),IRON)
    g.strut((-1.,-3.23,11.08),(-1.,3.23,11.08),.91,RUBBER,10)
    # A patch of gums creeping over one side of the glass. The remainder is bolted in.
    rng=np.random.default_rng(949)
    g.tube([(-5.46,7.72,-3.4,2.82),(.49,10.75,-4.35,2.31),
            (4.03,10.11,-5.68,2.03),(6.06,7.26,-6.64,1.13),(5.19,2.4,-7.4,.55)],SKIN,10,3,.15,caps=True)
    g.tube([(5.1,7.17,7.12,1.14),(6.16,9.42,5.53,1.74),(6.03,10.,1.2,1.45),
            (6.46,9.54,-4.78,1.67),(6.37,5.58,-6.9,1.43),(6.19,-1.24,-7.12,.73),
            (5.56,-2.16,-7.19,.34),(4.86,-2.75,-7.22,.18)],GUM,10,3,.17,caps=True)
    if not g.level:
        # Anchored capillary flesh rolls onto the bezel around the enamel.
        g.tube([(6.1,9.3,6.3,.62),(6.8,10.67,4.2,.51),(6.91,10.93,-1.45,.39),
                (7.,10.31,-4.71,.53),(6.4,7.22,-6.65,.37)],MUSCLE,6,3,.16)
    for j in range(7):
        z=4.93-1.61*j
        crown(g,rng,[6.98,9.59,z],X*.51-Y-Z*(z*.06),X,.84,rng.uniform(1.61,3.1),j,j==2,j==5)
    for j in range(5):
        crown(g,rng,[6.93,7.3-j*1.72,-6.98],X*.38+Z-Y*.23,X,.82,1.67+rng.random()*1.46,j,j==2,j==1)
    if g.level<2:
        g.tube([(-4.6,-8.6,2.5,1.14),(-1.26,-11.83,4.79,.79),(-.31,-11.77,10.35,.73),
                (2.44,-7.22,9.91,.73),(2.68,-6.83,7.78,.7)],WIRE,7,3)
        for y in [-6.33,-.86,5.52]:
            g.drum((6.67,y,7.33),.39,.28,IRON,FWD,6)
        g.tube([(6.76,-7.02,6.74,.52),(6.86,-7.43,2.51,.36),(6.76,-7.27,.07,.17)],BLOOD,7,2,caps='tip')
        for y,dist in ((6.12,4.82),(5.3,2.65),(-7.19,3.24)):
            g.tube([(6.64,y,-5.65,.42),(7.28,y+.22,-7.32,.3),
                    (7.16,y,-7.81-dist,.13)],BLOOD,7,2)
            g.lump((7.16,y,-7.81-dist),(.24,.24,.53),BLOOD,6,4,.06)
