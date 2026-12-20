"""Convex CRT envelope and a dentition grown around its retaining lip."""
from math import cos,sin,pi
import numpy as np
from geometry import (I,X,Y,Z,SKIN,FAT,GUM,SCAB,MUSCLE,TOOTH,CLAW,WIRE,PLUG,RUST,
                      BLOOD,SALIVA,CASE,GRATE,SCREEN,unit,texture,rx,ry,rz)

def crown(g,rng,root,axis,out,width,length,rot=0,broken=False,hook=False):
    """Taper enamel along a bent centreline, shearing isolated cusp vertices."""
    root=np.array(root)
    tooth=unit(np.array(axis))
    front=unit(out-tooth*np.dot(out,tooth))
    across=unit(np.cross(tooth,front))
    small=g.bone!='tube' and width<1.17
    n=([6,5,5] if small else [8,6,5])[g.level]
    a=2*pi*np.arange(n)/n+rot
    # Preserve the authored placement and chip pattern when switching LOD.
    jagged=rng.uniform(-.15,.16,8)[np.arange(n)*8//n]
    drift=rng.uniform(-.38,.38)*width
    points=[]
    rounds=[(0,.72,0),(.33,1,.54),(.73,.89,.89),(1.,.65,1.)]
    if hook:rounds=[(0,.82,0),(.34,1,.61),(.69,.64,.95),(1.,.13,.86)]
    if broken:rounds=[(0,.78,0),(.42,1,.6),(.735,.94,.87),(1,.83,1.)]
    for j,(h,r,b) in enumerate(rounds):
        # Keep the most widely separated rings on a short broken crown.
        if (g.level==2 or small and (length<2.7 or g.level)) and j==(2 if broken else 1):continue
        shift=(drift*h*h)*across+front*width*b*.69
        c=root+tooth*(h*length)+shift
        # Keep even a distal cusp large enough for the 1/64-unit MD3 grid.
        rr=max(.137,width*r)*(1+jagged*.44)
        edge=c+(rr*.81*np.cos(a))[:,None]*front+(rr*np.sin(a))[:,None]*across
        if j==3:
            chip=jagged*.5
            if broken:
                chip-=np.maximum(0,np.cos(a+rot*2))*.14
            edge+=(np.clip(chip,-.15,.11)*length)[:,None]*tooth
        points.append(edge)
    # An irregular chipped face gets its own normal, separate from the enamel.
    g.rings(points,CLAW if hook else TOOTH,caps=False)
    g.polygon(points[-1],CLAW if broken else TOOTH,[(.5+.36*cos(t),.80+.13*sin(t)) for t in a],tooth)

def curve(t):
    return np.sign(t)*np.abs(t)**.34

def set_piece(g):
    n=[52,32,20][g.level]  # keep smooth barrel distortion at the corners
    t=np.arange(n)*2*pi/n
    y,z=curve(np.cos(t)),curve(np.sin(t))
    def envelope(rows,tile):
        p=np.array([np.stack([np.full(n,x),w*y,h*z],axis=1) for x,w,h in rows])
        g.rings(p,tile,caps=False)
        return p
    case=envelope([(-9.1,6.5,5.63),(-6,10.32,7.61),(-3.61,12.56,9.79),
                   (4.42,13.57,10.43),(6.3,13.4,10.34),(7.33,12.67,9.58)],CASE)
    g.polygon(case[0][::-1],GRATE,np.c_[y,z][::-1]*.45+.5,-X)
    envelope([(6.87,13.06,9.86),(7.6,12.74,9.43),(7.88,12.12,9.08),(7.49,11.81,8.79)],RUST)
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
    g.polygon(circles[-1],SCREEN,uv[-1],X)

def jaw(g):
    rng=np.random.default_rng(19392)
    for idx,(side,edge,u,count) in enumerate([(1,Z,Y,12),(-1,Z,Y,12),(-1,Y,Z,9),(1,Y,Z,8)]):
        horizontal=idx<2
        extent=11.76 if horizontal else 8.51
        radius=10.42 if horizontal else 13.3
        wall=edge*side
        def point(x,i,h):return x*X+i*u+wall*h
        gum=[]
        for i in np.linspace(-extent,extent,12):
            rad=radius-.94*(i/extent)**6+.34*sin(i*.92+idx)
            gum.append((*point(7.01+.25*sin(i*.57),i,rad),1.51+.24*cos(i*1.24)))
        g.tube(gum,GUM,11,2,.106,caps=False)
        g.tube([(*(np.array(p[:3])-2.53*X+wall*.53),r*1.46) for *p,r in gum],SKIN,10,1,.127,caps=False)
        if g.level==0:
            g.tube([(*(np.array(p[:3])+1.32*X+.74*wall),r*.27) for *p,r in gum],MUSCLE,6,2,.17,caps=False)
        for j,i in enumerate(np.linspace(-extent+.63,extent-.63,count)):
            i+=rng.uniform(-.35,.26)
            if (idx,j) in ((0,4),(3,6),(1,8)): continue
            long=(idx,j) in ((0,1),(0,9),(1,2),(2,2),(3,3),(1,9))
            b=(idx,j) in ((0,3),(1,4),(3,5),(2,6),(0,7),(2,4),(1,10))
            off=radius-.95*(i/extent)**6+rng.uniform(-.2,.33)
            root=point(8.09+rng.uniform(-.23,.41),i,off)
            wid=rng.uniform(.78,1.19)
            length=rng.uniform(2.42,4.04) if not b else rng.uniform(1.69,2.24)
            if long:length=5.09
            axis=-wall+X*rng.uniform(.22,.51)+u*(rng.uniform(-.27,.27)-.018*i)
            if g.level==0 or (g.level==1 and j%2==0):
                g.lump(root-.19*X+.14*wall,(1.19,1.27,1.28),GUM if j%3 else MUSCLE,8,4,.125,phase=i)
            crown(g,rng,root,axis,X,wid,length,.16*j+idx,b,long)
        for i in (-1,1):
            corner=point(6.87,extent*i,radius-.96)
            g.lump(corner,(2.37,2.08,1.77),SCAB if i<0 else MUSCLE,9,5,.21,phase=idx)
    # Blood leaves the bottom edge of the phosphor glass in thick strings.
    for i,(pos,dist,r) in enumerate([(6.46,6.74,.52),(7.53,3.4,.28),(-3.85,4.43,.34),
                                     (-9.61,5.83,.53),(-8.53,1.61,.29),(1.2,2.07,.21)]):
        if g.level==2 and i%2: continue
        x=10.45+.45*sin(i*4.88)
        g.tube([(8.12,pos,-7.8,r*.62),(x,pos+.1,-9.25,r*1.02),(x-.07,pos,-11.26,r*.68),
                (x-.13,pos+.15,-11.41-dist*.64,.12),(x-.07,pos+.09,-11.61-dist,r*.55)],BLOOD,8,2,.09,caps=False)
        g.lump((x-.07,pos+.09,-11.64-dist),(r*.8,r*.78,r*1.54),BLOOD,7,4,.04)
    if g.level==0:
        for a,b,deep in [(-11.8,-8.6,2.84),(4.1,6.3,1.48),(-3.54,1.55,2.67)]:
            g.tube([(9.45,a,-9.3,.17),(10.5,a+.12,-11.2,.112),
                    (10.24,(a+b)*.5,-11.97-deep,.083),(9.23,b,-10,.17),(8.32,b,-10.15,.2)],SALIVA,5,4,caps=False)

def head(g):
    g.bone='tube'
    set_piece(g)
    jaw(g)
    for s in (-1,1):
        # Torn fascia folds over the chassis and roots the entire set into the neck.
        g.tube([(-7,4*s,0,4.76),(-4.39,s*8.44,6.73,4.11),(1.3,10.4*s,9.34,3.27),
                (5.58,11.45*s,9.69,2.18)],SKIN,11,3,.24)
        g.tube([(-6.,s*6.17,-1.28,4.2),(-1.37,10.93*s,-7.68,3.62),(3.58,11.72*s,-9.35,2.64),
                (6.98,s*10.62,-10.66,1.88)],MUSCLE,10,2,.13)
        if g.level<2:
            g.tube([(-1.55,7.29*s,10.49,1.84),(3.39,6.97*s,11.42,1.45),
                    (5.1,s*3.68,11.43,1.12),(7.16,1.85*s,11.16,.67)],GUM,8,3,.19)
            g.tube([(-2.2,11.87*s,3.3,.77),(3.17,13.96*s,1,.72),(4.18,13.98*s,-3.71,.62),
                    (5.92,13.64*s,-8.1,1.24)],MUSCLE,7,3,.2)
