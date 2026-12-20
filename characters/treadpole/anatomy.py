"""The larger frog's face, forelimbs and surgical detail. The driver lives in pilot.py."""
from math import pi,sin,cos
import numpy as np
from geometry import (Geometry,X,Y,Z,I,FWD,unit,rx,ry,rz,texture,IRIS,JADE,BELLY,PADS,MOSS,
                      SORE,EAR,SPOT,CAVITY,PUPIL,TONGUE,LEATHER,WEB,THROAT,
                      MUSCLE,SCAB,GUM,WIRE,CORD,BLOOD,PLUG,PAINT,RUBBER,STEEL,PLATE,IRON,
                      BRASS,LAMP,GRILL,BLACK,RIVET,VENTS,NUMBER,SKIN,FAT,MARROW,TOOTH)

def polar_cap(g,ring,tile,n):
    # A pole fan keeps the face well-conditioned on the fixed-point grid.
    k=len(ring)
    q=(ring-ring.mean(axis=0))[:,:2]
    uv=.5+.9*q/np.maximum(1e-4,np.ptp(q,axis=0))
    g.emit(np.vstack([ring,ring.mean(axis=0)]),[(k,i,(i+1)%k) for i in range(k)],
           texture(tile,np.vstack([uv,[.5,.5]])),np.tile(n,(k+1,1)))

def optic(g,s,skin):
    # Eyes face slightly sideways and up. The visor-like fold rolls over the ear.
    c=np.array([13.32,11.88*s,12.44])
    R=rz(s*37)@ry(-7)@FWD
    def pt(u,v,w):return c+R@np.array([u,v,w])
    g.lump(c-R[:,2]*.56,(5.74,5.41,4.39),skin,17,9,.018,R)
    g.lump(c+R[:,2]*.76,(4.53,4.38,4.19),PUPIL,16,8,.003,R)
    n=[30,24,16][g.level]
    angles=np.linspace(0.,2*pi,n+1)
    rings=[]
    uvs=[]
    for a in np.linspace(1.42,.21,[7,5,4][g.level]):
        u,v=np.cos(angles)*sin(a),np.sin(angles)*sin(a)
        q=np.stack([4.54*u,4.42*v,np.full(n+1,.82+4.36*cos(a))],axis=1)@R.T+c
        rings.append(q[:-1])
        uvs.append(np.c_[.5+.5*u,.5-.5*v])
    g.rings(rings,IRIS,caps=False,uv=np.array(uvs))
    # The central facet lies inside the dark pupil.
    g.emit(np.vstack([rings[-1],pt(0,0,5.18)]),[(n,j,(j+1)%n) for j in range(n)],
           texture(IRIS,np.vstack([uvs[-1][:-1],[.5,.5]])),np.vstack([unit(rings[-1]-pt(0,0,.82)),R[:,2]]))
    for above in [1,-1]:
        arch=[]
        for a in np.linspace(-.112,pi+.112,12):
            q=pt(4.87*cos(a),above*(4.47 if above>0 else 3.78)*sin(a),2.06-.42*sin(a))
            r=(1.12+.57*sin(a)) if above>0 else (.86+.29*sin(a))
            arch.append((*q,r))
        g.tube(arch,skin if above>0 else JADE,10,2,.027)
    fold=[(13.26,14.33*s,16.24,1.43),(9.13,15.03*s,14.01,2.41),
          (4.19,16.13*s,12.07,2.13),(-.66,16.9*s,10.25,2.31),(-5.8,15.27*s,6.29,2.37)]
    g.tube(fold,skin,10,3,.052)
    g.tube([(12.8,16.71*s,11.46,1.63),(9.,17.36*s,9.78,1.08),(4.39,17.18*s,9.24,.83),
            (-2.33,17.91*s,7.11,.63)],MOSS,8,2,.056)
    T=rz(s*85)@ry(-5)@FWD
    g.lump((3.04,17.61*s,7.38),(2.63,2.21,.65),EAR,12,6,.024,T)
    g.trim((3.04,18.06*s,7.38),2.49,.37,.6,MOSS,T,14)
    if g.level<2:
        for j in range(4):
            g.lump((7.9-1.85*j,(16.53+.51*j)*s,12.24-j*.51),
                   (.26+j*.047,.23,.23+j*.04),SPOT,7,3,.08)

def meridian(a,h=0.,u=1.,v=1.,cx=5.12):
    # A wide, blunt muzzle and higher mouth corners.
    t=np.cos(a)
    q=np.sin(a)
    x=cx+19.3*u*t
    y=18.03*v*q*(1+.069*t)
    z=3.32+h+1.44*q*q+.39*(1-t)-.32*np.cos(a*4)
    return np.stack([x,y,z],axis=-1)

def skull(g):
    skin=JADE
    n=[42,32,21][g.level]
    a=np.arange(n)*2*pi/n-pi
    face=[]
    for h,u,v,cx in [(0,1,1,5.12),(.73,1.028,1.011,5.15),(1.56,1.03,1.027,5.08),
                      (3.33,1.004,1.014,4.83),(5.03,.96,.99,4.19),(6.53,.85,.962,3.44),
                      (7.63,.72,.85,2.47),(8.74,.615,.74,1.25),(9.77,.512,.58,-.21),
                      (10.44,.391,.41,-1.04),(10.92,.19,.21,-1.06)]:
        ring=meridian(a,h,u,v,cx)
        ring[:,2]+=(1.31*np.exp(-((np.abs(ring[:,1])-11)/5)**2)-.74)*np.sin(pi*h/11)
        face.append(ring)
    g.rings(face,skin,caps=False)
    polar_cap(g,face[-1],skin,Z)
    polar_cap(g,face[0][::-1],CAVITY,-Z)
    lip=[(*meridian(t,.59,1.023,1.015),.5+.05*sin(7*t)) for t in np.linspace(-1.85,1.85,23)]
    g.tube(lip,BELLY,8,2,.047)
    for s in (-1,1):
        optic(g,s,skin)
        # Raised round nares separated by a shallow saddle.
        R=rz(s*14)@ry(-34)@FWD
        p=np.array([22.38,s*4.27,7.64])
        g.lump(p,(1.08,.84,.62),skin,10,5,.024,R)
        g.lump(p+.56*R[:,2],(.64,.39,.16),PUPIL,9,4,.012,R)
        if g.level<2:
            g.tube([(22.04,s*5.14,7.42,.66),(20.11,s*7.31,8.36,1.13),
                    (18.14,s*9.93,9.14,1.46),(16.07,s*12.38,9.76,1.59)],skin,7,2,.04)
        if g.level<2:
            for j in range(5):
                pos=meridian(s*(.62+j*.15),1.72+.37*sin(6.9*j),1.029,1.028)
                g.lump(pos,(.34,.31,.21),SPOT,6,3,.07)

def jaw(g):
    n=[38,27,18][g.level]
    a=np.arange(n)*2*pi/n-pi
    plates=[]
    for h,u,v,cx in [(-10.91,.19,.28,1.8),(-10.31,.41,.47,2.06),(-9.21,.61,.68,3.04),
                      (-7.61,.76,.85,3.49),(-5.42,.88,.96,4.19),(-3.07,.97,1.005,4.84),
                      (-1.65,1.,1.014,5.16),(-.77,1.,1.002,5.12),(-.45,.977,.987,5.12)]:
        plates.append(meridian(a,h,u,v,cx))
    g.rings(plates,BELLY,caps=False)
    polar_cap(g,plates[0][::-1],BELLY,-Z)
    polar_cap(g,plates[-1],CAVITY,Z)
    line=[(*meridian(t,-.51,.989,1.),.48) for t in np.linspace(-2.02,2.02,25)]
    g.tube(line,CAVITY,8,2,.033)
    g.lump((11.28,0,2.96),(10.8,12.12,1.66),MUSCLE,17,7,.065)
    g.tube([(20.,-7.,3.41,.74),(21.51,-3.92,3.01,.83),(20.51,.23,2.98,.81),
            (21.5,4.51,3.22,.71),(20,7.57,3.29,.56)],GUM,8,2,.07)

def implant(g,pos,axis,r):
    p=np.array(pos)
    d=unit(axis)
    R=rz(np.degrees(np.arctan2(d[1],d[0])))@ry(-np.degrees(np.arcsin(d[2])))@FWD
    g.lump(p,(r*1.56,r*1.42,r*.91),SORE,12,6,.21,R)
    g.drum(p+d*r*.69,r*1.07,r*.72,IRON,R,12)
    g.drum(p+d*r*1.12,r*.91,r*.28,BRASS,R,12)
    g.drum(p+d*r*1.42,r*.69,r*.57,PLATE,R,8)

def surgery(g):
    # Exposed lateral muscle, rib staples and supply hoses sewn through both cheeks.
    for s in (-1,1):
        p=np.array([7.68,17.77*s,5.86])
        axis=np.array([.37,s,.07])
        g.tube([(12.29,17.44*s,5.27,1.13),(7.41,17.91*s,5.04,1.66),
                (1.72,18.09*s,4.67,1.59),(-3.54,17.92*s,2.46,2.38)],MUSCLE,10,2,.26)
        implant(g,p,axis,2.17)
        g.tube([(8.47,20.09*s,5.86,1.21),(10.66,23.66*s,6.97,1.11),
                (9.16,27.17*s,10.71,1.02),(1.06,27.66*s,13.13,.99),
                (-5.84,23.61*s,11.93,1.07),(-9.33,17.43*s,8.66,1.12)],WIRE,10,3)
        implant(g,[-10.83,15.89*s,7.41],[-.04,s,.42],1.92)
        if g.level<2:
            for j in range(3):
                x=9.37+1.76*j
                y=(17.73-.38*j)*s
                g.tube([(x,y,6.91-j*.49,.21),(x+.31,y+.62*s,6.55-j*.46,.21),
                        (x+.86,y+.78*s,3.4-j*.35,.21),(x+1,y-.17*s,2.92-j*.33,.21)],STEEL,6,1)
            g.tube([(7.74,19.97*s,5.94,.49),(11.03,22.63*s,5.72,.55),
                    (8.54,24.54*s,9.71,.53),(1.06,25.61*s,11.72,.62),
                    (-9.61,17.07*s,8.84,.54)],CORD,7,3)
    # A split runs up the left cheek into a retaining ring on the orbital ridge.
    R=rz(-37)@ry(-7)@FWD
    c=np.array([13.32,-11.88,12.44])
    def point(a,rad,z):return c+R@np.array([rad*cos(a),rad*sin(a),z])
    g.tube([(*point(a,5.52,2.68),.87+.23*cos(a*6)) for a in np.linspace(1.79,5.12,14)],GUM,8,2,.21)
    g.tube([(*point(a,5.21,3.24),.43) for a in np.linspace(1.77,5.12,14)],STEEL,8,2)
    for a in [1.89,2.74,3.59,4.44,5.09]:
        g.drum(point(a,5.52,3.57),.69,.52,IRON,R,6)
        if not g.level:g.drum(point(a,5.52,3.91),.41,.24,BRASS,R,6)
    g.tube([(10.33,-17.56,13.77,.45),(5.38,-19.61,14.73,.54),
            (.71,-17.76,15.54,.48),(-1.57,-10.57,15.92,.51)],CORD,7,3)
    # Torn patch on the snout, held closed with actual steel staples.
    rim=[]
    for a in np.linspace(-1.03,-.51,9):
        rim.append((*meridian(a,.86,1.037,1.03),1.09+.17*sin(35*a)))
    g.tube(rim,SORE,8,2,.19)
    if g.level<2:
        for a in [-.98,-.85,-.689,-.54]:
            p=meridian(a,.96,1.04,1.032)
            vec=np.array([cos(a),sin(a),0])
            g.tube([(*(p+Z*1.57),.21),(*(p+vec*.75+Z*1.46),.23),
                    (*(p+vec*1.12-Z*.99),.23),(*(p+vec*.16-Z*1.26),.22)],STEEL,6,1)
        for i,a in enumerate([-.91,-.73,-.58]):
            p=meridian(a,.41,1.079,1.059)
            g.tube([(*p,.31),(*(p-Z*1.31+X*.26),.29),(*(p-Z*(2.28+i*.52)),.107)],BLOOD,6,2)

def belly(g):
    g.lump((-7.17,0,2.72),(17.94,18.88,12.22),JADE,22,12,.056,ry(-6))
    g.lump((-11.37,0,-1.81),(12.43,17.66,8.11),BELLY,16,9,.084)
    for s in [-1,1]:
        g.lump((-13.3,13.23*s,.32),(11.36,8.26,9.16),JADE,16,9,.063,ry(12))
        g.lump((-15.29,17.99*s,.53),(8.26,5.12,7.24),SCAB,15,8,.159,ry(20))
        for j in range(4):
            x=-20.4+j*3.36
            yc=(20.39+2.22*sin(j*1.03))*s
            # Cutaway window. Cables and tissue pass alternately above and under the ribs.
            g.tube([(x-2.11,yc*.84,6.81-j*.29,1.38),(x-1.19,yc,3.24,1.91),
                    (x+.06,yc+.31*s,-1.48,1.67),(x+1.65,yc*.96,-5.74,1.34)],
                    GUM if j==1 else MUSCLE,8,2,.21,phase=j)
            if j<3:
                g.tube([(x+1.13,yc*.81,8.16,1.),(x+1.81,yc+.73*s,4.26,.86),
                        (x+2.39,yc+1.07*s,-1.24,.74),(x+4.,yc,-6.16,.65)],STEEL,7,2)
        g.tube([(-21.3,15.26*s,2.4,1.11),(-18.57,20.6*s,6.11,1.48),
                (-11.01,22.18*s,6.66,1.36),(-5.92,20.84*s,4.51,1.63)],SORE,9,3,.23)
        g.tube([(-21.61,17.73*s,1.33,.76),(-21.39,25.14*s,-3.19,.78),
                (-16.13,26.44*s,-3.98,.84),(-11.51,21.42*s,.86,.69)],CORD,8,3)
        if g.level<2:
            g.tube([(-18.61,22.71*s,4.17,.84),(-14.91,24.46*s,2.14,.98),
                    (-12.07,23.24*s,-.69,.89),(-8.63,22.03*s,-3.52,.96)],BLOOD,7,3,.24)
    # Vertebral pump. The rear view should explain what powers the tracks.
    g.box((-22.28,0,1.68),(6.39,15.61,14.23),IRON,b=.37)
    g.box((-25.22,0,3.54),(2.84,13.63,8.51),PAINT,b=.36)
    g.plate((-26.74,0,3.6),11.77,7.76,VENTS,rz(180)@FWD)
    for s in [-1,1]:
        g.tube([(-23.57,5.42*s,-4.,1.26),(-28.32,7.25*s,-.81,1.18),
                (-27.19,11.64*s,6.22,1.16),(-19.39,13.26*s,8.26,1.17),
                (-14.27,10.37*s,7.61,1.36)],WIRE,10,3)
        g.tube([(-22.19,12.4*s,-4.71,1.97),(-23.4,13.41*s,.57,1.77),
                (-20.7,14.18*s,6.13,1.84),(-16.01,11.52*s,9.18,1.56)],MUSCLE,9,3,.19)
        g.drum((-23.62,4.39*s,8.71),2.18,6.51,PLATE,n=11)
        g.trim((-23.62,4.39*s,12.47),2.48,.69,1.32,STEEL,n=12)
        g.drum((-23.62,4.39*s,12.08),1.73,.36,BLACK,n=12)

def forelimb(g,s):
    R=rz(s*90)@FWD
    g.tube([(-3.4,14.35*s,3.16,4.31),(-5.34,19.64*s,1.24,4.52),
            (-4.77,24.19*s,-2.08,4.29),(.94,25.12*s,-1.81,3.94),
            (6.73,23.13*s,-2.24,3.39),(11.96,21.7*s,-3.18,2.56),
            (14.59,21.29*s,-4.53,1.95)],JADE if s>0 else MUSCLE,13,3,.064,flat=.91)
    g.lump((14.69,21.43*s,-4.43),(4.37,4.41,2.27),JADE,12,6,.06)
    g.tube([(-2.44,22.26*s,-3.92,1.75),(4.,21.31*s,-4.57,1.63),
            (9.21,20.24*s,-4.54,1.53),(15.18,21.37*s,-5.33,1.26)],BELLY,8,2,.08)
    # The near arm has an external fixator. The opposite forearm retains its green skin.
    if s<0:
        g.drum((-3.47,26.4*s,-2.09),4.28,4.11,IRON,R,12)
        g.drum((-3.47,28.71*s,-2.09),3.47,1.21,PAINT,R,12)
        g.drum((-3.47,29.39*s,-2.09),1.87,.72,STEEL,R,6)
        g.drum((9.58,22.36*s,-2.87),3.65,2.96,PLATE,ry(9)@rz(17*s)@FWD,12)
        g.strut((-2.76,28.52*s,-.64),(5.73,26.05*s,-.51),1.31,IRON)
        g.strut((5.32,26.21*s,-.51),(10.71,24.96*s,-1.36),.93,STEEL)
        g.strut((.39,28.31*s,-4.36),(10.59,24.9*s,-4.98),.69,BRASS)
        g.tube([(-1.62,25.92*s,.51,.65),(4.61,27.06*s,2.88,.64),
                (10.04,25.91*s,1.38,.63),(10.52,23.54*s,-1.36,.67)],WIRE,7,3)
    else:
        g.drum((8.79,22.5*s,-2.89),3.92,2.7,LEATHER,ry(7)@rz(-14)@FWD,13)
        g.box((9.09,25.9*s,-2.52),(3.06,1.64,3.63),IRON,rz(-16))
        g.drum((9.61,26.8*s,-2.49),1.14,.61,BRASS,R,6)
    for j,(y,x,z) in enumerate([(15.,20.71,-5.71),(18.54,24.32,-6.97),
                                 (22.61,25.41,-7.19),(26.71,22.82,-6.33)]):
        dy=y-21.
        g.tube([(14.,s*(21.48+dy*.36),-4.46,1.31),
                (16.87,s*(21.26+dy*.57),-4.75,1.22),
                (19.04,s*(y-dy*.19),-5.36,.97),(x-1.21,s*y,z+.74,.86),(x,s*y,z,.82)],
               JADE,8,2,.046,flat=.89)
        g.lump((x,y*s,z),(1.77,1.54,.88),WEB,10,5,.025,ry(14))
        if g.level<2:
            g.lump((x+.22,y*s,z-.29),(1.57,1.55,.63),PADS,9,4,.04,ry(14))

def scar(g):
    # The missing cheek opens onto a nest of muscle and a riveted feeding port.
    # Everything below the split travels with the mandible.
    g.lump((20.08,-9.89,-.68),(1.59,6.24,3.58),SCAB,14,7,.134,rz(-32))
    g.tube([(16.97,-14.2,2.34,1.19),(19.62,-12.04,2.56,1.04),
            (22.39,-8.53,2.,1.18),(23.91,-5.11,1.43,.91)],GUM,8,2,.22)
    for j in range(4):
        x=18.39+1.69*j
        y=-13.51+2.2*j
        g.tube([(x,y,2.51,1.19),(x+.47,y-.46,.34,1.27),
                (x-.82,y-.84,-1.61,1.19),(x-2.62,y-1.17,-3.91,.81)],MUSCLE,8,2,.27,phase=j)
    implant(g,[20.77,-10.93,-.49],[.91,-.45,-.18],1.92)
    g.tube([(22.54,-12.16,-.71,1.),(25.71,-13.53,-1.82,1.03),
            (26.41,-10.86,-4.47,1.21),(24.82,-6.91,-5.26,.98),
            (20.73,-4.91,-4.37,.91)],CORD,9,3,.05)
    g.tube([(16.21,-13.41,2.24,.81),(18.14,-15.67,-1.42,.74),
            (21.49,-14.17,-4.72,.81),(21.78,-10.19,-5.68,.61),
            (19.24,-7.2,-6.53,.7)],BLOOD,8,3,.14)
    g.tube([(23.77,-5.61,1.48,.72),(23.11,-6.36,-1.43,.76),
            (21.38,-6.16,-3.78,.53),(20.66,-7.29,-5.36,.71)],GUM,8,2,.22)
    if g.level<2:
        for j in range(3):
            x=23.51-.65*j
            g.tube([(x,-6.01,1.1-1.14*j,.211),(x+.94,-4.81,.84-1.14*j,.217),
                    (x+1.23,-3.41,.82-1.14*j,.22),(x+.43,-3.25,.81-1.14*j,.19)],STEEL,6,1)
        for y,z,sz in [(-12.06,1.74,3.2),(-6.73,1.43,4.13),(-4.33,1.72,3.14)]:
            x=24.5-y*y*.038
            g.tube([(x,y,z,.4),(x+.1,y,z-1.33,.36),(x-.34,y,z-sz,.12)],BLOOD,7,2,.14)
    # Ribbed soft palate, visible only at full gape.
    g.lump((8.61,0,4.43),(8.23,15.16,3.42),SCAB,15,8,.13)
    g.lump((14.66,0,4.39),(3.42,6.19,2.84),CAVITY,12,6,.08)
    for s in [-1,1]:
        g.tube([(13.48,s*11.76,4.41,1.47),(15.71,s*9.37,5.7,1.33),
                (16.62,s*6.89,5.54,.91),(15.55,s*2.97,6.46,.92)],GUM,8,2,.17)
