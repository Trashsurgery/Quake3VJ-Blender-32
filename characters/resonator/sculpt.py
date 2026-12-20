"""No. 08, a walking public-address cabinet. X forward, Y left, Z up."""
from math import pi, sin, cos
import numpy as np
from geometry import (Geometry, I, FWD, X, Y, Z, rx, ry, rz, STEEL, PAINT, IRON, PLATE,
                      RUBBER, BRASS, GRILL, LAMP, RIVET, VENTS, SERIAL, METER, BLACK,
                      CONE, NUMBER, STAMP)

def bolts(g,c,R,r,n,size):
    if g.level: return
    for i in range(n):
        t=2*pi*(i+.5)/n
        g.drum(np.array(c)+R@[r*cos(t),r*sin(t),0],size,size,PLATE,R,6)

def driver(g,c,R,r,spider,side=False):
    """Cast basket and guard rails fixed to the cabinet. Paper cone moves inside."""
    n=32 if side else 48
    def ring(z,rad,width,h,t):
        g.trim(c+R[:,2]*z*r,rad*r,width*r,h*r,t,R,n)
    def shell(rows,t):
        g.spin(c,[(z*r,rad*r) for z,rad in rows],t,R,n,False)
    shell([(-.39,.94),(-.21,1),(-.02,1),(.015,.96),(.015,.80),(-.31,.76)],IRON)
    ring(.025,.97,.13,.066,PLATE if side else STEEL)
    ring(.043,.833,.036,.085,BRASS)
    bolts(g,c+R[:,2]*.04*r,R,r*.906,8 if side else 12,.05*r)
    shell([(-.12,.815),(-.01,.775),(.018,.75),(.022,.733),(.013,.708),(-.021,.683),(-.1,.658),(-.335,.658)],RUBBER)
    if not side:
        # A pair of physical guards. Leave the centre open to see the piston.
        for s in (-1,1):
            g.box(c+R@[s*r*.54,0,.48],(.5,10.03,.53),IRON,R,b=.32)
            for k in (-1,1):
                g.box(c+R@[s*r*.54,k*4.57,.24],(.88,1.34,.74),PLATE,R)
    g.bone=spider
    shell([(-.347,.654),(-.137,.654),(-.133,.645),(-.149,.60),(-.192,.52),(-.251,.43),(-.31,.32),(-.34,.10)],GRILL if side else CONE)
    ring(-.236,.392,.046,.095,IRON)
    g.spin(c,[(-.334*r,.36*r),(-.17*r,.31*r),(-.112*r,.16*r)],BLACK,R,n)
    if not side:
        ring(-.115,.181,.038,.043,BRASS)
        g.drum(c-.114*r*R[:,2],r*.134,.046*r,IRON,R,10)

def head(g):
    # Welded box casting with a wide rolled lid and paired hooded inspection lamps.
    g.bone='helmet'
    g.hull((0,0,0),[(.12,2.73,3.26),(1.22,3.38,4.1),(7.72,3.68,4.3),(8.36,3.31,4.)],PLATE,.23)
    g.box((.05,0,7.78),(8.53,9.41,.8),IRON,b=.26)
    g.hull((0,0,0),[(8.07,4.23,4.59),(8.6,4.15,4.42),(9.04,3.09,3.56,-.39)],PAINT,.26)
    g.box((3.54,0,5.34),(1.56,8.11,4.26),IRON,b=.21,front=GRILL)
    g.box((4.12,0,7.39),(2.92,8.83,.67),STEEL,ry(6),b=.16)
    g.box((3.49,0,2.23),(2.75,6.75,3.17),PLATE,b=.31,front=VENTS)
    g.box((4.62,0,2.28),(.62,5.04,2.73),IRON,front=GRILL)
    if g.level<2:
        for i in range(-2,3):
            g.box((5.08,.93*i,2.24),(.4,.4,2.69),STEEL,ry(8))
    g.box((4.15,0,.86),(2.44,6.56,.59),PAINT)
    for s in (-1,1):
        out=rx(-90*s)
        g.drum((4.19,2.09*s,5.38),1.75,1.16,BLACK,FWD,32)
        g.trim((5.03,2.09*s,5.38),1.59,.34,.63,PLATE,FWD,32)
        g.trim((5.09,2.09*s,5.38),1.22,.23,.4,BRASS,FWD,32)
        g.drum((4.855,2.09*s,5.38),1.01,.26,LAMP,FWD,32)
        g.drum((-.52,4.28*s,4.34),2.54,1.34,IRON,out,12)
        g.drum((-.52,4.97*s,4.34),2.06,.41,STEEL,out,12)
        g.drum((-.52,5.29*s,4.34),.9,.35,IRON,out,6)
        if g.level==0:
            g.box((4.45,s*3.21,2.12),(1.13,.74,2.95),IRON,ry(12))
            g.drum((5.12,s*3.16,2.23),.31,.38,BRASS,FWD,6)
            g.box((-2.67,3.63*s,6.12),(1.28,1.83,3.04),IRON)
    g.box((-3.4,0,4.46),(1.23,5.77,4.74),PAINT,rz(180),front=VENTS)
    if g.level<2:
        g.box((-1.6,0,10.03),(.59,4.48,.53),IRON)
        for s in (-1,1):
            g.box((-1.6,s*1.97,9.42),(.59,.59,1.43),IRON)
            g.drum((4.38,s*3.55,7.39),.24,.23,BRASS,FWD,6)

def torso(g):
    g.bone='enclosure'
    g.drum((0,0,1.49),4.37,4.45,IRON,I,12)
    for z in (.43,1.79,3.31):
        g.drum((0,0,z),4.65,.54,PLATE,I,12)
    g.hull((0,0,0),[(2.44,4.24,5.3),(4.19,5.01,7.56),(14.9,5.16,8.33),(16.21,4.74,7.5)],PAINT,.25)
    g.box((3.81,0,9.56),(2.99,14.48,13.55),PLATE,front=RIVET,b=.1)
    g.box((.13,0,16.02),(11.6,16.96,1.37),STEEL,b=.26)
    g.box((2.15,0,3.28),(6.73,13.93,.98),IRON)
    g.drum((0,0,17.03),3.24,2.22,BLACK,I,12)
    g.drum((0,0,17.19),3.72,.5,BRASS,I,14)
    # Rear amplifier chassis, cast handles, two exhaust risers and braided power leads.
    g.box((-5.72,0,10.2),(4.91,12.54,13.72),PLATE,rz(180),front=RIVET)
    g.box((-8.07,0,11.82),(1.06,9.36,7.86),IRON,rz(180),front=VENTS)
    g.box((-8.24,0,6.42),(.71,7.45,2.6),IRON,rz(180),front=SERIAL)
    for s in (-1,1):
        g.box((5.32,s*6.42,9.35),(.88,1.75,11.9),IRON,front=RIVET)
        g.drum((-5.89,s*6.4,13.2),1.45,13.43,IRON,I,10)
        g.drum((-5.89,s*6.4,18.74),1.71,1.14,PLATE,I,10)
        g.drum((-5.89,s*6.4,20.04),1.02,.45,BLACK,I,10)
        if g.level<2:
            for z in (5.28,9.62,14.06):
                g.drum((5.89,s*6.52,z),.37,.51,STEEL,FWD,6)
            g.strut((-4.91,s*6.22,5.37),(-4.62,s*6.43,1.34),.78,BLACK)
            g.strut((-4.62,s*6.43,1.34),(1.62,s*5.02,.07),.78,BLACK)
            g.strut((1.62,s*5.02,.07),(2.71,s*5.44,4.83),.76,IRON)
            for z in (6.62,14.4):
                g.box((-8.63,s*5.21,z),(1.57,.59,.61),IRON)
            g.box((-9.19,s*5.21,10.51),(.59,.59,8.34),IRON)
    driver(g,np.array([7.29,0,9.8]),FWD,6.06,'woofer')
    for s,label in [(-1,'right'),(1,'left')]:
        g.bone='pod'+label
        R=rz(23*s)
        g.box((0,0,0),(9.83,10.59,10.84),PAINT,R,b=.19,front=RIVET)
        g.box((0,0,5.32),(10.63,11.33,1.09),PLATE,R)
        g.box((0,0,-5.09),(10.18,10.95,1.02),IRON,R)
        g.box(R@[0,5.19*s,.12],(.81,7.58,7.87),PAINT,R@rz(s*90),front=NUMBER if s<0 else VENTS)
        g.box(R@[-4.99,0,.12],(.97,8.11,8.4),IRON,R@rz(180),front=VENTS if s<0 else NUMBER)
        if g.level<2:
            # Fixed protective grille over each side speaker.
            for i in (-1,0,1):
                length=8.71-abs(i)*1.27
                g.box(R@[6.53,0,2.01*i],(.51,length,.55),PLATE,R)
                for sign in (-1,1):
                    y=sign*(length/2-.16)
                    g.box(R@[6.25,y,2.01*i],(.62,.55,.69),IRON,R,b=.2)
                    g.drum(R@[6.795,y,2.01*i],.147,.115,BRASS,R@FWD,8)
            for j in (-1,1):
                g.box(R@[3.41*j,0,6.13],(1.3,6.89,.61),IRON,R)
            if g.level==0:
                for j in (-1,1):
                    g.drum(R@[5.02,3.99*j,4.14],.39,.48,STEEL,R@FWD,6)
        driver(g,R@[6.04,0,0],R@FWD,4.54,'speaker'+label,True)
        arm(g,s,label)

def arm(g,s,label):
    side=rx(-s*90)
    g.bone='bicep'+label
    g.drum((0,0,-1.78),1.82,3.74,IRON,I,18)
    g.drum((0,0,0),2.45,4.44,PLATE,side,24)
    g.drum((0,s*2.23,0),1.36,.48,IRON,side,20)
    g.drum((0,s*2.55,0),.84,.41,BRASS,side,6)
    g.drum((0,0,-6.09),2.32,6.34,IRON,I,10)
    g.drum((0,0,-6.44),2.88,1.59,PLATE,I,10)
    g.drum((0,0,-9.4),2.61,5.73,IRON,side,10)
    if g.level<2:
        g.drum((0,s*2.94,-9.4),1.78,.49,PLATE,side,10)
        g.drum((0,s*3.32,-9.4),1.1,.44,BRASS,side,6)
        g.strut((-2.51,.96*s,-3),(-2.51,1.15*s,-8.35),.65,STEEL)
    g.bone='bracer'+label
    g.drum((0,0,-4.29),2.07,8.75,BLACK,I,10)
    g.box((0,0,-4.37),(6.15,6.47,5.96),PAINT,b=.28,front=RIVET)
    g.box((0,s*3.15,-4.36),(.75,5.12,4.86),PLATE,rz(s*90),front=VENTS if s>0 else NUMBER)
    g.box((0,0,-6.9),(6.38,6.65,1.06),IRON,b=.25)
    g.box((0,0,-1.94),(6.33,6.64,.8),PLATE,b=.25)
    if g.level<2:
        g.box((3.15,0,-4.42),(.75,4.44,3.89),PLATE,front=METER if s==1 else VENTS)
        g.strut((-3.17,0,-2.13),(-3.17,0,-6.76),.52,BRASS)
    g.bone='hand'+label
    g.box((0,0,-.26),(4.43,4.45,4.96),IRON,b=.27)
    g.box((0,s*2.12,-.05),(3.77,1.27,4.06),PLATE)
    if g.level<2:
        for i in range(3):
            g.box((1.98,-.29*s,1.24-1.55*i),(1.99,3.83,1.31),PLATE,b=.29)
        g.box((.22,-2.26*s,.54),(3.56,1.64,1.78),IRON,ry(13))
    else:
        g.box((2.01,-.29*s,0),(1.99,3.83,4.45),PLATE)

def lower(g):
    g.bone='waist'
    g.hull((0,0,0),[(-2.45,3.32,4.11),(.12,4.55,6.36),(3.65,4.45,6.28)],IRON,.29)
    g.box((0,0,2.5),(9.44,13.13,3.36),PLATE)
    g.box((4.77,0,2.14),(1.36,7.09,3.95),IRON,front=METER)
    g.box((3.72,0,-.73),(2.41,5.24,2.16),PAINT,front=RIVET)
    for s,label in [(-1,'right'),(1,'left')]:
        g.bone='waist'
        side=rx(-90*s)
        g.box((0,s*6.44,.92),(7.85,3.04,5.82),PAINT,b=.34,front=RIVET)
        g.drum((0,s*7.91,1.13),2.25,1.17,IRON,side,10)
        g.drum((0,s*8.52,1.13),1.38,.86,PLATE,side,6)
        g.box((-4.19,3.19*s,.7),(2.46,4.93,4.15),PAINT,rz(180),front=VENTS)
        g.bone='thigh'+label
        g.drum((0,0,-6.12),2.45,11.38,IRON,I,10)
        g.box((0,0,-6.15),(6.39,5.82,6.62),PLATE,b=.24,front=RIVET)
        g.drum((0,0,-12.8),2.89,6.18,BLACK,side,12)
        if g.level<2:
            for x in (-1.42,1.42):
                g.drum((x,s*2.91,-6.04),.65,8.7,STEEL,I,8)
                g.drum((x,s*2.91,-7.61),.86,3.33,IRON,I,8)
            g.drum((0,3.25*s,-12.8),2.35,.85,PLATE,side,10)
            g.drum((0,3.91*s,-12.8),1.2,.72,BRASS,side,6)
        g.bone='shin'+label
        g.drum((0,0,-7.32),2.85,12.25,IRON,I,10)
        g.box((0,0,-7.14),(7.36,7.03,8.31),PAINT,b=.24,front=RIVET)
        g.box((3.57,0,-7.04),(.79,5.12,6.51),PAINT,front=NUMBER if s<0 else VENTS)
        g.box((2.83,0,-.51),(3.46,6.52,5.25),PLATE,b=.29,front=RIVET)
        g.box((0,0,-11.15),(7.67,7.56,1.38),IRON,b=.29)
        if g.level<2:
            g.box((-3.63,0,-6.74),(1.39,5.36,6.72),IRON,rz(180),front=VENTS)
            g.box((-.21,3.52*s,-7.14),(.94,5.32,5.9),PLATE,rz(s*90),front=STAMP)
            g.drum((4.69,0,-.51),1.26,.51,IRON,FWD,6)
        g.bone='boot'+label
        g.box((1.72,0,-3.06),(12.52,7.93,1.58),RUBBER,b=.24)
        g.hull((0,0,0),[(-2.46,5.94,3.78,1.57),(.42,5.94,3.68,1.52),(2.5,3.62,3.54,-.45)],PLATE,.19)
        g.box((5.73,0,-.94),(4.58,7.74,3.04),IRON,b=.29,front=RIVET)
        if g.level<2:
            for j in range(3):
                g.box((2.31+1.14*j,0,2.29-.58*j),(.86,6.55,.97),STEEL,ry(25))
            g.box((-4.15,0,-.71),(1.48,6.94,2.81),IRON)
            g.box((1.56,3.86*s,-2.09),(1.24,8.59,1.12),PLATE,rz(s*90))

def model(level):
    parts={}
    for part,fn in [('lower',lower),('upper',torso),('head',head)]:
        g=Geometry(level)
        fn(g)
        parts[part]=list(g.chunks())
    return parts
