"""Open tanker's bucket seat, seated frog pilot, push-pull sticks and harness."""
import numpy as np
from geometry import (X,Y,Z,I,FWD,rx,ry,rz,Geometry,JADE,PILOT,BELLY,BIB,WEB,PADS,SKIN,IRON,
                      PLATE,PAINT,BLACK,RUBBER,WIRE,CORD,BRASS,LEATHER,RIVET,METER,
                      NUMBER,STEEL,VENTS,LAMP,GRILL)
from pilot import skull as pilot_skull
from anatomy import scar,skull,jaw,belly,forelimb,surgery
from chassis import undercarriage,SIDES

def cockpit(g):
    # Wide collar, with a low forward sill and a worn leather back rest.
    g.bone='saddle'
    g.drum((-6.33,0,13.36),10.78,4.27,IRON,n=22)
    g.trim((-6.33,0,15.81),11.21,1.09,1.22,STEEL,n=24)
    g.drum((-6.33,0,15.85),9.21,1.24,BLACK,n=18)
    g.box((-7.86,0,16.81),(12.83,14.7,1.84),LEATHER,b=.36)
    g.hull((-13.61,0,21.44),[(-5.14,1.86,7.41),(4.65,1.62,7.81,-1.37),
                            (7.31,1.48,6.13,-1.88)],PLATE,.37)
    g.box((-13.56,0,23.41),(2.17,12.65,10.79),LEATHER,ry(-9),.45)
    g.plate((-16.74,0,22.63),10.44,9.93,NUMBER,ry(-9)@rz(180)@FWD)
    g.box((3.11,0,17.32),(2.01,7.24,3.15),IRON,b=.39,front=RIVET)
    for s in [-1,1]:
        g.box((-6.96,s*8.48,18.09),(11.91,2.26,4.6),PAINT,b=.44)
        g.box((-8.58,s*8.68,20.52),(8.51,2.51,1.06),RUBBER)
        g.plate((-6.96,9.66*s,18.23),10.76,4.15,VENTS,rz(90*s)@FWD)
        g.tube([(-13.21,s*8.13,16.17,.62),(-15.91,s*8.11,24.67,.62),
                (-15.68,s*6.01,29.62,.62),(-15.68,0.,29.62,.62)],STEEL,8,1)
        g.tube([(-10.72,8.41*s,14.84,.86),(-14.91,13.24*s,14.52,.82),
                (-17.18,17.14*s,11.31,.81),(-12.25,18.61*s,8.21,.79)],WIRE,8,3)
        g.drum((1.58,6.33*s,16.65),1.79,1.87,PLATE,n=10)
        g.lump((1.58,6.33*s,17.65),(1.74,1.64,1.16),RUBBER,9,5,.03)
        if g.level<2:
            for j in (0,1):
                g.drum((4.26,1.66*s,16.81+j*1.21),.46,.47,LAMP if j else BRASS,FWD,8)
    # Radio aerial behind the co-driver side of the seat.
    g.drum((-14.41,8.21,24.21),1.28,4.32,IRON,n=9)
    g.strut((-14.41,8.21,26.),(-16.51,9.28,35.81),.196,STEEL,6)
    g.lump((-16.51,9.28,35.81),(.42,.42,.66),LAMP,7,4,.01)
    g.lump((-6.61,0,21.41),(5.88,6.19,5.81),PILOT,15,8,.04,ry(-13))
    g.lump((-3.51,0,20.98),(4.62,5.38,4.43),BIB,14,7,.03)
    for s in [-1,1]:
        # Folded hind legs sit inside the cushion. Leather webbing crosses the chest.
        g.lump((-5.84,s*5.21,18.93),(4.24,2.71,2.68),PILOT,10,6,.043,ry(9))
        g.tube([(-6.02,s*4.48,24.91,.79),(-2.57,s*4.23,23.41,.81),
                (.47,s*2.76,21.24,.73),(.74,s*.51,19.91,.68)],LEATHER,7,2)
        g.tube([(-5.23,4.38*s,22.91,1.62),(-3.34,s*6.31,21.51,1.28),
                (-2.09,s*7.12,20.71,1.03)],PILOT,9,3,.04,elbow=1)
    g.box((1.42,0,20.17),(.74,2.38,1.89),BRASS,front=PLATE)

def control(g,s,side):
    g.bone='stick'+side
    g.strut((1.58,6.33*s,17.31),(2.03,6.33*s,21.82),.43,STEEL)
    g.drum((2.03,6.33*s,21.76),.86,3.47,BLACK,n=10)
    g.drum((2.03,6.33*s,23.48),.68,.46,CORD,n=10)
    g.tube([(-2.96,7.01*s,20.86,1.03),(-.81,7.51*s,20.63,1.14),
            (.74,7.21*s,21.83,.83),(1.74,7.11*s,22.01,.83)],PILOT,9,2,.053,elbow=-1)
    g.lump((1.67,7.11*s,22.06),(1.41,.91,1.18),PILOT,9,5,.037)
    for j in range(3):
        z=21.17+.79*j
        g.tube([(1.71,7.18*s,z,.38),(2.57,7.1*s,z+.14,.4),(2.95,6.41*s,z,.31),
                (2.76,5.93*s,z-.2,.37)],PILOT,6,2,.04)
        if g.level<2:g.lump((2.74,5.84*s,z-.2),(.47,.49,.42),WEB,7,4,.026)

def pilot(g):
    g.bone='pilot'
    # Keep the nose clear of the mic and place the ear wells under the cups.
    temp=Geometry(g.level)
    pilot_skull(temp)
    for p,n,uv,t in temp.parts['']:
        g.emit((p-[5.66,0,5.32])*.407,t,uv,n)
    for s in [-1,1]:
        R=rz(90*s)@FWD
        g.drum((-2.57,s*6.11,.49),2.47,1.76,LEATHER,R,14)
        g.drum((-2.57,s*7.16,.49),2.13,1.04,IRON,R,14)
        g.drum((-2.57,s*7.74,.49),1.74,.37,PAINT,R,12)
        g.drum((-2.57,s*8.,.49),.75,.44,BRASS,R,8)
    g.tube([(-2.57,-7.41,1.29,.39),(-2.61,-6.21,3.41,.36),(-2.82,-3.46,3.83,.39),
            (-2.84,0,3.92,.42),(-2.82,3.46,3.83,.39),(-2.61,6.21,3.41,.36),(-2.57,7.41,1.29,.39)],IRON,7,2)
    g.tube([(-2.57,-7.49,-.26,.16),(1.94,-7.44,-1.41,.17),(5.71,-6.11,-1.81,.17),
            (7.36,-3.86,-1.62,.17)],PLATE,6,3)
    g.lump((7.35,-3.53,-1.65),(.49,.94,.53),BLACK,10,6,.02)

def host(g):
    g.bone='hull'
    belly(g)
    for s in [-1,1]:forelimb(g,s)
    g.bone='brow'
    skull(g)
    surgery(g)
    g.bone='chin'
    jaw(g)
    scar(g)
    g.bone='sac'
    g.lump((12.47,0,-2.41),(10.32,13.8,6.44),BELLY,19,10,.054,ry(-3))

    cockpit(g)
    for s,side in SIDES:control(g,s,side)

def model(level):
    out={}
    for part,fn in [('lower',undercarriage),('upper',host),('head',pilot)]:
        g=Geometry(level)
        fn(g)
        out[part]=list(g.chunks())
    return out
