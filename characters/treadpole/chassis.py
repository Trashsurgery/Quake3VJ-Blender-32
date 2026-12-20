"""Twin chain drives. Geometry for each shoe is local to its moving pin."""
from math import pi,sin,cos
import numpy as np
from geometry import (X,Y,Z,I,rz,ry,FWD,texture,IRON,STEEL,BLACK,RUBBER,PAINT,PLATE,LAMP,BRASS,
                      VENTS,SERIAL,NUMBER,GRILL,RIVET,RUST,GRATE)

COUNT=24
PITCH=5.
RADIUS=20/pi
AXLE_Z=-16.48
TRACK_Y=21.25
PERIMETER=PITCH*COUNT
SIDES=((-1,'right'),(1,'left'))
JOINTS=['keel']+[name+str(k) for s,side in SIDES
                 for name,n in [('pin'+side,COUNT),('hub'+side,4)] for k in range(n)]

def rail(distance):
    d=distance%PERIMETER
    if d<40:
        return -20+d, AXLE_Z+RADIUS,0.
    if d<60:
        a=(d-40)/RADIUS
        return 20+RADIUS*sin(a),AXLE_Z+RADIUS*cos(a),a*180/pi
    if d<100:
        return 80-d,AXLE_Z-RADIUS,180.
    a=pi+(d-100)/RADIUS
    return -20+RADIUS*sin(a),AXLE_Z+RADIUS*cos(a),a*180/pi

def mark(g,key):
    # Store the index after the UVs. Both exporters use the same rigid binding.
    n=JOINTS.index(key)
    for p,ns,uv,t in g.parts.pop('piece'):
        g.parts['drive'].append((p,ns,np.c_[uv,np.full(len(p),n)],t))

def shoe(g,s):
    c=np.array([0.,TRACK_Y*s,0.])
    # Split flats on the cleat, a central traction bar, and a hinge pin on the rim.
    def block(hx,hy,lo,hi,tile):
        corner=np.array([[1,1,0],[-1,1,0],[-1,-1,0],[1,-1,0]])*[hx,hy,0]+c
        for h,z in [(lo,-1),(hi,1)]:
            g.polygon((corner+Z*h)[::z],tile)
        if g.level==2:
            p=np.vstack([corner+Z*lo,corner+Z*hi])
            g.emit(p,[(j,(j+1)%4,(j+1)%4+4) for j in range(4)]+[(j,(j+1)%4+4,4+j) for j in range(4)],
                   texture(tile,[(.25,.25),(.75,.25),(.75,.75),(.25,.75),(0,0),(1,0),(1,1),(0,1)]))
        else:
            for i in range(4):
                a,b=corner[i],corner[(i+1)%4]
                g.polygon([a+Z*lo,b+Z*lo,b+Z*hi,a+Z*hi],tile)
    block(2.19,5.89,-.64, .72,IRON)
    block(.51,5.71,.66,7.52-RADIUS,STEEL if g.level<2 else PLATE)
    if g.level<2:
        g.drum(c+s*Y*6.03,.79,.69,PLATE,rz(90*s)@FWD,7)
        g.polygon([c+[-2.01,-4.8,.75],c+[-.73,-4.8,.75],c+[-.73,4.8,.75],c+[-2.01,4.8,.75]],RUBBER)

def axle(g,s,j):
    c=Y*s*TRACK_Y
    R=rz(90*s)@FWD
    def at(d):return c+s*d*Y
    g.drum(c,5.77,10.69,BLACK,R,16)
    g.spin(at(5.22),[(0,5.29),(.55,5.17),(.89,4.83),(.82,4.13),(.33,3.88)],PAINT,R,16,False)
    g.drum(at(5.51),4.19,.25,IRON,R,16)
    if g.level<2:
        for k in range(3):
            g.box(at(5.84),(8.49,.71,1.21),PLATE,ry(60*k),b=.3)
    g.drum(at(6.13),2.26,1.22,STEEL,R,10)
    g.drum(at(6.86),1.34,.64,IRON if j in (1,2) else BRASS,R,6)
    if g.level==0:
        for k in range(6):
            g.drum(at(6.14)+R@rz(60*k)@[4.56,0,0],.38,.38,STEEL,R,6)

def undercarriage(g):
    g.bone='keel'
    g.hull((-1,0,-13.84),[(-6.62,17.71,13.),(-3.88,22.33,16.23),
           (3.3,24.36,17.),(6.1,21.42,17.)],IRON,.38,front=GRILL)
    g.box((-.22,0,-8.69),(46.24,39.51,3.39),PAINT,b=.22)
    g.box((22.24,0,-13.43),(3.61,19.73,7.36),PLATE,b=.22,front=VENTS)
    g.box((24.18,0,-13.14),(.65,8.12,6.41),IRON,front=NUMBER)
    g.box((-24.29,0,-13.84),(2.31,25.31,7.04),IRON,b=.22)
    g.plate((-25.48,0,-13.82),14.22,6.12,SERIAL,rz(180)@FWD)
    for s,side in SIDES:
        g.bone='keel'
        g.box((-.31,21.2*s,-8.11),(44.47,12.7,1.53),PAINT,b=.41)
        g.box((-2.46,27.31*s,-8.34),(39.22,1.54,1.87),PLATE)
        g.box((-9.76,27.48*s,-8.99),(12.53,1.68,4.57),IRON,b=.31)
        g.plate((-9.76,28.4*s,-8.97),11.98,4.17,VENTS,rz(90*s)@FWD)
        # Caged amber marker lamp and a tow shackle in the front glacis.
        g.box((22.74,s*11.31,-12.37),(4.31,6.03,6.19),PAINT)
        g.drum((24.9,11.33*s,-12.08),2.81,1.32,BLACK,FWD,12)
        g.drum((25.68,11.33*s,-12.08),2.21,.53,LAMP,FWD,16)
        g.trim((26.33,11.33*s,-12.08),2.59,.53,.94,STEEL,FWD,16)
        if g.level<2:
            for d in [-.81,.81]:
                g.strut((26.51,11.33*s+d,-14.38),(26.51,11.33*s+d,-9.82),.19,IRON,6)
            g.tube([(21.84,s*5.51,-16.42,.54),(24.05,s*5.53,-17.38,.55),
                    (24.59,s*8.36,-17.56,.55),(21.39,s*8.61,-16.31,.54)],STEEL,7,2)
        g.drum((-24.97,10*s,-13.77),2.57,2.61,PLATE,rz(180)@FWD,12)
        g.drum((-26.33,10*s,-13.77),1.68,.61,GRILL,rz(180)@FWD,12)
        g.bone='piece'
        for i in range(COUNT):
            shoe(g,s)
            mark(g,'pin'+side+str(i))
        for i in range(4):
            axle(g,s,i)
            mark(g,'hub'+side+str(i))
