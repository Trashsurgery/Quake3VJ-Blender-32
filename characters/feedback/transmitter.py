"""Type 49 mobile transmitter. Parts are drawn in upper.md3 space, in game units."""
from math import cos,sin,pi
import numpy as np
from geometry import (I,X,Y,Z,FWD,rx,ry,rz,unit,SKIN,GUM,MUSCLE,MARROW,SCAB,
                      TOOTH,WIRE,CORD,PLUG,BLOOD,SALIVA,STEEL,PAINT,IRON,PLATE,RUBBER,
                      BRASS,GRILL,LAMP,RIVET,VENTS,SERIAL,METER,BLACK,CONE,NUMBER,STAMP)
from skull import crown

ORIGIN=np.array([0.,0.,5.48])
HORN_ROOT=np.array([-6.4,-14.2,19.6])
HORN_AXIS=rz(-28)@ry(-25)@FWD
BELL=HORN_ROOT+HORN_AXIS[:,2]*13.8
METER_PIN=np.array([7.12,17.98,12.44])
SOCKET=np.array([11.92,-16.71,10.14])

def receiver(g):
    g.bone='cabinet'
    g.hull((2,0,5.55),[(-12.38,8.43,11.75),(-11.39,9.36,13.19),
           (10.92,9.36,13.19),(12.14,8.42,12.61)],PAINT,.26,front=PLATE)
    g.box((2.21,0,17.48),(19.21,27.2,1.64),STEEL,b=.22)
    g.box((2,0,-6.23),(19.58,27.22,1.86),IRON,b=.23)
    g.box((10.49,0,5.46),(2.43,26.57,23.69),IRON,b=.39,front=GRILL,caps=False)
    for s in [-1,1]:
        g.box((10.86,12.75*s,5.36),(3.18,2.22,23.96),PLATE,b=.27)
        g.box((-.77,13.27*s,8.53),(12.71,1.04,15.82),RIVET)
        S=rz(s*90)@FWD
        g.plate((-.63,13.84*s,11.69),11.44,8.43,VENTS if s<0 else NUMBER,S)
        g.plate((-.51,13.89*s,4.06),11.65,6.49,SERIAL if s<0 else STAMP,S)
        if g.level<2:
            for z in [-5.29,16.03]:
                g.drum((12.63,s*12.56,z),.76,.63,STEEL,FWD,6)
            for x in [-6.56,6.1]:
                g.box((x,s*13.57,6.17),(1.45,1.21,20.81),IRON,b=.24)
                g.drum((x,s*14.26,14.87),.51,.48,STEEL,S,6)
    # The weapon socket rides a short slide on a bracket, below the horn.
    g.box((8.47,-14.55,10.14),(6.1,4.78,4.7),IRON,b=.31)
    g.box((9.76,-16.35,10.14),(4.08,3.57,3.14),STEEL,b=.26)
    g.drum(SOCKET-.49*X,1.49,.96,RUBBER,FWD,12)
    if g.level<2:
        g.trim(SOCKET,1.44,.26,.49,BRASS,FWD,12)
        for x in (6.92,9.89):
            g.drum((x,-17.08,10.17),.72,.74,BRASS,rz(-90)@FWD,6)
    # Rear cooling fins also serve as anchor points for the skin.
    g.box((-7.41,0,9.11),(3.28,21.5,13.17),IRON)
    g.plate((-9.13,-.3,9.27),18.8,11.44,VENTS,rz(180)@FWD)
    for y in np.linspace(-8.9,8.9,[5,4,3][g.level]):
        g.box((-9.18,y,10.52),(2.64,.77,11.34),PLATE,caps='tip')
    # Suspension, rolled flange, dark reveal and a fine brass witness line.
    g.spin(ORIGIN,[(11.42,12.26),(12.3,12.95),(14.47,12.96),(15.79,12.43),
           (15.97,11.47),(15.02,11.11),(11.5,11.11)],STEEL,FWD,36,False)
    g.trim((15.99,0,5.48),11.8,.29,.5,BRASS,FWD,36)
    g.spin(ORIGIN,[(11.53,11.33),(15.35,11.32),(16.,10.62),(15.79,9.73),
           (14.9,9.11),(12.,9.14)],RUBBER,FWD,36,False)
    if g.level<2:
        for i in range(12):
            a=2*pi*i/12
            g.drum(ORIGIN+[15.98,12.08*cos(a),12.08*sin(a)],.46,.65,IRON,FWD,6)
    # One narrow bent guard is all that remains on the uninfected edge.
    g.tube([(13.4,10.81,-6.96,.59),(17.31,11.54,-5.32,.66),(18.,11.13,4.88,.59),
            (17.8,11.67,11.58,.64),(14.12,10.94,18.03,.68)],IRON,7,1)
    for z in [-6.11,17.5]:
        g.box((13.2,10.8,z),(5.41,2.43,1.61),STEEL)
    # Recessed rolling surround. The paper suspension stays seated in the
    # basket as the throat telescopes forward through the centre.
    g.spin(ORIGIN,[(15.32,10.46),(15.48,9.31),(14.38,7.54),
           (13.45,5.14),(13.21,3.14),(12.95,1.3)],CONE,FWD,36,False)
    g.bone='diaphragm'
    g.spin(ORIGIN,[(7.84,3.03),(11.55,3.19),(12.73,3.71),(13.62,3.8)],
           MUSCLE,FWD,22,False,wrap=True)
    g.drum((13.12,0,5.48),3.34,1.06,BLACK,FWD,18)
    if g.level<2:
        g.trim((12.92,0,5.48),3.85,.4,.68,SCAB,FWD,22)
        g.trim((11.54,0,5.48),3.45,.28,.53,GUM,FWD,20)
    g.spin(ORIGIN,[(13.23,4.32),(13.94,4.01),(14.46,3.37),(14.38,2.91),
           (13.82,2.53),(13.59,1.97)],SCAB,FWD,22,False)
    g.lump((13.49,0,5.48),(.45,2.53,2.49),BLACK,14,6,.14)
    if g.level<2:
        for i in range(2):
            groove=[]
            for a in np.linspace(i*pi+.13,(i+1)*pi-.13,10):
                groove.append((14.42,3.14*cos(a),5.48+3.29*sin(a),.57+.18*sin(a*5)))
            g.tube(groove,MUSCLE,7,2,.27,caps=True)
    # Irregular inner bite survives at distance, even on compact L1.
    rng=np.random.default_rng(821)
    for j in [0,1,2,3,5,6,7,8,10,11]:
        a=j*pi/6+.21
        d=Y*cos(a)+Z*sin(a)
        g.bone='bite'+('east','top','west','bottom')[((j+1)//3)%4]
        w=.59+.08*sin(2.3*j)
        root=ORIGIN+X*14.13+d*3.21
        if not g.level:
            g.lump(root+.27*X,(.69,.72,.72),GUM,7,4,.23,phase=j)
        crown(g,rng,root,-d+X*(.83+.29*cos(j)),X,w,1.7+1.22*rng.random(),j,j%4==2,j%3==0)
    dentition(g)

def dentition(g):
    rng=np.random.default_rng(1949)
    # Two independent lip rails, one bolted to the cabinet and one hinged.
    # Shoulders of the broken rail. Each cheek overlaps the sliding lower
    # pad even at maximum gape, backed by rolled rubber and a pivot boss.
    for s in (-1,1):
        g.bone='cabinet'
        c=ORIGIN+np.array([16.35,s*11.52,.03])
        g.tube([(15.74,10.02*s,7.1,1.28),(16.08,10.36*s,5.21,1.63),
                (16.14,10.1*s,3.72,1.49),(16.52,10.09*s,1.06,1.09),
                (16.62,9.51*s,-.55,.69)],SCAB,9,2,.18)
        g.drum(c,1.65,2.41,IRON,FWD,14)
        g.trim(c+1.38*X,1.47,.39,.57,BRASS,FWD,14)
        g.drum(c+1.38*X,.85,.6,STEEL,FWD,6)
        g.bone='mandible'
        g.tube([(16.45,s*9.34,3.19,1.2),(16.37,10.04*s,5.31,1.37),
                (16.17,s*10.73,6.91,1.18),(15.42,10.96*s,8.67,.68)],GUM,8,2,.11,caps='tip')
    for side in [-1,1]:
        g.bone='mandible' if side<0 else 'cabinet'
        rad=10.24
        root=[]
        for a in np.linspace(.03,pi-.02,15):
            r=rad+.34*sin(5*a+side)
            root.append((16.22+.23*sin(6*a),r*cos(a),5.48+side*r*sin(a),1.54+.28*sin(7*a+side)))
        g.tube(root,GUM,10,2,.19,caps=True)
        if not g.level:
            g.tube([(x+.92,y*1.084,5.48+(z-5.48)*1.084,r*.26) for x,y,z,r in root],MUSCLE,6,2,.2)
        for i in range(15):
            if (side,i) in [(-1,9),(1,3),(1,11)]:continue
            a=(i+.55+rng.uniform(-.17,.17))*pi/15
            axis=Y*cos(a)+Z*side*sin(a)
            tangent=Z*side*cos(a)-Y*sin(a)
            point=ORIGIN+X*rng.uniform(16.39,16.89)+axis*(rad+rng.uniform(-.44,.31))
            long=(side,i) in [(1,2),(1,9),(1,12),(-1,5),(-1,13)]
            broken=(i+(side>0))%4==0
            width=rng.uniform(.79,1.12)
            length=rng.uniform(2.71,4.31) if not broken else rng.uniform(1.52,2.66)
            if long:length=5.88 if i!=9 else 6.21
            tilt=X*rng.uniform(.16,.56)-axis+tangent*rng.uniform(-.32,.27)
            if g.level==0 or (g.level==1 and long):
                g.lump(point+.23*X+.14*axis,(1.15,1.25,1.26),MUSCLE if i%3 else GUM,8,4,.19,phase=i)
            crown(g,rng,point,tilt,X,width,length,.18*i,broken and not long,long)
    # Draw these from actual sockets on the moving gum rail. Tensioned
    # saliva bridges neighbouring roots without crossing the speaker void.
    for j,y in enumerate([-7.3,-6.4,-1.86,3.54,7.39]):
        if g.level==2 and j%2:continue
        z=5.48-np.sqrt(104-y*y)
        end=z-[4.42,2.81,2.24,2.14,4.02][j]
        g.tube([(16.8,y,z+.21,.49),(17.79,y+.23,z-.18,.44),
                (18.31,y,z-1.11,.25),(18.39,y+.16,end,.14)],BLOOD,6,2,.17)
        g.lump((18.39,y+.16,end),(.29,.25,.45),BLOOD,6,3,.05)
    if g.level<2:
        for y in (-6.31,5.43):
            def tap(v):return (17.02,v,5.48-np.sqrt(102-v*v),.23)
            g.tube([tap(y-1.21),(17.93,y-.33,-5.31,.112),
                    (17.91,y+.28,-5.79,.078),tap(y+1.38)],SALIVA,5,3)

def siren(g):
    g.bone='cabinet'
    g.tube([(-7,-9,3.87,3.11),(-11.46,-13.48,10.17,2.98),(-11.27,-13.65,14.28,2.65),
            (-9.43,-13.8,17.33,2.42),(-5.4,-14.81,20.25,2.46)],IRON,13,3)
    g.drum((-11.36,-13.65,13.79),3.43,2.09,STEEL,n=12)
    g.bone='horn'
    p=HORN_ROOT
    R=HORN_AXIS
    axis=R[:,2]
    def at(x):return p+axis*x
    # Rolled sheet-metal horn with an actual hollow bell.
    g.spin(p,[(-2,3.39),(-.72,3.89),(1.65,3.81),(3,3.13),
              (5.34,3.66),(8.51,4.77),(11.27,6.33),(13.74,8.97)],PAINT,R,24,False)
    g.spin(p,[(13.74,8.75),(11.49,6.05),(8.93,4.38),(5.5,3.18),(3.,2.66)],PLATE,R,24,False)
    g.spin(p,[(13.16,8.58),(13.52,9.31),(14.09,9.42),(14.55,9.02),
              (14.14,8.46),(13.51,8.39)],STEEL,R,28,False)
    g.drum(at(.42),4.07,1.32,IRON,R,16)
    g.drum(at(5.01),3.29,1.3,BLACK,R,18)
    g.trim(at(6.45),3.09,.52,1.28,BRASS,R,18)
    g.spin(p,[(5.32,2.03),(7.35,2.06),(9.25,1.78),(10.17,.83)],RUBBER,R,16)
    g.drum(at(10.09),1.48,.62,IRON,R,10)
    g.trim(at(10.52),1.56,.28,.66,BRASS,R,14)
    if g.level<2:
        # Rolled seams and stampings follow the taper, past the voice coil.
        for d,radius in [(8.92,4.48),(11.53,6.16)]:
            g.trim(at(d),radius,.24,.44,IRON,R,24)
        for a in np.radians([36,78,129,259,325]):
            def along(d,r):
                return at(d)+R@np.array([r*cos(a),r*sin(a),0])
            g.tube([(*along(5.34,3.29),.18),(*along(8.93,4.38),.142),(*along(11.49,6.05),.15),
                    (*along(13.84,8.76),.21)],BRASS,5,1)

    g.plate(at(10.53),1.96,1.96,VENTS,R)
    if g.level<2:
        for a in np.arange(8)*(pi/4):
            g.drum(at(14.44)+R@np.array([8.94*cos(a),8.94*sin(a),0]),.31,.41,IRON,R,6)
    for j in [-1,1]:
        g.strut(at(13.62)+R@np.array([4.*j,-7.74,0]),at(13.62)+R@np.array([4.*j,7.74,0]),.32,IRON,7)
    # Flesh has pushed through a split in the bottom left of the flare.
    sinew=[]
    for a in np.linspace(2.15,4.51,9):
        q=at(13.83)+R@np.array([8.63*cos(a),8.63*sin(a),0])
        sinew.append((*q,.95+.41*sin(4*a)))
    g.tube(sinew,MUSCLE,8,2,.24,caps=True)
    rng=np.random.default_rng(817)
    for j in range(6):
        a=2.74+.218*j
        normal=R@np.array([cos(a),sin(a),0])
        crown(g,rng,at(14.24)+8.45*normal,axis*.36-normal,axis,.81,1.47+2.17*rng.random(),j,j==4,j==1)
    g.tube([(-8.46,-16.,19.,1.62),(-6.81,-19.,22.15,1.16),
            (-3.91,-23.7,23.9,1.4),(*sinew[3][:3],1.14)],GUM,9,2,.22)

def relays(g):
    g.bone='cabinet'
    g.box((-.1,17.76,11.96),(12.26,11.4,11.76),PAINT,b=.28,front=RIVET)
    g.box((-.04,17.76,17.59),(13.22,12.21,1.84),IRON)
    g.box((5.93,17.98,13.53),(2.12,8.85,6.52),IRON,b=.2,front=METER)
    g.plate((-.05,23.51,12.46),10.77,9.9,NUMBER,rz(90)@FWD)
    # Valve anodes and ceramic bases, protected by an open cage.
    for j,(x,y,h) in enumerate([(-3.,17.36,12.3),(2.14,16.12,8.91),(1.25,20.96,6.64)]):
        g.drum((x,y,19.53),2.27,2.87,PLATE,n=12,cap=False)
        g.drum((x,y,20.76),2.45,.83,BRASS,n=12)
        g.spin((x,y,20.92),[(0,1.49),(.92,1.94),(h*.62,1.95),(h*.79,1.83),
                 (h*.89,1.51),(h*.95,.92),(h,.35)],LAMP,n=16,cap='tip',wrap=True)
        g.drum((x,y,21.08+h*.91),1.44,.63,IRON,n=10,cap=True)
        g.drum((x,y,20.92+h),.54,.45,BRASS,n=8)
        g.trim((x,y,21.95),2.05,.21,.84,IRON,n=14)
        if g.level<2:
            g.trim((x,y,21.13+h*.66),2.,.16,.31,BRASS,n=14)
            for a in [0,2.09,4.19] if not g.level else []:
                pt=np.array([x+1.95*cos(a),y+1.95*sin(a),0.])
                g.strut(pt+20.84*Z,pt+(21+h*.66)*Z,.112,IRON,5)
    # Mechanical voltmeter. The needle is a tapered blade above the printed face.
    g.bone='needle'
    g.tube([(*METER_PIN,.11),(*(METER_PIN+Z*.88),.107),(*(METER_PIN+Z*2.89),.064)],
           BLOOD,5,1,caps='tip')
    g.drum(METER_PIN+.054*X,.37,.29,IRON,FWD,9)
    g.bone='cabinet'
    for x in [-5.32,4.74]:
        g.tube([(x,12.67,17.94,.49),(x,12.67,34.16,.49),(x,13.63,35.18,.49),
                (x,21.69,35.18,.49),(x,22.99,34.14,.49),(x,22.99,17.94,.49)],STEEL,7,1)
    g.box((-.28,17.77,35.22),(10.62,2.01,.86),IRON)
    for y in (15.37,18.38,21.47):
        g.drum((6.3,y,8.46),1.22,1.44,RUBBER,FWD,10)
        g.drum((7.11,y,8.46),.87,.33,BRASS,FWD,10)
        if g.level<2:
            g.drum((7.27,y,8.46),.68,.16,IRON,FWD,9)
            rot=rx((y-18)*14+11)
            g.strut([7.37,y,8.46],np.array([7.37,y,8.46])+rot@Z*.78,.097,TOOTH,6)
