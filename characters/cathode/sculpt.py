"""The grab, the visceral train and the wet sockets. No hind limbs or eyes."""
from math import sin,cos,pi
import numpy as np
from geometry import (Geometry,I,X,Y,Z,rx,ry,rz,unit,SKIN,FAT,MUSCLE,GUM,SCAB,TOOTH,
                      MARROW,CLAW,WIRE,CORD,PLUG,RUST,BLOOD,SALIVA,CASE)
from skull import head,crown

def lead(g,path,r=.6,tile=WIRE):
    """Swollen socket, brass compression ring and a tapered rubber boot."""
    pts=np.asarray(path,float)
    for p,exitpoint in ((pts[0],pts[1]),(pts[-1],pts[-2])):
        axis=unit(exitpoint-p)
        def end(x,width):return (*(p+axis*(x*r)),width*r)
        # Recess the mounting face. Only the exposed flange needs a bevel.
        g.tube([end(-.66,1.98),end(1,2.74),end(2.16,2.42),end(2.62,1.57)],
               GUM,9,1,.081,phase=p[0],caps=False)
        if g.level<2:
            g.tube([end(2.01,2.09),end(2.71,2.16),end(2.83,1.79)],
                   WIRE,9,1,caps=False)
            g.tube([end(2.57,2.12),end(3.11,2.13),end(3.39,1.37)],
                   PLUG,9,1,caps=False)
        g.tube([end(2.41,1.55),end(3.45,1.61),end(4.65,.9)],WIRE,8,1,caps=False)
    g.tube([(*p,r) for p in pts],tile,8,4,.009,caps=False)

def flank(g):
    # Build a deep, tapered cheek around a dark palate. The interrupted
    # lower dental arcade moves as a unit relative to the haunch.
    def edge(f,side):
        bed=sin(pi*f)
        return np.array([-25.41+14.86*f,-13.36-2.69*f-.76*bed,
                         -12.01+4.86*f+side*(.57+2.48*bed)+.23*sin(15*f+side)])
    g.lump((-18.01,-13.37,-9.93),(8.84,2.66,4.36),SCAB,14,8,.056,ry(-18))
    for f in (0,1):
        g.lump(edge(f,0)+Y*.13-Z*.42,(1.78,1.94,2.32),MUSCLE,8,5,.131,ry(-18),f)
    for side in (1,-1):
        if side==-1:g.bone='flank'
        arc=[]
        for f in np.linspace(0,1,10):
            p=edge(f,side)
            arc.append((*p,.87+.49*sin(pi*f)+.12*cos(23*f)))
        g.tube(arc,GUM,8,2,.09,caps=False)
        if g.level<2:
            # Overlapping folds close both tapered ends without flat cut faces.
            g.tube([(*(edge(f,side)+Y*.56+Z*(side*.84)),.61+.41*sin(pi*f))
                    for f in np.linspace(.01,.99,8)],SKIN,7,2,.10,caps=False)
            g.tube([(*(edge(f,side)-Y*1.08-Z*(side*.26)),.19+.13*sin(pi*f))
                    for f in np.linspace(.05,.94,10)],MUSCLE,6,1,.11,caps=False)
        for j in range(8):
            f=.09+j*.114+(.039 if side<0 else 0)
            if g.level==2 and j in [1,5]:continue
            rng=np.random.default_rng(431+16*side+j)
            root=edge(f,side)-.56*Y
            if g.level==0:
                g.lump(root-.29*Y+.19*side*Z,(.89,.82,.81),GUM,6,4,.12,phase=j)
            length=(1.07+1.85*sin(pi*f))*rng.uniform(.69,1.24)
            crown(g,rng,root,X*.31*side-Y*.69-side*Z,-Y,rng.uniform(.52,.84),
                  length,j,j in (1,6),j in (2,4,7))
        if side<0 and g.level<2:
            # A sliver of tongue rises behind the teeth.
            g.tube([(-22,-14.66,-12.08,.34),(-19,-15.95,-11.26,1.07),
                    (-15.4,-16.57,-10.35,.96),(-14.44,-16.77,-9.34,.43)],
                   BLOOD,8,2,.08,ref=Y,flat=.65)
    g.bone='spine'

def abdomen(g):
    g.bone='spine'
    # Interleaved rings give the soft mantle a broad, flat weight-bearing side.
    rows=[(-46,1.2,-21.54,1.72,1.41),(-42,2.51,-20.14,4.23,3.57),
          (-38,3.27,-19.44,6.32,4.52),(-34,3.43,-18.53,7.13,5.34),
          (-30,2.17,-16.45,8.38,7.44),(-26,.13,-15.71,9.76,8.22),
          (-23,-.74,-14.2,10.68,9.77),(-18,-.97,-11.94,12.46,12.04),
          (-14,-1.07,-10.39,13.78,13.5),(-9,-.53,-9.47,14.84,14.6),
          (-5,.64,-8.74,14.79,15.4),(-1,.32,-9.38,14.91,15.14),
          (3,-.8,-10.64,13.6,13.77),(7,-1.21,-13.49,12.38,11.01),
          (10,-.68,-15.24,10.97,9.2),(13,.42,-16.79,9.41,7.16),
          (15.52,.51,-18.17,7.19,4.83),(17.21,0,-18.44,3.36,2.2)]
    t=np.arange([22,15,10][g.level])*2*pi/[22,15,10][g.level]
    rings=[]
    for i,(x,y,z,w,h) in enumerate(rows):
        if g.level==2 and i%2 and i!=len(rows)-1:continue
        amp=1+.067*np.cos(5*t+i*.99)+.073*np.sin(i*1.76+3*t)+.03*np.cos(t*8-i*.8)
        rings.append(np.stack([x+.51*np.cos(3*t+i*.86),y+w*np.cos(t)*amp,z+h*np.sin(t)*amp],axis=1))
    g.rings(rings,SKIN)
    for s in [-1,1]:
        # A peeled edge with rails of exposed stringy muscle.
        g.tube([(-39,3+4.6*s,-19,1.84),(-30,2+6.61*s,-17.72,3.18),
                (-21,10.6*s,-14.23,3.86),(-11,13.69*s,-14.7,3.92),
                (1,13.12*s,-14.86,3.88),(9,10.91*s,-18.46,2.77),
                (15,4.25*s,-20.46,1.3)],MUSCLE,10,2,.19,caps=(False,True))
        if g.level<2:
            g.tube([(-24,9.19*s,-13.7,1.8),(-16,13.2*s,-16.21,1.74),
                    (-6,15.82*s,-15.87,1.27),(7,11.37*s,-19.12,1.14),
                    (13,4.86*s,-21.7,.43)],FAT,8,2,.14,phase=s)
            g.tube([(-37,3.11+4.6*s,-18.5,1.38),(-25,8.53*s,-13.77,2.43),
                    (-16,11.51*s,-8.51,2.21),(-4,13.44*s,-10.7,1.71)],GUM,8,2,.24,phase=s)
    for x,y,z,a,b,c,tile in [(-17,1,-4,7.76,10.02,6.12,SKIN),(-26,2,-11.37,6.61,7.92,6.31,MUSCLE),
            (-32,5,-15,5.84,6.12,4.84,FAT),(-34,-2,-18,6.3,5.3,5.1,SCAB),
            (-39,7.58,-19.4,5.2,4.25,3.65,MARROW),(9,-4.51,-18.6,7.86,6.88,5.61,GUM)]:
        g.lump((x,y,z),(a,b,c),tile,11,7,.115 if x in (-17,-26) else .18,phase=x)
    flank(g)
    rng=np.random.default_rng(25)
    # A second cable bridges the opening and the rump.
    lead(g,[(-27,-9.94,-12.34),(-30,-14.72,-10.1),(-29,-19.9,-11.31),
            (-23,-21.45,-14.84),(-16.6,-17.88,-17.26),(-14,-15.94,-15.15)],.69)
    if not g.level:
        lead(g,[(-36,8.32,-16.03),(-39.4,13.56,-13.29),(-34,18.06,-10.02),
                (-25,18.94,-11.97),(-19,10.25,-13.37)],.51,CORD)
    train(g)
    for s,side in [(-1,'right'),(1,'left')]:
        g.bone='grasp'+side
        rake(g,s,rng)

def train(g):
    # No hind supports. The train splays into coils and free, torn ends.
    ropes=[
        (MUSCLE,[(-17,6.9,-12.2,3.18),(-27,9.12,-14.26,2.88),(-32,12.78,-18.09,3.31),
                 (-39,13.84,-20.52,2.56),(-46,9.25,-21.13,2.74),(-55,11.72,-22.18,1.62),(-59,9.75,-22.67,.62)]),
        (GUM,[(-29,-1.64,-11.88,2.96),(-36,-4.17,-14.72,2.68),(-40,-7.66,-20.5,2.51),
              (-46,-6.21,-21.78,2.31),(-49,-1.4,-21.98,1.86),(-46,3.4,-21.7,1.78),(-42,2.77,-20.62,1.12)]),
        (MARROW,[(-37,5.57,-17.6,2.54),(-44,4.12,-19.79,3.35),(-52,5.38,-21.41,2.59),
                 (-57,1.24,-22.1,1.65),(-61,-2.81,-22.81,1.01),(-64,-1.7,-23.56,.18)]),
        (SCAB,[(-23,-3.47,-13.42,2.47),(-34,-7.56,-19.1,2.89),(-36,-11.86,-21.76,1.83),
               (-42,-12.3,-22.76,1.48),(-50,-9.94,-23.13,.68),(-53,-10.71,-23.8,.17)]),
        (FAT,[(-27,3.72,-7.13,1.63),(-36,4.65,-14.26,1.61),(-40,.49,-16.87,1.72),
              (-48,.26,-20.36,1.4),(-53,-3.63,-22.76,.98),(-60,-5.82,-23.22,.3)]),
        (BLOOD,[(-35,9.57,-18.41,1.26),(-41,6.73,-18.63,1.54),(-48,7.58,-20.7,1.62),
                (-52,13.4,-22.89,1.22),(-59,15.31,-23.43,.42)]),
        (MUSCLE,[(-28,-3.41,-10.33,1.6),(-34,-.76,-12.61,1.78),(-39,-2.93,-18.73,1.64),
                 (-48,-2.25,-19.69,1.65),(-56,3.89,-22.57,1.22),(-61,4.26,-23.7,.23)])]
    for j,(tile,pts) in enumerate(ropes[:[7,5,3][g.level]]):
        g.tube(pts,tile,9,3,.157,phase=j,caps=(False,True))
    if g.level<2:
        rng=np.random.default_rng(31)
        for j in range(8):
            if g.level and j%2:continue
            pos=(-31.6-1.62*j,1.31+3.58*sin(j*.53),-10.44-j*1.15)
            crown(g,rng,pos,-X*.63+Z,Y,.71+rng.random()*.36,2.38+rng.random()*2.16,.25*j,j%2==1,True)
        for j in range(6 if not g.level else 0):
            p=ropes[j][1][-2]
            g.lump(p[:3],(2.66,1.71,1.95),MARROW,9,6,.29,phase=j)

def rake(g,s,rng):
    # The two hauling organs flatten into uneven feeding rakes, never standing up.
    d=2.2 if s>0 else 0
    g.tube([(-6,10*s,-10,5.67),(-2,16.25*s,-9.29,4.73),(.7,20.11*s,-6.77-d,4.08),
            (4.26,22.63*s,-7.53-d,4.21),(7.3,23.15*s,-10.8-d,3.13),
            (10.1,23.78*s,-15.58,2.42),(14.91,23.84*s,-19.65,3.09),
            (19.62,22.48*s,-21.44,2.46),(22.57,21.1*s,-21.61,1.23)],SKIN,12,3,.13,phase=s,flat=.84,caps=False)
    g.lump((2.3,21*s,-7.22-d),(5.9,4.38,4.03),SKIN,11,6,.17,phase=2*s)
    g.tube([(-1,14.89*s,-10.33,1.76),(4,19.56*s,-10.6-d,2.39),(8.6,21.36*s,-15,1.49),
            (13.65,21.34*s,-19.44,1.91),(18.23,21.74*s,-21.16,1.2)],MUSCLE,9,2,.17,caps=False)
    if g.level<2:
        g.tube([(-2.11,16.21*s,-9.59-d*.4,1.02),(3,24.71*s,-6.18-d,1.12),
                (8,25.69*s,-10.83-d,.84),(12.31,25.35*s,-17.48,1.03),
                (17.54,24.47*s,-20.47,.74)],GUM,7,3,.14,caps=False)
        for k in range(4):
            c=np.array([k*1.76-.43,(21+k*.49)*s,-4.16-d+sin(k)])
            crown(g,rng,c,X*.71+Y*.53*s+Z,Y*s,.7+rng.uniform(0,.51),rng.uniform(2.1,4.13),.66*k,k==2,k==0)
    g.lump((18.42,22.26*s,-21.13),(5.67,4.41,2.91),GUM,12,6,.16,phase=s)
    for j in range(3 if s<0 else 2):
        stride=[-1.58,-.61,.42][j]+(.27 if s>0 else 0)
        reach=[5.7,14.1,8.63][j]+1.25*s
        pt=np.array([18.73,(22.22+2.16*stride)*s,-21.68])
        tip=pt+[reach,(2.64*stride-1.64)*s,-.44]
        g.tube([(*pt,1.77),(*(pt+[reach*.39,1.67*stride*s,.45]),1.4),
                (*(tip+[-1.75,.57*s,.36+sin(j)*.44]),.94),(*tip,.72)],MUSCLE if j%2 else SKIN,8,2,.11,caps=False)
        if g.level<2:
            g.tube([(*(tip+[-1.6,.55*s,.4]),.85),(*(tip+[-.78,.24*s,.22]),1.06),(*tip,.76)],
                   GUM,8,1,.08,caps=False)
        g.tube([(*(tip+[-.67,.23*s,.17]),.74),(*tip,.88),(*(tip+[1.15,-.72*s,-.35]),.69),
                (*(tip+[2.18,-2.35*s,-1.61]),.14)],CLAW,7,2,.044,caps=(False,True))
    # A long opposing, recurved feeding spur makes each rake an open asymmetric pincer.
    g.tube([(14.8,23.35*s,-19.47,2.14),(21.9,26.32*s,-19.14,2.02),
            (26.72,27.57*s,-17.89,1.59),(31.18,26.31*s,-16.78,1.31),
            (34.03,23.33*s,-17.28,.94)],MARROW,9,3,.12,caps=False)
    g.tube([(31.17,26.31*s,-16.78,1.15),(32.61,24.97*s,-16.97,1.34),
            (35.19,22.03*s,-17.9,1.01),(35.44,20.21*s,-19.18,.73),
            (34.31,18.35*s,-21.38,.12)],CLAW,9,2,.044,caps=(False,True))
    g.tube([(29.71,26.91*s,-17.07,1.27),(31.32,26.21*s,-16.69,1.62),
            (32.82,24.69*s,-17.01,1.28),(33.28,24.09*s,-17.27,1.08)],GUM,9,1,.12,caps=False)
    if g.level<2:
        for j in range(5):
            crown(g,rng,[21.5+j*2.39,(25.74+1.23*sin(j*.82))*s,-20.46+.61*j],
                  X*.14-Y*s*.33-Z,X,.64,1.53+1.23*rng.random(),j,j==2,True)
        g.tube([(9.26,23.61*s,-14.25,1.11),(14.61,27.87*s,-17.98,.97),
                (18.37,30.24*s,-20.07,.65),(24.97,31.07*s,-22.31,.41),
                (29.54,33.41*s,-23.34,.19)],BLOOD,6,3,.18)
    if g.level<2:
        # A fleshy-to-fleshy umbilical jumper above each hauling organ.
        lead(g,[(-3.66,14.28*s,-6.01),(-5.11,17.61*s,1.78),(-1.74,24.14*s,3.38-d*.44),
                (2.02,26.09*s,.48-d*.47),(2.62,24.02*s,-6.08-d)],.55)

def mantle(g):
    # Local origin is the mobile throat. The bulky set hangs forward of this pivot.
    g.bone='crop'
    g.lump((-4.74,0,5.61),(14.41,15.41,14.86),SKIN,21,13,.15,ry(-12))
    g.lump((-11.14,-1.3,7.23),(11.1,12.62,10.32),FAT,17,10,.16,ry(-23))
    g.lump((5.2,0,-4.87),(9.17,13.72,6.91),MUSCLE,13,7,.21)
    g.tube([(-19.43,-.79,8.38,2.26),(-13.44,-.6,15.58,3.61),(-5.28,.42,18.58,3.67),
            (2.07,2.71,16.7,2.69),(7.37,2.67,13.88,1.46)],MARROW,10,3,.18,caps=False)
    rng=np.random.default_rng(881)
    for s in [-1,1]:
        g.tube([(-14.47,s*7.66,4.87,4.11),(-8.18,s*11.31,6.41,4.16),(-2.29,s*12.12,5.62,4.02),
                (4.78,s*12.81,2.93,3.61),(8.91,s*11.91,-1.47,2.56)],SKIN,11,3,.142,phase=s,caps=False)
        if g.level<2:
            g.tube([(-17.76,s*4.42,7.46,1.66),(-11.84,s*12.52,6.61,1.48),
                    (-7.4,s*15.23,3.26,1.31),(-2.61,s*14.81,-1.21,.68)],MARROW,8,3,.13,caps=False)
        # Tall black coax looms. Both collars disappear into raised, sore skin.
        p=[(-13,7.26*s,12.96),(-16,12.1*s,19.14),(-10,15.8*s,25.65+s*2.48),
           (-3.73,13.65*s,22.94+s*2.48),(-.22,10.37*s,14.78)]
        g.bone='coilright' if s<0 else 'coilleft'
        lead(g,p,.85 if s<0 else .73)
        g.bone='crop'
        if g.level<2:
            lead(g,[(-12.19,s*12.91,7.35),(-12.1,s*19.66,12.3),(-5.46,s*21.66,12.47),
                    (1.81,s*20.12,9.33),(1.19,s*14.83,6.12)],.73)
        if not g.level:
            lead(g,[(-18.32,4.22*s,11.14),(-19.1,7.36*s,19.94),(-10.41,8.71*s,23.62),
                    (-5.31,7.17*s,16.87)],.49,CORD)
            for j in range(1,6):
                pos=np.array([-14.71+1.67*j,s*(4.62+.72*j),15.07+3.15*sin(j*.57)])
                g.lump(pos,(1.63,1.51,1.44),GUM,7,4,.13,phase=j)
                crown(g,rng,pos,-X*.56+Z+s*Y*.32,Y*s,.68+rng.random()*.48,
                      1.79+rng.random()*3.48,j,j==3,True)
    # Stretch the pharynx between the moving CRT and the hinged submental jaw.
    g.bone='palate'
    g.lump((13.14,0,-9.12),(4.07,9.83,4.19),SCAB,15,7,.12)
    for s in (-1,1):
        g.tube([(10.5,s*10.46,-3.33,2.54),(13.52,s*9.19,-7.21,2.21),
                (14.37,s*7.3,-11.63,1.76),(12.34,s*4.75,-11.92,1.29)],
               MUSCLE,9,2,.13,phase=s,caps=False)
        if g.level<2:
            for j in range(3):
                g.tube([(15.84,0,-8.35-j*.99,.54),(16.37,s*3.84,-7.92-j*1.09,.6),
                        (14.41,s*7.07,-6.89-j*1.41,.58)],GUM if j==0 else MARROW,7,2,.11,caps=False)
    g.bone='throat'
    g.lump((13.97,0,-10.97),(4.06,8.91,2.05),MUSCLE,13,6,.1)
    g.tube([(13.66,-8.91,-8.13,1.21),(16.21,-5.03,-10.84,1.76),
            (17.17,.21,-11.68,1.49),(16.19,4.54,-10.87,1.54),(13.7,8.83,-8.16,1.69)],
           GUM,11,3,.13,caps=False)
    g.tube([(12.91,-8.48,-9.67,1.33),(15.68,-4,-11.99,1.37),(16.24,.31,-12.38,1.1),
            (15.44,4.91,-11.72,1.21),(12.87,8.11,-9.33,1.58)],SKIN,9,2,.094,caps=False)
    for j in range(9):
        rng=np.random.default_rng(8913+j)
        y=j*1.72-6.94+rng.uniform(-.18,.18)
        root=[17.56-y*y*.044,y,-11.19+y*y*.043]
        length=3.36 if j in [1,7] else rng.uniform(1.45,2.61)
        crown(g,rng,root,X*.52+Z-Y*y*.049,X,rng.uniform(.71,.95),length,.44*j,j in (2,5),j in (1,7))
    if g.level<2:
        g.tube([(13.75,2.84,-10.98,1.62),(15.77,1.75,-10.14,1.56),
                (16.73,-.41,-9.71,1.16),(16.62,-2.73,-9.76,.69)],BLOOD,9,3,.11,flat=.66)

def model(level):
    out={}
    for part,fn in [('lower',abdomen),('upper',mantle),('head',head)]:
        g=Geometry(level)
        fn(g)
        if part=='lower':
            # Flatten only the underside resting on the floor. Leave thickness
            # under the train so contact triangles survive 1/64-unit rounding.
            for group in g.parts.values():
                for p,*_ in group:
                    z=p[:,2]
                    z[:]=np.where(z< -21,-21+(z+21)*.61,z)
            # Hollow the breast below the throat so the mobile pharynx can
            # retract without pulling the abdominal skin through its lumen.
            for p,*_ in g.parts['spine']:
                p[:,0]-=np.maximum(0,p[:,0]-8.)*.57
            for link,group in g.parts.items():
                support=g.parts['spine'] if link=='flank' else group
                minz=min(p[:,2].min() for p,*_ in support)
                for p,*_ in group:
                    p[:,2]+=(-24-minz)*np.clip((-p[:,2]-13)/7,0,1)
        out[part]=list(g.chunks())
    return out
