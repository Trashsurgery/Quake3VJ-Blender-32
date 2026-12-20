"""A transformer graft, driven forelimbs, torn viscera and live cable sockets."""
from math import sin,cos,pi
import numpy as np
from geometry import (Geometry,I,X,Y,Z,rx,ry,rz,unit,SKIN,FAT,MUSCLE,GUM,SCAB,TOOTH,
                      MARROW,CLAW,WIRE,CORD,PLUG,RUST,BLOOD,SALIVA,CASE)
from skull import head,crown
from geometry import FWD,STEEL,PLATE,PAINT,IRON,RIVET,VENTS,NUMBER,BRASS,BLACK,METER,RUBBER
from transmitter import receiver,siren,relays

def lead(g,path,r=.6,tile=WIRE):
    """The first and last points lie just inside living tissue."""
    pts=np.asarray(path,float)
    for p,exitpoint in ((pts[0],pts[1]),(pts[-1],pts[-2])):
        axis=unit(exitpoint-p)
        # One flared ferrule driven into a rolled wound. Each step covers
        # the previous one, with no stack of occluded end discs.
        from geometry import facing
        R=facing(axis,X if abs(axis@Y)>.95 else Y)
        g.lump(p+.66*r*axis,(2.81*r,2.74*r,2.81*r),GUM,8,4,.18,phase=p[0])
        if g.level<2:
            g.spin(p,[(1.64*r,2.29*r),(2.73*r,2.28*r),(2.98*r,1.49*r)],
                   WIRE,R,9,False)
            g.spin(p,[(2.71*r,2.07*r),(3.32*r,2.03*r),(3.46*r,1.19*r)],
                   PLUG,R,9,False)
        g.spin(p,[(2.82*r,1.53*r),(4.13*r,1.26*r),(4.27*r,.73*r)],
               RUST if tile==WIRE else WIRE,R,8,False)
    g.tube([(*p,r) for p in pts],tile,8,3,.012)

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
    # Roll the leading edge back under the driver. A high bulge here
    # would poke through the centre of the paper cone during recoil.
    for q in rings:
        q[:,0]-=3.21*np.clip((q[:,0]-9.)/5,0,1)*np.clip((q[:,2]+17.)/4.,0,1)
    # The front terminates under the folded apron. Keep it closed without
    # projecting the same skin swatch radially onto a prominent flat disc.
    g.rings(rings,SKIN,caps=False)
    g.tube([(6.66,-9.4,-16.1,2.05),(12.11,-7.5,-18.19,2.73),
            (15.5,-3.69,-19.08,2.49),(16.22,.41,-19.12,2.61),
            (14.81,4.86,-18.97,2.12),(10.95,8.47,-17.73,1.93),
            (5.84,10.84,-16.1,1.29)],MUSCLE,10,2,.15)
    g.tube([(9.,-6.,-15.,1.41),(13.63,-4.3,-16.51,1.79),
            (15.11,.62,-16.83,1.93),(13.88,4.52,-16.36,1.47),
            (10.12,7.4,-15.28,1.05)],GUM,9,2,.17)
    if g.level<2:
        # Three crooked surgical staples take up the tension between folds.
        for i,y in enumerate([-4.31,-1.62,1.87,4.11]):
            x=19.13-.076*y*y+(.51 if i==0 else 0)
            g.tube([(x-2.08,y,-17.46,.22),(x-.45,y-.17,-17.66,.24),
                    (x+.05,y-.06,-18.46,.228),(x+.07,y+.16,-19.91,.235),
                    (x-1.82,y+.28,-20.57,.21)],STEEL,6,2)

    for s in [-1,1]:
        # A peeled edge with rails of exposed stringy muscle.
        g.tube([(-39,3+4.6*s,-19,1.84),(-30,2+6.61*s,-17.72,3.18),
                (-21,10.6*s,-14.23,3.86),(-11,13.69*s,-14.7,3.92),
                (1,13.12*s,-14.86,3.88),(9,10.91*s,-18.46,2.77),
                (15,4.25*s,-20.46,1.3)],MUSCLE,10,2,.19)
        if g.level<2:
            g.tube([(-24,9.19*s,-13.7,1.8),(-16,13.5*s,-15.6,2.08),
                    (-6,16.44*s,-15.31,1.25),(7,11.37*s,-19.12,1.14),
                    (13,4.86*s,-21.7,.43)],FAT,8,2,.14,phase=s)
            g.tube([(-37,3.11+4.6*s,-18.5,1.38),(-25,8.53*s,-13.77,2.43),
                    (-16,11.51*s,-8.51,2.21),(-4,13.44*s,-10.7,1.71)],GUM,8,2,.24,phase=s)
    for x,y,z,a,b,c,tile in [(-17,1,-4,7.4,10,6,SKIN),(-26,2,-11.97,6.45,7.92,5.25,MUSCLE),
            (-32,5,-15,5.64,5.97,4.44,FAT),(-34,-2,-18,6.3,5.3,5.1,SCAB),
            (-39,7.58,-19.4,5.2,4.25,3.65,MARROW)]:
        g.lump((x,y,z),(a,b,c),tile,11,7,.18,phase=x)
    # Exposed flank cavity. Its teeth are unrelated to the bezel bite.
    g.lump((-18,-12.53,-9.37),(8.06,2.61,4.04),SCAB,13,7,.16,ry(-19))
    rng=np.random.default_rng(25)
    for s in [-1,1]:
        hem=[]
        for j in range(8):
            f=j/7
            pt=np.array([-24.53+13*f,-13.33-2.58*f,-11.92+4.83*f+s*(1.47+1.23*sin(pi*f))])
            hem.append((*pt,1.14+sin(3.8*j)*.25))
            if g.level==2 and j%2: continue
            crown(g,rng,pt-Y*.92,X*.22-Y*.63-s*Z,-Y,.54+rng.random()*.25,
                  rng.uniform(1.3,3.06),j,j%4==0,j in (2,5))
        g.tube(hem,GUM,7,2,.11,caps=True)
    # A second cable bridges the opening and the rump.
    lead(g,[(-27,-7.37,-12.34),(-30,-14.72,-10.1),(-29,-19.9,-11.31),
            (-23,-21.45,-14.84),(-16.6,-17.88,-17.26),(-14,-14.4,-15.15)],.69)
    if g.level<2:
        lead(g,[(-36,8.32,-16.03),(-39.4,13.56,-13.29),(-34,18.06,-10.02),
                (-25,18.94,-11.97),(-19,10.25,-13.37)],.51,CORD)
    train(g)
    spine_plates(g)
    for s,side in [(-1,'right'),(1,'left')]:
        g.bone='grasp'+side
        rake(g,s,rng)
        winch(g,s,side)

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
        g.tube(pts,tile,9,3,.157,phase=j,caps='tip')
        if g.level<2 and j<4:
            # Raised tendon on only one face. The last fibres disappear
            # under the rolled lip of the torn end.
            stripe=[(x,y+.37*w*cos(j),z+.87*w,max(.14,w*.18)) for x,y,z,w in pts[1:-1]]
            g.tube([pts[0][:3]+(.31,),*stripe,pts[-1][:3]+(.11,)],FAT if j==0 else BLOOD,
                   6,2,.18,caps='tip')
    if g.level<2:
        # Bony knots rise in the exposed channel between the last two straps.
        rng=np.random.default_rng(31)
        for j in range(5):
            pos=(-40.2-1.72*j,1.4+2.48*sin(j*.77),-15.91-j*1.02)
            g.lump(pos,(1.58,1.63,1.41),GUM,8,4,.2,phase=j)
            crown(g,rng,pos,-X*.87+Z,Y,.79+rng.random()*.28,2.88+rng.random()*1.82,.25*j,j%2==1,True)
        if g.level==0:
            for j in range(6):
                p=ropes[j][1][-2]
                g.lump(p[:3],(2.14,1.46,1.53),MARROW,8,5,.31,phase=j)
    # Two tensioned folds bind the weight-bearing underside into the flank.
    if g.level<2:
        for s in (-1,1):
            g.tube([(-36,3+4.3*s,-19.7,.66),(-26,7.6*s,-20.21,1.31),
                    (-14,9.64*s,-20.86,1.52),(-1.,9.7*s,-20.53,1.6),
                    (7,8.49*s,-21.48,1.37),(13,4.41*s,-21.42,.74)],GUM,8,2,.13,phase=s)

def rake(g,s,rng):
    # The two hauling organs flatten into uneven feeding rakes, never standing up.
    d=2.2 if s>0 else 0
    g.tube([(-6,10*s,-10,5.67),(-2,16.25*s,-9.29,4.73),(.7,20.11*s,-6.77-d,4.08),
            (4.26,22.63*s,-7.53-d,4.21),(7.3,23.15*s,-10.8-d,3.13),
            (10.1,23.78*s,-15.58,2.42),(14.91,23.84*s,-19.65,3.09),
            (19.62,22.48*s,-21.44,2.46),(22.57,21.1*s,-21.61,1.23)],SKIN,12,3 if g.level==0 else 2,.13,phase=s,flat=.84)
    g.lump((2.3,21*s,-7.22-d),(5.9,4.38,4.03),SKIN,9,5,.17,phase=2*s)
    g.tube([(-1,15.41*s,-9.75,2.27),(4,19.56*s,-10.6-d,2.39),(8.6,21.36*s,-15,1.49),
            (13.65,21.34*s,-19.44,1.91),(18.23,21.74*s,-21.16,1.2)],MUSCLE,9,2,.17)
    if g.level<2:
        g.tube([(-3.5,18.52*s,-7.4,1.36),(3,24.71*s,-6.18-d,1.12),
                (8,25.69*s,-10.83-d,.84),(12.31,25.35*s,-17.48,1.03),
                (17.54,24.47*s,-20.47,.74)],GUM,7,3,.17)
        # Spines break through the inner edge of the elbow in a single sore.
        g.tube([(-2.24,17.2*s,-6.1-d,1.12),(.27,19.42*s,-3.93-d,1.46),
                (3.41,19.77*s,-4.43-d,1.21),(6.29,20.7*s,-7.11-d,.74)],GUM,8,2,.18)
        for k in range(3):
            c=np.array([k*1.64-.39,(19.4+k*.11)*s,-4.34-d+.57*sin(k)])
            crown(g,rng,c,X*.61-Y*.18*s+Z,Y*s,.83+rng.uniform(0,.28),rng.uniform(2.1,3.5),.66*k,k==2,k==0)
    g.lump((18.42,22.26*s,-21.13),(5.77,4.53,2.95),GUM,10,5,.13,phase=s)
    for j in range(3 if s<0 else 2):
        stride=[-1.58,-.61,.52][j]+(.27 if s>0 else 0)
        reach=[10.12,14.21,8.16][j]+.86*s
        pt=np.array([18.78,(22.15+2.35*stride)*s,-21.58])
        tip=pt+[reach,(2.84*stride-1.31)*s,-.04]
        mid=pt+[reach*.49,1.27*stride*s,.18+.36*sin(j)]
        distal=tip+[-1.66,.55*s,.24]
        # Pads narrow either side of the knuckle. Opposing callus and nail
        # follow the same wrist weights as the distal finger.
        g.tube([(*pt,1.74),(*(mid-1.5*X),1.37),(*mid,1.48),(*(mid+.71*X),1.2),
                (*distal,1.06),(*tip,.81)],MUSCLE if j%2 else SKIN,9,1,.075,phase=j)
        if not g.level:
            g.lump(mid+Z*.37,(1.88,1.46,1.15),GUM,8,5,.09,phase=j)
            g.tube([(*(mid-X*1.7),.47),(*(mid+Z*1.32),.33),
                    (*(distal+Z*.81),.29),(*tip,.29)],FAT,6,2,.08)
        g.tube([(*(tip-.88*X),.69),(*tip,1.04),(*(tip+[1.18,-.52*s,-.21]),.85),
                (*(tip+[2.19,-1.64*s,-.87]),.56),(*(tip+[2.69,-2.67*s,-2.02]),.135)],
               CLAW,8,2,.036,flat=.72,caps='tip')
    # Flesh is pulled tight around the inner pair of chromed ram cylinders.
    for j in (-1,1):
        y=(23.6+2.22*j)*s
        g.tube([(4.36,y,-6.78-d,1.37),(7.56,y,-10.5,1.35),
                (10.27,y,-13.31,1.41)],IRON,9,1)
        g.tube([(8.68,y,-11.76,1.03),(14.,y,-16.65,1.03),
                (17.31,y,-19.54,1.03)],STEEL,9,1)
    g.tube([(2.22,24.74*s,-7.43-d,.65),(7.1,29.54*s,-6.19,.61),
            (14.59,30.81*s,-10.12,.61),(18.43,25.32*s,-16.49,.61)],CORD,7,3)
    if g.level==2:
        g.tube([(-4.,13.51*s,-6.84,.89),(-6.12,21.9*s,-1.5 if s>0 else 2.94,.82),
                (-1.73,26.75*s,-.7 if s>0 else 4.74,.82),(3.69,25.13*s,-1.11 if s>0 else 1.64,.82),
                (3.69,23.77*s,-3.21-d,.82)],WIRE,8,3)
    else:
        lead(g,[(-4.,13.51*s,-4.84),(-7.12,20.65*s,-.81 if s>0 else 2.94),
                (-1.73,26.75*s,-.7 if s>0 else 4.74),
                (3.69,25.13*s,-1.11 if s>0 else 1.64),(3.69,23.77*s,-3.21-d)],.58)

def winch(g,s,side):
    g.bone='bearing'+side
    R=rz(s*90)@FWD
    d=2.2 if s>0 else 0
    pivot=np.array([2.64,23.67*s,-7.54-d])
    g.drum(pivot,5.21,6.32,PLATE,R,16,cap=True)
    g.ferrule(pivot+np.array([1.05,0,5.03]),Z,.98,.84,BRASS,8)
    if g.level<2:
        g.trim(pivot+Y*(3.32*s),4.94,.41,.71,BRASS,R,16)
        for a in np.arange(4)*pi/2+.47:
            g.drum(pivot+R@np.array([4.41*cos(a),4.41*sin(a),3.28]),.37,.52,STEEL,R,6)
    g.drum(pivot+Y*(3.04*s),4.1,1.41,IRON,R,12)
    g.drum(pivot+Y*(3.92*s),3.39,.61,STEEL,R,12)
    g.drum(pivot+Y*(4.44*s),1.81,1.23,IRON,R,6)
    g.drum(pivot+Y*(5.02*s),1.04,.32,BRASS,R,9)
    if g.level<2:
        g.drum(pivot+Y*(5.21*s),.58,.28,BLACK,R,6)
    g.bone='cuff'+side
    # A stamped steel cuff moves rigidly with the palm. The inside is still alive.
    base=np.array([17.94,23.43*s,-18.28])
    M=ry(12)
    g.hull(base,[(-4.28,4.12,4.78),(-3.64,4.76,5.36),(2.94,4.76,5.36),
                 (3.73,4.34,5.19)],PAINT,.24,M,front=PLATE)
    g.plate(base+M@np.array([-1.19,s*5.402,-.48]),5.77,5.69,NUMBER if s<0 else VENTS,M@R)
    g.box(base+M@Z*3.7,(9.33,10.54,1.22),IRON,M,b=.24,caps='tip')
    g.plate(base+M@Z*4.36,7.24,8.44,VENTS,M)
    if g.level<2:
        for y in (-4.46,4.46):
            g.box(base+M@np.array([0,y,4.36]),(8.24,.52,.54),STEEL,M,caps='tip')
        g.ferrule(base+M@np.array([0,s*5.16,2.48]),Y*s,.92,.96,BRASS,10)
    # Bearing shells stay on the cuff. The forged tooth and its web pivot
    # about a common pin, separately from both the fingers and the wrist.
    pin=np.array([21.81,27.34*s,-17.06])
    g.drum(pin,2.97,4.21,IRON,R,12,cap=True)
    g.drum(pin+Y*s*2.21,2.24,.66,BRASS,R,14)
    g.drum(pin+Y*s*2.71,1.48,.98,STEEL,R,6)
    g.bone='pincer'+side
    curve=[(21.75,27.79*s,-17.,2.06),(25.65,27.83*s,-15.22,2.59),
           (30.54,26.93*s,-13.49,2.18),(34.64,24.93*s,-13.01,1.82),
           (37.22,22.76*s,-14.09,1.64),(38.36,20.21*s,-16.42,1.27),
           (37.98,18.32*s,-19.37,.79),(36.56,17.27*s,-21.72,.108)]
    g.tube(curve,STEEL,9,2,ref=Y*s,flat=.84,caps='tip')
    g.tube([(21.4,25.93*s,-17.26,1.84),(26.52,26.32*s,-16.39,1.52),
            (30.91,25.21*s,-15.04,1.35),(34.86,23.73*s,-14.09,.97),
            (37.15,22.61*s,-14.66,.63)],GUM,8,2,.16)
    if g.level<2:
        # Inset ridge following the outward cheek of the jaw.
        g.tube([(23.22,29.22*s,-16.44,.45),(25.88,30.22*s,-15.23,.65),
                (30.46,28.96*s,-13.61,.56),(35.,26.53*s,-12.98,.41),
                (38.13,22.86*s,-14.28,.19)],IRON,6,2)
        for x,y,z in [(26.21,30.58,-15.16),(30.38,29.29,-13.64)]:
            g.drum((x,y*s,z),.45,.67,BRASS,R,7)
    rng=np.random.default_rng(75+s)
    for j in range(5):
        crown(g,rng,[23.51+j*2.47,(25.99+.61*sin(j*1.3)-.37*j)*s,-17.12+.52*j],
              X*.26-Y*s*.33-Z,X,.85,1.73+1.55*rng.random(),j,j==2,True)

def spine_plates(g):
    # Each crooked strap is cut separately so the rear end can still bend.
    for j,(x,y,z,w) in enumerate([(-23,.55,-2.01,8.15),(-28,2.27,-6.34,7.33),
                                (-33.,2.87,-10.27,6.14),(-38.,3.41,-14.,4.63)]):
        R=ry(-37)@rx(6*cos(j))
        pt=np.array([x,y,z])
        g.box(pt,(4.92,1.81*w,1.84),IRON,R,.24,caps='tip')
        g.box(pt+R@Z,(3.78,1.74*w,.94),PAINT,R,b=.31,caps='tip')
        # Offset the paint sample on each casting so scars do not repeat.
        for p,n,uv,t in g.parts[g.bone][-1:]:
            uv[:,0]+=(.0028*(j-1.5))
            if j%2:uv[:,1]=.125-uv[:,1]
        for s in [-1,1]:
            g.box(pt+R@np.array([0,s*.84*w,-1.85]),(3.63,1.84,6.57),PLATE,R,caps=False)
            if g.level<2:
                g.drum(pt+R@np.array([0,s*.68*w,1.48]),.62,.61,STEEL,R,6)
    g.tube([(-34,4.34,-14.21,.97),(-39.41,10.47,-13.26,.83),(-46.22,11.5,-17.1,.83),
            (-55.64,8.2,-20.39,.77),(-60.37,4.61,-21.76,.79)],WIRE,8,3)
    P=rz(207)@FWD
    plug=np.array([-60.63,4.61,-21.76])
    g.spin(plug,[(-2.32,1.03),(-1.62,1.12),(-1.1,1.56),(1.29,1.68),(1.69,1.39)],RUBBER,P,10)
    g.drum(plug+P@Z*1.63,1.43,.37,PLUG,P,10)
    if g.level<2:
        for z in (-1.9,-1.26,-.76):
            g.trim(plug+P@Z*z,1.58 if z> -1.4 else 1.21,.62,.23,IRON,P,10)
    for k in (-1,1):
        g.drum(plug+P@np.array([.72*k,0,2.77]),.26,2.34,BRASS,P,6)

def mantle(g):
    receiver(g)
    siren(g)
    relays(g)
    g.bone='cabinet'
    # The cabinet has grown into the mantle. Exposed tendons lash the flanges to the gut.
    g.lump((-11.24,.4,4.09),(11.66,13.94,11.21),SKIN,19,11,.153,ry(-22))
    g.lump((2.13,.3,-5.39),(9.42,12.92,5.02),MUSCLE,12,6,.16)
    g.tube([(-22.,0,1.84,2.97),(-17.18,-.72,10.66,4.11),(-9.7,1.42,15.74,3.16),
            (-4.21,3.11,18.32,2.73),(2.64,4.38,18.04,1.72)],MARROW,10,3,.27)
    for s in [-1,1]:
        g.tube([(-15.72,s*6.8,3.61,4.31),(-10.2,s*11.12,3.94,4.49),(-2.29,s*13.12,1.16,4.44),
                (4.78,s*13.31,-1.93,3.61),(10.51,s*11.47,-4.47,2.56)],SKIN,11,3,.185,phase=s)
        g.tube([(-17.43,s*8.94,2.77,1.93),(-9.43,s*14.36,4.61,1.58),(-.8,s*15.04,-.46,1.44),
                (7.38,s*15.44,-2.04,1.55),(13.31,s*12.1,-3.44,1.21),(15.91,s*9.46,.34,.93)],
                MUSCLE,8,3,.22,phase=s)
        lead(g,[(-16.4,6.11*s,9.),(-22.9,9.55*s,17.61),(-19.24,10.78*s,26.82+s*2.14),
                (-12.36,7.03*s,27.44+s*2.14),(-6.33,3.38*s,22.71),(-5.81,2.87*s,17.64)],.91)
        if g.level<2:
            lead(g,[(-13.65,s*10.23,6.35),(-14.6,s*19.14,12.3),(-10.56,s*24.82,7.97),
                    (-5.21,s*23.92,3.29),(2.19,s*15.42,.65)],.79)
            lead(g,[(-20.65,3.64*s,6.14),(-22.91,6.31*s,13.36),(-22.49,5.71*s,21.64),
                    (-14.24,3.38*s,19.97),(-11.89,2.59*s,14.64)],.55,CORD)
    g.tube([(-7.13,-11.91,4.92,1.9),(-10.54,-15.92,10.41,1.68),
            (-10.49,-16.88,15.81,1.22),(-7.73,-17.07,19.68,1.07)],GUM,8,3,.22)

def model(level):
    out={}
    for part,fn in [('lower',abdomen),('upper',mantle),('head',head)]:
        g=Geometry(level)
        fn(g)
        if part=='lower':
            # Flatten only the underside resting on the floor. Leave thickness
            # under the train so contact triangles survive 1/64-unit rounding.
            for link,group in g.parts.items():
                if link.startswith(('bearing','cuff','pincer')):continue
                for p,*_ in group:
                    z=p[:,2]
                    z[:]=np.where(z< -21,-21+(z+21)*.61,z)
            for link,group in g.parts.items():
                if link.startswith(('bearing','cuff','pincer')):continue
                minz=min(p[:,2].min() for p,*_ in group)
                for p,*_ in group:
                    p[:,2]+=(-24-minz)*np.clip((-p[:,2]-13)/7,0,1)
        out[part]=list(g.chunks())
    return out
