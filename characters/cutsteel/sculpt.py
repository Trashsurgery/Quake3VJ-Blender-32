"""Torso, shoulders, arms and gripping hands. Personal gear lives in equipment.py."""
from form import *
from legs import model_legs
from face import skull
from equipment import harness,weapon,cuff
from motion import POSE,SCALE,upper
from iron import pauldrons,bell,pine

def chest(g):
    g.bone='spine'
    base=SKIN
    # Build the back, flanks, obliques and abdomen as one continuous casting.
    # The centre is hidden by the piston. Avoid nested spheres behind it.
    def relief(b,h,a):
        y=np.abs(b[:,1])
        b[:,0]+=np.maximum(0,np.cos(a))**2*(.68*np.exp(-((y-2.64)/1.72)**2)
            *np.sin((h-2.41)*pi/2)**2+.53*np.exp(-((y-4.4)/1.4)**2)*np.exp(-((h-7.)/4)**2))
        b[:,0]-=np.minimum(0,np.cos(a))**2*.43*np.exp(-((y-3.88)/1.77)**2-((h-12.3)/4.2)**2)
        return b
    section(g,[(1.48,3.41,4.55),(1.85,3.57,4.77),(2.38,3.77,4.91),(3.52,3.85,5.43),(4.42,3.69,5.53),(5.41,3.96,5.76),(6.4,3.72,5.87),
           (7.42,4.04,6.12),(8.9,4.34,6.86),(10.63,4.64,7.48),(12.5,4.73,8.2),(14.56,4.72,8.84),
           (15.97,4.32,8.9),(16.94,3.88,7.51),(17.72,3.36,5.1),(18.56,2.86,3.31)],base,34,.8,detail=relief,caps=False)
    section(g,[(-.95,3.16,4.21),(1.93,3.72,4.96),(2.66,3.83,5.26)],CLOTH,24,.79)
    # Neck meets both the jaw and the trapezius at the rotating head tag.
    section(g,[(15.24,4.11,6.84),(16.65,4.14,6.5),(17.59,3.66,5.2),(18.84,2.78,3.42),
               (20.24,2.6,2.86,.46),(21.94,2.47,2.6,.66),(22.58,2.09,2.4,.69)],SKIN,24,.88)
    for s in [-1,1]:
        ball(g,(3.38,3.74*s,13.54),(1.98,4.64,3.19),base if s==1 else CHEST,rx(6*s),22,13)
        cord(g,[(.41,s*2.17,21.86),(1.42,s*2.16,19.97),(3.27,1.46*s,17.41),(3.84,s*.73,16.59)],
             [.461,.48,.35,.21],SKIN,10)
        for j in range(2):
            z=4.57+j*2.04
            cord(g,[(3.1,s*4.27,z-1.24),(3.59,s*3.76,z-.41),(3.65,s*3.61,z+.52),
                    (3.11,s*4.86,z+1.65)],[.11,.52,.46,.18],SKIN,8,caps=False)
        cord(g,[(3.91,.16*s,16.12),(4.11,2.26*s,16.72),(3.49,s*4.45,16.91),(2.27,s*7.61,16.51)],
             [.17,.34,.36,.17],SKIN,10)
    harness(g)

def hand(g,s):
    # Local Y runs from little finger to index on the sword. The glove's
    # heel leans back into its wrist, leaving the blade-side thumb free.
    wrist=[(1.62,1.33,1.34,-.16),(2.23,1.19,1.18)] if s<0 else [
        (1.61,1.32,1.35,-.16,-.38),(2.47,1.16,1.10,0.,-.78)]
    palm=[(-1.16,.53,1.02,-.68),(-.51,.69,1.52,-.96),(.32,.78,1.61,-.92),
          (1.01,1.16,1.62,-.52)] if s<0 else [
          (-.75,.36,1.02,-.91),(-.22,.41,1.42,-.98),(.49,.52,1.52,-1.02),
          (1.03,.88,1.51,-.74,-.16)]
    section(g,[*palm,*wrist],LEATHER,14,.72)
    for i in range(4):
        y=s*(1.13-.745*i)
        z=.112*abs(i-1)
        r=[.407,.421,.393,.354][i]
        knuckles=[(-1.04,y,.41),(-1.19,y,-.41)] if s<0 else [
            (-1.01,y*.86,.93),(-1.3,y,.44),(-1.38+.047*i,y,-.38+z),(-1.19,y,-.76+z)]
        cord(g,[*knuckles,(-.79,y,-.97+z),(.09,y,-1.19+z),
                (.91,y,-.88+z),(1.19,y,-.19+z),(1.09,y,.56)],
              np.array(([1.04,1.1] if s<0 else [.76,.99,1.10,1.])+[1.,1.,.96,.91,.77])*r,GUN,7,1,caps='top')
        if s>0:
            # Four raised backs follow the arc of the knuckles. The index
            # has a brass keeper directly behind the guard.
            mat=BRASS if i==0 else STEEL
            dx=.047*i
            g.hull([dx,y,z],[(-.62,.13,.243,-1.57),(-.34,.156,.316,-1.737),
                  (.12,.129,.31,-1.719),(.52,.092,.242,-1.568)],mat,.48)
            if g.level==0:
                g.drum([-1.877+dx,y,z-.18],.134,.087,GUN,rz(180)@FWD,7,'top')
        # Separate rectangular knuckle plates. The thumb crosses the index.
        if g.level==0:
            g.box([.24,y,-1.47+z],[.88,.61,.235],BRASS if i==0 else STEEL,ry(-9),.29)
        else:
            g.plate([.24,y,-1.563+z],.74,.55,BRASS if i==0 else STEEL,ry(171))
    cord(g,[(-.26,s*1.07,1.24),(.62,s*1.31,1.12),(1.22,s*.96,.67),(1.36,.37*s,.49),
            (1.37,-.26*s,.26)],[.56,.55,.52,.47,.374],LEATHER,9,2)
    g.stud([1.76,.29*s,.47],.312,.11,BRASS,FWD,8,PIN)
def limbs(g,s,side):
    w=SCALE
    g.bone=side+'arm'
    tile=ARM if s<0 else SKIN
    def muscles(b,z,a):
        flex=np.exp(-((z+5.7)/2.16)**2)
        b[:,0]+=(.44*np.maximum(0,np.cos(a))**3-.33*np.maximum(0,-np.cos(a))**2)*flex
        return b*[w,w,1]
    section(g,[(-10.88,1.39,1.54),(-9.67,2.09,2.16),(-8.54,2.27,2.23),(-7.62,2.76,2.61),
               (-6.07,3.09,2.81),(-4.74,3.16,2.93),(-3.12,2.96,2.95),(-1.24,3.54,3.44),
               (.12,3.58,3.49),(1.73,3.21,3.03),(2.88,2.29,2.36),(3.51,1.09,1.36)],tile,24,.92,
               detail=muscles,caps='bottom')
    if s>0:
        section(g,[(-3.76,2.99,2.95),(-2.79,2.99,2.98)],SEAM,18,caps=False)
    g.bone=side+'fore'
    section(g,[(-8.96,1.26,1.21),(-7.93,1.51,1.48),(-6.62,1.7,1.71),(-4.93,2.09,1.96),
           (-3.39,2.69,2.26),(-1.84,2.8,2.44),(-.69,2.39,2.35),(.37,2.16,2.12),(1.21,1.58,1.67)],SKIN,20,.88,
           detail=lambda b,z,a:b*[w,w,1],caps='top')
    cuff(g,s)
    g.spin(-8.51*Z,[(-.66,1.29),(-.21,1.61),(.31,1.51)],LEATHER,I,14,False)
    g.bone=side+'hand'
    hand(g,s)
def model(level):
    g=Geometry(level)
    # Preserve the triangle budget for the cutters and facial casting.
    g.level=min(level+1,2)
    chest(g)
    g.level=level
    for s,side in [(-1,'r'),(1,'l')]:limbs(g,s,side)
    weapon(g)
    pauldrons(g)
    bell(g)
    g.level=min(level+1,2)
    pine(g)
    return dict(lower=model_legs(Geometry(level)),upper=list(g.batches('body',list(upper(POSE,0)))),
                head=skull(Geometry(level)))
