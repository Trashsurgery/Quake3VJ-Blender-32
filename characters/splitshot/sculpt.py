"""Two separately articulated heads share one broad sternum and a common belt."""
from form import *
from face import skull,sculpt
from legs import model_legs
from motion import upper,POSE
from equipment import harness,cuff,weapon

def chest(g):
    g.bone='spine'
    section(g,[(-.42,3.72,5.27),(1.73,4.03,5.65),(3.34,3.99,5.87),
           (5.54,4.14,6.36),(8.72,4.41,7.54),(10.66,4.77,8.96),
           (13.87,4.93,10.99),(15.82,4.39,11.19),(17.13,3.84,10.31),
           (17.81,3.38,9.74),(18.44,2.88,6.97)],LEATHER,28,.81)
    # Interlocking breast panels over the pressure vest.
    for s in [-1,1]:
        gunner=s<0
        skin=SKIN if gunner else TAN
        cloth=CLOTH if gunner else TEAM
        ball(g,(3.74,4.91*s,13.63),(2.07,5.57,3.78),CLOTH if gunner else CHEST,rx(s*6),24,14)
        ball(g,(-3.27,s*5.22,13.76),(1.87,5.61,3.44),cloth,rx(11*s),20,9)
        for j in range(4):
            z=3.49+1.97*j
            w=3.14+.52*j
            g.hull([3.84+.216*j,s*(w/2+.29),z],[(-1.11,.44,w*.37),(-.69,.78,w*.46),
                   (.61,.82,w*.51),(.99,.66,w*.49)],cloth,.57,rx(s*11)@rz(s*9))
        # Both necks share the same profile. Carry the two muscle ridges
        # into the skin so their ends taper inside the collar and jaw.
        def tendons(b,z,a):
            h=np.clip((z-18.49)/3.92,0,1)
            ridge=np.exp(-((abs(a)-(.19+1.19*h))/.30)**2)*sin(pi*h)
            b[:,:2]+=.224*ridge[:,None]*np.c_[np.cos(a),np.sin(a)]
            return b
        c=[.03,s*4.82,0]
        section(g,[(15.78,3.89,4.28),(17.78,3.94,4.44),(18.57,3.36,3.91,.23),
                   (19.56,2.86,3.22,.48),(20.87,2.67,2.73,.64),
                   (22.41,2.28,2.43,.78),(23.7,1.73,1.83,.72)],skin,22,.86,c,detail=tendons)
        section(g,[(16.74,4.07,4.27),(17.31,4.33,4.61),(18.23,3.98,4.51,.21),
                   (18.97,3.53,3.89,.26)],cloth,22,.82,c)
        section(g,[(18.31,3.86,4.37,.36),(18.79,3.74,4.23,.36)],SEAM,22,.79,c)
    g.box([4.48,0,6.79],(1.21,.89,7.31),GUN,b=.32)
    for j in range(4):g.box([5.08,0,4.09+1.39*j],(.33,1.17,.51),GOLD)
    # Layered spine guard on the back, with radiator slots.
    for j in range(5):
        z=3.56+j*1.51
        g.box([-.17*j-3.9,0,z],(1.07,5.74+.73*j,1.47),GUN,b=.49)
        g.box([-.17*j-4.47,0,z],(.24,4.67+.73*j,.57),RUBBER)
    harness(g)

def gun_hand(g,s):
    # The left hand alone closes on the grip. The index tracks the trigger.
    g.bone='pistol'
    section(g,[(-2.14,.62,.77,-.66,s*.48),(-1.82,1.12,.94,-.52,s*.54),
        (-1.12,1.43,1.19,-.34,s*.46),(-.14,1.51,1.29,-.3,s*.41),
        (.48,1.31,1.17,-.46,s*.36),(.79,.89,.86,-.67,s*.17),(.89,.57,.56,-.78,s*.09)],RUBBER,14,.83)
    for j in range(4):
        z=.16-.705*j
        x=1.21-.145*j
        k=1.02-j*.059
        index=j==0

        end=2.053 if index else x+.026
        # Curved finger ends with exposed skin and a separate glove hem.
        cord(g,[(-.64,1.41*s,z-.06),(.33,s*1.56,z), (x,s*1.19,z+.01),
              (end,s*.76,z), (end+.02,s*.39,z-.05)],np.array([.34,.399,.412,.372,.35])*k,RUBBER,9,1,)
        cord(g,[(end,s*.49,z-.05),(end+.034,.01*s,z-.07),
                (end-.047,-.59*s,z-.095),(end-.36,-.89*s,z-.08),(end-.743,-.89*s,z-.048)],
             np.array([.31,.349,.327,.301,.181])*k,SKIN,8,1,)
        g.bone='pistol'
        if g.level<2:
            ball(g,(.35-.087*j,(1.93-.023*j)*s,z),(.328,.162,.257*k),GUN,ry(-7),n=7,m=4)
    cord(g,[(-1.28,-.51*s,.31),(-.86,-1.14*s,.32),(-.23,-1.37*s,.12),(.26,-1.36*s,-.14)],
         [.55,.58,.501,.399],RUBBER,10,2,)
    cord(g,[(.14,-1.37*s,-.1),(.6,-1.37*s,-.36),(1.14,-1.17*s,-.53),(1.36,-.98*s,-.57)],
         [.354,.382,.308,.18],SKIN,9,2,)


def blade_hand(g):
    # Wrap four curved phalanges around the actual hilt and oppose the thumb.
    g.bone='tag_grip'
    section(g,[(-1.71,.58,.43,-.85,-.47),(-1.37,1.11,.83,-.48,-.62),
               (-.74,1.56,.79,-.15,-.85),(-.04,1.62,.77,-.09,-.84),
               (.76,1.52,.78,-.12,-.69),(1.12,1.21,.64,-.29,-.48),(1.29,.88,.45,-.51,-.38)],TAN,20,.85)
    for j in range(4):
        x=1.27-.753*j
        r=(.394,.405,.385,.34)[j]
        z=1.117-.019*j
        points=[(x*.83,-1.07,.29),(x,-1.02,.75),(x,-.54,z),(x,.24,z+.04),
                (x,.94,.73),(x,1.164,.03),(x,1.02,-.61),(x*.967,.56,-.94),(x*.94,.29,-.97)]
        cord(g,points,r*np.array([1.27,1.13,1.04,1.,1.,.97,.88,.82,.53]),TAN,11,2)
    cord(g,[(-1.15,-.95,-.48),(-.62,-1.24,-.97),(.18,-.98,-1.21),(.89,-.34,-1.27),
            (1.01,.36,-1.34),(.76,.88,-1.12),(.49,1.07,-1.0)],
            [.58,.57,.53,.47,.407,.36,.23],TAN,11,3)

def limbs(g,s,side):
    # A common bind space runs down the humerus into the forearm. The
    # half-angle elbow joint keeps its round section when the arm folds.
    g.bone=side+'arm'
    names=list(upper(POSE,0))
    n=[26,18,12][g.level]
    a=np.arange(n)*2*pi/n-pi
    ca,sa=np.cos(a),np.sin(a)
    loop=[]; weights=[]; coords=[]
    for z,d,w,x in [(-16.43,1.67,1.73,0),(-15.13,1.98,1.91,.16),(-13.87,2.34,2.19,.2),
            (-12.57,2.56,2.39,.17),(-11.18,2.56,2.38,.09),(-9.6,2.17,2.21,-.19),(-8.07,2.44,2.36,.073),(-6.74,2.97,2.69,.13),
            (-5.76,3.17,2.92,.15),(-4.4,3.07,2.99,.09),(-3.04,2.98,2.94,0),
            (-2.1,3.26,3.29,0),(-1.11,3.61,3.57,-.04),(.31,3.77,3.6,-.06),
            (1.62,3.49,3.25,-.05),(2.44,2.81,2.76,-.08),(3.18,1.84,1.91,-.18),(3.51,.85,1.09,-.31)]:
        ad=np.arctan2(sa*s,ca)
        def hill(u,width,h,depth):return np.exp(-((ad-u)/width)**2-((z-h)/depth)**2)
        swell=.55*hill(.18,.72,-5.46,1.79)+.39*hill(2.81,.78,-4.65,2.21)
        swell+=.34*hill(1.69,.55,-.61,2.17)-.25*hill(1.04,.22,-5.42,2.1)
        swell+=.22*hill(1.12,.36,-13.46,1.49)-.17*hill(1.98,.31,-13.94,1.71)
        h=z+.58*hill(1.54,.66,-3.14,1.49)-.51*hill(.4,.59,-6.74,1.42)
        taper=1.03 if s<0 else .926
        loop.append(np.c_[(x+(d+swell)*ca)*taper,(w+swell)*sa*taper,h])
        joint=side+('ext' if z<-9.6 else 'elbow' if z==-9.6 else 'arm')
        # At the inside of a deep bend, blend the two intermediate
        # rings toward the crease to avoid folding through the tendon.
        flex=.47*max(0,1-abs(abs(z+9.6)-1.56)/.15)
        weights.append(np.tile([names.index(joint),names.index(side+'elbow'),0,0,1-flex,flex,0,0],(n,1)))
        coords.append(np.c_[np.linspace(0,1,n+1) if s>0 else np.linspace(1,0,n+1),np.full(n+1,(z+16.43)/19.94)])

    p=np.array(loop); uv=np.array(coords); W=np.array(weights)
    ns=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    if s<0:
        g.rings(p,SKIN,ns,weights=W,uv=uv,caps=False)
    else:
        # One shared crease ring. Retain the ink mapping only above the elbow.
        for rows,tile in [(slice(None,6),TAN),(slice(5,None),ARM)]:
            q=uv[rows].copy()
            q[:,:,1]=np.linspace(0.,1.,len(q))[:,None]
            g.rings(p[rows],tile,ns[rows],weights=W[rows],uv=q,caps=False)
        section(g,[(-3.66,3.04,3.02),(-3.44,3.14,3.11),(-2.98,3.11,3.07),(-2.83,3.03,3.)],SEAM,26)
    # Crown of the shoulder, smoothly sharing normals with the last row.
    band=p[-1]; nn=ns[-1]
    xyz=np.vstack([band,band.mean(0)+.21*Z])
    g.emit(xyz,[(n,j,(j+1)%n) for j in range(n)],texture(SKIN if s<0 else TAN,.5+xyz[:,:2]*.31),np.vstack([nn,Z]))
    g.bone=side+'fore'
    cuff(g,s)
    # Continuous skin into the inside of the wrist opening.
    if s<0:
        section(g,[(-9.63,.86,.94),(-9.27,1.25,1.27),(-8.65,1.48,1.52),(-7.34,1.51,1.59)],RUBBER,18)
    else:
        section(g,[(-8.53,.81,.91),(-8.09,1.24,1.26),(-7.52,1.49,1.51),(-7.04,1.62,1.64)],TAN,18)
    if s<0:gun_hand(g,s)
    else:blade_hand(g)

def model(level):
    g=Geometry(level)
    chest(g)
    for s,side in [(-1,'r'),(1,'l')]:limbs(g,s,side)
    weapon(g)
    sculpt(g)
    return dict(lower=model_legs(Geometry(level)),upper=list(g.batches('body',list(upper(POSE,0)))),
                head=skull(Geometry(level)))
