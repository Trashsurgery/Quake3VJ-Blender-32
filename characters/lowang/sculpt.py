"""Torso, shoulders, arms and gripping hands. Personal gear lives in equipment.py."""
from form import *
from legs import model_legs
from face import skull
from identity import DUKE
from equipment import harness,weapon,cuff
from motion import POSE,SCALE,upper

def chest(g):
    # Sculpt the shoulders, trapezius, neck, pectorals and abdomen from a
    # single contour, preserving a separate patch for the painted dragon.
    g.bone='spine'
    n=72
    a=np.arange(n)*2*pi/n-pi
    def sh(x):return np.sign(x)*np.abs(x)**.83
    table=np.array([(-.86,3.6,5.02,0),(.55,3.89,5.4,0),(2.31,3.93,5.37,0),
       (3.63,3.72,5.43,0),(5.41,3.74,5.64,0),(7.42,4.04,6.12,0),
       (8.9,4.34,6.86,0),(10.63,4.64,7.48,0),(12.5,4.73,8.2,0),
       (14.56,4.72,8.84,0),(15.97,4.32,8.9,0),(16.94,3.88,7.81,0),
       (17.72,3.36,5.57,0),(18.56,2.86,3.71,0),(19.2,2.74,3.07,.17),
       (20.24,2.6,2.86,.46),(21.94,2.47,2.6,.66),(22.58,2.09,2.4,.69)])
    rows=[]
    for z in np.linspace(-.86,22.58,62):
        d,w,c=[np.interp(z,table[:,0],line) for line in table.T[1:]]
        x=c+d*sh(np.cos(a))
        y=w*sh(np.sin(a))
        t=abs(y)
        def bump(mid,sw,h,sh):return np.exp(-((t-mid)/sw)**2-((z-h)/sh)**2)
        forward=np.clip(np.cos(a)*2.,0,1)
        pec=1.48*bump(4.81,3.27,13.42+.09*(t-3.8),2.37)
        pec+=.43*bump(2.7,2.71,13.22,2.11)-.27*bump(0,.53,13.56,2.36)
        pec-=.14*bump(3.65,3.09,10.65+.06*t,.42)
        pec+=.38*bump(3.36,3.18,16.22+.13*t,.55)
        absx=sum((.54+.045*j)*bump(1.46+.081*j,1.49,3.48+1.96*j+.08*t,.879) for j in range(4))
        absx+=sum(.47*bump(4.35+.3*j,1.13,5.67+2*j-.36*(t-4),1.36) for j in range(3))
        absx-=.18*bump(0,.39,6.51,4.14)
        x+=forward*(pec+absx)
        x-=np.clip(-np.cos(a)*2.,0,1)*(.63*bump(5.41,2.97,13.71+.23*(t-5.),3.68)-.19*bump(0,.76,11.,6.76))
        h=np.clip((z-16.65)/5.3,0,1)
        k=.25*np.exp(-((abs(a)-(.20+1.14*h))/.30)**2)*sin(pi*h)
        rows.append(np.c_[x+k*np.cos(a),y+k*np.sin(a),np.full_like(x,z)])
    p=np.array(rows)
    ns=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    def closed(a):return np.concatenate([a,a[:,:1]],axis=1)
    x,y,z=closed(p).transpose(2,0,1)
    patch=(x[:-1,:-1]>.0)&(y[:-1,:-1]<-.1)&(z[:-1,:-1]>9.)&(z[:-1,:-1]<17.45)
    ink=np.stack([np.clip((y+8.)/8.,.006,.994),np.clip((z-10.59)/6.15,.006,.994)],axis=2)
    plain=np.stack(np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,len(p))),axis=2)
    for k in range(0,len(p)-1,11):
        for tile,mask,tex in [(SKIN,~patch,plain),(CHEST,patch,ink)]:
            if mask[k:k+11].any():
                g.rings(p[k:k+12],tile,ns[k:k+12],caps=False,mask=mask[k:k+11],uv=tex[k:k+12])
    for s in [-1,1]:
        xx=np.interp(12.32,p[:,0,2],[np.interp(5.22,row[18:55,1],row[18:55,0]) for row in p])
        ball(g,(xx-.064,s*5.22,12.32),(.155,.32,.25),SHADOW,rz(28*s))
    harness(g)

def fist(g):
    # The unarmed right hand hangs from the cuff. The little finger rolls
    # in first, with the thumb locked across index and middle phalanges.
    g.bone='rhand'
    start=len(g.parts[g.bone])
    section(g,[(-2.66,.94,.61,.17,-.22),(-2.33,1.41,.97,.08,-.19),
        (-1.85,1.495,1.14,.045,-.13),(-1.07,1.55,1.22,.05,-.09),
        (-.43,1.43,1.24,.02,-.01),(.43,1.38,1.21)],SKIN,16,.83)
    for i in range(4):
        x=1.173-.775*i
        z=-2.35+[.05,-.095,.029,.315][i]
        r=[.421,.438,.409,.37][i]
        v=.12*x
        path=[(.86*x,-.746,-.71),(.98*x,-.99,-1.51),(x,-1.24,z+.18),
              (x,-1.097,z-.35),(x,-.59,z-.68),(x,-.12,z-.79)]
        cord(g,path+[(.995*x,.28,z-.8),(.96*x,.804+v,z-.65),
             (.92*x,1.093+v,z-.34),(.883*x,1.09+v,z+.04),(.83*x,.791+v,z+.34)],
             r*np.array([.78,.92,1.07,1.04,1.,.94,.949,.973,.919,.83,.53]),SKIN,10,2)
    cord(g,[(.77,.28,-.35),(1.286,.358,-.86),(1.547,.392,-1.382),(1.643,.766,-1.923),(1.528,1.218,-2.148),(1.245,1.526,-2.361),(.876,1.644,-2.473),
            (.498,1.611,-2.566),(.238,1.529,-2.59),(.095,1.431,-2.602)],
         [.687,.749,.674,.482,.471,.47,.425,.414,.309,.151],SKIN,11,2)
    # Slight pronation exposes the knuckles when seen from the front.
    r=ry(-8)@rz(14)
    for j in range(start,len(g.parts[g.bone])):
        v,n,uv,f=g.parts[g.bone][j]
        g.parts[g.bone][j]=v@r.T,n@r.T,uv,f


def blade_hand(g):
    g.bone='tag_grip'
    section(g,[(-1.71,.58,.43,-.85,-.47),(-1.37,1.11,.83,-.48,-.62),
               (-.74,1.56,.79,-.15,-.85),(-.04,1.62,.77,-.09,-.84),
               (.76,1.52,.78,-.12,-.69),(1.12,1.21,.64,-.29,-.48),(1.29,.88,.45,-.51,-.38)],SKIN,20,.85)
    for j in range(4):
        x=1.27-.753*j
        r=(.394,.405,.385,.34)[j]
        z=1.117-.019*j
        points=[(x*.83,-1.07,.29),(x,-1.02,.75),(x,-.54,z),(x,.24,z+.04),
                (x,.94,.73),(x,1.164,.03),(x,1.02,-.61),(x*.967,.56,-.94),(x*.94,.29,-.97)]
        cord(g,points,r*np.array([1.27,1.13,1.04,1.,1.,.97,.88,.82,.53]),SKIN,11,2)
    cord(g,[(-1.15,-.95,-.48),(-.62,-1.24,-.97),(.18,-.98,-1.21),(.89,-.34,-1.27),
            (1.01,.36,-1.34),(.76,.88,-1.12),(.49,1.07,-1.0)],
            [.58,.57,.53,.47,.407,.36,.23],SKIN,11,3)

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
        loop.append(np.c_[(x+(d+swell)*ca)*.881,(w+swell)*sa*.881,h])
        joint=side+('ext' if z<-9.6 else 'elbow' if z==-9.6 else 'arm')
        # At the inside of a deep bend, blend the two intermediate
        # rings toward the crease to avoid folding through the tendon.
        flex=.47*max(0,1-abs(abs(z+9.6)-1.56)/.15)
        weights.append(np.tile([names.index(joint),names.index(side+'elbow'),0,0,1-flex,flex,0,0],(n,1)))
        coords.append(np.c_[np.linspace(0,1,n+1) if s>0 else np.linspace(1,0,n+1),np.full(n+1,(z+16.43)/19.94)])

    p=np.array(loop); uv=np.array(coords); W=np.array(weights)
    ns=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    for rows,tile in [(slice(None,6),SKIN),(slice(5,None),ARM if s<0 else SKIN)]:
        q=uv[rows].copy()
        q[:,:,1]=np.linspace(0.,1.,len(q))[:,None]
        g.rings(p[rows],tile,ns[rows],weights=W[rows],uv=q,caps=False)
    if s>0:
        section(g,[(-3.66,2.92,2.92),(-3.42,2.99,2.99),(-2.97,2.97,2.95),(-2.83,2.89,2.89)],SEAM,26)
    xyz=np.vstack([p[-1],p[-1].mean(0)+.21*Z])
    g.emit(xyz,[(n,j,(j+1)%n) for j in range(n)],texture(SKIN,.5+xyz[:,:2]*.31),np.vstack([ns[-1],Z]))
    g.bone=side+'fore'
    cuff(g,s)
    section(g,[(-8.82,.87,.91),(-8.09,1.24,1.26),(-7.52,1.49,1.51),(-7.04,1.62,1.64)],SKIN,18)
    if s<0:fist(g)
    else:blade_hand(g)

def model(level):
    g=Geometry(level)
    chest(g)
    for s,side in [(-1,'r'),(1,'l')]:limbs(g,s,side)
    weapon(g)
    return dict(lower=model_legs(Geometry(level)),upper=list(g.batches('body',list(upper(POSE,0)))),
                head=skull(Geometry(level)))
