"""Duke's continuous vest, shoulder girdle, bending arms and gloves."""
from form import *
from legs import model_legs
from face import skull
from equipment import harness,weapon,cuff
from motion import POSE,upper

def chest(g):
    g.bone='spine'
    # Section stations meet at the bound neck opening. There is no second
    # chest or neck shell poking through the fabric when seen from behind.
    n=[40,28,20][g.level]
    a=np.arange(n)*2*pi/n-pi
    ca,sa=np.cos(a),np.sin(a)
    def curve(v,e=.82):return np.sign(v)*abs(v)**e
    def band(h,d,w,x=0,e=.82):
        return np.c_[x+d*curve(ca,e),w*curve(sa,e),np.full(n,h)]
    rows=[]
    for z,d,w in [(-.58,2.93,4.02),(.52,3.13,4.45),(1.9,3.52,5.04),(2.71,3.68,5.28),
                  (3.27,3.91,5.57),(4.27,3.72,5.46),(5.23,3.94,5.82),(6.5,3.84,5.89),
                  (7.45,4.2,6.26),(9.58,4.33,7.19),(10.5,4.61,7.67),(11.28,4.82,8.13),
                  (12.76,4.99,8.64),(14.12,4.94,8.91),(15.76,4.42,8.89),(16.88,3.81,7.69)]:
        p=band(z,d,w)
        y=abs(p[:,1])
        pec=np.exp(-((z-13.16)/2.57)**2)
        p[:,0]+=pec*(.87*np.exp(-((y-4)/3.14)**2)-.40*np.exp(-(y/.94)**2))*ca
        p[:,0]+=.14*np.exp(-((z-13.86)/3.57)**2)*np.exp(-((y-4.5)/2.9)**2)*np.maximum(-ca,0)
        p[:,0]-=.28*np.exp(-((z-10.52)/.56)**2)*np.maximum(ca,0)
        p[:,1]+=.41*sa*pec
        p[:,2]-=1.76*max(0,(z-13.95)/2.93)*np.maximum(0,ca)**2.7
        if z<10:p[:,2]+=.34*np.sin(1.28*z+ca*3)*sa+.21*sa**2
        rows.append(p)
    edge=band(18.43,4.31,4.43,.55)
    edge[:,2]-=3.56*np.maximum(0,ca)**2+.87*np.minimum(0,ca)**2
    rows.append(.51*rows[-1]+.49*edge+np.c_[.19*ca,.14*sa,.21*sa**2])
    rows.append(edge)
    g.rings(rows,CLOTH,caps=False)
    ridge=np.c_[ca,sa,.86-.57*ca]
    inset=np.c_[-.31*ca,-.33*sa,.18+.05*ca]
    g.rings([edge,edge+ridge*.19,edge+ridge*.21+inset*.69,edge+inset],SEAM,caps=False)
    throat=[edge+inset]
    for h,d,w,x in [(18.82,3.36,3.92,.36),(19.54,2.87,3.13,.48),
                    (20.36,2.58,2.83,.53),(21.94,2.47,2.6,.66),(22.58,2.09,2.4,.69)]:
        t=band(h,d,w,x,.88)
        f=(h-18.82)/3.76
        t[:,2]-=1.31*max(0,1-f*3)*np.maximum(0,ca)**3
        k=.28*np.exp(-((abs(a)-(.35+1.05*f))/.26)**2)*sin(pi*(.28+.72*f))
        t[:,:2]+=k[:,None]*np.c_[ca,sa]
        t[:,0]+=.23*np.exp(-((abs(t[:,1])-1.9)/1.3)**2)*np.maximum(0,ca)**2*max(0,1-f*3)
        throat.append(t)
    p=np.array(throat)
    normal=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    radial=unit((p-[.69,0,0])*[1,1,0])
    blend=np.clip((p[:,:,2]-19.1)/1.2,0,1)*np.clip((.5-p[:,:,0])/1.4,0,1)
    normal=unit(normal+(radial-normal)*blend[:,:,None])
    g.rings(throat,SKIN,normals=normal,caps=False)
    harness(g)

def fist(g):
    # The unarmed right hand hangs from the cuff. The little finger rolls
    # in first, with the thumb locked across index and middle phalanges.
    g.bone='rhand'
    start=len(g.parts[g.bone])
    section(g,[(-2.66,.94,.61,.17,-.22),(-2.33,1.41,.97,.08,-.19),
        (-1.85,1.495,1.14,.045,-.13),(-1.07,1.55,1.22,.05,-.09),
        (-.43,1.43,1.24,.02,-.01),(.43,1.38,1.21)],RUBBER,16,.83,caps=False)
    for i in range(4):
        x=1.173-.775*i
        z=-2.35+[.05,-.095,.029,.315][i]
        r=[.421,.438,.409,.37][i]
        v=.12*x
        path=[(.86*x,-.746,-.71),(.98*x,-.99,-1.51),(x,-1.24,z+.18),
              (x,-1.097,z-.35),(x,-.59,z-.68),(x,-.12,z-.79)]
        cord(g,path,r*np.array([.78,.92,1.07,1.04,1.,.94]),RUBBER,10,2,caps=False)
        if g.level<2:
            ball(g,(x,-1.539,z+.14),(.301,.176,.36),LEATHER,rx(-9),n=8,m=5)
        cord(g,[path[-1],(.995*x,.28,z-.8),(.96*x,.804+v,z-.65),
             (.92*x,1.093+v,z-.34),(.883*x,1.09+v,z+.04),(.83*x,.791+v,z+.34)],
             r*np.array([.91,.949,.973,.919,.83,.53]),SKIN,10,2,caps='top')
    cord(g,[(.77,.28,-.35),(1.286,.358,-.86),(1.547,.392,-1.382),(1.643,.766,-1.923)],
         [.687,.749,.674,.482],RUBBER,12,2,caps=False)
    cord(g,[(1.629,.705,-1.863),(1.528,1.218,-2.148),(1.245,1.526,-2.361),(.876,1.644,-2.473),
            (.498,1.611,-2.566),(.238,1.529,-2.59),(.095,1.431,-2.602)],
         [.428,.471,.47,.425,.414,.309,.151],SKIN,11,2,caps='top')
    # Slight pronation exposes the knuckles when seen from the front.
    r=ry(-8)@rz(14)
    for j in range(start,len(g.parts[g.bone])):
        v,n,uv,f=g.parts[g.bone][j]
        g.parts[g.bone][j]=v@r.T,n@r.T,uv,f

def hand(g,s):
    if s<0:
        fist(g)
        return
    # The left hand alone closes on the grip. The index tracks the trigger.
    g.bone='tag_grip'
    section(g,[(-2.14,.62,.77,-.66,s*.48),(-1.82,1.12,.94,-.52,s*.54),
        (-1.12,1.43,1.19,-.34,s*.46),(-.14,1.51,1.29,-.3,s*.41),
        (.48,1.31,1.17,-.46,s*.36),(.79,.89,.86,-.67,s*.17),(.89,.57,.56,-.78,s*.09)],RUBBER,14,.83)
    for j in range(4):
        z=.16-.705*j
        x=1.21-.145*j
        k=1.02-j*.059
        index=j==0
        if index:g.bone='trigger'
        end=2.053 if index else x+.026
        # Curved finger ends with exposed skin and a separate glove hem.
        cord(g,[(-.64,1.41*s,z-.06),(.33,s*1.56,z), (x,s*1.19,z+.01),
              (end,s*.76,z), (end+.02,s*.39,z-.05)],np.array([.34,.399,.412,.372,.35])*k,RUBBER,9,1,caps=False)
        cord(g,[(end,s*.49,z-.05),(end+.034,.01*s,z-.07),
                (end-.047,-.59*s,z-.095),(end-.36,-.89*s,z-.08),(end-.743,-.89*s,z-.048)],
             np.array([.31,.349,.327,.301,.181])*k,SKIN,8,1,caps='top')
        g.bone='tag_grip'
        if g.level<2:
            ball(g,(.35-.087*j,(1.93-.023*j)*s,z),(.328,.162,.257*k),GUN,ry(-7),n=7,m=4)
    cord(g,[(-1.28,-.51*s,.31),(-.86,-1.14*s,.32),(-.23,-1.37*s,.12),(.26,-1.36*s,-.14)],
         [.55,.58,.501,.399],RUBBER,10,2,caps=False)
    cord(g,[(.14,-1.37*s,-.1),(.6,-1.37*s,-.36),(1.14,-1.17*s,-.53),(1.36,-.98*s,-.57)],
         [.354,.382,.308,.18],SKIN,9,2,caps='top')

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
        loop.append(np.c_[x+(d+swell)*ca,(w+swell)*sa,h])
        joint=side+('ext' if z<-9.6 else 'elbow' if z==-9.6 else 'arm')
        # At the inside of a deep bend, blend the two intermediate
        # rings toward the crease to avoid folding through the tendon.
        flex=.47*max(0,1-abs(abs(z+9.6)-1.56)/.15)
        weights.append(np.tile([names.index(joint),names.index(side+'elbow'),0,0,1-flex,flex,0,0],(n,1)))
        coords.append(np.c_[np.linspace(0,1,n+1) if s>0 else np.linspace(1,0,n+1),np.full(n+1,(z+16.43)/19.94)])
    g.rings(loop,BICEPS,caps='top',weights=np.array(weights),uv=np.array(coords))
    g.bone=side+'fore'
    cuff(g,s)
    hand(g,s)

def model(level):
    g=Geometry(level)
    chest(g)
    for s,side in [(-1,'r'),(1,'l')]:limbs(g,s,side)
    weapon(g)
    return dict(lower=model_legs(Geometry(level)),upper=list(g.batches('body',list(upper(POSE,0)))),
                head=skull(Geometry(level)))
