"""Belt, cloth, articulated knees, independent footwear and tread."""
from form import *
from identity import DUKE
from motion import lower, POSE

def trousers(g,s):
    # Each leg ends at the same U-shaped inseam, with half the waistband
    # above it. Only the two outer arcs continue up to the belt. No inner
    # hip caps or overlapping seat shells remain under the denim.
    side='r' if s<0 else 'l'
    names=list(lower(POSE,0))
    n=[24,16,12][g.level]
    a=np.arange(n)*2*pi/n
    ca,sa=np.cos(a),np.sin(a)*s
    def shape(x,e=.86):return np.sign(x)*np.abs(x)**e
    front,outer=shape(ca),shape(sa)
    loops=[]; weights=[]
    def bind(key,part=0,other='pelvis'):
        w=np.broadcast_to(part,(n,))
        return np.column_stack([np.full(n,names.index(side+key)),np.full(n,names.index(other)),
                    np.zeros((n,2)),1-w,w,np.zeros((n,2))])
    def leg(d,w,z):
        return np.c_[d*front,s*(3.23+outer*np.where(sa<0,w*.908,w)),np.full(n,z)]
    for z,d,w in [(-15.21,1.73,1.81),(-14.28,2.38,2.33),(-13.31,2.81,2.53),(-12.90,2.54,2.42),
               (-12.34,2.85,2.56),(-11.68,2.58,2.47),(-11.11,2.85,2.56),(-10.41,2.77,2.62),
               (-8.67,3.12,2.99),(-7.64,3.22,3.14),(-6.38,3.33,3.23),(-5.28,3.43,3.31)]:
        p=leg(d,w,z)
        wave=np.sin(1.9*z+2.9*a*s)
        bend=np.exp(-((z+11.43)/2.52)**2)
        p[:,2]+=bend*(.47*np.sin(a*s+.79*z)+.15*wave)
        p[:,0]+=.24*bend*np.maximum(ca,0)*wave
        loops.append(p)
        if z==-5.28:
            weights.append(bind('pocket',.42*np.maximum(-sa,0),side+'yoke'))
        else:weights.append(bind('pants',np.clip((z+7.64)/2.36,0,1),side+'pocket'))
    # Close the halves along a scooped centre seam. Ease out the seat on
    # either side of the seam and gather the front beneath the buckle.
    arc=np.maximum(0,sa)
    waist=np.c_[front*(4.03+.25*arc)-.08-.36*np.exp(-((arc-.48)/.35)**2)*np.maximum(-ca,0),
                s*6.34*shape(arc),-1.94+.64*arc-2.21*np.maximum(-sa,0)**1.69]
    waist[abs(sa)<1.e-6,1]=0
    for f,weight in [(.32,.04),(.68,.56)]:
        p=(1-f)*leg(3.43,3.31,-5.28)+f*waist
        p[:,0]+=(.48*front-.14)*np.maximum(0,sa+.52)*sin(pi*f)
        p[:,1]+=s*(.12*sa+.41*np.maximum(0,-sa)**1.6)*sin(pi*f)
        loops.append(p)
        weights.append(bind('yoke',weight+.105*np.maximum(-sa,0)))
    seam=len(loops)
    loops.append(waist)
    weights.append(bind('yoke',1.))
    for z,d,w in [(-.21,4.17,6.36),(.46,4.08,6.19),(1.31,3.94,5.84)]:
        loops.append(np.c_[d*shape(ca,.77),s*w*shape(sa,.77),np.full(n,z)])
        loops[-1][abs(sa)<1.e-6,1]=0
        weights.append(bind('yoke',1.))
    mask=np.ones((len(loops)-1,n),bool)
    mask[seam:]=s*np.sin(a+pi/n)>0
    p=np.array(loops)
    N=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    medial=sa<=1.e-6
    N[seam,medial]=unit(np.c_[ca[medial],np.zeros(sum(medial)),np.minimum(sa[medial],0)])
    N[seam+1:,[0,n//2],1]=0
    # Roll the light around the fold instead of carrying a diagonal
    # highlight across a straight line between the two upper leg rows.
    for j,f in [(seam-1,.64),(seam-2,.31)]:
        k=f*ca**4
        dest=unit(np.c_[ca,s*sa,.47*np.minimum(sa,0)])
        N[j]=unit(N[j]+k[:,None]*(dest-N[j]))
    # Mirror the twill at the gusset so both sides share the same texels.
    u,v=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,len(loops)))
    g.rings(loops,PANTS,N,caps=False,uv=np.stack([u if s>0 else 1-u,v],axis=-1),
            mask=mask,weights=np.array(weights))
    if g.level<2:
        cord(g,[(.2,s*3.23,-5.48),(.29,s*3.07,-8.44),
                (.23,s*2.54,-11.41),(.26,s*2.26,-13.8)],.106,FOLD,6,2,caps=False)
    if DUKE:
        # Cut the two leather straps to match the narrower inside leg.
        for z,r,key in [(-5.28,3.64,'pocket'),(-7.86,3.43,'pants')]:
            rows=[leg(r+e,r-.093+e,z+h) for h,e in [(-.57,-.41),(-.42,0),(.4,.06),(.54,-.39)]]
            belt=bind(key) if key=='pants' else bind('pocket',.42*np.maximum(-sa,0),side+'yoke')
            g.rings(rows,LEATHER,weights=np.array([belt]*4),caps=False)
        g.bone=side+'pocket'
        R=rz(67*s)
        c=np.array([1.38,6.47*s,-6.38])
        if s<0:
            g.hull(c,[(-3.52,.66,1.32),(-1.8,.79,1.74),(2.5,.93,1.86)],TEAM,.32,R)
            g.box(c+R@np.array([0,0,2.45]),(1.84,3.9,.47),GUN,R)
            g.box(c+R@np.array([0,-1.,3.25]),(1.36,2.2,2.14),RUBBER,R@rx(25))
            g.box(c+R@np.array([.93,0,1.68]),(.27,1.23,2.1),LEATHER,R)
            g.drum(c+R@np.array([1.08,0,.95]),.27,.13,BRASS,R@FWD,10)
        else:
            for j in (-1,1):
                p=c+R@np.array([0,j*1.14,0])
                g.box(p,(1.7,2.21,4.28),TEAM,R,.32)
                g.box(p+R@np.array([.17,0,1.26]),(1.91,2.19,1.97),LEATHER,R,.31)
                g.drum(p+R@np.array([1.14,0,.92]),.23,.15,STEEL,R@FWD,10)
def calf(g,s):
    # Keep cloth inside the boot shaft. The pad sits over two elastic bands.
    section(g,[(-7.75,2.02,2.06,-.23),(-5.81,2.39,2.31,-.22),(-4.29,2.74,2.62,-.34),
           (-2.75,2.51,2.43),(-1.2,2.68,2.45),(.38,2.5,2.33),(1.44,1.94,1.83)],PANTS,18,.8,caps=False)
    section(g,[(-15.4,1.89,1.94),(-12.97,2.07,2.01),(-11,2.15,2.11),(-9.57,2.36,2.21),
               (-6.48,2.59,2.64,-.25),(-5.49,2.87,2.81,-.26),(-5.31,2.46,2.48,-.26)],LEATHER,18,.77,caps=False)
    for z,r in [(-12.34,2.32),(-6.09,2.94)]:
        section(g,[(z-.59,r-.31,r-.27),(z-.46,r,r),(z+.33,r+.03,r+.09),(z+.49,r-.26,r-.26)],RUBBER,16,.8,(-.18,0,0),caps=False)
        R=rz(s*61)
        p=np.array([-.18,0,z])+R[:,0]*r
        g.box(p,(.39,1.79,1.13),GUN,R)
        g.block(p+.23*R[:,0],(.096,1.19,.62),BRASS,R)
    for z in (-2.21,-.12):
        section(g,[(z-.49,2.62,2.31),(z-.39,2.89,2.76),(z+.31,2.87,2.78),(z+.48,2.42,2.31)],RUBBER,16,.83,caps=False)
    ball(g,(1.91,0,-.32),(1.43,2.61,2.79),LEATHER,n=12,m=7)
    g.hull([2.96,0,-.05],[(-2.09,.36,1.02),(-1.04,.62,1.89),(1.17,.68,1.98),(2.1,.45,1.29)],GUN,.37)
    for j in (-1,0,1):g.block((3.61,0,.06+j*.76),(.26,2.67-.32*abs(j),.32),RUBBER)
    for k in (-1,1):
        for z in (-1.39,1.43):
            g.spin((3.51,k*1.04,z),[(-.23,.145),(.049,.161),(.121,.106)],BRASS,FWD,8,'top')
    if g.level<2:
        for j in range(5):
            z=-11.54+j*1.04
            for k in [-1,1]:
                x=2.02+.067*j
                cord(g,[(x,k*1.04,z),(x+.39+.082*k,0,z+.47),(x+.081,-k*1.04,z+.9)],
                     .109,SOLE2,6,1,caps=False)
        for k in (-1,1):
            cord(g,[(1.86,1.17*k,-11.92),(2.17,1.17*k,-9.32),(2.12,1.17*k,-6.28)],
                 .21,LEATHER,8,2,caps=False)
            if g.level==0:
                for j in range(6):
                    g.spin([1.95+.063*j,k*1.081,-11.54+j*1.009],[(-.18,.179),(.1,.162)],GUN,FWD,7,'top')

def boot(g,s):
    section(g,[(-3.,4.93,2.58,1.99),(-2.46,5.13,2.79,1.96),(-2.1,5.04,2.74,1.93)],RUBBER,18,.57)
    section(g,[(-2.34,5.09,2.7,1.94),(-1.04,4.9,2.62,1.86),(-.42,4.57,2.51,1.63),
              (.09,3.24,2.33,.58),(1.76,2.41,2.23,.04),(2.96,2.12,2.06,.06)],LEATHER,20,.64,caps='top')
    section(g,[(-2.36,1.78,2.74,5.33),(-1.48,1.67,2.7,5.32),(-.68,1.39,2.41,5.18),(-.16,1.07,2.15,4.91),
              (-.07,.85,1.87,4.8)],GUN,16,.57,caps='top')
    if g.level<2:
        section(g,[(-2.38,5.06,2.66,1.96),(-2.19,5.18,2.82,1.96),(-2.07,5.05,2.7,1.96)],LEATHER,20,.57,caps=False)
    # The original end lugs remain the contact envelope on a rolled foot.
    for j in (0,6):g.box([-2.19+j*1.38,0,-2.91],(.83,5.57 if g.level<2 else 5.437,.78),SOLE)
    for j in ([1,2,3,4,5] if g.level<2 else [2,4]):
        for k in (-1,1):
            g.block([-2.19+j*1.38,k*1.43,-2.98],(.87,2.42,.64),SOLE,rz(-13*k))
def model_legs(g):
    g.bone='pelvis'
    section(g,[(.1,4.34,6.45),(.38,4.46,6.47),(2.18,4.39,6.12),(2.48,4.19,5.94)],LEATHER if DUKE else CLOTH,24,.73)
    if DUKE:
        badge(g,[4.65,0,1.26],1.66)
        for s in [-1,1]:
            for i in range(3):
                R=rz(s*(34+i*25))
                p=R@np.array([4.52+.96*i,0,1.23])
                g.box(p,(1.23,2.06,2.82),TEAM,R,.34)
                g.block(p+.68*R[:,0],(.36,1.,2.36),RUBBER,R)
                g.spin(p+.94*R[:,0],[(-.16,.209),(.078,.21)],BRASS,R@FWD,8,"top")
    else:
        ball(g,[4.21,2.61,1.42],(1.13,1.76,1.57),CLOTH,ry(-14))
        for j in [0,1]:
            cord(g,[(4.34,2.51,1.59),(4.85,3.4+j*1.4,.91),(5.,4.4+j*1.7,-1.27),(4.55,5.7+j*1.81,-4.06-j*2.19)],
                  [.64,.89,.87,.69],CLOTH if not j else SEAM,10,3,flat=.38,ref=Y)
    for s,side in [(-1,'r'),(1,'l')]:
        g.bone=side+'thigh'
        trousers(g,s)
        g.bone=side+'shin'
        calf(g,s)
        g.bone=side+'foot'
        boot(g,s)
    return list(g.batches('stride',list(lower(POSE,0))))
