"""Walking rootstock, twin crimson lips, two banks of worn enamel."""
from flower import *
from motion import lower,upper,POSE,ROOTS,PALATE

def talon(g,side,key):
    # Weight-bearing heel and a fluted ankle. The underside has a broad,
    # flat contact patch. Raised digits fold inward from the fleshy palm.
    section(g,[(-2.07,2.13,1.88,.36),(-1.79,2.62,2.21,.38),(-.96,2.92,2.54,.45),
           (.13,2.66,2.32,.24),(1.25,1.91,1.87,.03),(2.22,1.56,1.49,-.18),
           (2.9,1.08,1.15,-.32)],BARK,16,.86,caps='soft')
    for j in (-1,0,1):
        g.bone=key+'toe'+str(j+1)
        rot=rz(31*j+2*side)
        reach=6.68-abs(j)*1.23-.26*j*side
        def p(x,z,y=0):return rot@np.array([x,y,z])
        # Slightly divergent knuckles, callus, cuticle and a recurved horn.
        tendril=[p(.2,.79),p(1.66,.68),p(2.71,.26),p(reach-1.9,-.26),
                 p(reach-.87,-.4),p(reach+.12,-.93)]
        cord(g,tendril,[1.11,1.18,1.04,.86,1.05,.58],VINE if j else THORN,
             9,1,rough=.058,phase=j+side)
        pad=[(-2.07,.89,.54,.13),(-1.83,1.4,.88,.07),(-1.52,1.47,.94,.01),
             (-.96,1.24,.85,-.12),(-.43,.81,.69,-.23)]
        if g.level>0:pad=[pad[0],pad[2],pad[4]]
        section(g,pad,BARK,9,.87,p(reach-.47,0),rot,caps='soft')
        cord(g,[p(reach-1.52,-.41),p(reach-.74,-.37),p(reach-.21,-.49),p(reach+.08,-.75)],
             [.61,.97,.92,.68],BUD,9,1,flat=.89,caps=False)
        hook=.22*side+.095*j
        cord(g,[p(reach-.65,-.49),p(reach-.07,-.53),p(reach+.54,-.66,hook*.32),
                p(reach+1.14,-1.04,hook*.57),p(reach+1.54,-1.51,hook*.82),p(reach+1.75,-1.94,hook)],
            [.59,.74,.64,.44,.235,.084],TEETH,9,1,flat=.91)
        if g.level<2 or j==0:cord(g,[p(.59,1.53),p(1.66,1.79),p(2.71,1.245),p(reach-1.9,.533),p(reach-.87,.563)],
             [.28,.229,.20,.16,.103],VEIN,5,1)
        if g.level==0:
            ball(g,p(reach-.86,.44),(.28,.27,.21),ROSE,rot,7,5)
    g.bone=key+'root'
    cord(g,[(-.06,-.22,.68),(-2.23,0.,-.31),(-2.68,.21,-1.1),(-3.81,.46,-1.63)],
         [1.2,.81,.64,.15],THORN,10)
    for s in (-1,1):
        cord(g,[(-.64,s*.83,2.46),(-1.38,s*1.29,1.01),(-1.55,s*1.72,-.76),(-.47,s*1.91,-1.8)],
             [.28,.56,.57,.21],THORN,7,2)
def roots(g):
    g.bone='bulb'
    # The sutures and vertical fluting continue down from the toothed seed pod.
    section(g,[(-10.32,3.26,3.74,-1.59),(-9.63,5.36,6.3,-1.78),
        (-8.1,6.79,9.1,-1.99),(-4.86,8.15,10.03,-1.74),(-2.71,7.47,9.88,-1.63),
        (2.13,6.51,9.02,-2.15),(4.61,5.61,7.33,-2.28)],BLOOD,24)
    for j in range(0,10,1 if not g.level else 2):
        R=rz(79+j*22.36)
        def p(x,z):return R@np.array([x,0,z])+[-1.67,0,0]
        path=[p(2.51,-9.15),p(5.86,-8.61),p(8.75,-5.71),p(8.7,-2.38),p(7.21,.47)]
        cord(g,path,[.81,1.33,1.73,1.56,.42],MEAT if j%3 else GUM,8,1,rough=.08)
    for i,(name,u,s) in enumerate(ROOTS):
        g.bone=name+'stock'
        section(g,[(-13.04,1.32,1.47),(-11.67,2.26,2.48),(-9.61,2.11,2.21,.43),
                (-7.23,1.98,1.93,.52),(-3.91,2.42,2.73),(-1.15,3.32,3.03),(.61,3.41,2.83),
                (2.51,2.06,2.09)],MEAT,14,caps='soft')
        for j in range(3):
            R=rz(120*j)
            path=[R@[x,.45*sin(z),z] for x,z in [(1.43,1.33),(2.91,-2.03),(1.68,-5.64),(2.01,-8.36),(1.18,-11.71)]]
            cord(g,path,[1.18,1.06,1.,.74,.83],VINE if j%2 else ROOT,8,1,rough=.081)
        g.bone=name+'shank'
        section(g,[(-12.97,.94,1.02),(-11.26,1.34,1.48),(-8.23,1.12,1.27,-.66),
                (-4.85,1.44,1.53,-.54),(-1.41,1.98,2.11),(.11,2.39,2.58),(1.83,1.94,2.04),(2.61,.91,.81)],VINE,14,caps='soft')
        for j in (range(4) if not g.level else [0,1,3] if g.level==1 else [1,3]):
            path=[]
            for x,z in [(1.45,2.02),(2.18,-.71),(1.47,-4.22),(1.33,-7.31),(1.11,-11.43)]:
                path.append(rz(j*90.+z*8.3)@[x,0,z]+np.array([-.53*sin(z*.29)**2,0,0]))
            cord(g,path,[.66,.73,.54,.42,.37],THORN if j!=1 else VEIN,7,2 if j==1 else 1)
        for j in range(2):
            cord(g,[(.82,-.63+j*1.37,1.67),(1.98,-1.49+j*2.71,2.61),
                    (2.59,-1.82+j*3.41,4.23+1.41*j)],[1.23,.76,.126],CALYX,9)
        g.spin([2.39,0,0],[(-.82,1.48),(-.17,1.85),(.48,1.56),(.82,1.31),(.55,1.08),(.19,.75)],BUD,FWD,16,False)
        ball(g,[2.97,0,0],(.72,1.18,1.18),SEED,n=14,m=8)
        if g.level<2:
            ball(g,[3.48,-.4,.52],(.14,.19,.22),DEW,n=7,m=5)
        g.bone=name+'root'
        talon(g,s,name)
    return list(g.batches('root',list(lower(POSE,0))))

# Per socket, from bottom to top. The two rows grew under different loads.
# Height, gum line, distance from midline at tip, half-height, bend, rake,
# protrusion, profile and enamel swatch. Positive bend hooks upward.
DENTITION={
    -1:[(-7.14, 7.61, .58, 1.47, 1.19,-.25, .3,'hook',0),
        (-4.48, 8.98, 3.86, 1.25, .22,-.43,-.2,'split',3),
        (-2.12, 6.78, .63, 1.62,-.53, .47, .8,'shard',2),
        ( 1.16, 7.75, 1.13,1.51,-.31,-.37, .2,'slab',1),
        ( 3.59, 8.22, 2.67,1.17, .13, .47, .1,'split',4),
        ( 6.84, 7.56, .56, 1.83,-1.52,.48, .4,'hook',2)],
     1:[(-7.39, 8.09, 2.08,1.24, .56,-.54,-.2,'split',1),
        (-4.61, 7.56, .76, 1.73, 1.08,-.32, .9,'hook',4),
        (-1.67, 8.68, 3.27,1.28,-.32, .29,-.3,'split',3),
        (  .83, 7.39, .51, 1.58, .72,-.57, .4,'shard',0),
        ( 4.21, 7.08, 1.45,1.62,-.81,-.22, .6,'slab',2),
        ( 7.08, 8.13, .69, 1.21,-.34, .39,-.1,'shard',1)]
}
def tooth(g,s,j):
    z,y,gap,h,bend,rake,offset,kind,swatch=DENTITION[s][j]
    mid=1.-abs(j-2.5)*.18
    x=9.71+.87*mid+offset
    length=y-gap
    seed=2.19*j+s*3.76
    # The gum swells around the neck, on a slant independent of its neighbours.
    cord(g,[(3.81,(10.41+.27*cos(seed))*s,z+.31*sin(seed)),(6.91,(10.33+mid)*s,z-rake*.58),
            (x+.21,(y+1.44)*s,z+rake*.39),(x+.16,(y-.47)*s,z+.08)],
            [1.53,1.69,1.29+h*.44,h+.08],GUM if j%3 else SCAR,11,2,rough=.126,phase=seed)
    # The gum gathers into a collar, then recedes behind the enamel.
    neck=[(x-.16,(y+.86)*s,z-.11),(x+.17,(y+.28)*s,z+.02),
          (x+.22,(y-.07)*s,z+.11),(x+.08,(y-.37)*s,z+.08)]
    cord(g,neck,[h+.10,h+.36,h+.25,h-.01],SCAR if j%2 else GUM,13,1,
         rough=.073,phase=seed,caps=False)
    # Taper and wear are independent. The split incisors have a V missing
    # from one corner and the hooked canines curve in two planes.
    profile={
        'hook':[.73,.97,1.,.82,.67,.47,.29,.155,.079],
        'shard':[.77,.96,1.,.91,.76,.6,.51,.36,.21],
        'slab':[.68,.94,1.,.99,1.,.93,.82,.77,.56],
        'split':[.71,.91,.99,.92,.91,.83,.79,.68,.49]}[kind]
    n=[16,12,8][g.level]
    a=np.arange(n)*2*pi/n-pi
    power=.81 if kind=='hook' else .58
    dx=np.sign(np.cos(a))*abs(np.cos(a))**power
    dz=np.sign(np.sin(a))*abs(np.sin(a))**power
    notch=np.maximum(0,1-abs(dz-.26*cos(seed))/.62)*np.maximum(0,dx)
    chips=.12*(1+np.sin(a*3+seed))+.31*(1+dz*np.sign(bend))
    if kind=='split':chips+=1.07*notch
    if kind=='slab':chips+=.54*notch
    if kind=='shard':chips+=.39*(1.+dz*np.sign(bend))
    if kind=='hook':chips*=.13
    bands=[]
    for ring,(u,r) in enumerate(zip([-.22,0,.13,.31,.52,.71,.84,.94,1.],profile)):
        if g.level==2 and ring in (1,3,6):continue
        if g.level==1 and ring==1:continue
        t=max(0.,u)
        yaw=s*.23*sin(seed+t*2.6)+rake*(t-.48)
        rough=r*(1+.069*np.cos(3*a+seed)+.046*np.sin(5*a+u*4.21+seed))
        # Crown grows out of the gum toward the gap, bending sharply at the end.
        advance=u*length-t**2*chips
        arch=bend*t**(2.9 if kind=='hook' else 1.9)+rake*sin(pi*t)
        bulge=.46*t+.63*sin(pi*t)+(.81*t*t if kind=='hook' else .16*t)
        xp=x+bulge+1.32*rough*(dx*cos(yaw)-dz*sin(yaw))
        yp=s*(y-advance)
        zp=z+arch+s*h*rough*(dz*cos(yaw)+dx*sin(yaw))
        bands.append(np.stack([xp,yp,zp],axis=1))
    g.rings(bands,ENAMEL[swatch],capmat=TEETH)

def jaw(g,s):
    g.bone='jaw'+('l' if s>0 else 'r')
    def muscle(verts,z,a):
        # Contract between the six tooth roots and gather into the
        # commissures, most visible as each bank opens.
        q=verts.copy()
        q[:,0]+=.24*np.cos(2.22*z+.9*np.sin(a*3))*np.maximum(0,np.cos(a))
        q[:,1]+=.19*np.sin(2.18*z+a*1.6)*np.sin(a)**2
        return q
    section(g,[(-9.21,1.91,1.7,2.1),(-8.78,5.77,3.36,1.7),(-6.27,8.32,4.51,1.24),
            (-2.11,9.13,5.22,1.03),(-.4,9.21,5.19,1.03),(2.26,9.03,5.01,1.04),(4.55,8.69,4.95,1.14),(6.28,7.87,4.72,1.38),
            (8.93,5.76,3.47,.73),(9.56,2.82,1.53,.95)],MEAT,22,.81,[0.,7.68*s,0.],detail=muscle)
    cord(g,[(6.37,7.64*s,-8.83),(8.31,8.11*s,-6.76),(8.46,8.62*s,-2.18),
           (8.43,8.43*s,2.51),(8.08,7.38*s,6.21),(6.71,6.44*s,8.34)],
           [1.83,2.54,2.71,2.84,2.76,1.88],GUM,17,3,rough=.099)
    for j in range(6):tooth(g,s,j)
    # Corrugated inner cheek folds radiate from the throat to each socket.
    # These catch light when the two lips roll apart during the strike.
    for j,(z,y,_,h,*_) in enumerate(DENTITION[s]):
        z0=.78*z
        a=abs(z*.13)**2
        path=[(-3.56,4.5*s,.77*z0),(.56,(2.62+.64*a)*s,z0-.29),(3.48,(2.86+.53*a)*s,z0),
              (6.23,(3.38+.73*a)*s,z*.92+.28),(8.38,(4.37+.85*a)*s,z),(9.84,(y+.18)*s,z)]
        cord(g,path,[.63,.85,1.06,1.14,1.05,.72],PALATAL if j%2 else GUM,8,2,
             rough=.10,phase=j,flat=.85)
        if g.level==0:
            cord(g,[(x+.06,yy-s*.69,zz+.1) for x,yy,zz in path[1:-1]],
                 [.11,.24,.17,.114],SCAR,6,2)
    # Side of each lip sweeps back into the folded outer sepals.
    for i in ([0,1,3] if g.level==2 else range(4)):
        z=-6.76+i*4.05
        x0=5.12-i*.86
        leaf(g,[x0,10.7*s,z],[-.47,15.83*s,z+3.6],[-8.71-i*.81,10.7*s,z+6.8],
            1.52,CALYX if i%2 else VINE,.67,lean=Y*s)
    for i in (range(3) if g.level<2 else [1]):
        ball(g,[6.74,11.99*s,-4.31+i*4.03],(.59,.71,.93),BUD,n=9,m=5)
        ball(g,[7.06,12.32*s,-4.17+i*4.03],(.37,.44,.49),ROSE,n=8,m=5)

def tongue(g,bones):
    # The mesh is shaped along local Z and mounted horizontally into the
    # throat. A groove runs between the two lobes all the way to the tip.
    g.bone='tongue0'
    n=[24,16,12][g.level]
    count=[25,17,13][g.level]
    angles=np.arange(n)*2*pi/n-pi/2
    ax,ay=np.cos(angles),np.sin(angles)
    mesh=[];bind=[]
    for t in np.linspace(0,1,count):
        u=t*4
        i=min(3,int(u))
        a=u-i
        b=bones.index('tongue'+str(i))
        q=np.vstack([2*PALATE[0]-PALATE[1],PALATE,2*PALATE[-1]-PALATE[-2]])
        p0,p1,p2,p3=q[i:i+4]
        c=p1+.5*a*((p2-p0)+a*((2*p0-5*p1+4*p2-p3)+a*(-p0+3*p1-3*p2+p3)))
        w=np.interp(t,[0,.14,.32,.52,.74,.88,.94,1.],[1.64,3.06,2.39,2.89,2.48,2.64,2.19,.55])
        h=np.interp(t,[0,.24,.61,.78,.91,1],[1.05,1.51,1.24,1.49,1.54,.47])
        fold=1+.078*np.sin(37*t+ay*1.7+ax)+.031*np.cos(69*t-3.1*ay)
        groove=1-.33*np.exp(-24*ay**2)
        dx=h*ax*groove*fold
        dy=w*ay*(1+.074*np.sin(22*t+ax*2.+ay))
        # A cleft at the very end separates the two lobes.
        dz=t**8*(.53-.60*np.exp(-9*ay**2))
        mesh.append(np.stack([dx,dy,dz],axis=1)+c)
        bind.append(np.tile([b,b+1,0,0,1-a,a,0.,0.],(n,1)))
    g.rings(mesh,TONGUE,weights=np.array(bind),caps='soft')
    # Bud-like papillae and yellow fluid blisters share the tongue transforms.
    for j,k in enumerate([1,2,3,4]):
        g.bone='tongue'+str(k)
        for s in (-1,1):
            r=[.41,.32,.48,.47][j]*(1.12 if s==1 else .94)
            p=PALATE[k]+np.array([.96 if j<3 else .55,s*[1.38,1.62,1.24,.94][j],.22*s-.28])
            ball(g,p,(r*.92,r,r*1.18),BUD,n=8,m=5)
            ball(g,p+[.61*r,0,.18*r],(r*.47,r*.72,r*.87),SEED if (j+s)%3==0 else ROSE,n=7,m=4)
        if k in (2,3):
            p=PALATE[k]+np.array([-1.03,(-1)**j*1.07,-.06])
            ball(g,p,(.39,.39,.52),ROSE,n=8,m=5)
            if g.level==0:
                ball(g,p+[-.32,.06,.07],(.146,.19,.16),DEW,n=7,m=4)

def flower(g):
    bones=list(upper(POSE,0))
    g.bone='cup'
    ball(g,[-2.41,0.,.02],(9.83,9.62,9.67),BLOOD,n=21,m=12)
    ball(g,[3.21,0,.09],(4.46,8.33,8.89),DEEP,n=23,m=13)
    for z in (-6.73,-5.32,5.71,7.14):
        cord(g,[(3.57,-7.,z),(5.43,-5.2,z+.37),(6.25,0,z-.37),(5.46,5.22,z+.47),
            (3.84,7.,z)],[.57,.89,1.12,.73,.57],BLOOD,9)
    # Ridges around a dark throat opening stay visible between the shut teeth.
    g.spin([7.16,0,-1.71],[(-1.45,4.87),(-.22,4.58),(.71,3.9),(.95,3.42),
            (.41,2.84),(.16,2.33)],BLOOD,FWD,24,False)
    g.spin([7.16,0,-1.71],[(-.07,2.68),(.51,2.51),(.53,2.16),(.06,1.71)],DEEP,FWD,24,False)
    # Raised labial folds surround the dark tongue pocket.
    folds=[16,12,8][g.level]
    for i in range(folds):
        a=2*pi*i/folds
        r=3.57+.22*cos(i*3.7)
        def fold(x,d,b):return [x,d*cos(a+b),d*sin(a+b)-1.71]
        cord(g,[fold(7.35,2.34,.09),fold(7.96,2.97,.06),fold(8.04,r,0),fold(7.12,4.46,-.073)],
             [.224,.33,.46,.28],PALATAL if i%3 else BLOOD,7,1,flat=.89)
    tongue(g,bones)
    g.bone='cup'
    for j in range(7):
        a=j*pi*2/7
        leaf(g,[-11.51,0,0],[-14.,8.15*cos(a),7.11*sin(a)],
             [-6.4,11.72*cos(a),10.62*sin(a)],2.37,VINE,.34,lean=-X)
    g.lump([-12.,0,0],[1.24,3.15,3.24],BUD,15,8,.049)
    for i in range([9,7,5][g.level]):
        a=2.39996*i
        r=.78*(i+.4)**.5
        ball(g,[-13.11+.11*r,r*cos(a),r*sin(a)],(.56,.66,.65),SEED if i%4==0 else ROSE,n=9,m=6)
    for s in (-1,1):jaw(g,s)
    stem(g,bones)
    curls(g,bones)
    return list(g.batches('petal',bones))

def model(level):
    return dict(lower=roots(Geometry(level)),upper=flower(Geometry(level)),head=globe(Geometry(level)))
