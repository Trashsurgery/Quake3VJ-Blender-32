"""Subsurface grafts, reverse knees and a wind-bent stand of birch."""
from geometry import *
from motion import SIDES,leg,lower,upper,head,GUN,ATTITUDE
from foundry import cannon,derrick
from claw import rootfan

def piece(g,rows,tile,n=9,steps=2,h=.091,flat=1):
    g.tube(rows,tile,n,steps,rough=h,flat=flat)

def bark_strip(g,c,length,width,heading=0,side=1):
    # Curl the outer paper off the cambium. Front, burnt back and torn edges
    # get separate points because the in-game shader culls backfaces.
    a=rz(heading)
    c=np.array(c)
    strand=[]
    for j,t in enumerate(np.linspace(0,1,[9,6,4][g.level])):
        w=width*(1.-t*.78)*(.94+.18*sin(j*2.67))
        v=1.07*t*t
        p=c+a@np.array([length*(.075*t+.23*t*t),.38*side*sin(4*t)*width,length*(t-.65*t**4)])
        strand.append([p+a@(Y*w),p-a@(Y*w)])
    p=np.array(strand)[:,::-1].reshape(-1,3)
    faces=np.array([[i,i+1,i+3] if not r else [i,i+3,i+2]
                    for i in range(0,len(p)-2,2) for r in range(2)])
    uv=[[j,t] for t in np.linspace(0,1,len(strand)) for j in (0,1)]
    g.emit(p,faces,texture(CURL,uv))
    g.emit(p,faces[:,::-1],texture(GRAIN,uv))

def roots(g):
    g.bone='root'
    piece(g,[(-.6,0,.4,1.1),(-.5,-.34,2.3,3.7),(.12,0,4.9,4.9),(.08,0,7.4,4.32)],SCAR,22,3)
    for s,label in SIDES:
        hip,knee,heel=leg(s)
        g.bone='thigh'+label
        g.lump(hip,(2.4,2.56,2.47),CUT,n=16,m=8)
        def beam(a,b,r1,r2,name):
            R=facing(b-a)
            def on(t,x=0,y=0):return (1-t)*a+t*b+R@np.array([x,y,0.])
            piece(g,[(*on(0),r1),(*on(.23,-.3,.37*s),r1*.85),(*on(.57,.12,.33*s),r2*.82),
                (*on(.82,.48,0),r2*.85),(*on(1.),r2)],name,18,3,.103)
            for j in range(5 if g.level!=2 else 3):
                k=2*pi*j/5+s
                rows=[]
                for t in np.linspace(0.,1.,8):
                    r=(r1*(1-t)+r2*t)*(.84+.21*sin(6*t+j))
                    theta=k+t*(1.26-.45*j)+.16*sin(6*t)
                    rows.append((*on(t,r*cos(theta),r*sin(theta)),.155+.158*(.5+.5*cos(6*t+j))))
                piece(g,rows,[GRAIN,PULP,ROOTWOOD,TENDON,RAW][j],7,1,.168)
            for j in range(2):
                d=on(.45+.16*j)
                v=np.array([-.56-.41*j,.93*s,1.])
                piece(g,[(*d,.71),(*(d+v*1.67),.48),(*(d+v*2.48-X),.23),(*(d+v*3.07-X*1.7),.076)],BRANCH2,8)
                if g.level==0:bark_strip(g,d+R@X*r2*.6,3.8,.49,26*j+19*s)
        beam(hip,knee,2.,1.41,SCAR)
        g.lump(knee,(1.89,1.84,2.11),RAW,14,8)
        for j in range(3):
            g.lump(knee+np.array([-.8,.85*s,(j-1)*1.02]),(1.33,1.17,.72),[RED,PULP,RAW][j],11,5)
        g.bone='stilt'+label
        beam(knee,heel,1.28,.83,BARK)
        # Broken straps wired through the flesh, anchored around the joint.
        R=facing(heel-knee)
        c=knee*.8+heel*.2
        g.drum(c,1.64,1.45,PAINT,R,16)
        for u in [-.67,.67]:g.drum(c+R@Z*u,1.7,.21,STEEL,R,15)
        for i in range(5):
            a=i*2*pi/5
            g.lump(c+R@np.array([1.59*cos(a),1.59*sin(a),0]),(.25,.25,.25),NUT,n=6,m=4)
        g.bone='toe'+label
        rootfan(g,heel,s)
        for j,(x,y) in enumerate([(6.99,-1.8),(7.9,1.2),(4.6,3.6),(-4.,1.74),(-3.5,-1.64)]):
            v=np.array([x,s*y,0.])
            p=heel+v
            q=p-Z*1.82
            end=p+unit(v)*1.14-Z*2.24
            piece(g,[(*q,.37),(*(p+unit(v)*.73-Z*2.06),.23),(*end,.087)],TWIG,8,1,.07)
            # Broad level contact patch under each little claw.
            g.spin(p-Z*2.35,[(0,.43),(.19,.48),(.42,.32)],BASE,n=9)

def trunk(g):
    g.bone='bole'
    piece(g,[(-.1,-.12,3.3,3.71),(-.74,.18,7.,4.7),(-1,0,11.5,5.38),(-.57,.16,14.82,5.71),
         (-1.,-.6,19.,5.02),(.1,-.63,22.41,4.02),(.33,.45,26.4,3.13)],BARK,28,3,.098)
    # A long narrow seam of stitching closes the old trunk split.
    for j in range(13):
        a=2*pi*j/13
        route=[]
        for k in range(7):
            drift=.12*sin(k+j)+a
            radius=[4.16,4.4,4.95,5.3,5.,3.54,3.27][k]
            route.append((-.4+radius*cos(drift),radius*sin(drift),4.36+3.4*k,
                          (1.1+.4*cos(k*.7+j))*(.45 if k==6 else 1)))
        piece(g,route,[RED,BARK,SCAR,BARK,ROOTWOOD,BARK,BARK,SCAR,BARK,SCAR,ROOTWOOD,BARK,SCAR][j],10,2)
        if j%2:bark_strip(g,np.array(route[3][:3])+rz(np.degrees(a))@X*.81,6.7,1.33,np.degrees(a))
    for side in [-1,1]:
        for j in range(3):
            x=4.32+.11*j
            p=[(x,-.9+side*(.65+j*.46),5.4,.88-j*.1),
               (x+.28,-.7+side*(.8+j*.46),9.88+j*.31,.64-j*.09),
               (x+.72,-.37+side*(.72+j*.43),14.31,.74-j*.09),
               (x-.39,.1+side*(.53+j*.39),18.7,.54-j*.1),
               (x-1.22,side*.77,21.1+j*.47,.16)]
            piece(g,p,[GASH,RED,SCAR][j],9,3)
    for j in range(3):
        z=12.34+2.23*j
        x=6.1-.28*j
        piece(g,[(x-1.77,-2.53,z,.151),(x-.14,-2.06,z-.12,.16),
                 (x,1.45,z+.28,.172),(x-1.64,1.69,z+.21,.16)],STEEL,7,1,.02)
    # Puckered bark forms sharp teeth over the wounds, stapled at the edges.
    for j in range(6):
        z=5.+1.12*j
        s=1 if j%2 else -1
        piece(g,[(4.54,s*2.-.75,z,.58),(5.11,s*1.33-.75,z+.02,.4),
              (5.33,-.51,z+.37,.12)],TOOTH,8)
        if j%2:
            piece(g,[(4.63,-3.2,z,.15),(5.86,-2.94,z,.18),(6.05,.75,z-.32,.19),
                (4.82,1.43,z-.37,.16)],STEEL,7,1,.03)
    for i in range(6):
        c=np.array([4.35+i*.12,-2.14+.67*i,6.21+.49*sin(i)])
        piece(g,[(*c,.5),(*(c+np.array([.6,-.31,-1.72])),.28),(*(c-Z*(4.41+2.48*cos(i*3.7))),.083)],RAW,8)
        if i%2:g.lump(c-Z*(4.41+2.48*cos(i*3.7)),(.25,.21,.39),SAP,n=8,m=4)
    for j in range(3):
        g.lump([-4.32-j*.32,3.8,11.2+2*j],[2.52,1.98,.68],FUNGUS,13,5,rot=ry(-5))
    # Infected cambium bulges around the lower row of staples.
    for j in range(8):
        z=7.25+j*.83
        c=np.array([4.5+.61*sin(.34*j),-2.14-.57*cos(j),z])
        g.lump(c,[1.04,.94,.72],(RED,RAW,SKIN)[j%3],11,5,.21,phase=j)
        if j%2==0:
            piece(g,[(*c,.39),(*(c+np.array([.87,-.4,-1.2])),.24),
                            (*(c+np.array([.73,-.4,-3.72])),.09)],RAW,7,2)
    for s in [-1,1]:
        bark_strip(g,[4.15,-.54+s*2.74,8.14],10.27,.72,55*s)
        bark_strip(g,[-1.83,s*4.82,16.46],8.74,1.44,105*s)
    # The primary bough emerges at shoulder height and rises outboard.
    # A second fork passes around the rear of the breech, so the recoil
    # stays clear of the eye and both branches stay under load.
    piece(g,[(-1.15,1.84,15.86,3.95),(-.14,5.23,18.86,3.46),
             (.73,8.64,19.64,2.98),(1.12,12.02,20.63,3.16),
             (1.49,14.71,22.68,3.13),(1.72,14.55,25.64,2.49)],BARK,19,3,.094)
    piece(g,[(-1.52,3.28,16.48,2.94),(-2.54,6.73,18.62,2.51),
             (-3.15,9.46,20.17,2.21),(-3.77,11.43,23.12,2.37),
             (-2.31,13.09,25.88,3.67),(-.42,13.38,26.31,3.86)],SCAR,15,3,.11)
    for s in [-1,1]:
        piece(g,[(.06,8.67,19.97,1.63),(.96,11.94+s*1.98,20.33,1.81),
              (1.59,14.15+s*3.76,22.64,1.62),(1.84,14.08+s*4.07,25.82,1.22),
              (2.21,14.12+s*4.17,28.24,.45)],BRANCH,13,3)
    for j in range(4):
        p=[(3.4,2.27,15.14+j*.61,.82), (2.75,6.42,17.72+j*.47,.61),
           (3.34,10.16,18.93+j*.62,.56), (3.77,12.81+.46*j,21.7+.31*j,.63),
           (3.27,13.87+j*.64,23.21+.34*j,.38)]
        piece(g,p,[SCAR,RAW,PULP,TENDON][j],8,3)
    for j in range(4):
        x,y,z=2.48+.26*j,8.77+1.91*j,17.73+j*.48
        piece(g,[(x,y,z+1.5,.52),(x+.22,y+.17,z,.28),(x+.13,y+.48,z-1.7-1.31*(j%2),.087)],RED,7,2)
        if j%2:g.lump([x+.13,y+.48,z-3.01],[.21,.24,.4],SAP,n=7,m=4)
    bark_strip(g,[2.71,7.9,19.4],5.7,.81,20)
    bark_strip(g,[-2.41,15.92,24.33],7.69,.78,128)
    cannon(g)
    derrick(g)

def eye(g):
    # A stripped branch scar with an unblinking wet eye and tacks.
    g.bone='crown'
    piece(g,[(.12,0,-1.5,3.15),(.21,-.04,.88,3.62),(0.,-.2,4.67,4.12),
             (-.94,.05,7.89,3.7),(-1.44,.56,10.91,2.46)],BARK,27,3,.11)
    g.lump([3.07,0.,3.85],[1.35,3.11,3.57],TAR,21,11)
    g.bone='eye'
    c=np.array([3.47,-.08,3.95])
    g.lump(c,[1.93,2.22,2.25],LENS,27,14,.002)
    g.spin(c,[(1.41,1.58),(1.75,1.20),(1.96,.75),(2.02,.22)],IRIS,FWD,n=32)
    g.bone='crown'
    for s in [-1,1]:
        for k in range(4):
            rows=[]
            for j in range(9):
                t=j/8.
                y=-3.52+7.04*t
                zz=4.14-.36*y+s*((1.55+.34*k)*sin(pi*t)**.72+.18*k)
                x=2.47+2.12*sin(pi*t)-.21*k
                rows.append((x,y,zz,.34+.11*k+.13*cos(t*6)))
            piece(g,rows,[GASH,RAW,RED,BARK][k],10,2)
        for j in range(3):
            y=s*(1.19+.64*j)
            piece(g,[(3.19,y,6.8-.32*y,.169),(4.38,y,7.-.32*y,.196),
                        (4.81,y,6.21-.42*y,.176),(3.56,y,5.76-.42*y,.17)],STEEL,7,1)
    for j in range(5):
        y=-1.87+j*.81
        p=np.array([3.72,y,2.8-.37*y])
        end=p+[.34,.18,-(1.63+1.39*abs(sin(2*j)))]
        piece(g,[(*p,.51),(*(p+[.48,0,-.85]),.31),(*end,.11)],RED,8)
        if j%2:g.lump(end,(.21,.21,.36),SAP)
    for s in [-1,1]:
        bark_strip(g,[1.74,s*3.13,4.94],7.52,.95,s*54)
        bark_strip(g,[-1.41,s*3.5,5.23],6.32,.91,s*112)

def crown(g):
    eye(g)
    rng=np.random.default_rng(22)
    def leaf(p,d):
        off=unit(np.cross(d,Y))*rng.uniform(.38,.67)
        end=p+unit(d+np.array([0.,.13,-.7]))*rng.uniform(1.29,2.64)
        path=np.array([p,p*.54+end*.46-off,end,p*.54+end*.46+off])
        g.polygon(path,LEAF)
        g.polygon(path[::-1],BUD)
    # Broken forks rise from five boles. Secondary branches shed their paper
    # and taper to black tips. Only a few dead leaves remain on the leeward side.
    for owner,rows in enumerate([
        [(-1,0,6,2.86),(-2.22,1.,10.,2.23),(-.56,1.23,15.,1.6),(-1.,2.13,20.38,1.16),(-1.12,1.31,25.1,.92),(-2.,2.04,29.72,.63),(-3.,.57,34.74,.093)],
        [(-1,-1,4,2.34),(-1.,-3.3,8.,1.62),(-1.63,-5.1,13.38,1.23),(-3.1,-5.55,17.,1.1),(-3.3,-8.55,20.2,.81),(-4.66,-9.5,25.,.49),(-5.15,-8.78,29.8,.08)],
        [(-1,1,4,2.11),(-.5,3.44,7.53,1.93),(-1.,6.1,10.9,1.49),(-1.65,7.6,15.,1.1),(-.3,10.86,19.7,.74),(.58,10.27,23.7,.6),(-.86,11.35,28.,.12)],
        [(-1,0,1,2.21),(-3.4,-1.9,5.65,1.77),(-5.,-2.27,10.16,1.23),(-7.03,-5.26,13.25,1.12),(-10.,-6.21,18.,.73),(-11.2,-7.,21.61,.37),(-13.41,-6.63,25.,.09)],
        [(-2.,1,4,2.),(-4.,3.66,6.,1.28),(-7.18,6.5,8.41,1.15),(-8.47,9.3,12.03,.82),(-11.,10.81,14.7,.63),(-13.,11.76,19.3,.43),(-14.,14.27,21.43,.11)]
        ]):
        g.bone='bough'
        piece(g,rows,BARK if owner<3 else BRANCH,15,3,.116)
        for j in [1,3]:
            p=np.array(rows[j][:3])
            bark_strip(g,p+X*rows[j][3]*.72,4.97,.62,34*cos(owner+j))
        for j in range(2,6):
            g.bone='top' if j>=4 else 'bough'
            pos=np.array(rows[j][:3],float)
            side=[(-1)**j,-1,1,-1,1][owner]
            d=np.array([rng.uniform(-3.1,3.2),side*rng.uniform(3.6,6.71),rng.uniform(3.2,7.4)])
            if (j+owner)%4==2:d[1]*=-.41
            def jitter():return rng.uniform(-.71,.71,3)
            path=[pos,pos+.31*d+jitter(),pos+.64*d+jitter(),pos+.83*d+jitter(),pos+d]
            # Keep the twig advancing along its chord. Tight backtracking
            # near the final fork would pinch the inner side of the sweep.
            for h,t in enumerate([.31,.64,.83],1):
                drift=path[h]-pos-d*t
                if abs(drift@d)>.09*(d@d):
                    path[h]-=d*(drift@d)/(d@d)
            piece(g,[(*p,r) for p,r in zip(path,[.69,.52,.37,.26,.086])],BRANCH2 if j<4 else TWIG,8,2,.126)
            for k in range(1,4):
                a=path[k]
                b=a+np.array([rng.uniform(-2.7,2.7),side*rng.uniform(-2.27,4.),rng.uniform(1.2,4.4)])
                c=.47*a+.53*b+jitter()
                piece(g,[(*a,.245),(*c,.171),(*b,.074)],TWIG,6,1)
                if k==2 or (j+k)%3==1:
                    tip=c+np.array([rng.uniform(-1.4,1.4),side*rng.uniform(.57,2.89),rng.uniform(0.,2.8)])
                    piece(g,[(*c,.135),(*tip,.066)],TWIG,5,1)
                    if rng.random()<.39:leaf(tip,tip-c)
                if rng.random()<.19:leaf(b,b-c)
    g.bone='crown'
    for j in range(3):
        g.lump([2.63,-1.41-.36*j,7.93+j*.61],[1.23-j*.24,1.34-j*.2,.51],FUNGUS,n=11,m=6)
    piece(g,[(1.63,-1.33,6.11,.83),(2.46,.03,8.47,.92),(1.54,2.61,10.64,.53),
                (1.45,3.61,12.11,.11)],SCAR,9)
    for s in [-1,1]:
        piece(g,[(2.14,s*2.11,4.,.81),(1.93,s*3.81,8.47,.72),(.46,s*4.53,10.9,.55),
                (-1.44,s*5.72,13.1,.16)],GRAIN,10)
        bark_strip(g,[2.3,s*2.44,6.45],9.3,1.05,16*s)


def model(level):
    result={}
    for label,fn,pose in [('lower',roots,lower('STRIDE',0)),('upper',trunk,upper('STRIDE',0)),('head',crown,head(0))]:
        g=Geometry(level)
        fn(g)
        result[label]=list(g.batches(label,list(pose)))
        if label=='head':
            # Bind adjacent limbs to the same continuous wind field. This
            # preserves the fork joints along the entire length of each bough.
            for _,v,t in result[label]:
                rows=np.where((v[:,8]==1)|(v[:,8]==2))[0]
                h=v[rows,2]
                start=np.clip((h-5.)/7.,0.,1.)
                tip=np.clip((h-14.)/11.,0.,1.)
                v[rows,8:12]=[0,1,2,0]
                v[rows,12:16]=np.c_[1-start,start-tip,tip,tip*0]

    return result
