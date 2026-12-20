"""Riveted derrick, two-fall rope, forged hook, and a sliding artillery graft."""
from geometry import *
from motion import GUN,ATTITUDE,HOIST,DROP,PIVOT

def cannon(g):
    g.bone='bole'
    R=ATTITUDE@FWD
    def at(x,y,z):return GUN+R@np.array([x,y,z])
    def rim(r,t,y,mat,n):
        path=[]
        for j in range(n+1):
            a=j*2*pi/n
            d=r+.31*sin(6*a)
            path.append((*at(d*cos(a),d*sin(a),y+.44*cos(4*a)),t+.16*cos(5*a)))
        g.tube(path,mat,9,2,.12)
    # Ragged white shell rolled outward around a ring of torn cambium.
    rim(4.25,1.04,-.47,SCAR,19)
    rim(3.78,.91,.31,RAW,21)
    rim(3.16,.73,.96,PULP,23)
    for j in range(9):
        a=j*2*pi/9
        def p(r,h):return at(r*cos(a),r*sin(a),h)
        g.tube([(*p(5.54,-2.73),.79),(*p(4.47,.87),.74),(*p(3.51,2.31+sin(4*a)),.46),
                 (*p(3.15,3.44+sin(4*a)),.09)],BARK if j%2 else TENDON,9,2,.14)
        if j%3!=0:
            g.tube([(*p(5.29,-2.2),.25),(*p(5.42,.53),.25),(*p(3.41,2.41),.26),(*p(2.65,2.32),.23)],NUT,8,1)
    # Transverse iron trunnions bear against both prongs. The retaining
    # collars sit proud of the torn outer bark.
    for s in [-1,1]:
        axle=R@ry(90*s)
        g.drum(at(s*3.44,0.,0.),1.18,5.81,LEAD,axle,n=17)
        g.drum(at(s*5.28,0.,0.),1.77,.81,PAINT,axle,n=18)
        g.drum(at(s*5.92,0.,0.),1.48,.58,STEEL,axle,n=18)
        g.drum(at(s*6.31,0.,0.),.76,.53,BRASS,axle,n=8)
        for j in range(6):
            a=j*pi/3
            g.drum(at(s*6.18,1.12*cos(a),1.12*sin(a)),.204,.39,NUT,axle,n=6)
    g.bone='saddle'
    g.spin(GUN,[(-3,2.92),(.46,3.24),(1.23,3.32),(3.71,3.12),(4.29,2.82)],STEEL,R,24)
    for z in (1.7,3.68):
        g.drum(at(0,0,z),3.34,.53,PAINT,R,24)
        for j in range(10):
            a=j*pi/5
            g.drum(at(3.33*cos(a),3.33*sin(a),z),.25,.28,NUT,R@rz(np.degrees(a))@ry(90),6)
    g.box(at(0,-2.24,4.2),[5.,2.53,6.72],PLATE,R)
    for s in [-1,1]:
        center=at(s*2.,-2.95,5.79)
        g.spin(center,[(-3.1,.76),(2.4,.76),(2.85,.67),(3.,.49)],LEAD,R,14)
        g.drum(center+R@Z*2.46,.85,.49,BRASS,R,14)
        g.drum(center+R@Z*3.04,.52,.36,EDGE,R,14)
    g.bone='slide'
    g.spin(GUN,[(1.5,2.47),(5.28,2.52),(6.02,2.2),(7.22,1.98),
             (10.7,1.92),(13.75,2.13),(14.32,2.25),(16.07,2.25)],STEEL,R,32,False)
    for z,r,h,t in [(5.11,2.69,.75,LEAD),(7.02,2.15,.52,BRASS),(12.93,2.36,.82,PAINT),(14.88,2.59,1.84,LEAD)]:
        g.trim(at(0,0,z),r,.51,h,t,R,n=32)
    g.spin(GUN,[(14.83,2.57),(15.69,2.61),(16.22,2.44),(16.22,1.66),(15.63,1.55)],EDGE,R,34,False)
    g.spin(GUN,[(15.66,1.55),(13.3,1.52),(8.64,1.36)],TAR,R,34,False)
    g.drum(at(0,0,8.53),1.53,.34,TAR,R,25)
    for j in range(12):
        a=pi*j/6
        g.strut(at(1.53*cos(a),1.53*sin(a),15.65),at(1.5*cos(a),1.5*sin(a),13.77),.088,LEAD,n=5)
    g.box(at(0.,2.32,13.67),[.43,1.23,.62],LEAD,R)

def derrick(g):
    g.bone='bole'
    # Rear worm winch and grooved rope drum.
    c=np.array([-5.46,-3.62,13.56])
    g.box(c-X*1.29,[3.69,7.2,6.36],PLATE,b=.13)
    for s in [-1,1]:
        g.box(c-X*3.+s*Y*2.3,[.56,.77,6.73],LEAD)
        g.box(c-X*2.+Z*3.21+s*Y*1.71,[3.52,1.41,.45],STEEL)
    g.bone='drum'
    g.drum(c-X*3.53,2.93,.92,STEEL,FWD,n=24)
    g.drum(c-X*4.01,2.58,.56,DRUM,FWD,n=21)
    for i in range(6):
        r=rx(i*60.)
        g.box(c-X*4.42+r@Y*1.47,[.41,2.41,.46],PAINT,r)
        g.drum(c-X*4.61+r@Y*2.38,.22,.36,NUT,FWD,n=6)
    g.drum(c-X*4.63,.86,.79,BRASS,FWD,n=13)
    g.bone='bole'
    # Stays and axle for the rotating jib.
    g.box(PIVOT,[5.61,5.35,6.7],PAINT)
    g.drum(PIVOT+X*2.8,3.43,.95,LEAD,FWD,n=24)
    g.drum(PIVOT+X*3.31,2.83,.41,PAINT,FWD,n=21)
    g.drum(PIVOT+X*3.61,1.64,.32,BRASS,FWD,n=16)
    g.drum(PIVOT+X*3.88,1.32,.43,GAUGE,FWD,n=24)
    for j in range(8):
        g.drum(PIVOT+X*3.63+rx(j*45)@Y*2.51,.286,.42,NUT,FWD,n=6)
    for r in [1.83,2.31]:
        g.tube([(-8.96,-5.1,15.,.19),(-8.24,-7.45,17.,.21),(-5.3,-7.7,19.11+r,.22),
                (-3.11,-6.8,18.75+r,.21),(-1.31,-5.21,16.2,.21)],BRASS,8,3)
    g.bone='crane'
    # A tapered truss of angle irons with a rivet at each crossing.
    path=HOIST-PIVOT
    d=np.linalg.norm(path)
    frame=facing(path,Z)
    u,v,w=frame.T
    def joint(f,s,h):
        return PIVOT+path*f+(s*u+h*v)*(1.65-.91*f)
    for s in [-1,1]:
        for h in [-1,1]:
            g.box(.5*(joint(0,s,h)+joint(1,s,h)),[.56,.49,d+.37],PAINT,
                   facing(joint(1,s,h)-joint(0,s,h),Z),b=.11)
            for j in range(1,6):
                f=j/6.
                g.drum(joint(f,s,h)+s*u*.3,.22,.26,NUT,frame@ry(90),6)
        for j in range(6):
            a,b=j/6.,(j+1)/6.
            h=(-1)**j
            g.strut(joint(a,s,h),joint(b,s,-h),.279,PAINT,7)
            if j%2==0:g.strut(joint(a,s,-h),joint(b,s,h),.173,STEEL,6)
            g.strut(joint(a,s,1),joint(a,-s,1),.19,LEAD,6) if s==1 else None
    # Two end flanges and the central cable groove.
    for s in [-1,1]:
        g.drum(HOIST+X*s*.63,1.95,.43,STEEL,FWD,n=23)
        g.drum(HOIST+X*s*.92,1.47,.32,PAINT,FWD,n=18)
        g.drum(HOIST+X*s*1.27,.63,.53,BRASS,FWD,n=14)
    g.drum(HOIST,1.62,1.07,DRUM,FWD,n=21)
    g.strut(PIVOT+np.array([-1.9,0.,2.62]),HOIST+Z*1.58,.178,ROPE,8)
    # A hoist tackle pivots with the load. Endpoints remain on the blocks.
    g.bone='rope'
    for side in [-1,1]:
        g.strut(HOIST+Y*(side*.73-1.),DROP+Y*(side*.61),.155,ROPE,8)
    g.drum(DROP,1.47,1.13,LEAD,FWD,20)
    for s in [-1,1]:
        g.drum(DROP+X*s*.64,1.23,.42,PAINT,FWD,n=18)
        g.drum(DROP+X*s*.91,.49,.34,EDGE,FWD,n=8)
    g.bone='hook'
    g.drum(DROP-Z*1.6,.98,1.41,STEEL,n=14)
    g.drum(DROP-Z*2.1,1.11,.6,BRASS,n=12)
    # Forged asymmetrical hook with a sharp return and dark rubbed throat.
    path=[(0.,0.,-1.38,.61),(.07,.46,-3.16,.71),(.37,1.68,-4.22,.98),
          (.34,1.52,-5.92,1.04),(.26,.19,-6.9,.97),(.1,-1.48,-6.33,.76),
          (-.16,-2.13,-4.87,.44),(-.21,-2.24,-3.2,.09)]
    g.tube([(*(DROP+p[:3]),p[3]) for p in path],STEEL,16,4,.032,ref=X,flat=1.12)
    g.tube([(*(DROP+np.array(p[:3])+X*(p[3]-.08)),p[3]*.175) for p in path[1:]],EDGE,8,3)
