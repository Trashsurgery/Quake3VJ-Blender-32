"""Surgically opened face. A single articulated eye uses the Q3 head slot."""
from form import *
from arms import chassis
from foundry import plant,water_jacket
from motion import upper,POSE,head,EYE_CENTER

def eyeball(g,c,r,R=I,detail=True):
    c=np.array(c)
    ball(g,c,(r,r,1.01*r),EYE,R,22 if detail else 13,12 if detail else 7)
    for mat,x,t,w in [(BRUISE,.853,.088,.542),(IRIS,.928,.061,.485),(PUPIL,.985,.05,.269)]:
        g.drum(c+R[:,0]*r*x,r*w,r*t,mat,R@FWD,28 if detail else 12)
    for x,y,z,a in [(.99,-.19,.24,.112),(1.,-.035,.37,.054)]:
        ball(g,c+R@np.array([x,y,z])*r,(max(.16,a*r),)*3,HOT,R,6 if not detail else 9,5)
    if detail:
        for j in range(17):
            A=R@rx(360*j/17)
            y=.036*sin(j*15)
            cord(g,[c+r*(A@np.array([a,b,d])) for a,b,d in [(.22,.97,0),(.58,.801,y),(.72,.68,0),(.86,.50,-y)]],
                [.093,.083,.077,.062],GUM,5)

def orbit(g,c,r,R=I):
    c=np.array(c)
    ball(g,c-R[:,0]*(r*.48),(r,r*1.27,r*1.34),BRUISE,R,n=15,m=8)
    for s in [-1,1]:
        path=[]
        for i in range(9):
            a=i*np.pi/8
            # Close the inner and outer corners on the primary socket.
            z=.83*sin(a)+.087
            if r>3:z-=.134*cos(a)**6
            path.append(c+r*(R@np.array([.38+.16*sin(a),cos(a)*.96,s*z])))
        cord(g,path,[.3*r,.32*r,.28*r,.267*r,.26*r,.27*r,.28*r,.29*r,.26*r],LIVID,11,1,rough=.13)
        cord(g,[p+R[:,0]*(.196*r) for p in path],.117*r,SCAR,7,1,rough=.085)
    if r>3:
        for j in range(5):
            a=.47+j*.51
            m=c+R@np.array([.71*r,r*cos(a),r*sin(a)])
            A=R@rx(np.degrees(a))
            cord(g,[m+.05*X-A[:,1]*.66,m+.61*X-A[:,1]*.43,m+.47*X+A[:,1]*.39,m-.87*X+A[:,1]*1.16],.14,STEEL,6,1)
def maw(g,upper_half):
    sign=1 if upper_half else -1
    if not upper_half:g.bone='jaw'
    def line(a,h=0):
        return np.array([(9.26 if upper_half else 7.72)+2.21*cos(a)+h,9.05*sin(a),
            (1.14 if upper_half else .41)+sign*(1.01+5.53*cos(a))])
    pts=[line(a) for a in np.linspace(-1.526,1.526,19)]
    for mat,dx,w in [(LIVID,-1.3,2.57),(GUM,0,1.73),(SCAR,.83,.82)]:
        cord(g,[p+X*dx+sign*Z*(.43 if mat==SCAR else 0) for p in pts],w,mat,12,1,rough=.089)
    for j in range(15):
        a=(j-7)*.196
        p=line(a,.85)
        size=.66+.21*(1+sin(j*4+sign))
        l=2.18+.75*cos(5*j)+1.03*(abs(j-7) in (4,5))
        b=unit(np.array([.29-.21*cos(j*2),-.84*sin(a),-sign*(.94*cos(a)+.14)]))
        inner=p+b*l
        cord(g,[p-.82*b,p,b*l*.52+p,inner+.26*X],
             [size*.56,size*.73,size*.61,.148+.17*(j%3)],TOOTH,9,2,rough=.112)
    if not upper_half:
        ball(g,[3.86,0.,-5.68],(6.53,8.34,3.68),LIVID,n=18,m=9)
        for i in range(3):
            z=-7.16+.96*i
            cord(g,[(3.1,-8.91,z+.83),(8.66,-5.58,z),(10.25,0,z-.91),
                (8.66,5.58,z),(3.1,8.91,z+.83)],1.07,SKIN if i%2 else GUM,9,2,rough=.09)

def recess(points):
    # The cheek and forehead overlap. Set both surfaces back under the
    # bruise and let the sewn lids define the opening at every mesh level.
    radius=np.linalg.norm((points-EYE_CENTER)[:,:,1:],axis=-1)
    x=points[:,:,0]
    depth=EYE_CENTER[0]-.52+.059*radius**2
    fade=np.clip((7.6-radius)/2.52,0.,1.)
    x-=np.maximum(x-depth,0.)*fade**2*(3-2*fade)
    return points

def tissue(g):
    g.bone='spine'
    g.lump([.1,0,4.83],[11.39,13.72,11.76],SKIN,27,15,.077,shape=recess)
    g.lump([.3,0,12.29],[10.88,11.96,9.99],SKIN,25,12,.072,shape=recess)
    # The cauterised throat and sockets grow around the feed.
    ball(g,[9.18,0,1.13],(3.14,10.08,7.64),VOID,n=22,m=9)
    for s in [-1,1]:
        cord(g,[(.46,s*10.6,9.1),(6.1,s*10.68,7.88),(8.,s*11.07,3.9),
            (7.41,s*11.71,1.48),(5.25,s*10.44,-3.43)],
            [3.86,3.16,3.09,2.68,1.63],MEAT,16,2,rough=.089)
        for j in range(3):
            cord(g,[(1.21,12.6*s,11.8-j*3.),
                 (6.41,13.21*s,9.21-j*3.2),(9.81,11.91*s,6.26-j*2.82),
                 (11.77,8.84*s,5.-j*2.68)],[.83,1.11,.86,.42],SKIN if j%2 else LIVID,9,2,rough=.08)
        for j in range(4):
            z=6.42-1.58*j
            c=np.array([9.3,11.84*s,z])
            cord(g,[c-X*.4,c+Y*.98*s,c+X*.88+Y*.89*s,c+X*1.6-Y*.31*s],.206,STEEL,7,1)
    maw(g,True)
    maw(g,False)
    g.bone='spine'
    orbit(g,EYE_CENTER,4.21)
    for x,y,z,r,angle in [(9.04,6.89,12.84,2.5,27),(5.6,8.23,18.17,1.94,41),
          (3.07,-11.64,12.53,1.89,-57),(.36,-10.53,16.9,1.41,-69)]:
        c=np.array([x,y,z])
        R=rz(angle)@ry(-9)
        orbit(g,c,r,R)
        eyeball(g,c,r,R@rz(-.43*angle),False)
    # Flesh around a failed coronal repair, staples crossing the open seam.
    for s in (-1,1):
        cord(g,[(-6.,s*.61,19.),(-2.,s*.92,21.97),(2.9,s*.96,21.39),(6.,s*.84,19.7),
             (8.94,s*.76,18.03)],[.84,1.06,1.29,.97,.48],LIVID,10,2,rough=.14)
    for j in range(6):
        x=6.76-1.99*j
        z=22.82-.057*(x-.8)**2
        cord(g,[(x,-1.96,z-1.44),(x,-1.45,z+.28),(x,1.46,z+.28),(x,1.91,z-1.5)],.192,STEEL,7,1)
    g.bone='sac'
    g.lump([-.42,1.52,5.03],[5.88,6.51,7.52],MEAT,18,10,.15)
    for j in range(9):
        x,y=cos(j*2.399),sin(j*2.399)
        g.lump([4.5*x-1.06,4.5*y+1.07,8.32+1.5*sin(j*1.96)],[2.69,2.17,2.23],
               FAT if j in (2,6,7) else GUM,10,7,.22,phase=j)

def model(level):
    g=Geometry(level)
    lower=chassis(g)
    g=Geometry(level)
    tissue(g)
    plant(g)
    water_jacket(g)
    trunk=list(g.batches('lung',list(upper(POSE,0))))
    g=Geometry(level)
    g.bone='globe'
    eyeball(g,[0,0,0],4.26)
    return {'lower':lower,'upper':trunk,'head':list(g.batches('eye',list(head())))}
