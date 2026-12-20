"""Walking yew belfry with a living clapper."""
from geometry import *

BIO = ("At curfew, four bent yew roots carry a drowned belfry up from the river. "
       "Six small chimes hang under the eaves. The bronze bell swings on its iron pins, "
       "and the human eye that serves as its clapper follows a fraction of a beat behind.")
TITLE = 'Curfew'
COLOR = (39,138,132)
NECK = (0,0,-3.36)
FOCUS = (0,0,7.25)
WEAPON = (7,-13,9)
ANGLE = -20
TRAVEL = 18
HINGE = np.array([0.,0.,18.])

def pin(u,s):
    return (np.array([4*u,10*s,-5]),np.array([12*u,19*s,-8]),np.array([14*u,15*s,-20]))

def bend(a,b):
    x,y,z=np.cross(unit(a),unit(b))
    k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return I+k+k@k/(1+unit(a)@unit(b))

def feet(g,u,s):
    a,b,c=pin(u,s)
    name=f'lower_{u}_{s}'
    g.bone=name+'hip'
    g.tube([(*a,4.77),(*(a*.45+b*.55+1.4*Z),3.68),(*b,3.23)],BARK,14,3,.21)
    g.lump(b,(3.69,3.88,3.68),ROT,13,8,.12)
    g.drum(b+3.1*s*Y,2.64,1.19,IRON,rx(-90*s))
    g.drum(b+3.81*s*Y,1.64,.83,BRASS,rx(-90*s),9)
    g.bone=name+'shin'
    g.tube([(*b,3.06),(*(b*.45+c*.55-2.13*u*X),2.64),(*c,3.21)],BARK,14,3,.19)
    g.tube([(*(b+2.5*s*Y),.54),(*(b*.5+c*.5+2.13*s*Y-u*X),1.14),
            (*(b*.28+c*.72+1.5*u*X),.94),(*(c+4.21*u*X-Z),.17)],WOOD,9,3,.12)
    g.drum(c+.17*(b-c)-.62*u*X,3.63,1.86,PAINT,facing(b-c),15)
    g.bone=name+'pad'
    g.lump(c,(4.51,3.41,3.83),ROT,14,8,.14)
    for j in range(-1,2):
        tip=c+[u*(8.-j*j*2),j*4.52,-2.52]
        g.tube([(*(c+1.51*j*Y),2.),(*(c+[u*4,2.96*j,0]),1.83),(*tip,.69)],BARK,9,2,.14)
        g.lump(tip,(1.48,1.15,1.53),WOOD,10,6,.08)
        g.tube([(*tip,.83),(*(tip+[1.6*u,j*.6,-.91]),.22)],WOOD,8)

def limbs(g):
    for s in (-1,1):
        for u in (-1,1): feet(g,u,s)
        g.bone='lower'
        g.tube([(-5,s*11,-6,5.41),(0,s*11,-4,5.3),(6,s*11,-5,4.45)],ROT,13,3,.18)
        g.bone='upper'
        for u in (-1,1):
            g.tube([(u*4,s*11,-6,4.53),(u*6,s*15,1,3.57),(u*6,s*14,9,2.56),
                    (u*3,s*12,14,2.66),(u*1,s*12,19,3.19)],BARK,15,3,.17)
            g.tube([(u*7,s*13,-3,1.1),(u*4,s*17,4,1.47),(u*6,s*15,8,1.16),
                    (u*6,s*13,14,.46)],WOOD,10,3,.21)
            g.tube([(u*7,s*14,1,1.9),(u*9,s*16,4,1.5),(u*9.5,s*23,5,1.43),
                    (u*10,s*27,10,.57),(u*9,s*26,14,.17)],BARK,11,3,.14)
            g.tube([(u*9,s*21,5,1.),(u*8,s*19,9,.79),(u*7,s*19,13,.15)],WOOD,8,3,.17)
            for j in range(4):
                p=np.array([9.8*u, s*(22+j*1.46),6+.44*j+1.31*cos(3*j)])
                g.lump(p,(2.21,2.74,1.77),MOSS,10,5,.21,rx(j*19*s),j)
            for j in range(2):
                x=u*(5.83+j)
                y=s*(14.7+j*.51)
                g.lump((x,y,10.2+j*2),(3.16,2.26,.91),FUNGUS,11,6,.08,ry(-11*u))
        # Suspension lugs join the twisted posts to the transverse beam.
        g.box((0,11.56*s,17),(8.,4.7,7.1),IRON)
        g.drum((0,12*s,18),3.18,7.2,PAINT,rx(90),18)
        g.drum((0,15.78*s,18),2.31,1.31,BRASS,rx(90),13)
        g.drum((0,16.6*s,18),1.31,.71,STEEL,rx(90),7)
        g.box((0,13*s,20),(21.,5.61,2.1),WOOD)
        g.box((0,13*s,21.1),(23.,6.1,1.4),PAINT)
        if not g.level:
            for j in range(4):
                x=6.9+.76*j
                y=(20+1.72*j)*s
                g.tube([(x,y,5.66,.6),(x+.77,y,2.87,.66),(x-.14,y-.36,-.38-j,.32),
                        (x+.98,y+.31,-5.63+2.3*sin(j*4),.13)],MOSS,7,3,.15)
    for s in (-1,1):
        # Three shorter chimes hang behind each fork, clear of the bell's swing.
        g.box((-9.6,14*s,18.21),(2.13,11.64,2.28),WOOD)
        g.strut((-5,13*s,12),(-9.6,17*s,18.27),.94,IRON)
        for j in range(3):
            p=np.array([-10.,s*(11+j*3.26),16.5])
            d=6+j*3-s
            g.strut(p+1.62*Z,p-3.1*Z,.35,ROPE)
            g.spin(p,[(-d,1.23),(-d+.87,.92),(-2,.91),(-1.84,.76)],BRASS,n=12)
            g.drum(p-(d-.53)*Z,1.27,.44,PAINT,n=14)

def belfry(g):
    g.bone='upper'
    for s in (-1,1):
        r=rx(-s*24)
        g.box((0,8.66*s,23.78),(20.2,19.46,1.94),ROT,r)
        for j in range(4):
            c=np.array([0,8.66*s,23.78])+r@[0,s*(j-1.5)*5,1.34]
            for k in range(-2,3):
                g.box(c+[k*4.43,0,.14*cos(k*4+j)],(4.33,6.27,1.18),PAINT,r@rx(-s*7))
        for x in (-11.43,11.43):
            g.box((x,8.66*s,24.12),(1.6,20.84,2.36),BRASS,r)
            for i in range(-1,2):
                g.drum(np.array([x*1.075,8.66*s,24.12])+r@[0,i*6,0],.53,.8,IRON,FWD,9)
    g.strut((-13,0,28.17),(13,0,28.17),1.41,PAINT,15)
    # Cap both exposed ends of the ridge with brass collars and iron pins.
    for s in (-1,1):
        g.drum((s*12.18,0,28.17),1.76,1.76,BRASS,FWD,16)
        g.drum((s*13.21,0,28.17),.82,.47,IRON,FWD,8)
    g.box((8.5,0,21.4),(4.43,26,2.32),BARK)
    g.box((10.32,0,22.8),(1.41,7.46,5.34),IRON,front=STENCIL)
    g.bone='upper_yoke'
    g.drum(HINGE,1.79,23,IRON,rx(90),18)
    g.box(HINGE,(5.46,17.62,3.1),WOOD)
    for s in (-1,1):
        g.box((0,4*s,17.54),(6.32,1.4,4.38),IRON)
        g.drum((3.23,4*s,17.74),.72,.74,BRASS,FWD,9)
    # Open casting, flared lip and shadowed interior.
    g.spin(HINGE,[(-17,8.9),(-16.66,9.25),(-15.76,9.04),(-14.49,8.01),(-12.4,7.14),
                 (-8.18,6.32),(-5.1,6.09),(-3.77,5.53),(-3.,4.17),(-2.8,2.66),
                 (-.42,2.62)],BRASS,n=34,cap=False)
    g.spin(HINGE,[(-3.,3.21),(-4.9,5.43),(-11,5.73),(-14,6.64),(-16.9,7.92),(-17.11,8.94)],
           DARK,n=31,cap=False)
    for z,r,w in [(1.19,9.23,.81),(3.79,8.15,.67),(4.51,7.84,.25),(11.68,6.55,.57),(12.65,6.51,.38)]:
        g.trim((0,0,z+w),r,.93,w,GOLD if w<.65 else IRON,n=30)
    for i in range(14):
        r=rz(i*360/14)
        g.box(r@[6.74,0,8.3],(.73,1.7,1.7),PAINT,r@ry(-11)@rx(45))
        g.drum(r@[7.12,0,8.3],.39,.29,GOLD,r@FWD,8)
    g.bone='upper_clapper'
    g.strut((0,0,16),(0,0,-3),.71,IRON,14)
    g.drum((0,0,.22),1.32,1.61,GOLD,n=17)
    # The eye can turn in play while the pivot stays on the clapper.
    g.bone='head'
    p=np.array(NECK)
    g.lump(p,(4.08,4.26,4.1),WHITE,22,13,.024)
    g.spin(p,[(2.71,3.14),(3.37,2.62),(4.04,1.44),(4.23,.61)],IRIS,FWD,25)
    g.trim(p+3.11*X,3.44,.48,.76,IRON,FWD,21)
    g.lump(p+[4,-.56,1.18],(.3,.52,.53),GLOW,9,5,.01)

def sculpt(g):
    limbs(g)
    belfry(g)

def pose(t,gait,act):
    q=t*2*pi
    ring=(5+6*gait)*sin(q)+act*(38*cos(q*2)-18*sin(q))
    clapper=xf(HINGE,ry(-ring+6*sin(q)+11*act*sin(2*q+.48)))
    out={'head':clapper, 'upper_yoke':xf(HINGE,ry(-ring)), 'upper_clapper':clapper}
    for s in (-1,1):
        for u in (-1,1):
            a,b,c=pin(u,s)
            name=f'lower_{u}_{s}'
            v=(t+.125*(1+s)+.25*(1+u))%1
            f=max(0,(v-.71)/.29)
            d=gait*(TRAVEL*(.355-v+f-sin(2*pi*f)/(2*pi))*X+sin(pi*f)**2*(Z*5.6+s*Y*1.8))
            foot=c+d
            l=np.linalg.norm(foot-a)
            axis=unit(foot-a)
            p=(l*l+(b-a)@(b-a)-(c-b)@(c-b))/(2*l)
            k=a+axis*p+unit(b-a-axis*((b-a)@axis))*np.sqrt(max(.01,(b-a)@(b-a)-p*p))
            out[name+'hip']=xf(a,bend(b-a,k-a))
            out[name+'shin']=xf(b,bend(c-b,foot-k),k-b)
            out[name+'pad']=xf(c,ry(-2*u*d[2]),d)
    return out
