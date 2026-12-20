"""Two steel crawler units and a rope-hoisted bulldozer blade."""
from geometry import *
from motion import lower,PLANE,TRACK,LINKS,HALF,RADIUS,rail,hook,mast,PIN

def bind(g,k,d,w):return [g.names.index(k),g.names.index(d),0,0,1-w,w,0,0]

def rivet(g,p,a,size=.43):
    g.drum(p,size,.39,BRASS if g.level==0 else IRON,facing(a,Y if abs(a@Y)<.91 else X),7)

def shoes(g,s):
    level=g.level
    # Local +Z is the outside, +X the direction of travel.
    g.level=max(g.level,1)
    for j in range(LINKS):
        g.bone=f'shoe{s}_{j}'
        g.box([0.,0.,.13],[3.72,10.86,1.25],IRON,b=.26)
        g.box([0.,0.,.97],[.86,11.41,.56],STEEL if j%3 else OXIDE,b=.25)
        if level==0:
            g.box([0.,5.13*s,.19],[2.,1.19,1.22],STEEL,b=.27)
    g.level=level

def running_gear(g,s):
    R=rx(-90*s)
    d=s*Y
    for j in (0,1,2):
        g.bone=f'wheel{s}_{j}'
        r=RADIUS*(1 if j<2 else .5)
        g.drum([0,0,0],r-.32,8.77,IRON,R,22)
        g.drum(d*4.44,r-.75,.41,OXIDE,R,20)
        g.trim(d*4.98,r-.44,1.,1.43,STEEL,R,25)
        g.drum(d*4.82,r*.72,.72,PAINT,R,22)
        if j<2:
            for k in range([8,6,4][g.level]):
                spoke=ry(360*k/[8,6,4][g.level])
                g.box(d*5.17+spoke@X*4.41,[4.56,.69,.77],IRON,spoke,b=.29)
        g.drum(5.32*d,r*.34,.88,IRON,R,15)
        g.drum(5.87*d,r*.24,.77,BRASS,R,8)
        if g.level==0:
            for k in range(5):rivet(g,d*6.25+ry(72*k)@X*r*.157,d,.32)
    g.bone='frame'
    # Fixed suspension rails, axle pin and side cheeks.
    g.box([0,20.6*s,PLANE+1.87],[24.73,3.55,7.5],PAINT,b=.28)
    g.box([0,22.81*s,PLANE+3.39],[21.41,1.28,2.4],IRON,b=.29)
    g.box([-.8,TRACK*s,PLANE+3.31],[27.,6.2,7.29],IRON,b=.23)
    g.drum(PIN+d*23.72,2.77,5.73,IRON,R,17)
    g.drum(PIN+d*26.53,2.36,.74,PAINT,R,14)
    g.drum(PIN+d*26.91,1.17,.66,BRASS,R,8)

def hoist(g,s):
    R=rx(-90*s)
    d=s*Y
    base=mast(s)
    toe=hook(s)
    g.bone='frame'
    for j,u in enumerate(([-1.9,16.71*s,-.51],[18.81,17.31*s,-.81])):
        g.strut(u,base,1.33 if j else 1.09,PAINT,9)
    g.box(base-[0.,0.,1.41],[4.24,3.83,6.71],IRON,b=.28)
    g.bone=f'sheave{s}'
    g.drum(base,2.52,2.31,STEEL,R,16)
    g.drum(base+1.21*d,2.74,.49,IRON,R,19)
    g.drum(base+1.57*d,2.18,.64,PAINT,R,16)
    g.drum(base+1.96*d,.83,.72,BRASS,R,6)
    g.bone='frame'
    for i in (-1,1):
        p=base+X*.93+Z*1.6+d*i*.47
        q=toe+Y*i*.47*s
        # Vertices along the free span interpolate between fixed pulley and
        # moving hook. No cable end is free in the air.
        g.tube([[*p,.41],[*q,.41]],ROPE,9,1,bind=lambda t:bind(g,'frame','blade',t))
    g.tube([[*base,.52],[*(base+2*Z-X),.48],[1.,20.64*s,2.38,.48],[-12.,16.9*s,1.71,.47]],ROPE,7,2)
    g.bone='blade'
    g.drum(toe,1.52,4.,IRON,R,12)
    g.drum(toe+d*2.,.94,.93,BRASS,R,7)
    g.box([14.13,25.11*s,-12.66],[31.72,2.32,3.71],PAINT,ry(3.),b=.28)
    g.strut(PIN+d*25.11,toe,1.11,IRON,10)
    g.strut(toe,[31.,23.*s,-17.76],1.61,PAINT,9)

def mouldboard(g):
    # Rolled sheet tracing a concave profile. Full-width wear lip and
    # two side stiffeners transfer the load into the push arms.
    g.bone='blade'
    rows=[(-20.91,1.31,28.61,34.12),(-18.2,1.12,28.59,31.34),
          (-15.71,1.06,28.58,29.91),(-11.33,1.21,28.54,29.39),(-7.81,1.18,28.57,29.86),
          (-5.91,1.28,28.56,30.72),(-4.43,1.21,28.52,32.11)]
    g.hull([0.,0.,0.],rows,PAINT,.27)
    g.box([32.17,0.,-4.43],[3.51,57.91,1.46],IRON,b=.32)
    g.box([34.69,0.,-20.51],[2.19,58.06,2.61],STEEL,ry(-36),b=.23)
    g.box([31.32,0.,-15.41],[1.14,57.46,1.31],IRON,ry(-18),b=.23)
    for s in (-1,1):
        g.hull([0.,s*27.89,0.],[(z,2.13,1.08,x) for z,_,w,x in rows],IRON,.32)
        g.box([30.96,24.05*s,-10.57],[.71,5.7,8.51],PAINT,b=.27,front=STRIPE)
        g.box([30.91,18.72*s,-10.57],[.61,2.47,8.41],OXIDE,b=.19)
    for j in range(-6,7):
        rivet(g,np.array([31.93,4.26*j,-15.47]),X,.46)
        rivet(g,np.array([33.98,4.26*j,-4.47]),X,.39)
    g.box([31.01,0.,-10.39],[1.04,9.47,8.4],IRON,b=.24,front=STENCIL)
    g.plate([31.57,0.,-10.39],8.05,8.06,STENCIL)
    for s in [-1,1]:
        for j in (1.,-1.):rivet(g,np.array([31.64,4.02*s,-10.39+3.21*j]),X,.32)

def crawler(level):
    g=Geometry(level)
    g.names=list(lower('HAUL',0.))
    g.bone='frame'
    g.hull([0,0,0],[(-16.6,16.7,11.),(-9.8,21.61,13.),(-3.41,21.19,13.5),(-.36,19.94,15.)],IRON,.26)
    g.box([-1.,0.,-1.03],[43.81,43.51,2.98],PAINT,b=.26)
    for s in (-1,1):
        shoes(g,s)
        running_gear(g,s)
        hoist(g,s)
    mouldboard(g)
    return list(g.batches('bed',g.names))
