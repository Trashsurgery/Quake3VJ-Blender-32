"""The bar, circulating cutters and grafted engine. All dimensions in game units."""
from math import pi,cos,sin
import numpy as np
from geometry import *
from motion import LINKS,RAIL
from roots import axis,strand

def extrude(g,outline,depth,tile,side=IRON,uv=None):
    # Counterclockwise x,z contour as seen from the port face.
    a=np.array([[x,-depth,z] for x,z in outline])
    b=a*[1.,-1.,1.]
    g.polygon(a,tile,uv)
    g.polygon(b[::-1],tile,None if uv is None else uv[::-1])
    # Continuous edge strip with separate flat faces.
    n=len(a)
    ring=np.arange(n)*2*pi/n
    st=[(.5+r*cos(t),.5+r*sin(t)) for r in (.29,.48) for t in ring]
    faces=[]
    for i in range(n):
        j=(i+1)%n
        faces.extend([(i,n+i,n+j),(i,n+j,j)])
    g.emit(np.vstack([a,b]),faces,texture(side,st))

def chain(g):
    rng=np.random.default_rng(132)
    for i in range(LINKS):
        g.bone=f'chain{i}'
        stain=i in [1,2,6,9,11,17,18,21,22,25,26,33]
        tile=BLOOD if stain else IRON
        g.block([0,0,.02],[2.56,1.96,.98],tile)
        s=(-1)**i
        if g.level<2:
            for face in [-1,1]:
                mint=BRASS if stain else STEEL
                if g.level==1:
                    # A stamped pin head at this scale. Its base is flush
                    # with the shoe and its centre is raised above it.
                    a=np.arange(6)*pi/3
                    pts=np.c_[.344*np.cos(a),.344*np.sin(a),np.zeros(6)]
                    r=rx(-90*face)
                    g.emit([0,.985*face,.02]+np.vstack([pts,[0.,0.,.153]])@r.T,
                           [(j,(j+1)%6,6) for j in range(6)],texture(mint,np.vstack([pts[:,:2],[0.,0.]])+.5))
                else:g.stud([0,.95*face,0],.343,.22,mint,rx(-90*face),6)
        if i%2==0:
            # The hooked chisel projects beyond the guide, with its bent
            # cap alternating across the kerf.
            leaf=BLOOD if i%10==0 or i==24 else STEEL
            h=1.61+rng.uniform(-.14,.14)
            extrude(g,[(-1.09,.41),(.64,.41),(1.04,h),(-.41,h-.24)],.83,leaf,leaf)
            if g.level<2:g.box([.39,.28*(-1)**(i//2),h-.07],[1.32,1.97,.27],STEEL,I,.23)
        elif g.level==0:
            g.box([.48,0,.55],[.67,1.64,.51],tile,ry(18),.2)

def saw(g):
    g.bone='drive'
    coords=[]
    for center,phi in [(5.85+RAIL,-pi/2),(5.85,pi/2)]:
        for a in np.linspace(phi,phi+pi,[15,10,7][g.level]):
            coords.append((center+4.05*cos(a),4.05*sin(a)))
    uv=[((x-1.8)/(RAIL+8.1),.5-z/8.1) for x,z in coords]
    extrude(g,coords,.83,BAR,IRON,uv)
    tip=np.array([5.85+RAIL,0,0])
    for s in [-1,1]:
        g.trim(tip+.99*s*Y,1.54,.35,.23,STEEL,rx(-90*s),16)
        g.stud(tip+.79*s*Y,.97,.31,IRON,rx(-90*s),12)
        g.stud(tip+1.07*s*Y,.47,.17,BRASS,rx(-90*s),6)
        if g.level<2:
            for j in range(6):
                a=2*pi*j/6
                g.stud(tip+[2.47*cos(a),.8*s,2.47*sin(a)],.21,.15,IRON,rx(-90*s),6)
    # Asymmetric enamel shroud, air intake and exposed clutch.
    g.hull([1.23,0,0],[(-6.1,5.38,4.3),(-4.46,7.22,5.38,0,0),
        (3.41,7.22,5.4),(6.24,5.12,4.3,-1.,0)],PAINT,.31)
    g.box([.32,0,5.39],[9.59,9.64,2.68],IRON,I,.35)
    g.drum([.1,1,7.13],2.01,1.19,BRASS,I,12)
    g.drum([.1,1,7.82],1.81,.48,CABLE,I,12)
    for s in (-1,1):
        R=rx(-s*90)
        g.drum([4.4,5.54*s,.08],4.39,1.14,IRON,R,20,cap=(False,True))
        g.drum([4.4,6.05*s,.08],3.83,.83,PAINT,R,20,cap=(False,True))
        g.drum([4.4,6.64*s,.08],2.26,.64,CABLE,R,16,cap=(False,True))
        g.trim([4.4,7.09*s,.08],2.18,.31,.52,STEEL,R,16)
        g.bone='clutch'
        g.stud([4.4,6.81*s,.08],1.06,.68,BRASS,R,6)
        g.stud([4.4,7.45*s,.08],.51,.15,IRON,R,6)
        if g.level!=2:
            for k in range(6):
                phi=k*60+20
                g.box([4.4+1.46*cos(phi*pi/180),7.06*s,.08+1.46*sin(phi*pi/180)],
                      [.89,.31,.23],BRASS if k==1 else STEEL,ry(18-phi))
        g.bone='drive'
        for k in range(4):
            a=k*pi/2+.68
            g.stud([4.4+3.07*cos(a),6.42*s,.08+3.07*sin(a)],.42,.42,STEEL,R,6)
        g.box([-2.03,s*5.71,-.1],[4.33,.93,7.47],CABLE)
        for k in range(6 if g.level<2 else 4):
            g.box([-2.04,s*6.31,-2.92+k*(1.12 if g.level<2 else 1.7)],[3.88,.51,.49],STEEL,rx(-25*s))
        g.hull([8.44,2.01*s,-.14],[(-4.78,1.59,.53,-.52,0),(.26,1.95,.5),(4.84,1.78,.51,.42,0)],IRON,.21)
        if g.level<2:
            for z in [-2.33,1.06,4.06]:
                g.stud([8.91+z*.13,2.47*s,z],.41,.28,BRASS,R,6)
        for k in range(3):
            g.box([10.,2.18*s,-3.51+k*3.1],[3.5,1.05,1.01],BLOOD if k==0 else STEEL,ry(25))
        strand(g,[[4.2,s*4.,3.4],[5.2,5.25*s,6.2],[7.,5.43*s,8.7],
                  [7.4,3.85*s,9.46],[7.4,0.,9.46]],.55,CABLE,9,2,rough=.0,caps=(False,s==1))
    # Blood trails are fixed to the edge of the housing, clear of the return run.
    for x,y,z,L in [(4.,-3.,-5.58,3.28),(.6,-3.,-5.61,2.04),(8.4,-2.,-4.12,4.81)]:
        strand(g,[[x,y,z],[x-.18,y,z-L*.67],[x-.14,y,z-L]],[.38,.12,.21],BLOOD,5,1,caps=(False,True))
    # Shredded fibres snagged on the bucking spikes.
    for x,z,drop in [(7.75,-3.4,5.25),(10.2,-3.51,4.18),(11.31,-4.01,2.93)]:
        strand(g,[[x,-2.31,z],[x-.22,-2.69,z-.94],[x+.25,-2.39,z-drop*.68],
            [x+.31,-2.29,z-drop]],[.54,.37,.09,.18],BLOOD,6,2,caps=(False,True))
    chain(g)
