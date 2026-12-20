"""The bar, circulating cutters and grafted engine. All dimensions in game units."""
from math import pi,cos,sin
import numpy as np
from geometry import *
from motion import LINKS,RAIL
from legs import axis,strand

def extrude(g,outline,depth,tile,side=IRON,uv=None):
    # Counterclockwise x,z contour as seen from the port face.
    a=np.array([[x,-depth,z] for x,z in outline])
    b=a*[1.,-1.,1.]
    g.polygon(a,tile,uv)
    g.polygon(b[::-1],tile,None if uv is None else uv[::-1])
    for i,j in zip(range(len(a)),np.roll(np.arange(len(a)),-1)):
        g.polygon([a[i],b[i],b[j],a[j]],side)

def chain(g):
    rng=np.random.default_rng(132)
    for i in range(LINKS):
        g.bone=f'chain{i}'
        stain=i in [1,2,6,9,11,17,18,21,22,25,26,33]
        tile=BLOOD if stain else IRON
        g.box([0,0,.02],[2.58,1.96,.98],tile,I,.26)
        s=(-1)**i
        if g.level<2:
            g.drum([0,-1.04,0],.313,.21,BRASS if stain else STEEL,rx(90),7)
            if not g.level:g.drum([0,1.04,0],.313,.21,STEEL,rx(90),7)
        if i%2==0:
            # The hooked chisel projects beyond the guide, with its bent
            # cap alternating across the kickback.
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
        g.drum(tip+.87*s*Y,.89,.22,IRON,rx(90),13)
        g.drum(tip+1.01*s*Y,.45,.23,BLOOD,rx(90),8)
        if g.level<2:
            for j in range(6):
                a=2*pi*j/6
                g.drum(tip+[2.47*cos(a),.884*s,2.47*sin(a)],.179,.125,IRON,rx(90),6)
    # Asymmetric enamel shroud, air intake and exposed clutch.
    g.hull([1.23,0,0],[(-6.1,5.38,4.3),(-4.46,7.22,5.38,0,0),
        (3.41,7.22,5.4),(6.24,5.12,4.3,-1.,0)],ENAMEL,.31)
    g.box([.32,0,5.39],[9.59,9.64,2.68],IRON,I,.35)
    g.drum([.1,1,7.13],2.01,1.19,BRASS,I,12)
    g.drum([.1,1,7.82],1.81,.48,CABLE,I,12)
    for s in (-1,1):
        R=rx(-s*90)
        g.drum([4.4,5.57*s,.08],4.39,1.0,IRON,R,20)
        g.drum([4.4,6.05*s,.08],3.83,.83,ENAMEL,R,20)
        g.drum([4.4,6.64*s,.08],2.26,.64,CABLE,R,16)
        g.trim([4.4,7.09*s,.08],2.18,.31,.52,STEEL,R,16)
        g.drum([4.4,7.14*s,.08],.89,.7,BRASS,R,6)
        for k in range(4):
            a=k*pi/2+.68
            g.drum([4.4+3.07*cos(a),6.61*s,.08+3.07*sin(a)],.34,.42,STEEL,R,6)
        g.box([-2.03,s*5.71,-.1],[4.33,.93,7.47],CABLE)
        for k in range(6 if g.level<2 else 4):
            g.box([-2.04,s*6.31,-2.92+k*(1.12 if g.level<2 else 1.7)],[3.88,.51,.49],STEEL,rx(-25*s))
        g.box([9.02,2.01*s,-.14],[2.26,.92,9.17],IRON,ry(-7))
        for k in range(3):
            g.box([10.,2.18*s,-3.51+k*3.1],[3.5,1.05,1.01],BLOOD if k==0 else STEEL,ry(25))
        strand(g,[[4.2,s*4.,3.4],[5.2,5.25*s,6.2],[6.51,4.36*s,6.74],
                  [7.4,3.41*s,7.24],[7.4,0.,7.24]],.55,CABLE,9,2,rough=.0)
    # Blood trails are fixed to the edge of the housing, clear of the return run.
    for x,y,z,L in [(4.,-3.,-5.72,3.28),(.6,-3.,-5.85,2.04),(8.4,-2.,-4.12,4.81)]:
        strand(g,[[x,y,z],[x-.18,y,z-L*.67],[x-.14,y,z-L]],[.38,.12,.21],BLOOD,6,2)
    # Shredded fibres snagged on the bucking spikes.
    for x,z,drop in [(7.75,-3.4,5.25),(10.2,-3.74,4.18),(12.,-4.21,2.93)]:
        strand(g,[[x,-2.31,z],[x-.22,-2.69,z-.94],[x+.25,-2.39,z-drop*.68],
            [x+.31,-2.29,z-drop]],[.54,.37,.09,.18],BLOOD,7,2)
    chain(g)
