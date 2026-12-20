"""Webbed left hand. Curl the four articulated pad chains around the actual grip."""
import numpy as np
from webbing import boundary,Surface
from geometry import WEB
from math import cos,sin,pi,sqrt

def sword_hand(g):
    g.bone='sword_hand'
    surf=Surface()
    across,depth=[(3,3),(2,2),(1,2)][g.level]
    rim=boundary(4*across,depth)
    # Keep the fingers centred about the shaft through the entire motion.
    def weights(w):return None
    wrist=[
        (-4.03,-5.18,2.62,1.02,.87,0.),
        (-3.53,-4.12,2.07,1.55,1.28,.04),
        (-2.77,-3.49,1.89,1.58,1.14,.25),
        (-2.03,-2.81,1.72,1.66,1.05,.6),
        (-1.48,-2.13,1.70,1.79,.89,.90),
        (-1.09,-1.41,1.78,1.99,.75,1.),
        (-.78,-.75,1.86,2.13,.69,1.),
        (-.64,.01,1.76,2.18,.61,1.)]
    for k,(x,y,z,w,h,flex) in enumerate(wrist):
        ring=[]
        for i,j in rim:
            u,v=i/(2*across)-1,2*j/depth-1
            r=k/7
            l=u*sqrt(1-(.28-.23*r)*v*v)
            d=v*sqrt(1-(.64-.44*r)*u*u)
            pos=[x-w*l,y-.11*u*u,z+h*d*(1.-.066*r*cos(4*pi*u))]
            ring.append(surf.add(np.array(pos),l,d,.053+.049*k,.19 if k<5 else .31,weights(flex)))
        if k:surf.join(prev,ring)
        else:surf.close(ring[::-1],surf.add(np.array([x,y,z]),0.,0.,.004,0.,weights(0)))
        prev=ring
    base=dict(zip(rim,prev))
    for i in range(across,4*across,across):
        lo,hi=(surf.points[base[i,j]] for j in [0,depth])
        for j in range(1,depth):
            p=lo+j/depth*(hi-lo)+np.array([0,.155,0])
            base[i,j]=surf.add(p,i/(2*across)-1,2*j/depth-1,.409,.34,weights(1.))
    contour=boundary(across,depth)
    angles=(2*np.arange(len(contour))-across)*pi/len(contour)-pi*.5
    for finger in range(4):
        loop=[base[i+across*finger,j] for i,j in contour]
        f=finger-1.5
        def point(t,shift=0,r=0):
            a=t*pi/180
            return np.array([-.64-1.145*f+shift,(1.595+r)*sin(a),(1.595+r)*cos(a)])
        for j,(t,w,h) in enumerate([(18,.51,.53),(34,.48,.47),(51,.445,.447),(68,.44,.45),
            (85,.44,.459),(102,.396,.433),(119,.38,.437),(137,.41,.45),(150,.482,.46),
            (161,.544,.43),(172,.538,.421),(181,.45,.358),(190,.25,.195)]):
            ring=[]
            phase=.44+j*.041
            for angle in angles:
                u,v=cos(angle),sin(angle)
                p=point(t-3*abs(f),-u*w,v*h)
                ring.append(surf.add(p,.62*u+.21*f,v,phase,.24 if j<2 else .085,weights(1.)))
            surf.join(loop,ring)
            loop=ring
        surf.close(loop,surf.add(point(194-3*abs(f)),.21*f,.0,.997,.035,weights(1.)))
    surf.emit(g,16+WEB,np.zeros(3),1)
