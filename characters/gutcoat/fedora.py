"""Felt blocked to the lookout's skull. Coordinates are in the neutral head frame."""
from math import pi
import numpy as np
from geometry import WOOL, TAPE, RIBBON, BAND, BRASS, texture, rx, ry, rz

CENTRE_X=-2.45

def oval(a,x,y,z):
    return np.stack([CENTRE_X+x*np.cos(a),y*np.sin(a),np.broadcast_to(z,np.shape(a))],axis=-1)

def brow(a):
    # Bridge the eyes with a shallow dip, easing down at the temples.
    front=np.maximum(0.,np.cos(a))
    return 5.57*front**3*np.sin(a)**2+.80*front**8

def seat(a):
    return 4.21+1.70*np.cos(a)-.56*np.sin(a)+1.33*brow(a)

def edge(a):
    return seat(a)+.42*brow(a)+.87*np.sin(a)**2-.33*np.cos(a)

def brim_tag():
    return oval(0.,12.15,13.04,edge(0.)+.22),ry(-4.)@rx(-2.5)

def fedora(g):
    g.bone='crown'
    n=[56,44,32][g.level]
    a=np.arange(n)*2*pi/n
    q,s=np.cos(a),np.sin(a)
    foot=seat(a)
    lip=edge(a)
    # Measured sections under the band from forehead to nape. Tuck the
    # inside edge into the skin. Leave the centre hollow for the skull.
    inner=np.interp(np.degrees(np.arccos(q)),np.arange(0,181,10),
        [4.07,4.22,4.90,5.55,5.65,5.47,5.19,4.84,4.76,4.60,
         4.48,4.31,3.98,3.65,3.37,3.11,2.91,2.79,2.76])-.56
    lining=oval(a,6.60,7.10,inner)
    join=oval(a,8.17,8.94,foot)
    g.rings([lining,oval(a,7.28,7.95,.45*inner+.55*foot-.12),join],TAPE,caps=False)
    # The edge binding shares the outermost rings of the felt.
    low=oval(a,12.08,12.98,lip+.06)
    high=oval(a,12.05,12.95,lip+.37)
    g.rings([join,oval(a,10.46,11.32,.42*foot+.58*lip-.05),
             oval(a,11.83,12.72,lip-.06),low],WOOL,caps=False)
    g.rings([low,oval(a,12.15,13.04,lip+.22),high],TAPE,caps=False)
    rim=oval(a,8.16,8.95,foot+.45)
    g.rings([high,oval(a,11.84,12.76,lip+.48),
             oval(a,10.46,11.32,.42*foot+.58*lip+.41),rim],WOOL,caps=False)
    # The felt relaxes above the ribbon, keeping the centre pinch straight.
    band=4.21+1.70*q-.70*s+1.05*np.maximum(q,0.)**1.4
    def level(z,blend):
        return z+(1.-blend)*foot+blend*band
    line=oval(a,8.04,8.81,level(2.26,.78))
    seam=oval(a,8.03,8.80,level(2.44,.84))
    top=oval(a,7.94,8.72,level(2.74,.94))
    g.rings([rim,oval(a,8.24,9.03,level(.61,.06)),line],RIBBON,caps=False)
    g.rings([line,seam],BAND,caps=False)
    g.rings([seam,oval(a,8.01,8.78,level(2.65,.91)),top],RIBBON,caps=False)
    rows=[top]
    pinch=np.exp(-((abs(s)-.59)/.27)**2)*(q>0)
    for z,x,y,k in [(3.24,7.88,8.59,.16),(5.08,7.64,8.37,.78),(6.42,7.41,8.08,1.),
                    (6.77,7.07,7.77,1.),(6.79,6.44,6.35,1.),(6.44,5.54,4.25,1.),
                    (5.63,5.,2.33,1.),(5.15,4.24,.63,1.)]:
        w=1-.22*k*pinch
        height=4.21+z+q*(.2*x+.72*k)-.081*y*s-.36*k*s*s+(1.-k)*np.maximum(q,0.)**1.4
        rows.append(oval(a,x*w,y*w,height))
    g.rings(rows,WOOL,caps=False)
    ring=rows[-1]
    uv=np.vstack([np.c_[.5+.44*q,.5-.44*s],[.5,.5]])
    g.emit(np.vstack([ring,ring.mean(0)]),[(n,j,(j+1)%n) for j in range(n)],texture(WOOL,uv))
    # Folded grosgrain bow and brass pin on the high side.
    base=np.array([CENTRE_X,-9.02,6.55])
    for side in (-1,1):
        r=ry(-12)@rz(11.*side)
        pos=base+ry(-12)@[1.44*side,.10,0.]
        g.box(pos,[3.04,.61,2.05],RIBBON,r)
        if g.level<2:g.box(pos+[0,-.34,.03],[3.02,.14,.24],BAND,r)
    g.box(base+[0,-.26,0],[1.09,.78,2.25],TAPE,ry(-12))
    g.spin(base+[0,-.65,0],[(0,.4),(.1,.45),(.22,.33)],BRASS,rx(90),12)
