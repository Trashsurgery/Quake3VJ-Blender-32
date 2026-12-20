"""Evert's fitted cap. X forward, Z up in the local tag_crown frame."""
import numpy as np
from math import pi,sin,cos
from geometry import FWD,rx,rz,STEEL,IRON,LEATHER,BRASS,CLOTH,BLOOD,FASCIA,texture
from motion import PIN

def cap(g):
    # The forehead and the leather lining are one continuous profile.
    # Leave the bright raised brow and the six moving eyelids uncovered.
    g.bone='tag_crown'
    n=[30,18,12][g.level]
    a=np.arange(n)*2*pi/n-pi
    c,d=np.cos(a),np.sin(a)
    rim=-2.25+1.86*np.maximum(0,c)**1.38+.13*np.sin(a*2+.32)
    def ring(h,x,y,off=0.):
        return np.column_stack((x*c+off,y*d,np.broadcast_to(h,n)))
    def seam(h,x,y):
        return ring(rim+h,x,y)
    def band(rows,tile):
        g.rings(rows,tile,caps=False)
    contact=seam(.13,8.36,8.98)
    def forehead(row,recess):
        row[:,0]-=recess*np.maximum(0,c)**3
        return row
    band([forehead(ring(-8.4,6.61,7.82),1.27),
          forehead(ring(-5.37,8.61,9.55),3.12),
          forehead(seam(-2.35,8.61,9.5),1.73),
          forehead(seam(-1.17,8.64,9.41),.59),
          seam(-.5,8.55,9.34),contact],FASCIA)
    # Share the contact ring exactly. Roll out over the skull and then up
    # into the woven band. There is no flat disk through the eyes.
    band([contact,seam(0.,8.85,9.38),seam(.28,9.05,9.62),ring(2.8,8.94,9.56),
          ring(3.39,8.61,9.34)],LEATHER)
    band([ring(.48,9.09,9.68),ring(.8,9.12,9.69)],BLOOD)
    band([ring(2.68,9.04,9.65),ring(3.04,9.11,9.68),ring(3.29,9.04,9.61)],STEEL)
    # The seat is almost level. The crushed cloth carries the rakish tilt.
    def puff(z,x,y,h):
        swell=1.46*c+.95*d+.64*np.sin(2*a)+.42*np.cos(3*a+.51)
        return ring(z+h*swell,x,y,h*.38)
    rows=[(3.15,8.8,9.33,0),(4.57,9.39,10.24,.48),(5.56,10.81,11.96,.95),
          (6.21,10.76,11.89,1.),(6.84,9.31,10.39,.91),
          (7.13,6.51,7.62,.61),(6.61,3.27,3.44,.18)]
    top=[puff(*row) for row in rows]
    b=np.linspace(-pi,pi,n+1)
    rr=np.array([.495,.46,.409,.386,.339,.249,.121])
    uv=.5+rr[:,None,None]*np.stack([np.cos(b),-np.sin(b)],axis=1)
    g.rings(top,CLOTH,caps=False,uv=uv)
    g.polygon(top[-1],CLOTH,uv[-1,:-1])
    band([puff(5.69,10.9,12.07,.96),puff(5.94,11.,12.17,.98),
          puff(6.14,10.84,11.99,1.)],STEEL)
    # Under-rolled lacquered peak. The front edge is turned down and
    # lifted over the temples. Back corners tuck beneath the side studs.
    count=[24,16,10][g.level]
    T=np.linspace(-1.42,1.42,count)
    def point(t,f,z):
        return np.array([(8.68+4.95*f)*cos(t),(9.53+.08*f)*sin(t),
                        .39-1.29*f-.42*sin(t)**2+.17*cos(2*t)+z])
    def strip(start,end,z1,z2,tile):
        v=np.array([point(t,b,z) for b,z in ((start,z1),(end,z2)) for t in T])
        uv=[(j/(count-1),i) for i in range(2) for j in range(count)]
        tr=[f for k in range(count-1) for f in [(k,k+count,k+count+1),(k,k+count+1,k+1)]]
        g.emit(v,tr,texture(tile,uv))
    strip(0,.925,0,0,LEATHER)
    strip(.925,1.,0,-.082,IRON)
    strip(1,1,-.082,-.48,LEATHER)
    strip(1,0,-.48,-.46,LEATHER)
    # Braid curves into the two enameled fasteners. A single strand
    # resolves better once the cap is just a few pixels tall.
    for k in range(2 if g.level==0 else 1):
        T=np.linspace(-1.386,1.386,[37,17,10][g.level])
        path=[]
        for t in T:
            w=t*24+k*pi
            dr=.145*cos(w) if not g.level else 0.
            rise=.157*sin(w) if not g.level else 0.
            path.append(((9.22+dr)*cos(t),(9.73+dr)*sin(t),1.29+rise+.34*sin(t)**2,
                         .188 if not g.level else .302))
        g.tube(path,STEEL,5,1,.02,ends=False)
    for s in [-1,1]:
        R=rz(79*s)@FWD
        g.spin([1.73,9.67*s,1.57],[(-.49,1.12),(.31,1.1)],IRON,R,12,'end')
        g.spin([1.75,10*s,1.57],[(-.14,.86),(.17,.81)],BRASS,R,12,'end')
        # Each feather curves around the crown. Its raised inner end
        # disappears beneath the cast socket of the badge.
        for j in range(3):
            w=5.84-1.33*j
            q=1.+w*.5
            R=rz(q*5.3*s)@rx(9*s)
            pos=[9.35-.043*q*q,q*s,5.14-j*.61]
            if g.level==0:g.box(pos,[.86,w+.35,.54],STEEL,R)
            else:
                # Taper the outer return into the crown at reduced LODs.
                a0,b0,c0=R.T
                p=np.array(pos)+a0*.45
                corner=[p+a*b0*w*.55+b*c0*.285 for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]
                g.polygon(corner,STEEL,[(0,0),(1,0),(1,1),(0,1)])
                if g.level==1:
                    for i in (0,1,2,3):
                        v0,v1=corner[i],corner[(i+1)%4]
                        g.polygon([v1,v0,v0-a0*1.05,v1-a0*1.05],STEEL,[(0,0),(1,0),(1,1),(0,1)])
    g.spin(PIN,[(-1.06,1.74),(-.35,1.87),(-.08,1.67)],IRON,FWD,18,'end')
    g.spin(PIN,[(-.47,1.893),(-.28,1.892)],STEEL,FWD,18,False)

def badge(g):
    # A rounded back keeps the pin engaged as the client adds look pitch.
    # Its pivot is at the center of the iron socket. It doubles as the HUD head.
    g.bone='badge'
    g.lump([-.13,0.,.01],[.74,1.34,1.32],IRON,15,9,.01)
    g.lump([.24,0.,.25],[.85,1.53,1.36],STEEL,19,11,.027)
    g.hull([.53,0.,-.96],[(-.68,.39,.72),(-.16,.53,.89),(.38,.52,1.13)],STEEL,.28)
    for s in (-1,1):
        g.lump([.72,s*1.08,-.42],[.37,.37,.34],STEEL,10,6,.02)
        g.lump([.95,s*.645,.18],[.215,.491,.464],LEATHER,13,8,.012,rx(-18*s))
        g.lump([.994,.102*s,-.46],[.145,.142,.247],LEATHER,9,5,0.,rx(-13*s))
        if g.level==0:
            g.tube([(1.02,.18*s,.53,.118),(.98,.67*s,.74,.16),(.75,1.22*s,.62,.078)],
                   STEEL,7,2,.02)
    for offset in (-.51,-.17,.17,.51):
        g.plate([1.073,offset,-1.06],.072,.46,IRON)
    return list(g.batches('crest',['badge','tag_badge']))
