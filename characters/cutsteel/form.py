"""Hand shaped cross sections. +X faces the audience, seam at the nape."""
from geometry import *

def section(g, rows, material, n=20, power=.87, origin=(0,0,0), R=I, detail=None, caps=True):
    n=max(8,2*round(n*[1,.7,.47][g.level]/2))
    a=np.arange(n)*2*pi/n-pi
    def shape(x):return np.sign(x)*np.abs(x)**power
    path=[]
    for row in rows:
        h,d,w,*extra=row
        x,y=(extra+[0.,0.])[:2]
        band=np.stack([x+d*shape(np.cos(a)),y+w*shape(np.sin(a)),np.full(n,h)],axis=1)
        if detail:band=detail(band,h,a)
        path.append(band@R.T+origin)
    g.rings(path,material,caps=caps)

def ball(g,c,size,tile,rot=I,n=14,m=8):
    g.lump(c,size,tile,n=n,m=m,rough=0,rot=rot)
def cord(g,path,r,tile,n=7,steps=2,**kw):
    radii=[r]*len(path) if np.isscalar(r) else r
    g.tube([(*p,k) for p,k in zip(path,radii)],tile,n=n,steps=steps,**kw)
def badge(g,c,r,rot=FWD):
    g.drum(c,r,.19,BRASS,rot,24,'top')
    g.spin(np.asarray(c)+.09*rot[:,2],[(-.01,.97*r),(.06,.93*r)],MARK,rot,24,'top')
