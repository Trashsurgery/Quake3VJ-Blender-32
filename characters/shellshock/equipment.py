"""Paired ammunition belts, raised slide, laser sight and field watch."""
from form import *

def fitting(g):
    """Project fittings against the actual LOD of the vest and throat."""
    a,b,c=np.concatenate([v[t] for v,_,_,t in g.parts['spine']]).transpose(1,0,2)
    e1,e2=b-a,c-a
    normal=np.cross(e1,e2)
    def radius(center,axis):
        d=(normal*axis).sum(1)
        d=np.where(abs(d)>1.e-9,d,np.inf)
        origin=np.asarray(center)-a
        q=np.cross(axis,origin)
        u=(e2*q).sum(1)/d
        v=-(e1*q).sum(1)/d
        t=-(normal*origin).sum(1)/d
        return t[(u>=-1.e-7)&(v>=-1.e-7)&(u+v<=1.0000001)].max(initial=0.)
    return radius

def necklace(g,radius):
    # A continuous strand from the crimp, round the nape and back. The
    # rear arc rides below the skull pivot even with the chin lowered.
    half=[]
    for theta in np.r_[np.linspace(180,48,14),np.linspace(44,0,14)]:
        h=np.interp(theta,[0,8,17,24,32,46,64,92,133,180],
                    [13.01,14.02,15.71,16.69,17.55,18.39,18.83,18.94,18.92,18.91])
        axis=rz(theta)[:,0]
        r=max(radius(Z*(h+dh),axis)+extra for dh,extra in
              [(-.21,.092),(-.13,.158),(0,.205),(.16,.134)])
        r=max(r,np.interp(theta,[0,9,18,31,49,90],[5.85,5.82,5.64,5.19,3.8,0.]))
        # Enough clearance for each bead, including the slope where
        # the chain crosses the collar and the MD3 position tolerance.
        r+=np.interp(theta,[0,28,38,48,68,86,120,180],[0,0,.042,.102,.106,.067,.043,.032])
        half.append(h*Z+r*axis)
    half[-1]=np.array([5.85,0,13.01])
    path=np.vstack([half[::-1],np.array(half[1:])*[1,-1,1]])
    cord(g,path,.104,STEEL,7,1,caps=False,ref=X)
    g.spin(half[0],[(-.43,.144),(-.31,.185),(.31,.185),(.43,.144)],GUN,rx(90),9,False)
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    if g.level<2:
        def at(u):return np.array([np.interp(u,lengths,q) for q in path.T])
        for u in np.arange(.27,lengths[-1]-.25,[.497,.78][g.level]):
            if abs(u-lengths[-1]*.5)<.49 or (g.level and at(u)[2]>18.4):continue
            d=at(u+.09)-at(u-.09)
            R=facing(d,Z if abs(unit(d)[2])<.81 else X)
            g.spin(at(u),[(-.139,.081),(0,.147),(.139,.081)],STEEL,R,6,False)


def harness(g):
    necklace(g,fitting(g))
    for s in [-1,1]:
        path=[(-4.29,s*5.56,11.2),(-4.54,s*5.35,14.72),(-2.78,s*5.66,17.48),
              (.05,s*5.88,18.26),(2.91,s*5.71,17.52),(4.91,s*5.26,15.44),(5.54,s*4.4,13.17),
              (4.87,s*3.86,10.47)]
        if s>0:path+=[(4.48,3.36,7.81),(4.15,3.09,6.13)]
        else:path[-1]=(4.56,-4.95,12.56)
        cord(g,path,1.62,LEATHER,12,3,ref=Y,flat=.285)
        for k in [-1,1]:
            cord(g,[(x,y+1.48*k,z) for x,y,z in path],.17,TEAM,6,3)
        for j in range(2 if s<0 else 5):
            p=np.array([5.4-.291*j+(0 if j else -.27),s*(4.92-.397*j),14.89-1.77*j])
            R=rx(90*s-12*s)@rz(0)
            g.box(p,(1.57,3.29,1.42),RUBBER,rx(-s*11),.23)
            c=p+.77*X
            g.spin(c,[(-1.64,.28),(-1.24,.5),(-1.09,.54),(.93,.54),(1.1,.42),(1.31,.42),(1.47,.59),(1.69,.57)],BRASS,R,12)
            g.drum(c+R[:,2]*1.52,.609,.176,GOLD,R,12)
            g.spin(c,[(-2.08,.167),(-1.62,.354),(-1.36,.406)],STEEL,R,10)
            # A loop, rather than a floating block, embraces each cartridge.
            phi=np.linspace(-1.87,1.87,[9,7,5][g.level])
            arc=np.c_[.636*np.cos(phi),.636*np.sin(phi),np.zeros_like(phi)]
            v=np.vstack([(arc+Z*u)@R.T+c for u in (-.606,.606)])
            k=len(phi)
            faces=[f for i in range(k-1) for f in ((i,i+1,i+k+1),(i,i+k+1,i+k))]
            uv=[(u,v) for u in (0,1) for v in np.linspace(0,1,k)]
            g.emit(v,faces,texture(TEAM,uv))
            if g.level==0:
                for u in (-.606,.606):
                    ring=np.vstack([(arc+u*Z)@R.T+c,(arc*.793+u*Z)@R.T+c])
                    sign=1 if u>0 else -1
                    g.emit(ring,[f[::sign] for f in faces],texture(LEATHER,uv))

    pivot=np.array([5.85,0.,13.01])
    g.drum(pivot,.226,.44,BRASS,FWD,12)
    for sign in (-1,1):
        R=rx(22 if sign>0 else -28)
        c=pivot+sign*.124*X+R@[0,0,-.98]
        g.box(c,(.175,1.16,2.),STEEL,R,.40)
        g.spin(c+R@[.105,0,.753],[(-.064,.102),(.036,.112),(.062,.073)],BRASS,FWD,9,'front')
        # Incised service lines in the plate, read even when reduced.
        if g.level==0:
            for j,w in enumerate((.69,.55,.73)):
                g.box(c+R@[.091,-.355+w*.5,.298-.221*j],(.019,w,.043),GUN,R,.15)
    # The old plate split off the spine. One riveted corner still
    # holds the trefoil against the remaining left shoulder strap.
    R=rz(154)@FWD@rz(-23)
    pivot=np.array([-4.97,5.39,13.59])
    g.box(pivot,(4.61,4.78,1.12),LEATHER,R,.38)
    badge(g,pivot+.69*R[:,2],1.84,R)
    for x in (-1.76,1.76):
        g.drum(pivot+R@[x,1.93,.61],.19,.26,STEEL,R,7)
