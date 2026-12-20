from form import *

def fitting(g):
    """Project fittings against the actual LOD of the vest and throat."""
    a,b,c=np.concatenate([v[t] for v,_,_,t in g.parts['torso']]).transpose(1,0,2)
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
                    [13.01,14.02,15.71,16.69,17.55,18.39,18.83,19.01,19.04,19.08])
        axis=rz(theta)[:,0]
        r=max(radius(Z*(h+dh),axis)+extra for dh,extra in
              [(-.21,.092),(-.13,.158),(0,.205),(.16,.134)])
        r=max(r,np.interp(theta,[0,9,18,31,49,90],[5.59,5.61,5.51,5.09,3.8,0.]))
        # Enough clearance for each bead, including the slope where
        # the chain crosses the collar and the MD3 position tolerance.
        r+=np.interp(theta,[0,28,38,48,68,86,120,180],[0,0,.042,.102,.106,.067,.043,.032])
        half.append(h*Z+r*axis)
    half[-1]=np.array([5.59,0,13.01])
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
    radius=fitting(g)
    necklace(g,radius)
    for s in [-1,1]:
        path=[(-3.41,3.25*s,1.84),(-3.64,3.39*s,2.79),(-3.84,3.62*s,5.12),
              (-4.32,3.87*s,7.58),(-4.68,4.11*s,9.81),(-4.99,4.56*s,12.37),(-4.86,5.12*s,14.84),
              (-3.34,5.42*s,17.26),(-1.51,5.51*s,18.24),(.04,5.6*s,18.53),(2.14,5.49*s,18.21),(3.87,5.34*s,17.04),
              (4.89,5.09*s,15.12),(5.62,4.49*s,13.29),(4.91,3.94*s,10.35),
              (4.26,3.38*s,7.75),(3.91,2.77*s,4.67),(3.21,2.52*s,1.3)]
        # Wide continuous strip. Texture coordinates run along the strap,
        # with an inset double stitch and burnished edges on both faces.
        rings=[]
        for p,d in zip(path,unit(np.gradient(path,axis=0))):
            b=unit(np.cross(d,Y)); w=np.cross(b,d)
            rings.append([p+a*w+k*b for a,k in ((-1.57,-.18),(-1.39,-.36),(1.39,-.36),(1.57,-.18),
                                               (1.57,.18),(1.39,.36),(-1.39,.36),(-1.57,.18))])
        # Form the broad face to the curve of the back. Use the shirt
        # surface at each edge, including the inner edge by the carrier.
        for i in range(7):
            for j,p in enumerate(rings[i]):
                padding=[.085,-.10,-.10,.085,.445,.625,.625,.445][j]
                base=radius([0,p[1],p[2]],-X)
                p[0]=-base-padding+(.17 if i==0 else -.18 if i<4 else -.036)
        for j in (0,4):
            surf=np.array(rings)[:,[(j+i)%8 for i in range(5)]]
            faces=[f for i in range(len(path)-1) for a in range(5*i,5*i+4) for f in ((a,a+1,a+6),(a,a+6,a+5))]
            uv=[(u,v) for v in np.linspace(0,1,len(path)) for u in (0,.055,.945,.979,1)]
            g.emit(surf.reshape(-1,3),faces,texture(WEB,uv))
        for j in range(6):
            z=14.89-1.77*j
            p=np.array([[5.22,5.83,5.26,4.75,4.41,4.19][j],s*(4.97-.398*j),z])
            R=rx(s*78)
            g.block(p,(1.22,3.25,1.41),RUBBER,rx(-s*12))
            c=p+.65*X
            # One continuous open case beneath a crimped rim and projectile.
            sides=12 if g.level==0 else 10
            body=[(-1.54,.348),(-1.16,.529),(1.05,.529),(1.18,.419),(1.34,.419),(1.45,.563)]
            if g.level==2:body=[body[j] for j in (0,1,2,5)]
            g.spin(c,body,BRASS,R,sides,False)
            g.spin(c,[(1.45,.563),(1.67,.563)],GOLD,R,sides,'top')
            g.spin(c,[(-2.09,.119),(-1.67,.334),(-1.43,.36)],STEEL,R,sides,'bottom')
            # A loop, rather than a floating block, embraces each cartridge.
            phi=np.linspace(-1.87,1.87,[9,7,5][g.level])
            arc=np.c_[.653*np.cos(phi),.653*np.sin(phi),np.zeros_like(phi)]
            v=np.vstack([(arc+Z*u)@R.T+c for u in (-.606,.606)])
            k=len(phi)
            faces=[f for i in range(k-1) for f in ((i,i+1,i+k+1),(i,i+k+1,i+k))]
            uv=[(u,v) for u in (0,1) for v in np.linspace(0,1,k)]
            g.emit(v,faces,texture(TEAM,uv))
            if g.level==0:
                for u in (-.606,.606):
                    ring=np.vstack([(arc+u*Z)@R.T+c,(arc*.81+u*Z)@R.T+c])
                    sign=1 if u>0 else -1
                    g.emit(ring,[f[::sign] for f in faces],texture(LEATHER,uv))
        g.box((-4.56,3.77*s,7.69),(1.23,3.69,1.68),GUN,rx(-s*9))
        g.box((-5.44,3.58*s,13.42),(.56,2.87,1.08),LEATHER,rx(s*7))
        g.spin((-5.76,s*4.35,13.48),[(-.17,.232),(.034,.233),(.097,.173)],BRASS,rz(180)@FWD,9,'top')
        g.box((-3.77,3.45*s,3.73),(.83,2.37,.74),LEATHER,rx(-s*5))
        g.spin((-4.213,s*3.42,3.72),[(-.15,.201),(.048,.199)],BRASS,rz(180)@FWD,9,'top')
        for z in [7.69,16.32]:
            if z<10:p=[-5.24,s*3.78,z]; R=rz(180)@FWD
            else:p=[-4.38,s*5.24,z];R=ry(-55)
            g.spin(p,[(-.18,.29),(.05,.31),(.12,.24)],BRASS,R,10,'top')
    g.bone='pendant'
    g.drum([0,0,0],.216,.29,BRASS,FWD,10)
    for s in (-1,1):
        r=rx(s*(21 if s>0 else 29))
        c=np.array([.028+.111*s,0,-.07])+r@[0,0,-.92]
        g.box(c,(.186,1.19,1.99),STEEL,r,.44,front=TAG)
        if g.level<2:
            g.spin(c+r@[.13,0,.735],[(-.074,.102),(.028,.11),(.066,.074)],BRASS,FWD,9,'top')
