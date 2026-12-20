"""Loft the skull along its nasal ridge, with openings for the orbits and nares."""
from parts import *
from eyes import orbit

# x, half-width, crown, mouth line. Both sides share the unmodified nasal ridge.
SKULL=np.array([
    (12.31,.4,10.97,8.94),(12.86,1.71,12.44,7.23),(13.9,2.81,13.61,6.6),
    (15.14,3.46,14.26,6.02),(16.43,3.88,14.62,5.73),(17.23,3.98,14.63,5.7),
    (18.08,4.03,14.42,5.84),(18.84,3.95,14.12,6.07),(19.61,3.75,13.64,6.35),
    (20.37,3.46,13.04,6.48),(21.16,3.14,12.38,6.45),(21.99,2.78,11.79,6.28),
    (22.87,2.55,11.23,6.04),(23.81,2.41,10.69,5.84),(24.76,2.31,10.21,5.67),
    (25.66,2.26,9.82,5.55),(26.36,2.31,9.58,5.49),(26.91,2.39,9.47,5.42),
    (27.32,2.41,9.36,5.4),(27.76,2.37,9.24,5.38),(28.16,2.25,9.09,5.38),
    (28.55,2.01,8.91,5.41),(28.91,1.58,8.62,5.49),(29.19,1.12,8.28,5.52),
    (29.37,.64,7.97,5.56),(29.45,0.,7.71,5.58)])
FRACTION=[1,.971,.897,.786,.65,.505,.366,.233,.13,.052,0]
GIRTH=[0,.383,.668,.852,.956,1,.99,.952,.941,.918,.792]

def patch(g,p,n,uv,tile,mask=None,flip=False):
    """Emit only the used points, preserving normals on material boundaries."""
    h,w=p.shape[:2]
    ids=np.arange(h-1)[:,None]*w+np.arange(w-1)
    if mask is not None:ids=ids[mask]
    ids=ids.reshape(-1,1)
    tris=np.vstack([ids+[0,w,w+1],ids+[0,w+1,1]])
    if flip:tris=tris[:,::-1]
    keep,ind=np.unique(tris.ravel(),return_inverse=True)
    g.emit(p.reshape(-1,3)[keep],ind.reshape(-1,3),texture(tile,uv.reshape(-1,2)[keep]),
           n.reshape(-1,3)[keep])

def opening(i,k,j,l):
    # In x,down coordinates, the perimeter walks along the top edge first.
    return tuple(np.array(([(x,j) for x in range(i,k)]+[(k,y) for y in range(j,l)]+
            [(x,l) for x in range(k,i,-1)]+[(i,y) for y in range(l,j,-1)])).T)

def nare(g,s,edge,normal,uv):
    # Turn the raised alar rim back into a deep, pinched, blind-ended pocket.
    c=np.array([28.61,1.94*s,7.75])
    out=unit(np.array([.69,.72*s,.13]))
    along=unit(np.array([.72,-.69*s,0]))
    up=np.cross(along,out)*s
    a=np.arctan2((edge-c)@up/.5,(edge-c)@along)
    a=np.unwrap(a)
    a=.22*a+.78*(a[0]-2*pi*np.arange(len(a))/len(a))
    x=np.cos(a)
    y=np.sin(a)
    curve=along*x[:,None]*.891+up*(.505*y*(1+.28*x)-.234*x+.112*(1-x*x))[:,None]
    ring=c+curve-out*(.177*x*x+.063*y*y)[:,None]
    rows=[edge,edge*.46+ring*.54+out*.06,ring+out*.104,ring-.061*curve+out*.039]
    uv=uv.copy()
    uv[:,0]/=.73
    uv[:,1]=(uv[:,1]*17.14+12.31-26.55)/2.92
    st=np.array([uv,uv*.59+[.18,.27],uv*.33+[.31,.47],uv*.28+[.34,.52]])
    def surface(rows,tile,coords=None,finish=False):
        p=np.array(rows)
        if s<0:
            p=p[:,::-1]
            if coords is not None:coords=coords[:,::-1]
        ns=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
        if tile==PAD:ns[0]=normal if s>0 else normal[::-1]
        g.rings(p,tile,ns,caps=False,uv=None if coords is None else np.concatenate([coords,coords[:,:1]],1))
        if finish:g.emit(np.vstack([p[-1],p[-1].mean(axis=0)]),
                         [(len(a),i,(i+1)%len(a)) for i in range(len(a))],
                         texture(tile,np.full((len(a)+1,2),.5)),np.tile(out,(len(a)+1,1)))
    # Edge order is clockwise as seen from +Y when projected toward +X and +Z.
    surface(rows,PAD,st)
    surface([rows[-1],ring-.134*curve-out*.162,c+.59*curve-out*.5-along*.13,
             c+.46*curve-out*.83-along*.33],COAL,finish=True)

def skull(g):
    n=(30,20,20)[g.level]
    x,w,top,lip=SKULL.T[:,:,None]
    t=np.linspace(0,1,n+1)[None,:]
    verts=np.stack([x+0*t,w*np.interp(t*10,np.arange(11),GIRTH),
                    lip+(top-lip)*np.interp(t*10,np.arange(11),FRACTION)],-1)
    # Flared cheek bones, slim nasal bridge, soft outward turn of the upper lip.
    def bell(u,v,a,b):return np.exp(-((x-u)/a)**2-((t-v)/b)**2)
    verts[:,:,1]+=.31*bell(17.72,.67,2.4,.14)-.21*bell(22.21,.52,2.36,.24)+.24*bell(26.6,.794,1.9,.136)
    verts[:,0,1]=0.
    verts[:,:,2]+=.24*bell(18.67,.25,1.94,.14)
    verts[:,:,0]-=.366*bell(29.45,1,1.09,.173)
    verts[-1,:,1]=0.
    uv=np.stack([.73*t+0*x,(x-12.31)/17.14+0*t],-1)
    J=np.arange(n)[None,:]
    K=np.arange(len(x)-1)[:,None]
    for s in (-1,1):
        p=verts*[1,s,1]
        N=unit(np.cross(np.gradient(p,axis=0),np.gradient(p,axis=1)))*s
        N[:,0,1]=0
        N[-1,:,1]=0
        # Both lateral derivatives vanish at the centre of the nasal ridge.
        # Continue the sagittal normal from the slope of the bridge.
        N[-1,0]=unit(np.cross(Y,p[-2,0]-p[-1,0]))
        hole=np.zeros((len(p)-1,n),bool)
        for i,k,j,l,func in [(4,10,n//5,6*n//10,orbit),(17,23,2*n//10,7*n//10,nare)]:
            hole[i:k,j:l]=True
            ids=opening(i,k,j,l)
            func(g,s,p[ids],N[ids],uv[ids])
        pad=(K>=17)&(J<8*n//10) | (K>=21)&(J<9*n//10) | (K>=22)
        st=uv.copy()
        st[:,:,0]/=.73
        st[:,:,1]=np.clip((x-26.55)/2.92,0,1)
        patch(g,p,N,uv,FAWN,~hole&~pad,s<0)
        patch(g,p,N,st,PAD,~hole&pad,s<0)
        guard_hairs(g,p,N,s,n)
    from grafts import brow_clamp
    brow_clamp(g,verts)
    mandible(g,verts[:,-1])

def guard_hairs(g,p,N,s,n):
    # Lift a few discrete light and dark hairs off the cheek and whisker pad.
    rng=np.random.default_rng(92+s)
    for i in range((204,102,28)[g.level]):
        j=rng.integers(3,17)
        k=rng.integers(round(n*.62) if j<=10 else 2,round(n*.84))
        a,b=rng.random(2)
        def interp(P):
            return ((P[j,k]*(1-b)+P[j,k+1]*b)*(1-a)+(P[j+1,k]*(1-b)+P[j+1,k+1]*b)*a)
        v=interp(p)
        normal=unit(interp(N))
        D=-X-Z*rng.uniform(.14,.61)
        D=unit(D-normal*(D@normal))
        side=unit(np.cross(normal,D))
        r=rng.uniform(.033,.057)
        length=rng.uniform(.32,.67)
        tip=v+length*D+normal*.051
        tone=2 if j>12 and k>.66*n else (1 if i%3 else 3)
        st=np.array([tone%2,tone//2])*.5+[(.025,.017),(.475,.017),(.47,.49),(.03,.49)]
        g.emit([v-r*side-normal*.04,v+r*side-normal*.04,tip+side*.028,tip-side*.028],
               [(0,2,1),(0,3,2)],texture(FRINGE,st),np.tile(normal,(4,1)))

def mandible(g,edges):
    # The last row of the living muzzle is the upper lip. A black seal,
    # folded sheet, recessed iron core and PCB replace everything below.
    from grafts import lower_hardware,stitches
    e=edges[2:]
    x,w,z=e.T
    fade=np.clip((x-20.)/2.5,0,1)
    base=np.interp(x,[13.9,16.4,18.7,20.37,21.99,23.81,25.66,27.32,28.16,28.55,28.91,29.19,29.45],
                 [5.44,4.41,4.34,4.68,4.66,4.42,4.03,3.91,4.07,4.24,4.48,4.81,4.99])
    shape=[]
    for a,b in [(1.,0.),(.954,.12),(.975,.19),(1.043,.26),(1.02,.35),(.967,.64),(.94,.79),(.76,.9),(.47,.951),(0.,1.)]:
        shape.append(np.stack([x-.38*fade*b**1.35,w*a,z-(z-base)*b],1))
    raw=np.stack(shape,1)
    for s in (-1,1):
        p=raw*[1,s,1]
        for k,j,tile in [(0,2,COAL),(2,4,BEARING),(4,6,IRON),(6,9,STEEL)]:
            band=p[:,k:j+1]
            N=s*unit(np.cross(np.gradient(band,axis=0),np.gradient(band,axis=1)))
            N[-1,:,1]=0
            if j==9:
                N[:,-1,1]=0
                N[-1,-1]=unit(np.cross(p[-2,-1]-p[-1,-1],Y))
            u,v=np.meshgrid(np.linspace(.024,.976,j-k+1),np.linspace(.01,.99,len(x)))
            patch(g,band,N,np.stack([v,u],-1),tile,flip=s<0)
        pts=edges[9:].copy()
        pts[:,1]*=s
        pts[:,2]-=.074
        g.tube([(*v,.124 if i else .071) for i,v in enumerate(pts)],RUBBER,8,2)
    plate(g,raw)
    lower_hardware(g)
    stitches(g)

def plate(g,jaw):
    # Laminate follows actual vertices on both mandibular arcs. It turns partway
    # up the side walls without crossing either lip or projecting past the chin.
    section=jaw[5:-4,6:]
    surface=np.concatenate([section[:,:-1],section[:,::-1]*[1,-1,1]],axis=1)
    surface=surface[:,::-1].copy()
    surface[0,:,1]*=.69
    surface[-1,:,1]*=.72
    N=unit(np.cross(np.gradient(surface,axis=0),np.gradient(surface,axis=1)))
    if N[:,:,2].mean()>0:
        surface=surface[:,::-1]
        N=-N[:,::-1]
    top=surface-N*.068
    bottom=surface+N*.195
    h,w=surface.shape[:2]
    u,v=np.meshgrid(np.linspace(.01,.99,w),np.linspace(.01,.99,h))
    st=np.stack([u,v],-1)
    patch(g,bottom,N,st,PCB)
    patch(g,top,-N,st,BOARD,flip=True)
    ids=opening(0,h-1,0,w-1)
    g.rings([top[ids],bottom[ids]],JADE,caps=False)
    for i in (2,7,12):
        for k in (1,w-2):
            p=bottom[i,k]
            bolt(g,p+N[i,k]*.045,facing(N[i,k],X)@rz(19*i),.168,DETAIL,False)
    for i in range(4,12):
        for k in (0,w-1):
            p=bottom[i,k]
            g.box(p,[.232,.097,.172],CRIMP,ry(6))
    for i in range(-3,4):
        g.box(bottom[-3,w//2]+[.01,i*.249,-.042],(.61,.154,.091),BRASS,ry(-9))
    for k in (1,w-2):
        p=bottom[1,k]
        d=N[1,k]
        g.drum(p,.269,.319,IRON,facing(d,X),10)
        g.drum(p+d*.17,.209,.129,BRASS,facing(d,X),9)
        s=np.sign(p[1])
        wire(g,[(17.58,4.13*s,6.26),(17.24,4.79*s,5.47),(17.33,4.68*s,4.37),
                (18.42,3.78*s,3.62),p+.33*d,p+.18*d],.123,BLUE if s<0 else RED,3)
