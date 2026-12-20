"""Continuous muzzle, recessed eyes, fixed irises and independently moving lids."""
from math import pi,sin,cos
import numpy as np
from geometry import (X,Y,Z,I,FWD,unit,rx,ry,rz,texture,IRIS,JADE,BELLY,PADS,MOSS,NARES,
                      EAR,FLANK,SPOT,CAVITY,LID,VEIL,WEB,THROAT,SPECKLE)

SIDES=((-1,'right'),(1,'left'))
SCALE=1.27
def socket(s):
    return np.array([13.64,9.01*s,11.86]),rz(s*48)@ry(-5)@FWD

def polar_cap(g,ring,tile,n):
    # A pole fan keeps the face well-conditioned on the fixed-point grid.
    k=len(ring)
    q=(ring-ring.mean(axis=0))[:,:2]
    uv=.5+.9*q/np.maximum(1e-4,np.ptp(q,axis=0))
    g.emit(np.vstack([ring,ring.mean(axis=0)]),[(k,i,(i+1)%k) for i in range(k)],
           texture(tile,np.vstack([uv,[.5,.5]])),np.tile(n,(k+1,1)))

EYE_SCALE=1.20
EYE_DEPTH=1.13
EYE_RADIUS=3.786*EYE_SCALE
LID_STEPS=12

def eye_pivot(s):
    c,r=socket(s)
    return (c+EYE_DEPTH*r[:,2])*SCALE

def eyelid_well(g,s,p,normals,uv,keep):
    """Join the skin to a rounded palpebral opening with a single continuous patch."""
    c,R=socket(s)
    n=p.shape[1]
    lo,hi=[(4,12),(3,8),(2,5)][g.level]
    left,right=sorted((n//2+s*lo,n//2+s*hi))
    keep[2:8,left:right]=False
    path=([(2,j) for j in range(left,right)]+[(i,right) for i in range(2,8)]+
          [(8,j) for j in range(right,left,-1)]+[(i,left) for i in range(8,2,-1)])
    border=tuple(np.array(path).T)
    outer=(p[border]-c)@R
    ns=normals[border]@R
    x,y,z=outer.T
    # Use a raised viewing axis to follow both the steep cheek and the forehead.
    theta=np.unwrap(np.arctan2(.8*y-.6*(z-2.4),x))
    even=np.arange(len(path))*2*pi/len(path)
    theta=.58*theta+.42*(even+np.mean(theta-even))
    u,v=np.cos(theta),np.sin(theta)
    def circle(radius,beta):
        radius*=EYE_SCALE
        phi=beta+.052*v
        w=radius*np.sin(phi)
        return np.c_[w*u,w*v,EYE_DEPTH+radius*np.cos(phi)]
    rim=circle(4.19,1.15)
    d=rim-outer
    first=outer+.38*(d-ns*(d*ns).sum(axis=1)[:,None])
    last=rim+np.c_[1.36*u,(1.114+.482*v)*v,-.76-1.71*v]
    rows,st=[],[]
    coord=uv[border]
    center=coord.mean(axis=0)
    for t in np.linspace(0,1,[9,7,5][g.level]):
        h=1-t
        rows.append(h**3*outer+3*h*h*t*first+3*t*t*h*last+t**3*rim)
        st.append(center+(1.-.57*t)*(coord-center))
    rows.extend([circle(4.063,1.106),circle(3.893,1.106),circle(3.71,1.174)])
    st.extend([center+r*(coord-center) for r in (.405,.382,.36)])
    rows=np.array(rows)@R.T+c
    rows[0]=p[border]
    st=np.array(st)
    return border,rows,np.concatenate([st,st[:,:1]],axis=1)

def fair_bridge(p,normals,patches,keep,level):
    """Relax the two eye surrounds and the nasal bridge as one sheet of skin.

    Use common vertex IDs around the cut-outs. Only the transition can move.
    The lip, nostril centers, lid openings and neck have fixed positions.
    """
    def quads(grid):
        right=np.roll(grid,-1,axis=1)
        return np.stack([grid[:-1],right[:-1],right[1:],grid[1:]],axis=-1)
    grid=np.arange(p.shape[0]*p.shape[1]).reshape(p.shape[:2])
    cells=[quads(grid)[keep]]
    parts=[p.reshape(-1,3)]
    x,y,z=p.transpose(2,0,1)
    mask=np.clip((x-2.4)/5.,0.,1.)*np.clip((21.-x)/2.68,0.,1.)
    mask*=np.clip((z-5.5)/3.6,0.,1.)
    mask[[0,-1]]=0.
    mask[4,grid.shape[1]//2+np.array([-1,1])*[3,2,1][level]]=0.
    weights=[mask.ravel()]
    maps=[]
    for border,rows,st in patches:
        m,n=rows.shape[:2]
        start=sum(len(t) for t in parts)
        ids=np.vstack([grid[border],start+np.arange((m-1)*n).reshape(-1,n)])
        maps.append(ids)
        parts.append(rows[1:].reshape(-1,3))
        fade=np.clip((m-4-np.arange(1,m))/2.,0.,1.)
        weights.append(np.repeat(fade,n))
        cells.append(quads(ids).reshape(-1,4))
    faces=np.concatenate(cells)
    rest=np.concatenate(parts)
    w=np.concatenate(weights)[:,None]
    # Gently lift the saddle where it meets the inside of the eye.
    x,y,z=rest.T
    inner=np.exp(-((x-15.1)/5.58)**2-(y/7.9)**4)
    rest[:,2]+=inner*(1.2+1.24*(y/5.4)**2)*w[:,0]
    pts=rest.copy()
    a,b=faces.ravel(),np.roll(faces,-1,axis=1).ravel()
    count=np.maximum(1,np.bincount(a,minlength=len(pts)))[:,None]
    def avg(data):
        total=np.zeros_like(data)
        np.add.at(total,a,data[b])
        return total/count
    # The rigid lids need radial clearance even on the coarse mesh.
    center,R=socket(1)
    eye=np.broadcast_to(center+EYE_DEPTH*R[:,2],pts.shape).copy()
    eye[y<0,1]*=-1.
    radius=[4.98,5.06,5.21][level]
    for _ in range([22,16,12][level]):
        pts+=w*(.55*(avg(pts)-pts)+.037*(rest-pts))
        delta=pts-eye
        gap=radius-np.linalg.norm(delta,axis=1,keepdims=True)
        pts+=unit(delta)*np.maximum(0.,gap)*(w>0)
    # Round off the join with the arched lid. Keep the center of the nose
    # and the ring at the edge of the lid fixed.
    delta=pts-eye
    distance=np.linalg.norm(delta,axis=1)
    blend=np.clip((radius+1.35-distance)/1.35,0.,1.)
    pts+=unit(delta)*(.43*inner*blend**2*w[:,0])[:,None]
    for _ in range(4):
        pts+=.43*w*inner[:,None]*(avg(pts)-pts)
        delta=pts-eye
        pts+=unit(delta)*np.maximum(0.,radius-np.linalg.norm(delta,axis=1,keepdims=True))*(w>0)
    # Share tangent directions across the opening, including both UV copies.
    v0,v1,v2,v3=pts[faces].transpose(1,0,2)
    ns=np.zeros_like(pts)
    np.add.at(ns,a,np.repeat(unit(np.cross(v2-v0,v3-v1)),4,axis=0))
    ns=unit(ns)
    for _ in range(3):ns=unit(ns+.89*w*avg(ns))
    for _ in range(6):ns=unit(ns+1.12*inner[:,None]*w*avg(ns))
    p[:]=pts[grid]
    active=mask>0
    normals[active]=ns[grid][active]
    for (border,rows,st),ids in zip(patches,maps):
        rows[:]=pts[ids]
        lighting=ns[ids]
        lighting[0]=normals[border]
        yield rows,lighting,st

def optic(g,s,side):
    c,R=socket(s)
    center=c+EYE_DEPTH*R[:,2]
    g.bone='crown'
    # The colored hemisphere sits inside the socket and has no gaze control.
    n=[40,28,18][g.level]
    angles=np.linspace(0.,2*pi,n+1)
    rings,uvs=[],[]
    for a in np.linspace(1.29,.162,[10,7,5][g.level]):
        u,v=np.cos(angles)*sin(a),np.sin(angles)*sin(a)
        q=EYE_RADIUS*np.stack([u,v,np.full(n+1,cos(a))],axis=1)@R.T+center
        rings.append(q[:-1])
        uvs.append(np.c_[.5+.556*u,.5-.556*v])
    g.rings(rings,IRIS,unit(np.array(rings)-center),caps=False,uv=np.array(uvs))
    g.emit(np.vstack([rings[-1],center+EYE_RADIUS*R[:,2]]),[(n,j,(j+1)%n) for j in range(n)],
           texture(IRIS,np.vstack([uvs[-1][:-1],[.5,.5]])),np.vstack([unit(rings[-1]-center),R[:,2]]))
    # The upper rim overlaps a finer, paler membrane that sweeps up from
    # below. Concentrate rows at the free margins to keep a rounded edge.
    for sign,key,tile in ((1,'lid',LID),(-1,'veil',VEIL)):
        g.bone=key+side
        r=EYE_SCALE*(3.995 if sign>0 else 3.928)
        u=np.linspace(-1.372,1.372,[23,17,13][g.level])
        depth=np.r_[0.,.083,.16,np.linspace(.25,1.88,[8,6,5][g.level])]
        edge=(1.188 if sign>0 else -1.077)-.161*np.sin(u)**2
        a=edge[None,:]+sign*depth[:,None]
        radius=r+.048*np.exp(-((depth[:,None]-.036)/.041)**2)
        grid=radius[:,:,None]*np.stack([np.broadcast_to(np.sin(u),a.shape),
               np.cos(u)*np.sin(a),np.cos(u)*np.cos(a)],axis=-1)
        grid=grid[::sign]@R.T+center
        N,M=grid.shape[:2]
        uv=np.stack(np.meshgrid(np.linspace(.04,.96,M),depth[::sign]/1.88),axis=-1)
        t=np.array([i*M+j for i in range(N-1) for j in range(M-1)])[:,None]
        tr=np.vstack([t+[0,1,M+1],t+[0,M+1,M]])
        g.emit(grid.reshape(-1,3),tr,texture(tile,uv.reshape(-1,2)),unit(grid-center).reshape(-1,3))
    g.bone='crown'

def meridian(a,h=0.,u=1.,v=1.,cx=5.12):
    # Elliptical scaffold for the crown. The snout has its own section curves.
    t=np.cos(a)
    q=np.sin(a)
    x=cx+19.3*u*t
    y=14.03*v*q*(1+.055*t)
    z=3.32+h+1.44*q*q+.39*(1-t)-.32*np.cos(a*4)
    return np.stack([x,y,z],axis=-1)

# A transverse section just behind the ear. Both sides of the moving
# head/shoulder boundary use the same coordinates and tangent plane.
CUT=1.88
BRIDGE=-1.48
PIVOT=np.array([8.57,0,3.01])
EDGE=np.array([(13.97,5.12),(14.38,5.84),(14.71,6.67),(15.06,8.32),
               (14.88,9.87),(14.08,11.26),(12.79,12.35),(10.88,13.15),
               (8.51,13.62),(5.70,13.88),(2.89,14.02),(0,14.07)])
# The cheeks tuck in under the eye and blend back into the shoulders.
CHEEK=np.array([(12.93,4.83),(13.39,5.56),(13.83,6.39),(14.44,8.11),
                (14.75,9.71),(14.52,10.88),(13.96,12.14),(12.51,13.37),
                (10.17,14.19),(7.01,14.28),(3.41,14.19)])
def edge_normals():
    dy,dz=np.gradient(EDGE,axis=0).T
    return unit(np.c_[.085*dz+.155*dy,dz,-dy])

def shape_side(ring,a,i):
    q=np.abs(a)
    def ease(x):
        t=np.clip(x,0.,1.)
        return t*t*(3.-2*t)
    # Cross sections carry the volume over the tympanum into the back.
    cheek=ease((q-.73)/.67)
    edge=ease((q-1.35)/(CUT-1.35))
    profile=CHEEK[i]+(EDGE[i]-CHEEK[i])*edge[:,None]
    ring[:,1:]+=cheek[:,None]*(profile*np.c_[np.sign(a),np.ones_like(a)]-ring[:,1:])
    ring[:,0]+=(BRIDGE-np.interp(CUT,q[len(q)//2:],ring[len(q)//2:,0]))*ease((q-.83)/(CUT-.83))
    if i>=7:
        dx=ring[:,0]-BRIDGE
        y=np.abs(ring[:,1])
        dome=14.07+.069*dx-.0166*dx*dx-.00625*y*y+.99*np.exp(-((y-8.7)/4.)**2)*ease(dx/9.)
        ring[:,2]+=(dome-ring[:,2])*ease((i-6.75)/3.15)*ease(dx*.99)*(1.-.7*ease((y-8.)/4.8))
    # Each cross section specifies tip depth, height, lateral radius,
    # the round-off either side of the tip, and lift at the nasal openings.
    # The lower lip shares the bottom curve. The upper rows recede into
    # a saddle between the eyes, above the short convex end of the nose.
    if i<8:
        tip,z,width,roundoff,lift=[
            (23.53,3.66,14.36,1.89,.04),
            (24.19,4.21,14.61,2.01,.05),
            (24.48,5.03,14.82,2.19,.11),
            (24.23,6.43,15.06,2.53,.24),
            (23.41,7.95,15.17,2.49,.58),
            (21.42,9.42,14.81,1.49,.63),
            (18.03,10.34,13.42,.93,.66),
            (13.91,11.33,11.83,.46,.61)][i]
        arc=1.-np.exp(-(q/.368)**2)
        depth=tip-(tip-5.05-roundoff)*(1-np.cos(q))-roundoff*arc
        lateral=width*np.sin(a)
        peak=np.exp(-((q*q-.33**2)/.16)**2)
        top=z+lift*peak+(.98+.06*i)*ease((q-.18)/1.04)
        ramp=1.-ease((q-.47)/.72)
        nasal=np.c_[depth,lateral,top]
        ring+=ramp[:,None]*(nasal-ring)
    # A soft roll behind the eye tapers above the tympanum into the shoulder.
    x=ring[:,0]
    distance=ring[:,2]-(6.22+.91*x-.022*x*x)
    span=ease((x-BRIDGE)/3.8)*ease((12.4-x)/3.6)*ease((q-.67)/.4)
    roll=span*(.71*np.exp(-(distance/1.78)**2)-.24*np.exp(-((distance+1.84)/.98)**2))
    ring[:,1]+=np.sign(a)*roll
    ring[:,2]+=.37*roll
    # A recessed rear shell keeps the player closed when the game adds aim pitch.
    back=q>CUT
    u=(q[back]-CUT)*(.5*pi/(pi-CUT))
    reach=np.interp(i,[0,5,8,10],[11.55,9.33,6.16,3.48])
    ring[back,0]=BRIDGE-reach*np.sin(u)
    ring[back,1]=EDGE[i,0]*np.sign(a[back])*np.cos(u)
    ring[back,2]=EDGE[i,1]-(1.67+i*.1)*np.sin(u)
    return ring

# Share one sheet of pigment from the rump to the snout. These radial
# stations follow the arc length over the cheek and the crown.
RADII=np.array([1.,.974,.945,.887,.832,.778,.717,.634,.506,.345,.176,0.])
def forehead_uv(a):
    phi=np.where(np.abs(a)<=CUT,a*pi/(2*CUT),
                 np.sign(a)*pi*.5*(1.+(np.abs(a)-CUT)/(pi-CUT)))
    r=RADII[:-1,None]
    front=np.array([1.,.972,.94,.865,.784,.69,.571,.463,.36,.251,.131])[:,None]
    radius=r+(front-r)*np.cos(phi)**2
    return np.stack([.5-.22*radius*np.sin(phi),.57+.425*radius*np.cos(phi)],axis=-1)

def muzzle(g,face,a,offset):
    # Two openings cut directly into the snout. The skin meets each inset
    # at the same positions, UVs and normals as the surrounding face.
    p=np.array(face)
    m,n=p.shape[:2]
    normals=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
    for j in np.flatnonzero(np.isclose(np.abs(a),CUT)):
        normals[:,j]=edge_normals()[:-1]*[1,np.sign(a[j]),1]
    uv=forehead_uv(np.r_[a,pi])
    keep=np.ones((m-1,n),dtype=bool)
    patches=[eyelid_well(g,s,p,normals,uv,keep) for s,_ in SIDES]
    eyes=list(fair_bridge(p,normals,patches,keep,g.level))
    for (s,_),(patch,light,mapping) in zip(SIDES,eyes):
        g.rings(patch,FLANK,light,caps=False,uv=mapping)
        j=n//2+s*offset
        keep[3:5,j-1:j+1]=False
        border=(np.array([3,3,3,4,5,5,5,4]),j+np.array([-1,0,1,1,1,0,-1,-1]))
        t=np.arange(8)*pi/4-3*pi/4
        c=p[4,j]
        out=normals[4,j]
        across=unit(p[4,j+1]-p[4,j-1])
        up=np.cross(out,across)
        # Keep the grain of the skin continuous over the roll into the opening.
        tangent=np.array([across,up])
        jac=np.array([p[4,j+1]-p[4,j-1],p[5,j]-p[3,j]])@tangent.T
        def slope(field):
            change=np.array([field[4,j+1]-field[4,j-1],field[5,j]-field[3,j]])
            return np.linalg.solve(jac,change)
        gradient,curvature=slope(uv),slope(normals)
        rows,st,ns=[p[border]],[uv[border]],[normals[border]]
        for w,h,d in [(1.02,.91,.002),(.764,.696,.008),(.624,.587,-.024),(.504,.48,-.081),(.363,.338,-.139)]:
            xy=np.c_[w*np.cos(t),h*np.sin(t)+s*.05*w*np.cos(t)]
            delta=xy@tangent
            bend=xy@curvature
            depth=d-.5*(delta*bend).sum(axis=1)
            rows.append(c+delta+depth[:,None]*out)
            st.append(uv[4,j]+xy@gradient)
            ns.append(unit(out+bend+min(0.,d)*1.45*delta))
        rows,st,ns=map(np.array,(rows,st,ns))
        g.rings(rows[:3],FLANK,ns[:3],caps=False,uv=np.concatenate((st[:3],st[:3,:1]),axis=1))
        disc=.5+np.array([.472,.371,.297,.189])[:,None,None]*np.c_[np.cos(t),np.sin(t)]
        g.rings(rows[2:],NARES,ns[2:],caps=False,uv=np.concatenate((disc,disc[:,:1]),axis=1))
        ndisc=len(t)
        g.emit(np.vstack([rows[-1],c-.162*out]),[(ndisc,j,(j+1)%ndisc) for j in range(ndisc)],
               texture(NARES,np.vstack([disc[-1],[.5,.5]])),np.vstack([ns[-1],out]))
    g.rings(p,FLANK,normals,caps=False,uv=uv,mask=keep)

def skull(g):
    g.bone='crown'
    n=[58,38,24][g.level]
    a=np.arange(n)*2*pi/n-pi
    cut=round(n*CUT/(2*pi))
    a[n//2-cut],a[n//2+cut]=-CUT,CUT
    offset=[3,2,1][g.level]
    for s,_ in SIDES:
        for j in range(1,offset+1):a[n//2+s*j]=s*.263*j/offset
        a[n//2+s*(offset+1)]=s*.441
    face=[]
    for h,u,v,cx in [(0,1,1,5.12),(.73,1.028,1.011,5.15),(1.56,1.03,1.027,5.08),
                      (3.33,1.004,1.014,4.83),(5.03,.96,.99,4.19),(6.53,.85,.962,3.44),
                      (7.63,.72,.85,2.47),(8.74,.615,.74,1.25),(9.77,.512,.58,-.21),
                      (10.44,.391,.41,-1.04),(10.92,.19,.21,-1.06)]:
        # Leave room for the circular lids on both sides of the narrower
        # bridge. The snout grid forms the inside boundary of each socket.
        row=len(face)
        gather=[0,0,0,0,0,.11,.39,.485,.46,.31,.11][row]
        bias=np.clip((1.25-np.abs(a))/.64,0.,1.)
        param=a*(1.-gather*bias*bias*(3.-2.*bias))
        ring=meridian(param,h,u,v,cx)
        ring[:,2]+=(1.31*np.exp(-((np.abs(ring[:,1])-8.7)/4)**2)-.74)*np.sin(pi*h/11)
        face.append(shape_side(ring,param,row))
    # Lift the corners slightly so that the resting expression survives lip motion.
    for i in range(3):
        face[i][:,2]+=(1-i/3)*.62*np.exp(-((np.abs(a)-1.14)/.39)**2)
    muzzle(g,face,a,offset)
    crown=np.array([BRIDGE,0.,EDGE[-1,1]])
    g.emit(np.vstack([face[-1],crown]),[(n,j,(j+1)%n) for j in range(n)],
           texture(FLANK,np.vstack([forehead_uv(a)[-1],[.5,.57]])),
           np.tile(unit(np.array([-.155,0.,1.])),(n+1,1)))
    for s,side in SIDES:
        optic(g,s,side)
    jaw(g,a,face[0])

def jaw(g,a,top):
    """Hinge at the cheek. The lip, lining and elastic vocal sac share their edges."""
    g.bone='crown'
    n=len(a)
    def ease(t):
        t=np.clip(t,0,1)
        return t*t*(3.-2.*t)
    # The soft commissures take up the rotation ahead of the ear.
    hinge=ease(1.-(np.abs(a)/1.58)**1.37)
    def skin(turn,air=0):
        w=turn*hinge
        breath=np.broadcast_to(air,hinge.shape)
        return np.c_[np.tile([g.names.index(k) for k in ('crown','jaw','sac')]+[0],(n,1)),
                     1-w-breath,w,breath,np.zeros(n)]
    radial=np.c_[np.cos(a),np.sin(a),np.zeros_like(a)]
    base=top-(.31+.034*hinge[:,None])*Z-(.08+.17*(1.-hinge[:,None]))*radial
    # Concave buccal lining. The central pink tongue rolls back into shadow.
    rows=[]; weights=[]
    for u,setback in [(0.,0.),(.25,.42),(.50,1.27),(.75,.86),(1.,0.)]:
        rows.append(base*(1-u)+top*u-radial*(setback*hinge[:,None]))
        weights.append(skin(1-u))
    uv=np.stack(np.meshgrid(np.r_[a/(2*pi)+.5,1.],np.linspace(0,1,len(rows))),axis=-1)
    g.rings(rows,CAVITY,caps=False,uv=uv,weights=np.array(weights))
    # One continuous chin, from the ventral fold to the rolled lip.
    # A second joint carries the breath down and forward underneath the chin.
    plates=[]; weights=[]
    for depth,rx_,ry_,turn,air in [
        (10.47,.155,.19,.04,.87),(10.06,.345,.435,.07,.83),(8.92,.54,.64,.12,.72),
        (7.39,.69,.81,.19,.63),(6.03,.77,.87,.30,.52),(5.04,.82,.915,.47,.36),
        (4.44,.838,.931,.61,.22),(4.03,.87,.95,.75,.13),
        (3.16,.933,.974,.87,.06),(2.03,.977,.99,.95,.02),
        (1.01,.997,1.,1.,0.),(.48,1.006,1.005,1.,0.),(.19,1.003,1.003,1.,0.)]:
        x=4.18+(base[:,0]-4.18)*rx_
        y=base[:,1]*ry_
        z=base[:,2]-depth-(base[:,2]-3.76)*(depth/10.47)**2
        z+=1.32*np.sin(a)**2*(depth/10.47)**1.5*ease((10.47-depth)/2.9)
        plates.append(np.c_[x,y,z])
        weights.append(skin(turn,air))
    plates.append(base);weights.append(skin(1.))
    uv=np.stack(np.meshgrid(np.r_[a/(2*pi)+.5,1.],np.linspace(0.,1.,len(plates))),axis=-1)
    g.rings(plates,BELLY,caps=False,uv=uv,weights=np.array(weights))
    loop=plates[0][::-1]; w=weights[0][::-1]
    q=loop[:,:2]-loop[:,:2].mean(axis=0)
    uv=.5+.4*q/np.ptp(q,axis=0)
    g.emit(np.vstack([loop,loop.mean(axis=0)-.12*Z]),[(n,j,(j+1)%n) for j in range(n)],
           np.c_[texture(BELLY,np.vstack([uv,[.5,.5]])),np.vstack([w,w.mean(axis=0)])],
           np.tile(-Z,(n+1,1)))
