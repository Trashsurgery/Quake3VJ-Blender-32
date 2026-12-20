"""Treadpole. X points forward, +Y is the viewer's right, Z is up."""
from math import sin, cos, radians, pi
from collections import defaultdict
import numpy as np

I = np.eye(3)
X, Y, Z = I
FWD = I[:, [1, 2, 0]]  # local Z -> forward, X -> screen-right
def rx(deg):
    c,s = cos(radians(deg)),sin(radians(deg))
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(deg):
    c,s = cos(radians(deg)),sin(radians(deg))
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(deg):
    c,s = cos(radians(deg)),sin(radians(deg))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def unit(x):
    return x / np.maximum(1e-10,np.linalg.norm(x,axis=-1,keepdims=True))
def facing(z, ref=Y):
    z = unit(z)
    x = unit(np.cross(ref,z))
    return np.stack((x,np.cross(z,x),z),axis=1)


SKIN, FAT, MUSCLE, GUM, TOOTH, CLAW, MARROW, SCAB, WIRE, CORD, PLUG, RUST, BLOOD, SALIVA, CASE, GRATE = range(16)
IRIS,JADE,BELLY,PADS,MOSS,PILOT,SORE,EAR,SPOT,CAVITY,PUPIL,TONGUE,LEATHER,WEB,THROAT,SPECKLE=range(33,49)
STEEL, PAINT, IRON, PLATE, RUBBER, BRASS, GRILL, LAMP, RIVET, VENTS, SERIAL, METER, BLACK, CONE, NUMBER, STAMP = range(17,33)
# The pilot occupies previously unused rectangles of the 1024-square atlas.
# x, y, width and height are in pixels. The long chart spans two square tiles.
FACE_CHART=(0,512,512,256)
PILOT_IRIS=(768,768,256,256)
CHIN_CHART=(256,896,128,128)
NARES=(384,896,128,128)
BIB=(512,640,256,128)
LID=(512,896,128,128)
VEIL=(640,896,128,128)
def texture(tile,uv):
    uv=np.asarray(uv)
    if isinstance(tile,tuple):
        x,y,w,h=tile
        return ((x+.045*h,y+.045*h)+uv*(w-.09*h,.91*h))/1024
    if tile>=17:
        k=tile-17
        return (np.array([(4 if k<16 else 0)+k%4,k%16//4])+.045+.91*uv)/8
    return (np.array([tile%4,4+tile//4])+.035+.93*uv)/[4,8]

class Geometry:
    def __init__(self,level):
        self.level=level
        self.parts=defaultdict(list)
        self.bone=''

    def emit(self,verts,faces,uv,normals=None):
        pts=np.array(verts,dtype=float)
        faces=np.asarray(faces,dtype=int)
        if normals is None:
            a,b,c=pts[faces].transpose(1,0,2)
            normals=np.zeros_like(pts)
            for ids in faces.T:
                np.add.at(normals,ids,unit(np.cross(b-a,c-a)))
        self.parts[self.bone].append((pts,unit(normals),np.asarray(uv),faces))

    def polygon(self,verts,tile,uv=None,normal=None):
        p=np.asarray(verts)
        if uv is None:
            axes=np.argsort(np.ptp(p,axis=0))[-2:]
            q=p[:,axes]
            uv=(q-q.min(axis=0))/np.maximum(.0001,np.ptp(q,axis=0))
        n=np.cross(p[1]-p[0],p[2]-p[0]) if normal is None else normal
        self.emit(p,[(0,i-1,i) for i in range(2,len(p))],texture(tile,uv),np.tile(n,(len(p),1)))

    def plate(self,c,w,h,tile,R=FWD):
        self.polygon(np.array(c)+np.array([[-w,-h,0],[w,-h,0],[w,h,0],[-w,h,0]])@R.T*.5,
                     tile,[(0,1),(1,1),(1,0),(0,0)])


    def rings(self,rings,tile,normals=None,caps=True,uv=None,capmat=None,mask=None,elbow=0):
        # Rings run anticlockwise looking down the path toward its start.
        p=np.array(rings,float)
        m,n=p.shape[:2]
        if normals is None:
            normals=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
        if elbow:
            # Round the facing ends of the two pilot arm segments. The original
            # cap fans are retained, with the rim normal shared across the seam.
            end,neighbour=(-1,-2) if elbow>0 else (0,1)
            direction=unit((p[end]-p[neighbour]).mean(axis=0))
            radius=np.linalg.norm(p[end]-p[end].mean(axis=0),axis=1).mean()
            normals[end]=unit(normals[end]+.38*direction)
        if uv is None:
            a,b=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,m))
            uv=np.stack([a,b],axis=-1)
        def open_ring(a):
            return np.concatenate([a,a[:,:1]],axis=1).reshape(-1,3)
        k=np.arange(n)[None,:]+np.arange(m-1)[:,None]*(n+1)
        if mask is not None:k=k[mask]
        ids=k.reshape(-1,1)
        faces=np.concatenate([ids+[0,1,n+2],ids+[0,n+2,n+1]])
        attrs=texture(tile,uv.reshape(-1,2))
        verts,ns=open_ring(p),open_ring(normals)
        if mask is not None:
            # Remove the vertices under the recessed nostrils and eye sockets.
            used,ids=np.unique(faces.ravel(),return_inverse=True)
            verts,attrs,ns=verts[used],attrs[used],ns[used]
            faces=ids.reshape(-1,3)
        self.emit(verts,faces,attrs,ns)
        if caps:
            circle=np.arange(n)*(2*pi/n)
            st=np.stack((.5+.45*np.cos(circle),.5-.45*np.sin(circle)),axis=1)
            if capmat is None: capmat=tile
            for side,loop,which,coords in [(-1,p[0,::-1],tile,st[::-1]),(1,p[-1],capmat,st)]:
                center=loop.mean(axis=0)
                ns=None
                if side==elbow:
                    center+=.64*radius*direction
                    ns=np.vstack([normals[end,::side],direction])
                self.emit(np.vstack([loop,center]),[(n,j,(j+1)%n) for j in range(n)],
                          texture(which,np.vstack([coords,[.5,.5]])),ns)

    def tube(self,rows,tile,n=9,steps=2,rough=0,ref=None,phase=0,flat=1.0,elbow=0):
        """Variable-radius Catmull-Rom tube with parallel transported cross sections."""
        n=max(4,round(n*[1,.72,.51][self.level]))
        steps=max(1,steps-self.level)
        a=np.array(rows,float)
        if len(a)>2 and steps>1:
            q=np.vstack([2*a[0]-a[1],a,2*a[-1]-a[-2]])
            p0,p1,p2,p3=[q[i:i+len(a)-1,None,:] for i in range(4)]
            t=np.arange(steps)[None,:,None]/steps
            p=p1+.5*t*((p2-p0)+t*((2*p0-5*p1+4*p2-p3)+t*(-p0+3*p1-3*p2+p3)))
            a=np.vstack([p.reshape(-1,4),a[-1]])
        path=a[:,:3]
        axis=unit(np.gradient(path,axis=0))
        if ref is None:ref=I[np.argmin(abs(axis[0]))]
        u=ref
        rings=[]
        b=np.arange(n)*2*pi/n
        for j,(pos,d,r) in enumerate(zip(path,axis,a[:,3])):
            v=unit(np.cross(d,u))
            if np.linalg.norm(v)<.1:v=unit(np.cross(d,I[np.argmin(abs(d))]))
            u=np.cross(v,d)
            amp=1+rough*(.53*np.sin(3*b+j*.61+phase)+.34*np.cos(5*b-j*.37)+.36*sin(j*1.45+phase))
            rings.append(pos+max(.065,r)*amp[:,None]*(np.cos(b)[:,None]*u+flat*np.sin(b)[:,None]*v))
        self.rings(rings,tile,elbow=elbow)

    def lump(self,c,size,tile,n=10,m=6,rough=.11,rot=I,phase=0):
        n=max(5,round(n*[1,.74,.52][self.level]))
        m=max(3,round(m*[1,.76,.57][self.level]))
        u,v=np.meshgrid(np.arange(n)*2*pi/n,np.linspace(-1.29,1.29,m))
        cloud=1+rough*(.54*np.sin(4*u+.9*v+phase)+.38*np.cos(3*u-4*v)+.37*np.sin(7*v+phase))
        pts=np.stack([np.cos(u)*np.cos(v)*cloud,np.sin(u)*np.cos(v)*cloud,np.sin(v)],axis=2)*size
        self.rings(pts@rot.T+np.array(c),tile)

    def ferrule(self,center,direction,r,length,tile,n=10):
        axis=unit(direction)
        a=np.array(center)-axis*length*.5
        b=a+axis*length
        self.tube([(*a,r),(*b,r)],tile,n,1)

    def hull(self,c,rows,tile,bevel=.16,R=I,front=None):
        """Horizontal octagons. Each row is z, half depth, half width, optional x/y offsets."""
        rings=[]
        for row in rows:
            z,x,y,*off=row
            a,b=(off+[0.,0.])[:2]
            d=min(x,y)*bevel
            edge=[(x,d-y),(x,y-d),(x-d,y),(d-x,y),(-x,y-d),(-x,d-y),(d-x,-y),(x-d,-y)]
            if self.level==2: edge=[(x,-y),(x,y),(-x,y),(-x,-y)]
            rings.append(np.array([(u+a,v+b,z) for u,v in edge])@R.T+np.asarray(c))
        rings=np.array(rings)
        m,n=rings.shape[:2]
        if self.level==0 or front is not None:
            # Split the perimeter along the long faces for crisp highlights.
            for j in range(n):
                p=rings[:,[j,(j+1)%n]].reshape(-1,3)
                t=front if front is not None and j==0 else tile
                uv=[(u,1-k/(m-1)) for k in range(m) for u in (0,1)]
                faces=[f for i in range(0,len(p)-2,2) for f in ((i,i+1,i+3),(i,i+3,i+2))]
                self.emit(p,faces,texture(t,uv))
        else:
            faces=[]
            for k in range(m-1):
                for j in range(n):
                    i=k*n+j
                    b=k*n+(j+1)%n
                    faces.extend([(i,b,b+n),(i,b+n,i+n)])
            # Spread successive rows across the grain. Identical UVs on
            # every ring sampled a single line and streaked the side walls.
            uv=[(.5+r*cos(2*pi*j/n),.5+r*sin(2*pi*j/n))
                for r in np.linspace(.19,.48,m) for j in range(n)]
            self.emit(rings.reshape(-1,3),faces,texture(tile,uv))
        for ring in [rings[0][::-1],rings[-1]]:
            q=(ring-c)@R
            self.polygon(ring,tile,(q[:,:2]-q[:,:2].min(axis=0))/np.ptp(q[:,:2],axis=0))

    def box(self,c,size,tile,R=I,b=.16,front=None):
        x,y,z=np.array(size)*.5
        self.hull(c,[(-z,x,y),(z,x,y)],tile,b,R,front)

    def spin(self,c,rows,tile,R=I,n=16,cap=True):
        """Revolve (z, radius) rows, tracing the outside bottom to top, then inward."""
        n=[n,max(6,round(n*.6)),max(5,round(n*.37))][self.level]
        angles=np.arange(n)*2*pi/n
        radial=np.c_[np.cos(angles),np.sin(angles),np.zeros(n)]
        rings=np.asarray([(radial*r+Z*z)@R.T+c for z,r in rows])
        # use exact radial normals along the circumference, blend across adjacent bands
        slope=np.diff(rows,axis=0)
        norms=unit(slope[:,0,None,None]*radial-slope[:,1,None,None]*Z)@R.T
        norms=np.concatenate([norms[:1],unit(norms[:-1]+norms[1:]),norms[-1:]])
        # Give each band area on the atlas, including the sides of straight
        # drums. Use actual radius on the speaker paper so its ribs stay round.
        rmax=max(r for z,r in rows)
        def radius(j,r):
            if tile==CONE: return .48*r/rmax
            return .23+.20*j/(len(rows)-1)+.055*(r/rmax)
        uv=[(.5+radius(j,r)*cos(t),.5-radius(j,r)*sin(t))
            for j,(z,r) in enumerate(rows) for t in angles]
        faces=[]
        for k in range(len(rows)-1):
            for j in range(n):
                a=k*n+j
                b=k*n+(j+1)%n
                faces.extend([(a,b,b+n),(a,b+n,a+n)])
        self.emit(rings.reshape(-1,3),faces,texture(tile,uv),norms.reshape(-1,3))
        if cap:
            face=[(.5+.48*cos(t),.5-.48*sin(t)) for t in angles]
            self.polygon(rings[0][::-1],tile,face[::-1])
            self.polygon(rings[-1],tile,face)

    def drum(self,c,r,h,tile,R=I,n=16):
        self.spin(c,[(-h/2,r),(h/2,r)],tile,R,n)

    def trim(self,c,r,w,h,tile,R=I,n=20):
        self.spin(c,[(-h,r),(0,r),(0,r-w),(-h,r-w)],tile,R,n,False)

    def strut(self,a,b,r,tile,n=8):
        d=np.subtract(b,a)
        self.drum((np.array(a)+b)*.5,r,np.linalg.norm(d),tile,facing(d,Y if abs(unit(d)[1])<.94 else X),n)

    def chunks(self):
        """Group small pieces by skin region while staying below RB_CheckOverflow."""
        for name,items in self.parts.items():
            i=0
            while items:
                count=0
                batch=[]
                inds=[]
                while items and count+len(items[0][0]) <= 940:
                    p,n,uv,t=items.pop(0)
                    batch.append(np.c_[p,n,uv])
                    inds.append(t+count)
                    count+=len(p)
                if not batch: raise ValueError(name)
                yield name+(str(i) if i else ''),name,np.concatenate(batch),np.concatenate(inds)
                i+=1
