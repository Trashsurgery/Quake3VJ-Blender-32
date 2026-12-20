"""Flyback. X points forward, +Y is the viewer's right, Z is up."""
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


IRIS,JADE,LESION,GLASS,ENAMEL,NARES,FLANK,EAR,FIBRE,GUM,LID,VEIL,WIRE,BRASS,THROAT,SPECKLE=range(16)
# The space below the flank, left of the forehead, holds the end of the body.
# Pixel centres relative to the 512 by 256 flank chart, with mipmap gutters.
RUMP_CENTER=np.array([67.5,200.])
RUMP_AXES=np.array([54.,44.])
RUMP_START=-39.
RUMP_JOIN=-29.
CROWN_ANGLES=np.array([.31,.36,.41,.503,.606,.703,.813,.943,1.087,1.24,1.405,pi/2])

def texture(tile,uv):
    extent=np.array([1.91,.91]) if tile==FLANK else .91
    return (np.array([tile%4,tile//4])+.045+extent*np.asarray(uv))/4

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


    def rings(self,rings,tile,normals=None,caps=True,uv=None,capmat=None,mask=None,weights=None):
        # Rings run anticlockwise looking down the path toward its start.
        p=np.array(rings,float)
        m,n=p.shape[:2]
        if normals is None:
            normals=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
        if uv is None:
            a,b=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,m))
            uv=np.stack([a,b],axis=-1)
        def open_ring(a):
            return np.concatenate([a,a[:,:1]],axis=1).reshape(-1,a.shape[-1])
        k=np.arange(n)[None,:]+np.arange(m-1)[:,None]*(n+1)
        if mask is not None: k=k[mask]
        ids=k.reshape(-1,1)
        faces=np.concatenate([ids+[0,1,n+2],ids+[0,n+2,n+1]])
        attrs=texture(tile,uv.reshape(-1,2))
        if weights is not None: attrs=np.c_[attrs,open_ring(weights)]
        verts,ns=open_ring(p),open_ring(normals)
        if mask is not None:
            # The eye and nostril openings replace portions of this grid.
            # Discard unreferenced points before packing either format.
            used,ids=np.unique(faces.ravel(),return_inverse=True)
            verts,attrs,ns=verts[used],attrs[used],ns[used]
            faces=ids.reshape(-1,3)
        self.emit(verts,faces,attrs,ns)
        if caps:
            circle=np.arange(n)*(2*pi/n)
            st=np.stack((.5+.45*np.cos(circle),.5-.45*np.sin(circle)),axis=1)
            if capmat is None: capmat=tile
            for row,loop,which,coords in [(0,p[0,::-1],tile,st[::-1]),(-1,p[-1],capmat,st)]:
                center=loop.mean(axis=0)
                attrs=texture(which,np.vstack([coords,[.5,.5]]))
                if weights is not None:
                    w=weights[row,::-1] if row==0 else weights[row]
                    attrs=np.c_[attrs,np.vstack([w,w.mean(axis=0)])]
                self.emit(np.vstack([loop,center]),[(n,j,(j+1)%n) for j in range(n)],attrs)

    def tube(self,rows,tile,n=9,steps=2,rough=0,ref=None,phase=0,flat=1.0,caps=True):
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
        self.rings(rings,tile,caps=caps)

    def lump(self,c,size,tile,n=10,m=6,rough=.11,rot=I,phase=0,caps=True):
        n=max(5,round(n*[1,.74,.52][self.level]))
        m=max(3,round(m*[1,.76,.57][self.level]))
        u,v=np.meshgrid(np.arange(n)*2*pi/n,np.linspace(-1.29,1.29,m))
        cloud=1+rough*(.54*np.sin(4*u+.9*v+phase)+.38*np.cos(3*u-4*v)+.37*np.sin(7*v+phase))
        pts=np.stack([np.cos(u)*np.cos(v)*cloud,np.sin(u)*np.cos(v)*cloud,np.sin(v)],axis=2)*size
        self.rings(pts@rot.T+np.array(c),tile,caps=caps)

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
