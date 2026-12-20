"""Workshop. X points forward, +Y is the viewer's right, Z is up."""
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


LIME, FLANK, LOBE, NEAR_ARM, THROAT, PALATE, TONGUE, WHITE, PUPIL, PEARL, DROP, GUM = range(12)
RUBY, GLASS = 12, 13
# The face, mantle and paddles have separate, continuous paint maps.
# Four pixels of padding protect their edges through texture filtering.
RECTS=[(0,0,512,512),(512,0,512,512),(0,512,256,512),(256,512,256,512),
       (512,512,128,128),(640,512,128,128),(512,640,256,128),(768,512,256,256),
       (512,768,128,128),(640,768,128,128),(512,896,64,128),(768,768,256,256),
       (576,896,96,128),(672,896,96,128)]

def xf(p=(0,0,0), R=I, shift=(0,0,0)):
    return R, np.add(p,shift)-R@p

def mul(parent,child):
    R,d=parent
    S,e=child
    return R@S,R@e+d

def texture(tile,uv):
    x,y,w,h=RECTS[tile]
    return (np.array([x+4,y+4])+np.array([w-8,h-8])*np.asarray(uv))/1024.

class Geometry:
    def __init__(self,level):
        self.level=level
        self.parts=defaultdict(list)
        self.surfaces={}
        self.bone=''

    def emit(self,verts,faces,uv,normals=None):
        pts=np.array(verts,dtype=float)
        faces=np.asarray(faces,dtype=int)
        if normals is None:
            a,b,c=pts[faces].transpose(1,0,2)
            normals=np.zeros_like(pts)
            for ids in faces.T:
                np.add.at(normals,ids,unit(np.cross(b-a,c-a)))
        # Split after smoothing so a surface boundary can't crease the sculpt.
        normals=unit(normals)
        uv=np.asarray(uv)
        def chunk(f):
            used,order=np.unique(f.ravel(),return_inverse=True)
            if len(used)>940 or len(f)>1840:
                chunk(f[:len(f)//2])
                chunk(f[len(f)//2:])
            else:
                self.parts[self.bone].append((pts[used],normals[used],uv[used],order.reshape(-1,3)))
        chunk(faces)

    def rings(self,rings,tile,normals=None,caps=True,uv=None,capmat=None,mask=None,weights=None,capweights=None,chart=True):
        # Rings run anticlockwise looking down the path toward its start.
        p=np.array(rings,float)
        m,n=p.shape[:2]
        if normals is None:
            normals=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
        if uv is None:
            a,b=np.meshgrid(np.linspace(0,1,n+1),np.linspace(0,1,m))
            uv=np.stack([a,b],axis=-1)
        if chart:self.surfaces.setdefault(tile,(p,uv[:,0,1]))
        def open_ring(a):
            return np.concatenate([a,a[:,:1]],axis=1).reshape(-1,a.shape[-1])
        k=np.arange(n)[None,:]+np.arange(m-1)[:,None]*(n+1)
        if mask is not None: k=k[mask]
        ids=k.reshape(-1,1)
        faces=np.stack([ids+[0,1,n+2],ids+[0,n+2,n+1]],axis=1).reshape(-1,3)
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
                    pole=capweights[row] if capweights is not None else w.mean(axis=0)
                    attrs=np.c_[attrs,np.vstack([w,pole])]
                self.emit(np.vstack([loop,center]),[(n,j,(j+1)%n) for j in range(n)],attrs)

    def tube(self,rows,tile,n=9,steps=2,rough=0,ref=None,phase=0,flat=1.0,bind=None):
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
        weights=None
        if bind is not None:
            info=np.asarray([bind(x) for x in np.linspace(0.,1.,len(rings))])
            weights=np.repeat(info[:,None,:],n,axis=1)
        self.rings(rings,tile,weights=weights)

    def lump(self,c,size,tile,n=10,m=6,rough=.11,rot=I,phase=0):
        n=max(5,round(n*[1,.74,.52][self.level]))
        m=max(3,round(m*[1,.76,.57][self.level]))
        u,v=np.meshgrid(np.arange(n)*2*pi/n,np.linspace(-1.29,1.29,m))
        cloud=1+rough*(.54*np.sin(4*u+.9*v+phase)+.38*np.cos(3*u-4*v)+.37*np.sin(7*v+phase))
        pts=np.stack([np.cos(u)*np.cos(v)*cloud,np.sin(u)*np.cos(v)*cloud,np.sin(v)],axis=2)*size
        self.rings(pts@rot.T+np.array(c),tile)

    def batches(self,label,names):
        # MD3 splits do not have to coincide with the skeleton.
        i,count,tris=0,0,0
        vs,ts=[],[]
        for bone,items in self.parts.items():
            for p,ns,st,t in items:
                if len(p)>940 or len(t)>1840:raise ValueError(bone)
                if count+len(p)>940 or tris+len(t)>1840:
                    yield label+str(i),np.vstack(vs),np.vstack(ts)
                    vs,ts=[],[]
                    i+=1
                    count=tris=0
                if st.shape[1]==2:
                    st=np.c_[st,np.tile([names.index(bone),0,0,0,1,0,0,0],(len(p),1))]
                vs.append(np.c_[p,ns,st])
                ts.append(t+count)
                count+=len(p)
                tris+=len(t)
        if vs:yield label+str(i),np.vstack(vs),np.vstack(ts)
