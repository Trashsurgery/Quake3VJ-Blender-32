"""Marrow. X points forward, +Y is the viewer's right, Z is up."""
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


MUSCLE,FASCIA,GUM,IVORY,STEEL,IRON,CLOTH,LEATHER,BLOOD,VEIN,INTESTINE,BRASS,SCOPE_L,SCOPE_R,SINEW,THROAT=range(16)
def texture(tile,uv):
    return (np.array([tile%4,tile//4])+.045+.91*np.asarray(uv))/4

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
            if tile in (MUSCLE,FASCIA,GUM,IVORY,BLOOD,VEIN,INTESTINE,SINEW,THROAT):
                # Wrap the fibres continuously around the seam.
                a=.5-.49*np.cos(2*np.pi*a)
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
        if caps=='soft':
            # Tapered tips and buried muscle roots need only a cap centre.
            # Share their perimeter with the sides on every animation frame.
            assert weights is None and mask is None
            for row,direction in [(0,-1),(m-1,1)]:
                lo=row*(n+1)
                edge=np.arange(lo,lo+n+1)[::direction]
                tri=np.column_stack([edge[:-1],edge[1:],np.full(n,len(verts))])
                pts=verts[edge]
                centre=pts[:-1].mean(axis=0)
                normal=unit(np.cross(pts[:-1]-centre,pts[1:]-centre).sum(axis=0))
                verts=np.vstack([verts,centre])
                if tile in (MUSCLE,FASCIA,GUM,IVORY,BLOOD,VEIN,INTESTINE,SINEW,THROAT):
                    ns[edge]=unit(.64*ns[edge]+.36*normal)
                ns=np.vstack([ns,normal])
                attrs=np.vstack([attrs,texture(tile,(.5,.5+.39*direction))])
                faces=np.vstack([faces,tri])
        self.emit(verts,faces,attrs,ns)
        if caps and caps!='soft':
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

    def tube(self,rows,tile,n=9,steps=2,rough=0,ref=None,phase=0,flat=1.0,bind=None,caps=True):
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
        if caps and tile in (MUSCLE,FASCIA,GUM,IVORY,BLOOD,VEIN,INTESTINE,SINEW,THROAT):
            caps='soft'
        self.rings(rings,tile,weights=weights,caps=caps)

    def lump(self,c,size,tile,n=10,m=6,rough=.11,rot=I,phase=0):
        n=max(5,round(n*[1,.74,.52][self.level]))
        m=max(3,round(m*[1,.76,.57][self.level]))
        u,v=np.meshgrid(np.arange(n)*2*pi/n,np.linspace(-1.29,1.29,m))
        cloud=1+rough*(.54*np.sin(4*u+.9*v+phase)+.38*np.cos(3*u-4*v)+.37*np.sin(7*v+phase))
        pts=np.stack([np.cos(u)*np.cos(v)*cloud,np.sin(u)*np.cos(v)*cloud,np.sin(v)],axis=2)*size
        pts=pts@rot.T+np.array(c)
        if self.bone=='core' and tile in (MUSCLE,THROAT,BLOOD):
            # Terminate tissue behind the swept radius of the retracted wheel.
            pts[...,0]=np.where(pts[...,0]>9,9+4.54*np.tanh((pts[...,0]-9)/4.54),pts[...,0])
        self.rings(pts,tile,caps='soft')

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
            # Concentric UV rings give each wall area without splitting vertices.
            uv=[(.5+r*cos(2*pi*j/n),.5+r*sin(2*pi*j/n))
                for r in np.linspace(.20,.48,m) for j in range(n)]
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
        # drums. Use actual radius on the cut ends so its ribs stay round.
        rmax=max(r for z,r in rows)
        def radius(j,r):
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
            def face(r):
                k=.48
                return [(.5+k*cos(t),.5-k*sin(t)) for t in angles]
            self.polygon(rings[0][::-1],tile,face(rows[0][1])[::-1])
            self.polygon(rings[-1],tile,face(rows[-1][1]))

    def drum(self,c,r,h,tile,R=I,n=16):
        self.spin(c,[(-h/2,r),(h/2,r)],tile,R,n)

    def trim(self,c,r,w,h,tile,R=I,n=20):
        self.spin(c,[(-h,r),(0,r),(0,r-w),(-h,r-w)],tile,R,n,False)

    def strut(self,a,b,r,tile,n=8):
        d=np.subtract(b,a)
        self.drum((np.array(a)+b)*.5,r,np.linalg.norm(d),tile,facing(d,Y if abs(unit(d)[1])<.94 else X),n)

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
