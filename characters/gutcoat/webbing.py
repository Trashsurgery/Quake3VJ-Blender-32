"""A continuous skin for limbs that divide into independently shaped digits."""
import numpy as np
from geometry import texture, unit

def boundary(width,height):
    return ([(i,0) for i in range(width)]+[(width,j) for j in range(height)]+
            [(width-i,height) for i in range(width)]+[(0,height-j) for j in range(height)])

class Surface:
    def __init__(self):
        self.points=[]
        self.tex=[]
        self.relax=[]
        self.weights=[]
        self.faces=[]
        self.ends=[]

    def add(self,pos,lateral,dorsal,phase,relax,weights):
        # Use the same pigment through the webs. The underpads and backs
        # of the digits sample opposite sides of a single gradient.
        self.points.append(pos)
        spread=np.clip((.54-phase)*6.,0.,1.)
        self.tex.append([.50+(.371-.128*spread)*dorsal+(.087+.143*spread)*lateral,
                         phase+(.018+.022*spread)*lateral])
        self.relax.append(relax)
        self.weights.append(weights)
        return len(self.points)-1

    def join(self,a,b):
        assert len(a)==len(b)
        self.faces.extend(zip(a,a[1:]+a[:1],b[1:]+b[:1],b))

    def close(self,loop,tip):
        self.ends.extend((tip,i,j) for i,j in zip(loop,loop[1:]+loop[:1]))

    def emit(self,g,tile,origin,side,slope=0.):
        pts=np.asarray(self.points,float)
        quads=np.asarray(self.faces)
        ends=np.asarray(self.ends)
        # Relax the cage across the valleys between digits. Only
        # use the quad edges, so the triangulation cannot pull to one side.
        pairs=np.vstack([quads[:,[j,(j+1)%4]] for j in range(4)]+
                        [ends[:,[j,(j+1)%3]] for j in range(3)])
        a,b=pairs.T
        degree=np.bincount(a)[:,None]
        amount=np.asarray(self.relax)[:,None]
        for _ in range(4):
            total=np.zeros_like(pts)
            np.add.at(total,a,pts[b])
            pts+=amount*(total/degree-pts)
        pts[:,0]-=slope*pts[:,1]
        pts=pts*[1.,side,1.]+origin
        # One normal per vertex, including both sides of every web and
        # the whole transition into the flattened adhesive pad.
        normals=np.zeros_like(pts)
        for polys in (quads,ends):
            p=pts[polys]
            n=unit(np.cross(p[:,2]-p[:,0],p[:,-1]-p[:,1]))
            for ids in polys.T:np.add.at(normals,ids,n)
        # Soften the change of curvature on the shared digit roots.
        mean=np.zeros_like(pts)
        normals=unit(normals)
        np.add.at(mean,a,normals[b])
        normals+=amount*1.3*(mean/degree-normals)
        tris=np.vstack([quads[:,[0,1,2]],quads[:,[0,2,3]],ends])
        if side<0:tris=tris[:,::-1]
        uv=texture(tile,self.tex)
        attrs=np.c_[uv,self.weights] if self.weights[0] is not None else uv
        g.emit(pts,tris,attrs,side*unit(normals))
