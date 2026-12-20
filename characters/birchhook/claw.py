"""An uninterrupted woody foot, built on the existing heel joint and toe contacts."""
from geometry import np,unit,texture,SCAR

def rootfan(g,heel,side):
    step=.163
    x,y,z=np.mgrid[-5.5:9.2:step,-4.8:4.8:step,-2.76:2.14:step]
    p=np.stack([x,y,z],axis=-1)
    field=(np.linalg.norm(p/[1.26,1.21,1.52],axis=-1)-1)*1.26
    for a,b in ((6.99,-1.8),(7.9,1.2),(4.6,3.6),(-4.,1.74),(-3.5,-1.64)):
        v=np.array([a,b*side,0.])
        path=[np.zeros(3),v*.32-[0,0,.33],v*.77-[0,0,1.66],v-[0,0,1.91]]
        radii=[1.08,.72,.48,.33]
        for u,w,r,s in zip(path,path[1:],radii,radii[1:]):
            d=w-u
            t=np.clip(((p-u)@d)/(d@d),0.,1.)
            k=np.linalg.norm(p-u-d*t[...,None],axis=-1)-(r+(s-r)*t)
            # Transition with an organic crease between the roots.
            blend=.41
            field=np.minimum(field,k)-.25/blend*np.maximum(0,blend-np.abs(field-k))**2
    field+=.028*np.sin(3*x+.37*z)*np.sin(5.7*y+.7*x)+.019*np.sin(x+4*z)+.012*np.sin(7*y+5*x)
    inside=field<0
    pts=np.zeros_like(p)
    count=np.zeros_like(field)
    faces=[]
    for axis in range(3):
        idx=np.stack(np.where(inside!=np.roll(inside,-1,axis)),axis=-1)
        nxt=idx.copy();nxt[:,axis]+=1
        a=field[tuple(idx.T)];b=field[tuple(nxt.T)]
        root=p[tuple(idx.T)]+(step*a/(a-b))[:,None]*np.eye(3)[axis]
        du=np.eye(3,dtype=int)[(axis+1)%3];dv=np.eye(3,dtype=int)[(axis+2)%3]
        cells=np.stack([idx,idx-du,idx-du-dv,idx-dv],axis=1)
        for i in range(4):
            t=tuple(cells[:,i].T)
            pts[t]+=root;count[t]+=1
        flat=np.ravel_multi_index(tuple(cells.transpose(2,0,1)),field.shape)
        flat[a>0]=flat[a>0,::-1]
        faces.extend([flat[:,[0,1,2]],flat[:,[0,2,3]]])
    keys,idx=np.unique(np.concatenate(faces).ravel(),return_inverse=True)
    idx=idx.reshape(-1,3)
    v=pts.reshape(-1,3)[keys]/count.ravel()[keys,None]
    # Laplacian relaxation on the crossover rings prevents diagonal folds.
    for _ in range(4):
        t=np.zeros_like(v);n=np.zeros(len(v))
        for j in range(3):
            np.add.at(t,idx[:,j],v[idx[:,(j+1)%3]])
            np.add.at(n,idx[:,j],1.)
        v=v*.56+t*.44/n[:,None]
    a,b,c=v[idx].transpose(1,0,2)
    normals=np.zeros_like(v)
    for j in idx.T:np.add.at(normals,j,np.cross(b-a,c-a))
    normals=unit(normals)
    edges=np.concatenate([idx[:,[0,1]],idx[:,[1,2]],idx[:,[2,0]]])
    unique,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    assert counts.min()==counts.max()==2
    assert len(v)-len(unique)+len(idx)==2
    assert len(np.unique(edges,axis=0))==len(edges)
    cosine=np.sum(unit(np.cross(b-a,c-a))*normals[idx].mean(axis=1),axis=1).min()
    assert cosine>.25,cosine
    print(side,'root fan',len(v),'points',len(idx),'triangles, minimum normal agreement',cosine)
    uv=(v[:,:2]*[1,side]+[4.9,4.25]+v[:,2:]*[.14,-.19])/[14.,9.]
    assert uv.min()>0 and uv.max()<1
    g.emit(v+heel,idx,(uv*[496,240]+[8,776])/1024.,normals)

def finish(im):
    """Use the unused lower-left patch of the atlas for continuous lenticels and stripped grain."""
    from PIL import Image
    from geometry import GRAIN
    data=np.array(im)
    def tile(idx):
        x,y=idx%8*128,idx//8*128
        return data[y+6:y+122,x+6:x+122].transpose(1,0,2)
    # Reflect the edges instead of stamping darker bands along the grain.
    def mirror(pos):
        return np.abs((pos.astype(int)+116)%230-115)
    Y,X=np.mgrid[0:256,0:512]
    x=(X-8)*14/496-4.9
    y=(Y-8)*9/240-4.25
    bark=tile(SCAR)[mirror(Y*.96+np.sin(X*.04)*2),mirror(X*.87)]
    wood=tile(GRAIN)[mirror(Y-4.55*x),mirror(X*.58)]
    dist=abs(y-x*(1.2/7.9)-np.clip(.19*x/3,0,.37))
    shape=np.clip((x-.75)/1.3,0,1)*np.clip((.99-.052*x-dist)*3,0,1)
    data[768:1024,:512]=np.rint(bark*(1-shape[...,None])+wood*shape[...,None])
    return Image.fromarray(data)
