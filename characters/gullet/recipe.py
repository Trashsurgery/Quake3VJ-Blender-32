import numpy as np
from PIL import Image
import motion, editable, materials, sculpt
from form import *
import arms
fingers=[(3.27,-3.69,4.19,-26,.93),(4.17,-1.21,6.28,-9,1.04),(4.23,1.33,7.64,7,1.04),(3.71,3.72,6.2,21,1.04),(.16,4.2,5.12,63,1.16)]
def smooth(a,b,w):
    return np.minimum(a,b)-np.maximum(0,w-np.abs(a-b))**2/(4*w)
def net(field,origin,spacing):
    # One dual vertex per crossed cell, averaged from linearly interpolated edge hits.
    # Resolve ambiguous saddles by the smallest local distance perturbation.
    for j in range(5):
        for dim in range(3):
            face=np.moveaxis(field,dim,0)
            corners=np.array([face[:,:-1,:-1],face[:,1:,:-1],face[:,1:,1:],face[:,:-1,1:]])
            a,b,c,d=corners<0
            for h,x,y in zip(*np.where((a==c)&(b==d)&(a!=b))):
                vals=corners[:,h,x,y]
                idx=np.argmin(abs(vals))
                u,v=[(0,0),(1,0),(1,1),(0,1)][idx]
                face[h,x+u,y+v]=-.03*np.sign(vals[idx])
    active=field<0
    labels=np.zeros(field.shape,np.int32)
    points=np.zeros((*field.shape,3))
    quads=[]
    for a in range(3):
        b=(a+1)%3;c=(a+2)%3
        ind=np.stack(np.nonzero(np.diff(active,axis=a)),axis=1)
        end=ind+I[a].astype('i')
        f=field[tuple(ind.T)];g=field[tuple(end.T)]
        hit=ind+(f/(f-g))[:,None]*I[a]
        ring=ind[:,None,:]-np.array([I[b]+I[c],I[c],[0,0,0],I[b]],int)
        ring[f>=0]=ring[f>=0,::-1]
        for cells in ring.transpose(1,0,2):
            labels[tuple(cells.T)]+=1
            points[tuple(cells.T)]+=hit
        quads.append(ring)
    loc=labels>0
    p=points[loc]/labels[loc,None]*spacing+origin
    labels[loc]=np.arange(len(p))
    ring=labels[tuple(np.vstack(quads).transpose(2,0,1))]
    for weight in [.46,.42,.29]:
        accum=np.zeros_like(p);count=np.zeros(len(p))
        for col in range(4):
            np.add.at(accum,ring[:,col],p[ring[:,(col+1)%4]])
            np.add.at(count,ring[:,col],1)
        p+=weight*(accum/count[:,None]-p)
    p[:,2]=np.where(p[:,2]<-3.805,-3.85,p[:,2])
    faces=np.concatenate([ring[:,[0,1,2]],ring[:,[2,3,0]]])
    a,b,c=p[faces].transpose(1,0,2)
    n=np.zeros_like(p)
    normal=unit(np.cross(b-a,c-a))
    for ix in faces.T:np.add.at(n,ix,normal)
    n=unit(n)
    edges=np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
    uniq,count=np.unique(edges,axis=0,return_counts=True)
    print('topology',count.min(),count.max(),len(p)-len(uniq)+len(faces),p[uniq[count!=2]][:5])
    assert count.min()==count.max()==2 and len(p)-len(uniq)+len(faces)==2
    dot=(normal*n[faces].mean(1)).sum(1)
    print('closed hand vertices, triangles, min cosine, floor',len(p),len(faces),dot.min(),p[:,2].min())
    assert dot.min()>.25
    return p,n,faces
def construct():
    spacing=.258
    org=np.array([-5.6,-10,-5.4])
    x,y,z=np.ogrid[-5.6:14.7:spacing,-10:11:spacing,-5.4:5.5:spacing]
    def egg(x0,y0,z0,w,d,h,p=2.):
        return ((abs((x-x0)/w)**p+abs((y-y0)/d)**p+abs((z-z0)/h)**p)**(1/p)-1)*min(w,d,h)
    core=egg(.92,0,-.87,4.57,5.57,3.45,2.37)
    core=smooth(core,egg(-.62,0,1.37,3.55,4.12,2.6),1.1)
    def link(start,end,r,s):
        d=end-start
        a,b,c=x-start[0],y-start[1],z-start[2]
        u=np.clip((a*d[0]+b*d[1]+c*d[2])/(d@d),0,1)
        return np.sqrt((a-u*d[0])**2+(b-u*d[1])**2+(c-u*d[2])**2)-(r+(s-r)*u)
    digits=100.
    for j,(xx,yy,l,angle,width) in enumerate(fingers):
        def pt(a,h):return np.array([xx,yy,h])+rz(angle)[:,0]*a
        path=[pt(-1.4,-.95),pt(1,-.65),pt(.53*l,-.42),pt(.79*l,-.97),pt(l,-2.51)]
        radii=np.array([1.34,1.24,1.06,.92,.85])*width
        branch=100.
        for k in range(4):branch=smooth(branch,link(*path[k:k+2],*radii[k:k+2]),.20)
        for k in (1,2):
            branch=smooth(branch,egg(*path[k],radii[k]*1.1,radii[k]*1.04,radii[k]*1.08),.16)
        branch=smooth(branch,egg(*pt(l,-3.1),.95,.91*width,1.18,2.32),.48)
        digits=np.minimum(digits,branch)
        if j<4:
            tendon=[np.array([-.9,.37*yy,3.44]),np.array([1.38,.62*yy,2.93-.13*abs(yy)]),np.array([3.,.85*yy,1.7-.13*abs(yy)]),pt(1.6,.13)]
            for k in range(3):core=smooth(core,link(*tendon[k:k+2],.52-.06*k,.45-.06*k),.51)
    field=smooth(core,digits,.85)
    for a in range(3):
        field=.5*field+.25*np.roll(field,1,a)+.25*np.roll(field,-1,a)
    field=smooth(field*-1,z+3.85,.12)*-1
    # Intersection with the floor half-space.
    return net(field,org,spacing)
def hand_detail(g,s,key):
    g.bone=key+'hand'
    side=-s if s else 1
    for j,(x,y,l,angle,width) in enumerate(fingers):
        r=rz(angle*side)
        def p(d,h):return np.array([x,y*side,h])+r[:,0]*d
        ball(g,p(l+.653,-2.39),(.48,.74*width,1.16),BRUISE if j==4 else NAIL,r@ry(-23),16,8)
        for sign in (-1,1):
            t=r[:,1]*.29*sign
            g.strut(p(l+.85,-1.97)+t,p(l+1.21,-2.92)+t,.065,LINE,7)
        for off in (0,.34):
            delta=r[:,1]*width*.79
            a=l*.53+off
            cord(g,[p(a,.15)-delta,p(a,.69),p(a,.15)+delta],.093,LIVID,7)
    cord(g,[(2.57,1.,2.36),(1.41,.8,3.52),(.92,-.31,3.95),(-1.22,-.62,3.95)],.17,VEIN,8)

def generate():
    atlas = list(materials.atlas("default"))
    p, n, f = construct()
    # Project the palm onto a disused atlas tile, preserving veins and warmth variation across the webs.
    tex=np.asarray(atlas[0]).copy()
    Y0,X0=np.mgrid[:170,:170]
    fade=np.clip((X0-63+.31*np.abs(Y0-78))/52.,0,1)[...,None]
    fade=fade**2*(3-2*fade)
    def patch(t):return tex[round(t//6*1024/6):round(t//6*1024/6)+170,round(t%6*1024/6):round(t%6*1024/6)+170].astype(float)
    tile=patch(PALM)*(1-fade)+patch(SKIN)*fade
    tex[512:682,341:511]=tile.astype('u1')
    atlas[0]=Image.fromarray(tex)
    arms.hand=hand_detail
    model=sculpt.model(0)
    frames,clips,_=motion.score()
    coords=texture(WHITE,np.c_[(p[:,0]+4.6+.079*p[:,2])/18.7,(p[:,1]+7.1+.17*p[:,2])/18.])
    assert np.all((np.floor(coords*6)==[2,3]))
    for key,mirror in [('r',1),('l',-1),('rear',1)]:
        bone=list(frames['lower'][0]).index(key+'hand')
        verts=np.c_[p*[1,mirror,1],n*[1,mirror,1],coords,np.tile([bone,0,0,0,1,0,0,0],(len(p),1))]
        model['lower'].append((key+'hand',verts,f if mirror>0 else f[:,::-1]))
    payload=editable.glb(model,frames,clips,atlas)
    return payload, []
