from geometry import *

def joined_palp(g,f,names,labels,k,s):
    # Replace overlapping gland and flexor with one uninterrupted section.
    # Preserve the distal bone's rotation at the base of the four claws.
    path=np.array(f)
    r=np.array([3.13,4.12,2.74,1.78,1.18,2.13])
    seg=[5,4,3][g.level]
    n=[18,14,10][g.level]
    p=np.c_[path,r]
    q=np.vstack([2*p[0]-p[1],p,p[-1]+[0,0,5.6,0]])
    axes=[];weights=[]
    def pair(a,b,t):
        return [names.index(a),names.index(b),0,0,1.-t,t,0.,0.]
    # New rings follow the existing trajectory to the last knuckle.
    for j in range(4):
        a,b,c,d=q[j:j+4]
        for t in np.arange(seg)/seg:
            axes.append(b+.5*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(-a+3*b-3*c+d))))
            weights.append(pair(labels[j],labels[j+1],t))
    for u in np.arange(seg)/seg:
        center=f[-2]+(f[-1]-f[-2])*u
        axes.append(np.r_[center,1.18+.14*u+.39*u**4])
        weights.append(pair(labels[4],labels[5],u))
    # The transition starts three units below the crown. Bring it tangent
    # to the gland by rolling the moving tip toward the upper axis.
    for i in range(1,3):
        axes.pop();weights.pop()
    a=f[-2];b=f[-1];e=b-a
    for u,radius,t in [(.63,1.36,0.),(.75,1.72,.18),(.86,1.97,.51),(1.,2.10,.90)]:
        center=a+u*e
        center[:2]+=(1-u)*e[:2]*u**3
        axes.append(np.r_[center,radius])
        weights.append([names.index(labels[4]),names.index(labels[5]),names.index(k+'bud'),0,1.-u,u*(1-t),u*t,0.])
    for dz,radius in [(.69,2.06),(1.28,1.87),(1.82,1.58),(2.23,1.19),(2.51,.67),(2.62,.22)]:
        axes.append(np.r_[b+Z*dz,radius]);weights.append(pair(labels[5],k+'bud',1.))
    coords=np.array(axes)[:,:3]
    axis=unit(np.gradient(coords,axis=0))
    u=Z; rings=[]
    angle=np.arange(n)*2*pi/n
    for i,(p,d) in enumerate(zip(axes,axis)):
        v=unit(np.cross(d,u));u=unit(np.cross(v,d))
        lump=1+.028*np.sin(3*angle+.27*i+s)+.013*np.cos(5*angle+1.3*s+.42*i)
        rings.append(p[:3]+p[3]*lump[:,None]*(np.cos(angle)[:,None]*u+np.sin(angle)[:,None]*v))
    # Match the seam samples by reflecting the tissue texture across the outer meridian.
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(coords,axis=0),axis=1))]
    a,b=np.meshgrid(.5-.5*np.cos(np.linspace(0,2*pi,n+1)),length/length[-1])
    bind=np.repeat(np.asarray(weights)[:,None,:],n,axis=1)
    g.rings(rings,SKIN,caps=True,weights=bind,uv=np.stack([a,b],axis=-1))
