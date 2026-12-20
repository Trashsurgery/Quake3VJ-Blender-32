"""Anatomical cross sections with grain following the underlying hide."""
from geometry import *

def contour(g,c,R,rows,tile,panels,tufts,seed,length,shade,twist=.0,region=(.0,1.),tone=(0.,1.),neck=False):
    """Rows specify height, radii and centre offset, from the joint up.
    The guard hairs share a local frame with the surface they grow from.
    """
    rng=np.random.default_rng(seed)
    rows=np.array([list(row)+[0.]*(5-len(row)) for row in rows],float)
    n=panels*((9,8,5) if neck else (12,8,5))[g.level]
    z,rx0,ry0,ox,oy=rows.T[:,:,None]
    # A single angular coordinate follows both the contours and their coat.
    phase=np.arange(n)[None,:]*2*pi/n+pi*.5
    t=np.linspace(0,1,len(z))[:,None]
    a=phase+twist*t
    irregular=1.+.018*np.sin(5*a+seed+2*t)+.014*np.sin(9*a+1.5*t)+.007*np.sin(15*a-5*t)
    x=ox+rx0*irregular*np.cos(a)
    y=oy+ry0*irregular*np.sin(a)
    path=np.stack([x,y,z+0*a],axis=-1)@R.T+c
    around=np.roll(path,-1,1)-np.roll(path,1,1)
    upward=np.gradient(path,axis=0)
    normal=unit(np.cross(around,upward))
    # Split only the UVs so a local patch of hair remains sharp around
    # the circumference without introducing seams in the lighting.
    stride=n//panels
    m=len(path)
    for k in range(panels):
        col=(np.arange(stride+1)+stride*k)%n
        u,v=np.meshgrid(np.linspace(0,1,stride+1),np.linspace(*tone,m))
        if k%2:u=1-u
        ids=(np.arange(m-1)[:,None]*(stride+1)+np.arange(stride)).reshape(-1,1)
        faces=np.vstack((ids+[0,1,stride+2],ids+[0,stride+2,stride+1]))
        g.emit(path[:,col].reshape(-1,3),faces,texture(tile,np.c_[u.ravel(),v.ravel()]),
               normal[:,col].reshape(-1,3))
    for loop in [path[0,::-1],path[-1]]:
        uv=np.r_[np.c_[.5+.36*np.cos(phase[0]),.5+.36*np.sin(phase[0])],[[.5,.5]]]
        g.emit(np.vstack([loop,loop.mean(0)]),[(n,j,(j+1)%n) for j in range(n)],texture(tile,uv))
    # The cutout clumps are attached in tangent space. Each extends away
    # from the skin before tapering, with the roots beneath the short coat.
    count=round(tufts*(1,.39,.107)[g.level])
    if not count:return
    row=rng.uniform(region[0],region[1],count)*(m-1.001)
    col=rng.uniform(0,n,count)
    j=row.astype(int)
    i=col.astype(int)
    f=(row-j)[:,None]
    l=(col-i)[:,None]
    def sample(arr):
        a=arr[j,i]*(1-l)+arr[j,(i+1)%n]*l
        b=arr[j+1,i]*(1-l)+arr[j+1,(i+1)%n]*l
        return a*(1-f)+b*f
    p=sample(path)
    N=unit(sample(normal))
    T=unit(sample(around))
    D=unit(np.cross(T,N))
    D=unit(D+T*rng.normal(0,.134,(count,1)))
    T=unit(np.cross(N,D))
    L=length*rng.uniform(.48,1.19,(count,1))
    w=L*rng.uniform(.076,.153,(count,1))
    if neck:w*=1.4
    root=p-N*.085
    lean=rng.uniform(.13,.38,(count,1))
    tip=p+L*(D+N*lean)
    side=T*w
    # Taper at both the cutout and the mesh level. The tips still
    # converge at the coarsest texture mip and at grazing angles.
    # Keep the edge longer than one diagonal of the 1/64 MD3 grid
    # after a joint turns, including on the shortest hairs.
    taper=np.maximum(rng.uniform(.24,.43,(count,1)),.022/w)
    sweep=side*rng.uniform(-.51,.51,(count,1))
    blades=np.stack([root+side,root-side,tip+sweep-side*taper,tip+sweep+side*taper],1)
    norm=unit(N-D*lean)
    # The four quadrants carry different root-to-tip colours.
    if callable(shade):tone=shade(row/(m-1),rng.random(count))
    else:tone=np.full(count,shade,dtype=int)
    uv=np.stack([tone%2,tone//2],1)[:,None,:]*.5+np.array([(.484,.022),(.016,.022),(.016,.492),(.484,.492)])
    uv=texture(FRINGE,uv)
    if neck:
        # A pointed tuft only needs one triangle. Keep the full width at
        # the root while tapering both exterior edges to the distal hair.
        for start in range(0,count,220):
            sl=slice(start,start+220)
            q=blades[sl,:3].copy()
            q[:,2]=blades[sl,2:].mean(1)
            st=uv[sl,:3].copy()
            st[:,2]=uv[sl,2:].mean(1)
            ids=np.arange(len(q)*3).reshape(-1,3)
            g.emit(q.reshape(-1,3),ids,st.reshape(-1,2),np.repeat(norm[sl],3,0))
        return
    for start in range(0,count,160):
        sl=slice(start,start+160)
        q=blades[sl]
        face=(np.arange(len(q))[:,None,None]*4+np.array([[0,1,2],[0,2,3]])).reshape(-1,3)
        g.emit(q.reshape(-1,3),face,uv[sl].reshape(-1,2),np.repeat(norm[sl],4,0))

def torso(g,R):
    # Short pale guard hairs on the rump and flanks. The deep umber
    # belly is visible between the rear thighs and the chest.
    contour(g,(-1.53,0,-3.45),R,[
        (-5.02,3.45,1.9,1.12),(-4.66,7.26,3.56,1.06),(-3.97,10.82,4.44,1.04),
        (-2.71,13.13,5.51,.46),(-1.02,14.17,5.89,-.06),(.62,14.71,6.08),
        (2.03,14.58,5.78),(3.61,12.96,5.09),(4.81,8.63,3.71),(5.76,3.14,1.94)],
        COAT,8,385,134,1.06,lambda h,v:np.where(h<.29,0,np.where(h<.58,3,1)),
        twist=.22,region=(.12,.76))
    contour(g,(.53,0,-4.13),R,[
        (-4.88,3.87,1.9),(-4.54,5.79,3.37),(-3.65,8.,4.),(-2.42,9.38,4.86),
        (-1.13,10.23,5.45),(.87,9.96,5.31),(2.3,8.56,4.49),(3.72,6.74,3.4)],MANE,
        5,124,785,1.12,0,twist=-.18,region=(.14,.57))

def leg(g,f,s,a,k,i):
    length=np.linalg.norm(a-k)
    axis=facing(a-k)
    # The forearm has an elbow at the rear and the long extensor plane in
    # front. The haunch swells around the stifle, then runs back to the hock.
    if f>0:
        rows=[(-.74,1.08,1.05),(-.27,1.33,1.16),(.35,1.37,1.33,.04),
              (1.22,1.22,1.22,.13),(.32*length,1.33,1.29,.08),(.49*length,1.65,1.48,-.17),
              (.62*length,2.14,1.77,-.43),(.73*length,2.41,1.93,-.57),
              (.86*length,2.47,2.04,-.36),(length,2.64,2.12,-.13),
              (length+1.34,2.62,1.88,.24),(length+2.69,1.97,1.51,.34),
              (length+3.69,1.31,1.03,.37),(length+4.19,.72,.68,.24)]
    else:
        rows=[(-.73,1.06,1.04),(-.24,1.31,1.23),(.56,1.47,1.33,-.1),
              (1.46,1.32,1.27,-.03),(.28*length,1.67,1.41,.38),(.42*length,2.23,1.65,.81),
              (.57*length,2.87,1.94,1.09),(.71*length,3.44,2.26,.91),
              (.86*length,3.86,2.52,.46),(length,3.91,2.66,.06),
              (length+1.55,3.46,2.3,-.45),(length+2.77,2.57,1.8,-.86),
              (length+3.52,1.58,1.22,-1.03),(length+3.82,.91,.73,-.92)]
    contour(g,k,axis,rows,COAT,3,308 if f>0 else 386,370+i,.813 if f>0 else 1.06,
            lambda h,v:np.where(h<.31,0,np.where(h<.55,3,1)),twist=.083*s,region=(.15,.86))
