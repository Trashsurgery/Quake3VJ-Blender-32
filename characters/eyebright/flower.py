"""An ivory eyeball in a violet calyx. Local +X is the sight line."""
from form import *
from motion import COILS,LEAVES,NODES,stem_at,petiole,head

def leaf(g,root,through,tip,w,tile=LEAF,roll=0,glow=True,lean=X,mount=False):
    root,b,c=np.asarray(root,float),np.asarray(through,float),np.asarray(tip,float)
    broad=w>=1.6 and lean[0]>.9
    count=([17,12,9] if broad else [12,7,6])[g.level]
    # Dedicated blade swatches carry the rim pigment and vein network.
    # Their transverse UVs follow the front, edges and return of the leaf.
    if broad:tile=LANTERN if tile==VINE else LEAF
    def band(u):
        p=(1-u)**2*root+2*u*(1-u)*b+u*u*c
        axis=unit((1-u)*(b-root)+u*(c-b))
        side=unit(np.cross(axis,lean))
        normal=np.cross(side,axis)
        a=roll*(u-.34)
        lens=sin(pi*u)**.82
        r=.305*(1-u)+.108*u+(w-.12)*lens*(1.+.105*sin(4*pi*u))
        depth=.19+.22*w*lens
        if g.bone=='node2':
            r*=1.-.56*max(0.,1.-(u/.51)**2)**2
        if broad:
            a+=.15*sin(3*pi*u+roll)
            r*=1+.057*sin(12*pi*u+roll)*lens
            if g.bone in ('leaf0','leaf1','leaf3','leaf4','leaf5'):
                # Narrow sinuses let the blades open beyond the stalk.
                r*=1.-.44*max(0.,1.-(u/.40)**2)**2
            p=p+.30*sin(3*pi*u)*normal-.44*u**4*Z
            if mount:
                # Roll the blade forward under tag_weapon. Its own midrib
                # supports the mount, with no added bud or seed geometry.
                p=p+1.08*X*np.exp(-((u-.36)/.205)**2)*sin(pi*u)
                depth+=.19*np.exp(-((u-.36)/.18)**2)
        p=p+.135*w*sin(2*pi*u)*normal
        return p,r,depth,normal*cos(a)+side*sin(a),side*cos(a)-normal*sin(a)
    path=[]
    for t in np.linspace(0,1,count):
        p,r,d,n,v=band(t)
        profile=[(1.,0.),(.47,.59),(.08,1.),(-.31,.87),(-.73,0.),(-.31,-.87),(.08,-1.),(.47,-.59)]
        # A folded margin, cupped at the base and rippled at the tip.
        path.append([p+d*(x+.32*y*y*sin(3*pi*t+roll)+.16*y*sin(9*pi*t))*n+r*y*v for x,y in profile])
    g.rings(path,tile,caps='soft')
    def vein(t,x=0):
        p,r,d,n,v=band(t)
        return p+d*(1-.96*abs(x))*n+v*r*x
    if glow and (g.level==0 or broad or w>2.):
        points=[vein(u) for u in np.linspace(.02,.99,count)]
        cord(g,points,np.linspace(.181,.079,count),VEIN if tile!=CALYX else TIP,6,1)
    # The smaller veins are part of the blade itself at every distance.
def stem(g,bones):
    # Interpolate two adjacent transforms around each node for a continuous stem.
    def bind(t):
        u=t*4
        j=min(3,int(u))
        i=bones.index('node'+str(j))
        h=ramp_local((u-j-.58)/.42) if j<3 else 0.
        return [i,i+int(j<3),0,0,1.-h,h,0.,0.]
    def ramp_local(t):
        u=np.clip(t,0.,1.)
        return u*u*(3.-2*u)
    g.bone='node0'
    cord(g,NODES,[2.42,1.46,1.02,1.23,3.15],STEM,17,5,rough=.045,bind=bind)
    for j in ([0,3] if g.level==2 else range(4)):
        a=j*pi/2
        points=[]
        for i,p in enumerate(NODES):
            theta=a+i*1.44
            points.append(p+[cos(theta)*[2.14,1.44,1.,1.22,2.71][i],sin(theta)*[2.09,1.51,1.,1.38,2.71][i],0])
        cord(g,points,[.56,.42,.38,.38,.74],VEIN if j%3==0 else VINE,8,4,rough=.082,bind=bind)
    for j,(s,z,l,h) in enumerate(LEAVES):
        g.bone='leaf'+str(j)
        p=petiole(j)
        end=p+np.array([1.32*sin(j*3.7),s*l,h])
        mid=p+np.array([2.12*sin(j*2.98),s*l*.47,7.34+j*.24])
        if j<2:
            mid[2]=p[2]+[5.8,5.55][j]
            mid[0]+=[5.,.6][j]
            end[0]+=[4.7,.9][j]
        if j>=3:
            # Stagger the upper blades in depth. The inner curve clears
            # the underside of the globe before the tip turns up.
            x,rise,tip=[(-4.5,5.25,-5.5),(-3.83,4.15,-3.9),(4.4,1.05,2.55)][j-3]
            mid=p+np.array([x,s*l*.53,rise])
            end[0]=p[0]+tip
        cord(g,[p,p*.64+mid*.36,p*.31+mid*.54+end*.15],[.77,.52,.34],STEM,9)
        leaf(g,p,mid,end,2.78+.3*sin(j),LEAF if j%3 else VINE,(-1)**j*(.54+j*.052),mount=j==2)
    # Two leaves on the back capture a very different profile as the plant turns.
    for j,s in enumerate([-1,1]):
        g.bone='node'+str(1+j)
        p=stem_at(14.8+5.5*j)+[-.70,-.54*j,-.67*j]
        leaf(g,p,p+[-7.6,3.42*s-2.9*j,5.4-4.42*j],p+[-12.,4.64*s,2.36],2.28,CALYX,.47,lean=unit([-1,s,.16]))

def curls(g,bones):
    g.bone='tag_bloom'
    for s in [-1,1]:
        cord(g,[[.19,0,-11.46],[.34,1.72*s,-10.38],[-.7,6.7*s,-7.36],
                [-4.23,7.72*s,-4.56],[-7.49,5.96*s,-1.76],[-9.32,3.09*s,1.49]],
                [1.28,1.69,1.68,1.54,1.16,.42],VINE,13,3,rough=.055)
    # Veined back of the flower forms a six-point star around a resinous seed.
    for j,a in enumerate(COILS):
        r=rx(a)
        leaf(g,[-9.62,0,0],r@np.array([-11.23,5.55,.26]),r@np.array([-4.43,9.68,-.97]),
            1.79,CALYX,.43,lean=-X)
    g.lump([-10.18,0,0],(.99,3.85,3.85),BUD,18,10,.044)
    for j in range([11,9,7][g.level]):
        a=j*2.39996
        r=.86*np.sqrt(j+.31)
        g.lump([-11.11+.12*r,cos(a)*r,sin(a)*r],(.68,.59,.62),SEED if j%3==0 else ROSE,10,7,.02)
    for j,a in enumerate(COILS):
        g.bone='curl'+str(j)
        R=rx(a)
        k=(-1.)**j
        # Stagger the bends into six hand-shaped curls. The tips turn back
        # across the globe and stop short of the central pupil.
        lift=[.38,1.51,.37,.53,1.46,.44][j]
        base=[(-8.56,3.11,-.6),(-6.91,7.4,.1),(-3.78,9.55,-.58),
            (-.15,10.31+lift,-1.28),(3.42,10.28+.27*lift,.1),(5.83,8.88,1.03),
            (7.47,7.51,.27),(8.02,6.98,-1.32),(8.61,6.11,-1.66),(8.79,5.95,-.76),(8.52,6.29,-.44)]
        p=np.array([[x,y,z*k*(1+.38*sin(j*9))] for x,y,z in base])
        if j in (1,4):
            p[3:6,2]*=1.51
            p[7:,1]-=.36
            p[7:,0]+=.38
        ws=[1.42,1.73,1.77,1.4,1.14,.94,.71,.59,.38,.26,.095]
        # Rear insertion stays on the calyx. The tendon, ridge and
        # raised details use the same stations along the centreline.
        p[7:]+=np.array([[.18,-.07,-.11*k],[.28,.05,-.17*k],[.36,-.17,.02*k],[.39,-.22,.03*k]])
        # Leave enough room around the tight return for the inside
        # rings to remain distinct after rounding to the MD3 grid.
        p[10]+=[-.07,.14,.23*k]
        ws[9]=.225
        def wind(t,lo=0,hi=10):
            u=lo+(hi-lo)*t
            if u<=2:left,right,h='tag_bloom','curl'+str(j),u/2
            elif u<=4:left,right,h='curl'+str(j),'bend'+str(j),(u-2)/2
            else:left,right,h='bend'+str(j),'whorl'+str(j),min(1.,(u-4)/3)
            return [bones.index(left),bones.index(right),0,0,1-h,h,0,0]
        cord(g,p@R.T,ws,THORN if j%2 else VINE,10,2,rough=.043,phase=j,bind=wind,samples=[3,2,1])
        ridge=p.copy()
        ridge[:,:2]+=unit(p[:,:2])*np.asarray(ws)[:,None]*.912
        cord(g,ridge[1:-1]@R.T,np.linspace(.226,.091,len(ridge)-2),VEIN,6,2,samples=[2,1,1],bind=lambda t:wind(t,1,9))
        for i in ([2,4,7] if g.level<2 else [4]):
            g.bone={2:'curl',4:'bend',7:'whorl'}[i]+str(j)
            u=unit(p[i])
            ball(g,R@(p[i]+ws[i]*u),(.21,.38,.22),ROSE if i==4 else TIP,R,8,5)
        g.bone='curl'+str(j)
        items=g.parts[g.bone]
        start=len(items)
        if j%2:
            leaf(g,R@p[3],R@(p[3]+[-1.34,.92,1.84]),R@(p[3]+[-2.6,.38,3.7]),.79,VINE,.7)
        if g.level==0:
            for i in (3,):
                x=p[i]+[.53,0.,ws[i]*.81]
                ball(g,R@x,(.26,.27,.28),BUD,R,9,5)
        # The small side blade and its bud grow out of station three.
        for i in range(start,len(items)):
            points,normals,attrs,faces=items[i]
            items[i]=points,normals,np.c_[attrs,np.tile(wind(.3),(len(points),1))],faces

def globe(g):
    g.bone='globe'
    # Calotte over an ivory sphere. Its polar UVs use a double-width iris swatch.
    # Align the vascular field with the optic axis. Keep the pole splits
    # under the central seed and the opaque front calotte.
    n,m=[(44,20),(34,15),(26,12)][g.level]
    u,v=np.meshgrid(np.arange(n)*2*pi/n,np.linspace(-1.46,1.46,m))
    globe=np.stack((np.sin(v),np.cos(v)*np.cos(u),np.cos(v)*np.sin(u)),axis=-1)
    g.rings(9.96*globe,SCLERA,normals=globe,caps='soft')
    n=[58,38,26][g.level];m=[13,9,7][g.level]
    a=np.arange(n)*2*pi/n
    r=np.linspace(6.81,1.04,m)
    yy=r[:,None]*np.cos(a)
    zz=r[:,None]*np.sin(a)
    xx=np.sqrt(10.15**2-yy**2-zz**2)
    shell=np.stack([xx,yy,zz],axis=-1)
    attrs=(np.array([5.,5.])+np.stack([yy,-zz],axis=-1)*(.923/6.81))/6
    uv=np.concatenate([attrs,attrs[:,:1]],axis=1)
    g.rings(shell,IRIS,normals=unit(shell),caps=False,uv=uv)
    # Give the cornea a dark rolled edge that remains visible in profile.
    g.spin([0,0,0],[(7.04,6.63),(7.37,6.91),(7.53,6.83),(7.57,6.69)],DEEP,FWD,48,False)
    # Two fixed brush-like glints on the edge of the iris.
    for y,z,w in [(-3.91,3.64,.78),(-2.89,4.37,.31),(-4.06,2.65,.154),(4.72,-2.02,.29)]:
        x=np.sqrt(10.16**2-y*y-z*z)
        ball(g,[x,y,z],(w*.54,w,w*.71),DEW,rx(34),13 if w>.4 else 8,8 if w>.4 else 5)
    g.bone='tag_pupil'
    # Sample the pupil around the sight line with the same angular divisions
    # as the iris. This keeps the intersection circular as it dilates.
    beta=np.linspace(.99,.061,[12,9,7][g.level])
    shell=np.array([np.c_[np.full(n,6.04*cos(b)),6.04*sin(b)*np.cos(a),6.04*sin(b)*np.sin(a)] for b in beta])
    g.rings(shell,PUPIL,normals=unit(shell),caps='tip')
    return list(g.batches('globe',list(head())))
