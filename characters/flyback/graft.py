"""Receiver, cheek looms and the exposed spinal splice. All geometry is animated MD3."""
from math import pi, sin, cos
import numpy as np
from geometry import (X,Y,Z,I,FWD,unit,rx,ry,rz,texture,JADE,FIBRE,GLASS,ENAMEL,
                      GUM,WIRE,BRASS)

MID=-3.34

def window(y,h):
    return 25.90-.031*y*y-.038*h*h+.10*h

def surface(y,h,x=0.):
    return np.array([window(y,h)+x,y,MID+h])

def screen(g):
    # A shallow compound curvature with a clipped radius in each corner.
    n,m=[(31,17),(23,13),(17,9)][g.level]
    u,v=np.meshgrid(np.linspace(-1.,1.,n),np.linspace(-1.,1.,m))
    y=13.45*u*(1-.061*v**6)
    h=6.91*v*(1-.106*u**8)
    p=np.stack([window(y,h),y,MID+h],axis=2)
    uv=np.stack([.5+.5*u,.5-.5*v],axis=2)
    normals=np.stack([np.ones_like(u),.062*y,.076*h-.10],axis=2)
    k=(np.arange(m-1)[:,None]*n+np.arange(n-1)).reshape(-1,1)
    t=np.vstack([k+[0,1,n+1],k+[0,n+1,n]])
    g.emit(p.reshape(-1,3),t,texture(GLASS,uv.reshape(-1,2)),normals.reshape(-1,3))

def tooth(g,start,mid,end,r,broken=False,phase=0.):
    # Taller incisors curve in, snapped teeth have a sloping exposed core.
    a,b,c=map(np.asarray,(start,mid,end))
    path=[(*a,.86*r),(*(.46*a+.54*b),r),(*b,.82*r)]
    if not broken:path.append((*(.36*b+.64*c),.39*r))
    path.append((*c,(.67 if broken else .095)*r))
    # Leave the buried root open and vary enamel wear around the circumference.
    g.tube(path,ENAMEL,9,1,.148,phase=phase,flat=.84)
    parts=g.parts[g.bone]
    del parts[-2]
    # Turn the crown in its socket to break repeated pits in the enamel.
    p,ns,uv,tr=parts[-2]
    rings=len(path)
    around=len(p)//rings-1
    shift=int(abs(phase*8.53))%around
    for arr in (p,ns):
        row=arr.reshape(rings,around+1,3)
        row[:,:-1]=np.roll(row[:,:-1],shift,axis=1)
        row[:,-1]=row[:,0]
    uv[:,0]+=.005*sin(phase*3.3)
    uv[:,1]+=.005*cos(phase*3.76)

def bite(g):
    # Outer red lip seals to the cheeks. The last two rings turn into the
    # rubber seal, just inside the boundary of the convex glass.
    a=np.arange([56,40,32][g.level])*2*pi/[56,40,32][g.level]
    def curve(u):
        return np.sign(u)*np.abs(u)**.508
    u,v=curve(np.cos(a)),curve(np.sin(a))
    noise=.39*np.sin(7*a)+.32*np.sin(10*a+1.)+.14*np.cos(16*a)
    rows=[]
    for x,w,t,wobble,blend,z in [
        (4.7,10.,4.43,.0,0.,4.),(7.1,13.25,6.32,.18,0.,3.21),
        (10.4,14.6,7.77,.39,.0,1.74),(13.55,15.18,8.31,.79,.16,.98),
        (15.5,15.62,8.6,.72,.42,.63),(16.46,15.93,8.8,.63,.71,.23),
        (-.9,15.84,8.81,.51,1.,0.),(.25,15.37,8.48,.64,1.,0.),
        (1.13,14.35,7.78,.52,1.,0.),(1.32,13.64,7.05,.26,1.,0.),
        (1.0,12.97,6.54,.14,1.,0.),(.49,12.53,6.18,0.,1.,0.),
        (-.61,12.56,6.24,0.,1.,0.)]:
        y=u*(w+wobble*noise)
        h=v*(t+noise*wobble)+z
        forward=window(y,h)
        dx=x+forward if blend==1. else x+(forward-2.-x)*blend
        rows.append(np.c_[dx+.27*wobble*noise,y,MID+h])
    p=np.array(rows)
    normals=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
    # Arc-length UVs tame the stretching around the corner of the receiver.
    dist=np.linalg.norm(np.diff(np.vstack((p[6],p[6,:1])),axis=0),axis=1)
    st=np.r_[0,np.cumsum(dist)/np.sum(dist)]
    def chart(m):
        return np.stack(np.meshgrid(st,np.linspace(0,1,m)),axis=-1)
    g.rings(p[:8],FIBRE,normals[:8],caps=False,uv=chart(8))
    g.rings(p[7:11],GUM,normals[7:11],caps=False,uv=chart(4))
    g.rings(p[10:],WIRE,normals[10:],caps=False)
    # Rear cap stays buried in the gular skin throughout the call.
    loop=rows[0][::-1]
    n=len(loop)
    g.emit(np.vstack([loop,loop.mean(axis=0)]),[(n,i,(i+1)%n) for i in range(n)],
           texture(FIBRE,np.vstack([np.c_[.5+.44*u,.5+.44*v],[.5,.5]])),np.tile(-X,(n+1,1)))
    rng=np.random.default_rng(3988)
    # Unequal spacing and several absent/broken teeth stop the rim reading as a zipper.
    for s in [-1,1]:
        row=[-11.53,-9.8,-8.03,-6.43,-4.51,-2.54,-.55,1.34,3.,4.96,6.93,9.05,11.39]
        for j,Y0 in enumerate(row):
            y=Y0+rng.uniform(-.17,.17)
            h=s*(7.08-.52*(abs(y)/11.8)**5+rng.uniform(-.18,.26))
            p=surface(y,h,1.22)
            r=rng.uniform(.65,1.07)
            g.lump(p,(1.01,r*1.34,r*1.36),GUM,8,5,.146,phase=y)
            if (j,s) in [(7,1),(4,-1),(10,-1)]:continue
            broken=(j+2*s)%4==1
            length=1.94+rng.uniform(-.16,1.22)+.83*(abs(y)>7.)
            if abs(y)<6.55:length=min(2.63,length)
            if (j,s) in [(2,1),(11,-1),(10,1),(0,-1)]:length=4.03
            if broken:length*=.63
            dx=rng.uniform(-.48,.48)-.078*y
            mid=surface(y+.34*dx,h-.51*s*length,1.84)
            tip=surface(y+dx,h-s*length,rng.uniform(.43,1.58))
            tooth(g,p,mid,tip,r,broken,y)
        for i,h in enumerate([-5.1,-3.3,-1.12,.88,2.86,4.83]):
            y=s*(13.45-.25*(h/5)**2)
            p=surface(y,h,1.31)
            g.lump(p,(.97,.97,1.32),GUM,8,5,.185,phase=h)
            length=rng.uniform(1.21,2.72)
            tooth(g,p,surface(y-.51*length*s,h-.16,2.06),
                  surface(y-s*length,h+rng.uniform(-.89,.37),1.17),.83,i%3==2,h)
    # Two blood trails, thickening into pendulous drops and a stretched strand.
    for y,h in [(-8.88,2.82),(-3.85,1.31),(6.74,2.98),(11.51,1.65)]:
        start=surface(y,-7.3,1.57)
        low=start-h*Z+np.array([-.1,.27*sin(7*y),-1.08])
        g.tube([(*start,.54),(*(start-.91*Z),.31),(*(.5*(start+low)),.135),(*low,.104)],FIBRE,7,2,.03)
        g.lump(low,(.237,.239,.54),GUM,7,5,.042)
    for s in [-1,1]:
        A=surface(s*12.44,4.4,1.84)
        B=surface(s*12.11,-5.36,1.87)
        mid=(A+B)*.5+.99*X
        g.tube([(*A,.247),(*mid,.1),(*B,.19)],GUM,6,3,.063)

def jack(g,c,d,r):
    """A recessed cable socket with a torn collar and brass ferrule."""
    c=np.array(c)
    d=unit(np.array(d,dtype=float))
    from geometry import facing
    rot=facing(d,Z if abs(d[2])<.88 else X)
    g.lump(c,(r*2.37,r*2.22,r*1.47),GUM,10,5,.21,rot,phase=c[0],caps=False)
    # Turned metal shoulder between a dark insulator and a stepped cable boot.
    # Share the section at each material change. No discs trapped inside.
    section=[(.74,1.94),(1.34,1.87),(1.49,1.78),(1.53,1.64),
             (1.59,1.72),(2.05,1.72),(2.18,1.52),(2.18,1.26),
             (2.5,1.26),(2.67,1.11),(2.67,.74)]
    if g.level==1:section=[section[j] for j in (0,2,4,5,7,8,10)]
    if g.level==2:section=[section[j] for j in (0,2,5,7,10)]
    angles=np.arange([11,8,6][g.level])*2*pi/[11,8,6][g.level]
    ring=np.outer(np.cos(angles),rot[:,0])+np.outer(np.sin(angles),rot[:,1])
    profile=np.array([c+(d*t+ring*w)*r for t,w in section])
    i,j=[(3,7),(1,4),(1,3)][g.level]
    g.rings(profile[:i+1],WIRE,caps=False)
    g.rings(profile[i:j+1],BRASS,caps=False)
    g.rings(profile[j:],WIRE,caps=False)
    return c+2.19*r*d

def patchcord(g,A,B,knots,r,tile=WIRE):
    start=jack(g,*A,r)
    end=jack(g,*B,r)
    current=g.bone
    if current=='back':g.bone='tether'
    g.tube([(*q,r) for q in [start,*knots,end]],tile,10,4,.018,caps=False)
    if current=='back':
        # Use the lengthwise UV to pin the zero-flex ends in their sockets.
        p,n,uv,t=g.parts['tether'][-1]
        v=(uv[:,1]*4-tile//4-.045)/.91
        strength=.76 if r<.7 else 1.
        w=np.sin(np.pi*np.clip(v,0.,1.))**2*strength
        g.parts['tether'][-1]=(p,n,np.c_[uv,1.-w,w],t)
    g.bone=current

def temples(g):
    for s in [-1,1]:
        # From the tympanum to the corner of the mouth. A smaller lead
        # disappears into the skin near the roof of the skull.
        patchcord(g,((5.46,s*14.53,8.51),(0,s,.12)),
                  ((15.47,s*15.04,-3.14),(-.14,s,-.04)),
                  [(5.09,s*20.33,8.08),(6.81,s*21.32,3.09),
                   (10.5,s*21.44,-2.79),(13.39,s*19.87,-3.91)],.817)
        patchcord(g,((1.12,s*8.38,13.68),(-.21,s*.42,1.)),
                  ((9.46,s*13.,3.91),(-.12,s,0.)),
                  [(.12,s*11.11,17.27),(1.6,s*15.66,15.03),
                   (4.12,s*18.79,9.59),(7.1,s*18.53,4.51)],.471)
        # Ragged folds of exposed masseter, following rather than crossing the cheek.
        g.tube([(4.54,11.7*s,4.22,1.2),(8.62,13.06*s,3.12,1.51),
                (12.4,14.26*s,2.21,1.66),(16.95,14.63*s,1.32,1.16),
                (18.12,13.4*s,.25,.52)],GUM,10,3,.168)
        g.tube([(7.31,12.21*s,3.15,.52),(9.64,13.62*s,.38,1.1),
                (12.05,14.4*s,-3.09,1.13),(16.19,13.77*s,-6.36,.51)],FIBRE,9,3,.174)
        # Cross the torn muscle with staples sunk at both ends. The
        # bridge stays outside the tendon even where it swells.
        for j in range(3):
            x=10.68+j*1.88
            z=2.79-.18*j
            y=13.84+.36*j
            points=[(x+.29,(y-.47)*s,z+1.37,.16),(x+.14,(y+1.05)*s,z+1.48,.168),
                    (x-.17,(y+1.87)*s,z+.6,.18),(x-.33,(y+1.83)*s,z-.56,.177),
                    (x-.43,(y+1.31)*s,z-1.26,.173),(x-.47,(y-.78)*s,z-1.71,.159)]
            g.tube(points,BRASS,7,2,caps=False)

def receiver(g):
    g.bone='crown'
    screen(g)
    bite(g)
    temples(g)

def spinal(g):
    """A second bite in the host's spine. Five leads loop back into pierced skin."""
    g.bone='back'
    center=np.array([-18.33,0.,13.85])
    R=ry(-17.)
    def back(x,y,z):
        return center+R@np.array([x,y,z])
    # Scar tissue turns under into a dark red, ridged gullet.
    # Its outer edge is buried in the host. The long lead exits at one end.
    n=[26,19,14][g.level]
    a=np.arange(n)*2*pi/n
    waves=.21*np.sin(7*a)+.24*np.cos(5*a+.38)
    def ellipse(x,y,z,k):
        return np.array([back((x+k*w)*cos(t),(y+.64*k*w)*sin(t),z+w*k-.011*(x*cos(t))**2)
                         for w,t in zip(waves,a)])
    rim=[ellipse(*params) for params in [(11.44,6.75,-1.,.8),(11.63,6.56,1.52,1.),
            (10.45,6.16,2.97,.61),(9.87,4.62,3.43,.34),(9.11,3.96,3.19,.31),
            (8.63,3.32,2.58,.45),(7.43,2.54,2.12,.32),(6.1,1.92,1.91,.25)]]
    g.rings(rim[:5],FIBRE,caps=False)
    g.rings(rim[4:],GUM,caps=False)
    g.emit(np.vstack([rim[-1],back(0,0,1.82)]),[(n,i,(i+1)%n) for i in range(n)],
           texture(WIRE,np.vstack([np.c_[.5+.36*np.cos(a),.5+.36*np.sin(a)],[.5,.5]])))
    # Exposed loops of the bundle run lengthwise through the bite.
    for j in ((-1,0,1) if g.level<2 else (0,)):
        path=[(*back(x,1.44*j+.42*sin(x*.5+j),z-.011*x*x),.87 if j==0 else .62)
              for x,z in [(-9.,1.89),(-5.,2.68),(-1.,2.94),(3.,2.68),(6.5,3.26),(7.68,4.36)]]
        g.tube(path,WIRE,8,2,.026,Y,caps=False)
    rng=np.random.default_rng(218)
    for s in (-1,1):
        g.bone='bitel' if s>0 else 'biter'
        row=np.arange(-9,10,3)
        g.tube([(*back(x,s*(4.39-.036*x*x),3.1-.014*x*x),1.75-.009*x*x) for x in row],
               GUM,10,2,.18)
        for j,x in enumerate(row):
            y=s*(4.11-.031*x*x)
            h=3.74-.014*x*x
            p=back(x+.21*sin(j*1.2),y,h)
            tooth(g,p,back(x+.14,y-.52*s,h+1.93),back(x+rng.uniform(-.62,.79),y-1.53*s,h+rng.uniform(2.1,4.5)),
                  1.13,(j+s)%3==0,j)
        g.bone='back'
        patchcord(g,((-12.,s*10.,13.85),(-.14,s*.65,.87)),
                  ((-27.6,s*11.4,5.06),(-.29,s*.8,.67)),
                  [(-13.,s*15.,18.7),(-17.76,s*18.91,20.82+s*2.5),
                   (-24.13,s*19.8,18.1+s*2.1),(-28.76,s*16.31,12.55)],1.03)
        patchcord(g,((-26.43,s*7.1,8.57),(-.20,s*.66,.75)),
                  ((-34.83,s*4.7,1.2),(-.48,s*.38,1.)),
                  [(-28.6,s*9.63,13.03),(-33.9,s*10.38,12.55),(-36.31,s*7.16,7.01)],.64)
    patchcord(g,((-12.,.54,19.04),(.31,.01,.94)),
              ((-29.51,-2.5,7.68),(-.55,-.12,.82)),
              [(-11.37,1.,22.9),(-14.69,.39,26.07),(-22.3,-1.8,26.31),
               (-30.,-2.14,20.8),(-32.07,-2.8,14.2)],.81)
