"""Anatomy in bind space. Each limb has a ball joint and two long bones."""
import numpy as np
from math import sin, cos, pi
from geometry import *
from motion import lower,upper,rest
from face import skull
from brawler import chest,limbs
from form import badge
from fusion import thorax, insertions

def curve(g,path,r,tile,n=8,steps=2,rough=.045,**opts):
    r=np.broadcast_to(np.asarray(r,float),len(path))
    g.tube([(*v,w) for v,w in zip(path,r)],tile,n,steps,rough,**opts)

def legs(g):
    g.bone='keel'
    g.lump([-2.,0,-6],[20.,14.7,7.2],BLOOD,18,9,.09)
    for i in range(6):
        j=i%3
        s=1 if i>=3 else -1
        a,b,c=rest(i)
        g.bone='femur'+str(i)
        beyond=unit(c*[.8,1,0])
        g.lump(a,[5.55,5.6,5.45],MARROW,11,7)
        # Proximal muscle with an ivory tendon laid down one edge.
        delta=b-a
        D=unit(delta)
        side=unit(np.cross(D,Z))
        top=unit(np.cross(side,D))
        def u(t,o=0.,z=0.):return a+t*delta+side*o+top*z
        curve(g,[a,u(.19,0,.25),u(.42,0,1),u(.65,0,1.2),u(.89,0,.28),b],
              [4.1,5.08,4.66,3.38,2.91,2.74],STRIATION,12,2,.063,caps=False)
        curve(g,[u(.1),u(.28,-.35,4.9),u(.55,-.6,4.74),u(.77,-.25,3.29),b],
              [2.14,1.42,1.23,1.26,1.51],IVORY,8,2,caps=False)
        if g.level<2:
            curve(g,[a,u(.35,3.34,-2.51),u(.6,2.57,-1.74),b],[1.53,1.31,.91,.69],FASCIA,7,2,caps=False)
            curve(g,[a,u(.21,-1.,-3.89),u(.57,-.52,-3.13),b],[1.38,1.46,1.16,1.64],VEIN,6,caps=False)
        g.bone='shin'+str(i)
        d=c-b
        D=unit(d)
        side=unit(np.cross(D,beyond))
        rim=unit(np.cross(side,D))
        def v(t,o=0.,z=0.):return b+t*d+side*o+rim*z
        g.lump(b,[3.46,3.81,4.13],FASCIA,11,7,.103)
        # Ossified blade starts thick and splits into two cords at the ankle.
        curve(g,[b,v(.11,0,1),v(.26,0,2),v(.43,0,2.5),v(.69,.36,1.22),v(.9,.22,.67),c],
              [2.65,3.42,2.96,2.17,1.71,1.13,1.36],IVORY,10,2,.051,caps=False)
        curve(g,[b,v(.18,.3,.3),v(.37,.54,.3),v(.57,.45,.62),v(.74,.29,1.16),c],
              [3.24,3.58,2.88,1.87,1.4,1.09],MUSCLE,10,caps=False)
        if g.level<2:
            curve(g,[b,v(.19,-2.72,-.56),v(.4,-2.38,.34),v(.62,-1.17,.53),c],
                  [1.4,1.98,1.38,.98,.69],LIGAMENT,7,2,caps=False)
        # Sickles and dark dried tips.
        curve(g,[b,v(-.07,.33,1.5),v(-.17,.68,2.88),v(-.24,.48,2.31)],
              [2.4,1.83,.81,.105],IVORY,8,2)
        # A dark laminated shell grows out of the anterior knee,
        # narrowing to a displaced barb under the leg restraints.
        curve(g,[v(.16,0,1.1),v(.092,.24,4.),v(.002,.39,4.52),
                 v(-.093,.23,3.93),v(-.159,-.6,3.52)],
              [2.82,3.91,3.27,2.31,.19],CHITIN,10,2,.055,ref=side,flat=.53)
        if g.level==0:
            curve(g,[v(.26,.93,.31),v(.46,1.91,-.9),v(.63,1.37,.03),
                     v(.84,.92,.47),v(.97,.51,.42)],[1.6,.91,.51,.34,.63],VEIN,6,2,caps=False)
        # Field boot cuffs cut back to clear the heel spurs.
        R=facing(D,X)
        for f,r,w,tile in [(.27,4.77,5.26,LEATHER),(.2,4.81,.58,STEEL),(.341,4.89,.86,CLOTH)]:
            g.drum(v(f,0,1.31),r,w,tile,R,14)
        if j==2:
            N=unit(np.array([.82,s*.73,0.]))
            N=unit(N-(D@N)*D)
            M=np.stack([np.cross(-D,N),-D,N],axis=1)
            badge(g,v(.27,0,1.31)+N*4.86,2.25,M)
        g.bone='claw'+str(i)
        g.lump(c,[1.88,1.73,1.99],MARROW,8,5,.093)
        out=unit(beyond+.32*X)
        curve(g,[c,c+out*1.37-1.27*Z,c+out*2.01-2.79*Z,c+out*2.17-4.21*Z,c+out*2.17-5*Z],
              [1.47,1.59,1.23,.69,.319],LEATHER,8,1,0.)
        curve(g,[c,c-1.13*out-1.04*Z,c-out*2.05-2.83*Z,c-out*1.96-4.47*Z],[1.26,1.39,.98,.23],IVORY,7)
    trunk=Geometry(g.level)
    anatomy(trunk)
    maw(trunk)
    # The thicker third pair of hips starts within the sac, behind
    # the mouth. Keep the tail high enough to clear the arena floor.
    for bone,items in trunk.parts.items():
        for p,ns,uv,t in items:
            scale=np.array([1.19,1.31,1.14])
            g.parts[bone].append((p*scale,unit(ns/scale),uv,t))
    return list(g.batches('talon',list(lower('HUNT',0))))

def anatomy(g):
    rng=np.random.default_rng(65)
    g.bone='keel'
    g.lump([-5,0,1],[20.,12.,10.8],BLOOD,18,9,.085,ry(5))
    g.bone='sac'
    g.lump([-13,0,3],[14.,11.3,10.9],MUSCLE,17,8,.142,ry(-14))
    # Split the pelvis along the spine. An exposed chain of centra continues
    # out the back, with the dorsal process left standing on each joint.
    spine=[np.array([8.-4.3*i,.5*sin(i),10.+4.8*sin(i*.47)-max(0,i-6)**1.6*1.64]) for i in range(10)]
    curve(g,spine,[2.95,2.85,2.47,2.33,2.31,2.55,2.61,2.22,1.41,.39],VEIN,9,2)
    for j,p in enumerate(spine[5:-1],5):
        R=facing(spine[j+1]-spine[j-1],Y)
        g.spin(p,[(-1.95,2.66),(-1.57,2.96),(0,2.52),(1.46,2.9),(1.91,2.6)],IVORY,R,12)
        curve(g,[p,p+Z*2.8-X*.6,p+Z*(6+.55*sin(j))-X*2.8,p+Z*6.-X*4.2],
              [1.4,1.7,.64,.08],IVORY,8)
    for s in [-1,1]:
        g.bone='sac'
        g.lump([-7.,6.7*s,5.8],[13.8,6.7,8.45],GUM if s==1 else FASCIA,16,9,.141,ry(11))
        # Loop of intestine folded back on itself. Vary depth and thickness
        # at each bend, then weave dark vein and artery along the saddle.
        path=[(4.,7.,3.),(2.,10.8,4.),(-1.,12.2,7.9),(-6.,11.5,8.4),
              (-8.7,13.,4.5),(-6.,13.1,1.4),(-1.,12.6,.7),(-.4,12.4,-3.2),(-6.,13.,-4.4),
              (-14.,11.7,-2.3),(-20.,8.47,1.2),(-17.6,10.1,4.74),(-13.,12.1,4.81),(-12.,10.6,10.1),(-16.,7.,10.3),(-17.,2.,6.)]
        path=np.array(path)*[1,s,1]
        curve(g,path,[1.68+sin(i*1.06+s)*.35 for i in range(len(path))],INTESTINE,9,2,.085)
        for n in range(1):
            path=[]
            for i in range(10):
                a=1.16+i*.28
                path.append([-8.+12.*cos(a),s*(8.+(4.34-n*.65)*sin(a)),5.53+2.53*n+2.3*sin(i*1.5+.48)])
            curve(g,path,[1,1.3,.51,.45,.7,.84,.56,.67,.7,.9],VEIN if n else BLOOD,7,2)
        # Ribs flaring backwards from the spine like the prongs of a trap.
        g.bone='keel'
        for i,x in enumerate([-12.2,-16.8,-20.2],2):
            z=11.9+sin(.73*i)*2.3
            bend=(i-2)*.39
            path=np.array([(x,0,z-1.5),(x+.5,3.4,z+1),(x+.2,7.6,z+1.45),
                           (x-.73,11.8,z+.34),(x-1.43,14.7,z-2.4),
                           (x-1.74,16.1+bend,z-5.35),(x-1.61,17.97+bend,z-5.15)])
            path[:,1]*=s
            path[-1,2]+=rng.uniform(-2.,1.)
            curve(g,path,[1.64,1.71,1.36,1.3,.92,.62,.123],IVORY,8,2,.065,flat=.73)
            if g.level==0:
                curve(g,[path[1]-Z,path[2]-Z*1.24,path[3]-Z*1.26,path[4]-.79*Z],
                      [.84,.45,.27,.22],BLOOD,6)
        # A blunt, pulsing mass and tendons at the open end of the trunk.
        p=np.array([-22.,s*5.,1.])
        g.lump(p,[6.7,6.6,7.4],GUM,14,9,.175)
        for i in range(3-g.level):
            off=(i-1.5)*2.25
            path=np.array([[-23.,5.,4.],[-27.,5.+off,1.],[-27.36,7.+off,-4.],[-29.,6.+off,-6.],[-26.8,4.+off,-6.],[-21.,3.,-3.5]])
            path[:,1]*=s
            path[:,2]+=i*1.84
            curve(g,path,[1.09,1.36,1.17,.89,1.,1.2],INTESTINE if i%2==1 else MUSCLE,8,3)
def maw(g):
    # The rifleman's old pelvis and legs have opened into a vertical mouth.
    g.bone='keel'
    g.lump([10.,0,.51],[8.68,11.21,11.49],MUSCLE,17,9,.073)
    g.lump([16.,0,-.21],[4.18,9.1,9.96],THROAT,18,10,.038)
    rng=np.random.default_rng(991)
    for s in (-1,1):
        g.bone='jaw'+str(s)
        g.lump([13.6,7.52*s,-.91],[6.55,4.87,8.84],GUM,16,8,.1)
        def at(z,x=0.,y=0.):
            f=np.sqrt(max(.04,1-(z/11.1)**2))
            return np.array([16.9+4.1*f+x,s*(1.48+4.43*f+y),z])
        zs=np.linspace(-10.,9.4,12)
        curve(g,[at(z,-.95,.68) for z in zs],2.22,GUM,10,2,.094)
        for j,z in enumerate(zs):
            anchor=at(z,-.14,.35)
            # Alternating chips, hook lengths and root pigment break up
            # the row without interfering with the closing tongue.
            length=rng.uniform(2.34,4.03)
            chip=.71 if j==(6+s*2) else 1.
            stagger=.39*sin(2.3*j+s)
            curve(g,[anchor,at(z,1.37),at(z*.94+stagger*.52,1.92,-.77*length*chip),at(z*.87+stagger,1.24,-length*chip)],
                  [1.04,.92,.64,.134 if chip==1 else .46],IVORY,8,2,.051,phase=j*1.41+s)
            wall=g.parts[g.bone][-3][2]
            x=(wall[:,0]-5/6)*6
            y=wall[:,1]*6
            u=.5+.15*sin(j*1.46+s)+(x-.5)*(.58+.08*cos(j))
            v=.5+.11*cos(j*2.03-s)+(y-.5)*.76
            wall[:,:]=np.c_[5+u,v]/6
        for j in range(3):
            p=at(-8.1+1.4*j,.75,.31)
            curve(g,[p,p+.2*X-2.42*Z,p-Z*(3.41+1.4*j)],[.47,.19,.16],BLOOD,6)
        for j in range(3):
            a=at(-4.9+3.55*j,-1.,2.13)
            curve(g,[a,a-3.22*X+3.6*s*Y,a-6.84*X+3.25*s*Y,a-11.3*X+1.23*s*Y],
                  [.75,1.1,.73,.63],FASCIA,7)
        # Pairs of luminous compound eyes set flush with the torn skin.
        for x,y,z,r in [(18.1,7.2,6.5,1.84),(16.3,9.38,5.12,1.23)]:
            p=np.array([x,s*y,z])
            N=rz(s*37)@X
            g.lump(p,[1.2*r,1.13*r,r],THROAT,10,6,.053)
            g.lump(p+N*.34*r,[r*.83]*3,GOLD,11,7,.014)
            g.lump(p+N*.9*r,[r*.52]*3,BLACK,10,6,.014)
            g.lump(p+N*1.31*r+.22*r*Z,[r*.125]*3,HOT,7,4,0.)
    g.bone='keel'
    curve(g,[[17.,0.,-3.],[22.,0.,-2.],[25.,1.,-4.],[28.,1.,-7.],[32.,-1.,-7.],[34.,-2.,-4.7]],
          [2.1,1.68,1.31,.95,.71,.22],MUSCLE,10,3,.047,ref=Y,flat=.81)

def cannon(g,s,k):
    g.bone=k+'mount'
    R=rx(-s*90)
    g.lump([-.5,0.,.4],[5.91,5.95,5.9],MUSCLE,12,8,.077)
    g.drum([-2.13,0.,.05],4.81,12.12,GUN,R,18)
    g.drum([-2.13,s*6.27,.05],3.83,1.1,STEEL,R,18)
    g.drum([-2.13,s*6.95,.05],2.92,.51,BLACK,R,18)
    badge(g,[-2.13,s*7.32,.05],2.45,R)
    g.spin([0,0,0],[(.12,5.1),(1.56,6.8),(6.91,6.92),(8.11,6.02),(8.44,5.71)],CLOTH,FWD,22)
    for x,r,wide,tile in [(1.83,7.02,1.15,GUN),(6.85,7.13,1.62,GUN),(7.14,7.25,.33,STEEL),(8.27,6.11,.55,BLACK)]:
        g.drum([x,0,0],r,wide,tile,FWD,20)
    # The contractile sheath locks under the front steel band.
    for j in (-1,1):
        for h in (0,1):
            N=rx((43+59*h)*j)@Y
            curve(g,[-4*X+3.1*N,-1.1*X+5.6*N,1.16*X+6.96*N,
                     4.79*X+6.98*N,6.71*X+6.47*N],
                  [1.23,1.66,1.29,.92,.36],STRIATION if h else GUM,8,2,.067,caps=False)
    # Clawed cuffs grow inward against the recoil buffers.
    for a in range(0,360,60):
        N=rx(a)@Y
        curve(g,[1.1*X+6.28*N,3.48*X+7.55*N,5.74*X+7.36*N,7.9*X+7.12*N],
              [1.24,1.05,.64,.14],IVORY,7,2)
    for j in (-1,1):
        curve(g,[[-4.61,3.62*j,1.],[-6.64,5.51*j,-2.81],[-2.6,6.31*j,-5.68],
                 [3.32,4.71*j,-5.53],[5.8,5.52*j,-2.44]],.89,VEIN if s*j<0 else LEATHER,8,3)
    g.bone=k+'drum'
    g.drum([14.3,0.,0.],1.23,14.54,IRON,FWD,14)
    g.drum([9.04,0,0],5.48,4.36,STEEL,FWD,21)
    for j in range(6):
        N=rx(j*60)@Y
        p=N*3.86
        g.spin(p+16.9*X,[(-8.415,1.48),(8.415,1.48)],GUN,FWD,12,False)
        g.spin(p+24.65*X,[(-.865,1.63),(.865,1.63)],STEEL,FWD,12,"front")
        g.spin(p+25.57*X,[(-.12,1.24),(.12,1.24)],BLACK,FWD,12,"front")
        g.spin(p+25.73*X,[(-.08,.43),(.08,.43)],HOT,FWD,10,"front")
    for x in [13.14,21.96]:
        g.trim([x,0,0],5.96,1.14,1.78,STEEL if x<15 else GUN,FWD,22)
    g.drum([23.,0,0],1.91,3.13,BRASS,FWD,12)
    g.drum([24.71,0,0],1.21,.47,GUN,FWD,6)

def model(level):
    from motion import SIZE
    g=Geometry(level)
    chest(g)
    for s,k in [(-1,'r'),(1,'l')]:
        limbs(g,s,k)
        g.bone=k+'arm'
        if s<0:
            curve(g,[[1.,-1.,-8.],[1.31,-3.21,-5.72],[1.54,-2.56,-2.24],[.64,-2.3,1.87]],
                  [.4,.72,.6,.27],FASCIA,8,3)
            for j in range(3):
                z=-1.8+1.64*j
                curve(g,[[1.5,-1.61,z],[1.,-3.26,z+.51],[-1.,-3.64,z+.51],[-1.76,-4.4,z+1.86]],
                      [.74,.62,.51,.08],IVORY,8,2)
        else:
            g.spin([0.,0.,-4.42],[(-1.02,2.68),(-.95,3.2),(-.83,3.53),(.82,3.51),
                   (.95,3.21),(1.01,2.65)],LEATHER,I,24,False)
    thorax(g)
    insertions(g)
    for items in g.parts.values():
        for p,ns,st,t in items:p*=SIZE
    for s,k in [(-1,'r'),(1,'l')]:
        cannon(g,s,k)
    head=skull(Geometry(level))
    for key,v,t in head:v[:,:3]*=SIZE*1.12
    return dict(lower=legs(Geometry(level)),upper=list(g.batches('arsenal',list(upper('HUNT',0)))),head=head)
