"""Rendsaw, a spruce wrapped around the remains of a portable sawmill."""
from math import pi,cos,sin
import numpy as np
from geometry import *
from roots import roots,crown,axis,strand
from saw import saw
from motion import upper

def splinter(g,a,b,size,tile,rng):
    d=b-a
    n=axis(d)[:,0]
    strand(g,[a,a+.51*d+n*size*.32,b],[size,size*.69,rng.uniform(.12,.48)*size+.031],tile,6,1,rough=.13,caps=(False,True))

def monitor(g):
    # Fixed glass and a pair of animated, blended jaw bones.
    rng=np.random.default_rng(48)
    r=rz(-38)@ry(-3)@FWD
    u,v,n=r.T
    origin=Z*20.53+n*9.68
    def pos(a,b,d):return origin+r@[a,b,d]
    g.box(pos(0,0,-1.15),[13.32,9.33,5.02],IRON,r,.32)
    g.box(pos(0,0,1.25),[12.48,8.58,.83],BRASS,r,.31)
    g.box(pos(0,0,1.67),[11.92,8.15,.37],CABLE,r,.29)
    pts,st=[],[]
    nx,ny=[(14,10),(12,8),(8,6)][g.level]
    for y in np.linspace(-1,1,ny+1):
        for x in np.linspace(-1,1,nx+1):
            pts.append(pos(5.58*x*(1.-.104*y**6),3.61*y*(1.-.15*x**6),2.86-.48*(x*x+y*y)))
            st.append((.5+.5*x,.5-.5*y))
    tr=[tri for j in range(ny) for i in range((nx+1)*j,(nx+1)*j+nx)
        for tri in [(i,i+1,i+nx+2),(i,i+nx+2,i+nx+1)]]
    g.emit(pts,tr,texture(CRT,st))
    names=list(upper('CREEP',0))
    links=[names.index(s) for s in ('brow','jaw')]
    # Equally spaced horizontal and vertical spans with curved corners.
    side=[12,10,8][g.level]
    h=np.linspace(-1.,1.,side,endpoint=False)
    x=np.r_[h,h*0+1,-h,h*0-1]
    y=np.r_[h*0-1,h,h*0+1,-h]
    a=np.arctan2(y,x)
    X1=x*(1-.104*y**6)
    Y1=y*(1-.15*x**6)
    def rim(rows,tile,motion=False):
        bands=[]
        weights=[]
        for w,l,depth,rough in rows:
            d=rough*(.28*np.cos(9*a)+.107*np.sin(17*a)-.14*np.sin(5*a))
            bands.append([pos((w+e)*xx,(l+e)*yy,depth-.31*(xx**2+yy**2-1)+e*.7)
                          for xx,yy,e in zip(X1,Y1,d)])
            weights.append([[*links,0,0,(1+b)*.5,(1-b)*.5,0,0] for b in y])
        g.rings(bands,tile,caps=False,weights=np.asarray(weights) if motion else None)
    rim([(5.98,4.06,1.44,0),(5.78,3.81,2.48,0),(5.40,3.48,2.46,0),(5.28,3.32,1.82,0)],BRASS)
    rim([(7.49,5.,-.91,.64),(8.06,5.74,.81,.9),(7.62,5.48,2.29,.85),
         (6.71,4.77,2.97,.51),(5.86,4.01,2.93,.4),(5.48,3.74,2.24,.12),(5.45,3.71,1.42,0)],GUM,True)
    # Flattened enamel crowns with crooked necks and chipped tips.
    def fang(x,y,dx,dy,L,w,j,broken=False):
        g.bone='brow' if y>=0 else 'jaw'
        along=u*dx+v*dy
        tangent=np.cross(n,along)
        root=pos(x,y,2.61)
        tilt=rng.uniform(-.35,.36)
        if g.level!=2 or L>1.9:
            strand(g,[root-.34*along-1.02*n,root-.13*along+.035*n,root+.32*along+.39*n],
                   [w*1.39,w*1.27,w*1.01],GUM,9,1,rough=.08,caps=False)
        curve=[]
        for t,radius,bend,lift in [(0.,.78,0.,0.),(.20,1.,.13,.61),(.48,.78,.21,.89),
                      (.79,.43,.14,.87),(1.,.11,0,.68)]:
            if g.level and t==.79:continue
            if g.level==2 and t==.48:continue
            if t==1:radius=.48 if broken else .09
            loc=root+along*(L*t)+tangent*(tilt*t+(-1)**j*w*bend)+n*lift
            curve.append((*loc,max(.075,radius*w)))
        g.tube(curve,IVORY,8,1,.071,ref=tangent,phase=j*.74,flat=.77,caps=(False,True))
    for s in [-1,1]:
        for j,x0 in enumerate([-4.31,-2.83,-1.24,.32,2.25,4.03]):
            if s==-1 and j==3:continue
            L=([1.62,2.51,1.54,1.19,2.26,1.66] if s==1 else [2.11,1.48,1.74,0,1.38,2.16])[j]
            fang(x0+rng.uniform(-.09,.09),s*(4.28-.2*(abs(x0)/4)**3+rng.uniform(-.08,.11)),
                 -.041*x0,-s,L,rng.uniform(.57,.79),j,j==3 or s<0 and j==1)
        for j,b in enumerate([-2.78,-1.44,-.11,1.33,2.71]):
            length=[1.09,1.53,2.04,1.76,1.22][j]+rng.uniform(-.2,.2)
            fang(s*(6.12-.04*b*b),b,-s,-.16*b,length,rng.uniform(.52,.67),j,s<0 and j==3)
        if g.level!=2:
            for j,z in enumerate([-.93,1.06]):
                g.bone='jaw' if z<0 else 'brow'
                strand(g,[pos(s*7.51,z,.53),pos(s*8.22,z,1.83),pos(s*7.63,z+.19,2.9),
                          pos(s*6.86,z+.2,3.21),pos(s*6.53,z+.26,2.46)],.137,STEEL,6,2,rough=0,caps=False)
    g.bone='wood'

def trunk(g):
    g.bone='wood'
    rng=np.random.default_rng(8163)
    def pos(a,z,d=0):
        return np.array([-.075*z+(.2 if z<9 else 0),.4*sin(.21*z),z])+np.array([cos(a),sin(a),0])*(10.12-.093*z+d)
    n=[44,30,22][g.level]
    a=np.arange(n)*(2*pi/n)
    rings=[]
    for z in [-11.,-5.,.1,5.,11.,16.,22.,26.,31.,36.]:
        p=[pos(t,z,1.21*sin(6*t+z*.135)+.51*sin(13*t+z*.07)+.54*sin(4*t-z*.26)) for t in a]
        rings.append(p)
    g.rings(rings,BARK,caps=False)
    # Individual plates of torn cambium. Each fork has a different height
    # and turns slightly as it grows round the bole.
    for j in range(17):
        a=2*pi*j/17
        top=rng.uniform(21.,37.)
        line=[pos(a+sin(k*.97+j)*.119,z,rng.uniform(-.64,.68)) for k,z in enumerate(np.linspace(-11.,top,7))]
        w=rng.uniform(1.2,2.)
        scar=(j>=12 or j<=2) and j%3
        if g.level==2 and j in (1,3,6,10,14):continue
        strand(g,line,[w*1.55,w*1.26,w,w*1.32,w*.81,w*.68,w*.21],TEAR if scar else BARK,8,2,rough=.25,caps=(False,True))
    for j,(a,z) in enumerate([(2.54,5.),(1.47,18.),(-2.23,16.),(-1.57,27.)]):
        d=np.array([cos(a),sin(a),.69])
        p=pos(a,z,-2.8)
        q=p+d*(9.18 if j!=2 else 6.8)
        strand(g,[p,p+d*4.3,q],[3.9,2.8,1.84],TEAR if j==2 else BARK,10,2,rough=.22)
        g.drum(q+unit(d)*.12,1.81,.28,CUT,axis(d),10,cap=(False,True))
        splinter(g,q+d*.1-Z,q+d*2.16,.48,IVORY,rng)
    # Living tissue closes round the crankcase at the front of the trunk.
    for s in (-1,1):
        y=-3.1+s*6.14
        strand(g,[[5.,y,-5.4],[10.,y,-1.4],[9.6,y,5.2],[8.,y*.89,11.1],[6.,y*.81,16.7]],
               [2.6,2.5,2.12,2.6,1.33],GUM,11,3,rough=.23,caps=False)
        for i in range(5):
            q=np.array([9.8,y+.01,1.4+2.51*i])
            splinter(g,q,q+[3.46,s*-.57,1.04],rng.uniform(.73,1.33),IVORY,rng)
    for j in range(4):
        b=np.array([10.8,-8.+3.05*j,-.71])
        splinter(g,b,b+[1.04,0.,2.6],.88,IVORY,rng)
    # Rusted staples, torn mouths, leads disappearing back into the bark.
    bones=list(upper('CREEP',0))
    for j,(a,b,z,h,reach) in enumerate([(-1.4,-1.88,9.,23.,11.),(-1.31,-.93,-3.,13.,8.4),
              (.57,1.29,23.,4.1,11.),(2.65,-2.67,19.,-2.,8.),
              (1.72,2.73,-2.,14.,10.),(-2.52,-2.15,2.,22.,9.),(.93,.5,8.,-4.,7.)]):
        if g.level==2 and j in (4,5):continue
        path=[pos(a,z,.21),pos(a,z,3.82),pos(a-.17,z+(h-z)*.33,reach),
              pos(b+.21,z+(h-z)*.77,reach*.91),pos(b,h,3.45),pos(b,h,0.)]
        key=bones.index('leads')
        def slack(t):
            f=sin(pi*t)**2
            return [bones.index('wood'),key,0,0,1-f,f,0,0]
        strand(g,path,.63 if j%3 else .86,CABLE if j!=5 else GUM,8,4,slack,.019,caps=False)
        for phi,dr in [(a,z),(b,h)]:
            u=rz(phi*180/pi)@X
            g.drum(pos(phi,dr,1.68),1.38,2.64,BRASS,axis(u),8,cap=False)
            g.drum(pos(phi,dr,2.92),1.23,.66,IRON,axis(u),9,cap=(False,True))
            if not g.level:g.trim(pos(phi,dr,3.64),.97,.23,.44,PAINT,axis(u),9)
    for a,z in [(-1.87,7.5),(2.84,10.),(1.22,2.)]:
        R=rz(a*180/pi)
        u,h=R[:,0],R[:,1]
        p=pos(a,z,.44)
        g.lump(p,[1.23,2.9,6.7],GUM,12,7,.16,R)
        g.lump(p+u*1.21,[.6,1.57,5.3],CABLE,9,6,.1,R)
        for k in range(7):
            if g.level==2 and k in (1,4):continue
            s=(-1)**k
            q=p+Z*(k*1.31-3.93)+h*1.83*s+u*1.02
            splinter(g,q,q+u*.99-s*h*rng.uniform(1.5,2.6)+Z*.4,.79,IVORY,rng)
        for k in range(3):
            q=p+u*1.27-Z*(4.6-abs(k-1))+h*(k-1)
            strand(g,[q,q-Z*(1.51+k),q-Z*(3.8+k*1.42)],[.46,.12,.17],BLOOD,5,1,caps=(False,True))
    # A drip on each corner of the split and a run of staples driven
    # through bark and muscle around the clutch.
    for j in range(6):
        x,y,z=9.8+.54*sin(j),-11.23,1.36+1.87*j
        if j in (1,4):z-=.25
        strand(g,[[x-2.39,y+1.35,z],[x-1.83,y-.27,z-.26],[x+.14,y-.37,z+.05],
                  [x+.72,y+.83,z+.29]],.183,STEEL,6,2,rough=.01,caps=False)
        if j%2==0:
            strand(g,[[x,y,z+1],[x-.64,y-.27,z-1.06],[x-.61,y-.47,z-2.65]],
                   [.45,.23,.13],BLOOD,5,1,caps=(False,True))
    for a,z in [(-1.69,10.),(-2.26,6.),(.36,9.4)]:
        line=[pos(a,z,1.),pos(a+.03,z-2.66,1.81),pos(a-.06,z-4.,1.79),pos(a-.09,z-9.,1.65)]
        strand(g,line,[.65,.63,.34,.15],BLOOD,6,2,caps=(False,True))
    monitor(g)
    saw(g)
    return list(g.batches('graft',list(upper('CREEP',0))))

def model(level):
    return dict(lower=roots(Geometry(level)),upper=trunk(Geometry(level)),head=crown(Geometry(level)))
