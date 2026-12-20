"""Woody tethers, two forward logging boots and the live spruce crown."""
from math import sin,cos,pi
import numpy as np
from geometry import *
from motion import rest,ANGLES,METAL,lower

def axis(d):
    return facing(d,Y if abs(unit(d)[1])<.94 else X)

def strand(g,points,rad,tile,n=7,steps=2,bind=None,rough=.09):
    g.tube([(*p,r) for p,r in zip(points,np.broadcast_to(rad,len(points)))],tile,n,steps,rough,bind=bind)

def collar(g,a,b,r,tile):
    g.strut(a,b,r,tile,10)

def claw(g,i):
    a,b,c=rest(i)
    R=rz((-1)**i*11)
    e,h=R[:,0],R[:,1]
    g.bone=f'iron{i}_0'
    d=unit(b-a)
    g.strut(a,b,2.14,IRON,10)
    g.strut(a+1.1*d,b-d*1.7,2.76,PAINT,10)
    g.strut(a+d*3,a+d*3.88,2.83,STEEL,10)
    strand(g,[a-h*2,a-h*4+Z*3.5,b-h*4.3+Z*4,b+2*Z],[.72,.47,.5,.68],CABLE,8,3)
    g.bone=f'iron{i}_1'
    v=unit(c-b)
    g.drum(b,3.16,6.31,IRON,axis(h),14)
    for s in (1,-1):
        g.drum(b+h*s*3.25,2.58,.82,PAINT,axis(h),12)
        g.drum(b+h*s*3.94,1.29,.65,STEEL,axis(h),6)
        if not g.level:g.drum(b+h*s*4.3,.53,.19,IRON,axis(h),6)
    g.strut(b,b+v*6.8,2.17,IRON,10)
    g.strut(b+v*2.68,b+v*5.77,2.25,PAINT,10)
    for k in [2.7,5.81,6.63]:
        g.strut(b+v*k,b+v*(k+.52),2.48,STEEL if k!=5.81 else CABLE,9)
    strand(g,[b+h*2,b+h*3.14+v*4,b+h*2.9+v*8,b+v*10],[.48,.42,.38,.32],CABLE,7,2)
    g.bone=f'iron{i}_2'
    g.strut(c,c-v*10.95,1.3,STEEL,12)
    g.strut(c+v*.2,c-v*2.18,1.89,BRASS,9)
    g.bone=f'iron{i}_3'
    g.drum(c,2.3,5.4,IRON,axis(h),13)
    for s in (-1,1):
        g.drum(c+h*s*2.72,1.34,.71,STEEL,axis(h),7)
    # Wide steel boots with a radiused top and ribbed sole. A pair
    # of sharpened wedges grip the earth under each step.
    g.box(c+e*1.34-Z*3.39,[11.7,7.91,1.62],CABLE,R,.33)
    g.hull(c,[(-2.85,5.94,3.87,1.21),(-.14,5.88,3.78,1.07),
        (1.91,3.55,3.64,-.4)],PAINT,.27,R)
    g.box(c+e*4.99-Z*1.74,[4.29,7.96,2.97],IRON,R,.33)
    for j in [-1,0,1]:
        g.box(c+e*7.19+h*j*2.34-Z*2.22,[1.91,1.62,2.37],STEEL,R@ry(-24),.32)
    if g.level<2:
        for j in range(3):
            g.box(c+e*(2.8+j*1.13)+Z*(1.68-j*.67),[.68,6.78,1.01],STEEL,R@ry(28))
        for s in (-1,1):
            g.box(c+h*s*3.81-Z*1.11+e*.46,[1.,6.5,2.63],ENAMEL,R@rz(s*90))
    # Spliced bark along the piston shroud.
    g.bone=f'iron{i}_0'
    strand(g,[a+Z*1.33,a-h*2+Z*3.,b-h*1.8+Z*2.,b+h+Z*1.75],
           [1.36,1.65,.98,.36],BARK,9,3,rough=.19)

def roots(g):
    names=list(lower('CREEP',0))
    g.bone='stump'
    g.tube([(-1.4,0.,-18.7,5.9),(-1.4,0.,-16.,9.3),(-1.4,0,-10.,11.8),(0,0,-5,10.43),(0,0,2.,8.)],BARK,27,2,.19)
    g.drum([0,0,-6.05],9.84,2.81,IRON,I,18)
    g.drum([0,0,-5.21],10.46,1.15,STEEL,I,18)
    g.box([9.17,0,-9.89],[3.15,9.91,4.95],IRON,b=.27)
    g.box([10.7,0,-9.89],[.59,8.74,4.26],BRASS,front=STAMP)
    for s in (-1,1):
        # Split the entering grain with a black lead and brass collars.
        strand(g,[[6.5,s*2.,-16.71],[8.32,s*4.6,-12.21],[9.12,s*5.3,-7.1],[7.42,s*3.25,-3.3]],
               [1.09,1.31,1.69,.74],BARK,9,3,rough=.21)
        strand(g,[[7.42,s*2.,-12.71],[9.17,s*3.95,-15.52],[7.67,s*6.61,-13.49],[6.22,s*6.43,-8.]],
               .43,CABLE,8,3,rough=.014)
        g.drum([9.54,s*4.,-12.48],.84,1.22,BRASS,I,8)
    for i in range(6):
        if i in METAL:
            claw(g,i)
            continue
        p=rest(i)
        R=rz(ANGLES[i])
        h,e=R[:,1],R[:,0]
        ids=[names.index(f'root{i}_{j}') for j in range(len(p))]
        def bind(u):
            x=u*(len(ids)-1)
            j=min(int(x),len(ids)-2)
            return [ids[j],ids[j+1],0,0,1-(x-j),x-j,0,0]
        g.bone='stump'
        strand(g,p,[5.6,4.92,3.14,2.78,1.67,.88,.215],TEAR if i==4 else BARK,13,4,bind,.154)
        # Corkscrew ridges and split tips follow the same deforming spine.
        k=(-1)**i
        for s in (1,-1):
            if g.level==2 and s<0:continue
            w=p+h*s*np.array([2.,3.65,2.86,2.22,1.28,1.55,3.11])[:,None]
            w+=np.array([1.6,2.75,2.9,.9,0,.2,.06])[:,None]*Z
            w[-1]-=e*(1.28+s*.7)
            strand(g,w,[1.83,1.72,.97,.89,.52,.33,.14],GUM if i==4 and s>0 else BARK,7,2,bind,.17)
        t=p[2:6].copy()
        t+=np.array([.5,4.15,6.88,11.1])[:,None]*h*k
        t[1:,2]=[-14.78,-20.4,-23.61]
        t[-1]-=e*2
        strand(g,t,[2.09,1.47,.69,.195],BARK,8,2,lambda u:bind((2+3*u)/6),.21)
        if i in (2,3,4):
            w=p[:5].copy()
            w+=np.array([1.4,8.6,8.6,4.6,.55])[:,None]*Z
            w[3]+=h*2
            strand(g,w,[.82,.7,.54,.42,.54],CABLE,8,3,lambda u:bind(u*4/6),.025)

            # Fit split ferrules around both hose entry points, on the same
            # flexing bones as the line. The old collar missed the cable by 4.83.
            for v,tip in [(0.,.064),(1.,.928)]:
                p0=w[0] if v==0 else w[-1]
                direction=(w[1]-w[0]) if v==0 else (w[-2]-w[-1])
                lo,hi=(1.15,2.9) if v==0 else (.79,1.68)
                point=p0+unit(direction)*lo
                end=p0+unit(direction)*hi
                strand(g,[point,end],[1.16,.98],BRASS,12,1,lambda u:bind((v*(1-u)+tip*u)*4/6),.01)
                strand(g,[.3*point+.7*end,end],[1.1,1.05],IRON,12,1,lambda u:bind((v*(1-u)+tip*u)*4/6),.01)
    # Distal contact patches share the translation of the tip. Ease the
    # thin underside onto the floor without hard-clipping a ring of faces.
    for points,ns,attrs,_ in g.parts['stump']:
        if attrs.shape[1]!=10:continue
        low=points[:,2]<-22.22
        if low.any():
            j=int(attrs[np.flatnonzero(low)[0],2])
            key=names[j].split('_')[0]+'_5'
            attrs[low,2:]=[names.index(key),0,0,0,1,0,0,0]
            d=points[low,2]+24.
            points[low,2]=-24.+.5*(d+np.sqrt(d*d+.042))
    return list(g.batches('roots',names))

def needles(g,origin,along,across,tile):
    # A slight fold along each midrib gives the two sides different light.
    up=unit(np.cross(along,across))
    p=[]
    for u in [0.,.47,1.]:
        for v in [-1.,0.,1.]:
            p.append(origin+along*u+across*v+up*(.105*abs(v)-.052)*np.linalg.norm(across)
                     +Z*(.38*sin(pi*u)))
    p=np.array(p)
    n=unit(np.array([up-.091*v*unit(across)+.20*Z for u in range(3) for v in [-1.,0.,1.]]))
    st=texture(tile,np.array([[u,v] for u in (0,.47,1.) for v in (0.,.5,1.)]))
    t=np.array([(k,k+3,k+4) for k in [0,1,3,4]]+[(k,k+4,k+1) for k in [0,1,3,4]])
    g.emit(p,t,st,n)
    g.emit(p,t[:,::-1],st,-n)

def crown(g):
    g.bone='canopy'
    start=len(g.parts['canopy'])
    def spine(z):return np.array([-.16*z-.87*sin(z*.19),.73*sin(z*.26),z])
    strand(g,[spine(z) for z in [-6,1,9,15,22,29,38,45,51]],
           [6.26,6.63,5.03,4.35,3.5,2.86,1.55,.7,.17],BARK,18,2,rough=.19)
    rng=np.random.default_rng(5921)
    for j in range(10):
        z=3.+j*4.86
        count=8 if j<5 else 7 if j<8 else 5
        for k in range(count):
            a=2*pi*k/count+j*2.377+rng.uniform(-.18,.18)
            length=(24.1-1.69*j-.049*j*j)*rng.uniform(.82,1.17)
            if j<3 and cos(a)>.18:length*=.52
            origin=spine(z+rng.uniform(-1.26,1.26))
            e=np.array([cos(a),sin(a),0.])
            h=np.cross(Z,e)
            s=rng.uniform(-1.,1.)
            twig=origin+length*(e*.58+h*.06+Z*(.027+.008*j))
            tip=origin+length*(e+h*s*.17+Z*(-.186+.044*j+s*.101))
            if g.level==2 and k==3:continue
            strand(g,[origin,(origin+twig)*.5+Z*.99,twig,.22*origin+.78*tip],
                   [length*.055,length*.038,length*.026,.14],BARK,6,1,rough=.16)
            vec=tip-origin
            m=0
            for t,side,tilt in [(.15,1,-.37),(.18,-1,.67),(.39,1,.46),(.42,-1,-.43),(.54,0,.7),(.62,0,-.65)]:
                u=.12*s+.08*sin(j+k+t)
                span=length*(.775 if side else .68)
                direction=unit(vec/length+side*.59*h+(u+(.12 if side==0 else -.24))*Z)
                spread=unit(np.cross(Z,direction)+tilt*Z)
                if m<[6,4,3][g.level] or (m==5 and g.level>0):
                    needles(g,origin+vec*t,direction*span,spread*span*.47,TIP if (k+m+j)%3==0 else SPRIG)
                m+=1
    for j in range(7):
        r=rz(51.42*j)
        needles(g,spine(42.),Z*(10.+1.03*sin(j))+r@X*4.2,r@Y*3.1,TIP)
        needles(g,spine(38.),Z*6.5+r@X*9.,r@Y*4.8,SPRIG)
    # The amplifier hides the base of the spruce. Its trunk grows away
    # from the lamp head, leaving an open wedge in front of the low branches.
    for pts,ns,_,_ in g.parts['canopy'][start:]:
        pts[:]=pts*.745+[-10.4,0.,5.1]
    return g
