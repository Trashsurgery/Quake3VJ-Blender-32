"""Woody tethers, three retrofitted logging claws and the live spruce crown."""
from math import sin,cos,pi
import numpy as np
from geometry import *
from motion import rest,ANGLES,METAL,lower

def axis(d):
    return facing(d,Y if abs(unit(d)[1])<.94 else X)

def strand(g,points,rad,tile,n=7,steps=2,bind=None,rough=.09,caps=True):
    g.tube([(*p,r) for p,r in zip(points,np.broadcast_to(rad,len(points)))],tile,n,steps,rough,bind=bind,caps=caps)

def collar(g,a,b,r,tile):
    g.strut(a,b,r,tile,10)

def claw(g,i):
    a,b,c=rest(i)
    R=rz(ANGLES[i])
    e,h=R[:,0],R[:,1]
    g.bone=f'iron{i}_0'
    d=unit(b-a)
    g.strut(a,b,2.14,IRON,9,False)
    g.drum(a+4.1*d,3.44,2.26,IRON,axis(d),11,cap=(False,True))
    g.trim(a+5.58*d,3.42,.45,.73,BRASS,axis(d),12)
    g.strut(a+3.86*d,b-d*1.7,2.76,PAINT,10,(False,True))
    strand(g,[a-h*2,a-h*4+Z*3.5,b-h*4.3+Z*4,b+2*Z],[.72,.47,.5,.68],CABLE,7,3,caps=False)
    g.bone=f'iron{i}_1'
    v=unit(c-b)
    g.drum(b,3.16,6.31,IRON,axis(h),14)
    for s in (1,-1):
        g.drum(b+h*s*3.25,2.58,.82,PAINT,axis(s*h),12,cap=(False,True))
        g.stud(b+h*s*3.61,1.32,.66,STEEL,axis(s*h),6)
        if not g.level:g.stud(b+h*s*4.25,.53,.11,IRON,axis(s*h),6)
    g.strut(b,b+v*8.43,2.17,IRON,10,(False,True))
    g.strut(b+v*2.68,b+v*7.52,2.25,PAINT,10,(False,True))
    for k in [2.7,7.82,8.81]:
        g.strut(b+v*k,b+v*(k+.52),2.48,STEEL if k!=7.82 else CABLE,9)
    strand(g,[b+h*2,b+h*3.14+v*4,b+h*2.9+v*8,b+v*10],[.48,.42,.38,.32],CABLE,7,2,caps=False)
    g.bone=f'iron{i}_2'
    g.drum(c-v*7.1,1.3,14.2,STEEL,axis(v),12,cap=False)
    g.strut(c+v*.2,c-v*2.5,1.89,BRASS,9,(False,True))
    g.bone=f'iron{i}_3'
    g.drum(c,2.3,5.4,IRON,axis(h),13)
    # Twin forged tines pivot on the wrist pin. The wear shoes touch the
    # ground when closed. The gaps under the heels stay open.
    g.box(c+e*.52,[4.63,5.22,2.71],PAINT,R,.38)
    for s in (-1,1):
        g.stud(c+h*s*2.61,1.51,.73,STEEL,axis(h*s),8)
        if g.level<2:g.stud(c+h*s*3.31,.76,.23,IRON,axis(h*s),6)
        g.bone=f'talon{i}_{s}'
        base=c+h*s*1.58
        g.hull(base,[(-4.2,.83,.35,6.32,-s*.39),(-3.62,1.72,.72,5.56,-s*.28),
            (-2.76,2.18,.85,4.28,-s*.15),(-.82,2.83,.89,2.86,0),
            (1.24,1.91,.84,1.35,0)],STEEL,.3,R)
        if g.level==2:continue
        g.hull(base,[(-3.01,1.03,.93,3.94,-s*.12),(-1.65,1.93,.99,2.68,0),
            (.65,1.11,1.,1.8,0)],IRON,.26,R)
        if g.level<2:
            g.stud(c+e*2.44+h*s*2.49-Z*1.27,.49,.24,BRASS,axis(s*h),7)
    g.bone=f'iron{i}_3'
def roots(g):
    names=list(lower('CREEP',0))
    g.bone='stump'
    g.tube([(0,0,-19.,6.),(-.5,.2,-16.,10.38),(-.4,0,-10.,12.8),(0,0,-5,10.43),(0,0,2.,8.)],BARK,23,2,.17,caps=(True,False))
    # Splayed buttress folds break up the underside and blend the root ball.
    for i in range(8):
        A=rz(ANGLES[i])
        if g.level and i in METAL:continue
        ridge=np.array([[1.,0,-17.9],[5.,-.53,-18.3],[9.,.44,-16.3],[12.,1.,-12.2],[11.,1.81,-7.4]])@A.T
        strand(g,ridge,[1.46,1.74,2.38,2.13,.87],TEAR if i==7 else BARK,7,1,rough=.15,caps=False)
    for i in range(8):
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
        strand(g,p,[5.6,5.13,3.95,2.94,1.67,.88,.215],TEAR if i==7 else BARK,12,4,bind,.18,caps=(False,True))
        # Corkscrew ridges and split tips follow the same deforming spine.
        k=(-1)**i
        for s in (1,-1):
            if g.level==2 and s<0:continue
            w=p+h*s*np.array([2.,3.65,2.86,2.22,1.28,1.55,3.11])[:,None]
            w+=np.array([1.6,2.75,2.9,.9,0,.2,.06])[:,None]*Z
            w[-1]-=e*(1.28+s*.7)
            w[5:]+=h*s*np.array([.51,1.94])[:,None]+Z*np.array([.29,.69])[:,None]
            strand(g,w,[1.83,1.72,.97,.89,.52,.33,.14],GUM if i==7 and s>0 else BARK,7,2,bind,.17,caps=(False,True))
        t=p[2:6].copy()
        t+=np.array([.5,3.67,5.32,8.55])[:,None]*h*k
        t[1:,2]=[-14.78,-20.4,-23.61]
        t[-1]-=e*2
        strand(g,t,[2.09,1.47,.69,.195],BARK,8,2,lambda u:bind((2+3*u)/6),.21)
        if not g.level or g.level==1 and i in (5,7):
            # Short gnarled lateral fork, following the curling tip.
            q=p[3:].copy()+h*k*np.array([.53,2.31,3.88,5.29])[:,None]
            q+=e*np.array([-.17,-.82,-.23,1.84])[:,None]
            q[:,2]=[-16.26,-20.87,-22.61,-23.69]
            strand(g,q,[1.27,1.13,.65,.19],TEAR if i==7 else BARK,7,2,
                   lambda u:bind((3+3*u)/6),.17,caps=(False,True))
        if i in (2,5,7):
            # Lead leaves the trunk and terminates in a gland over the
            # second knuckle. Both ends follow their respective joints.
            w=np.array([p[0]+Z*3,p[1]+Z*10.3,p[2]+Z*10.74-h*2,p[2]+Z*5.11])
            strand(g,w,[.78,.68,.58,.55],CABLE,8,3,lambda u:bind(u*2/6),.018,caps=False)
            g.bone=f'root{i}_2'
            g.drum(p[2]+Z*3.56,1.32,2.78,IRON,I,9,cap=(False,True))
            g.stud(p[2]+Z*4.82,1.21,.72,BRASS,I,7)
            if not g.level:g.trim(p[2]+Z*4.76,1.45,.17,.55,PAINT,I,9)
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
    # Fan upwards only on the tips that hang over the glass.
    forward=p@np.array([.788,-.616,0])
    lateral=p@np.array([.616,.788,0])
    lift=np.clip((forward-6.)/4.,0,1)*np.clip((15.-abs(lateral))/5.,0,1)
    p[:,2]+=np.maximum(0,4.55-p[:,2])*lift
    n=unit(np.array([up-.091*v*unit(across)+.20*Z for u in range(3) for v in [-1.,0.,1.]]))
    st=texture(tile,np.array([[u,v] for u in (0,.47,1.) for v in (0.,.5,1.)]))
    t=np.array([(k,k+3,k+4) for k in [0,1,3,4]]+[(k,k+4,k+1) for k in [0,1,3,4]])
    g.emit(p,t,st,n)
    g.emit(p,t[:,::-1],st,-n)

def crown(g):
    g.bone='canopy'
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
            if j<2 and cos(a)>.18:length*=.58
            # Lift the first whorl clear of the bite and droop the outer tips.
            clearance=max(0.,cos(a+.66))**2 if j<2 else 0.
            origin=spine(z+rng.uniform(-1.26,1.26))
            origin+=Z*clearance*3.45
            e=np.array([cos(a),sin(a),0.])
            h=np.cross(Z,e)
            s=rng.uniform(-1.,1.)
            twig=origin+length*(e*.58+h*.06+Z*(.027+.008*j))
            tip=origin+length*(e+h*s*.17+Z*(-.264+.048*j+s*.14+clearance*.21))
            if g.level==2 and k==3:continue
            strand(g,[origin,(origin+twig)*.5+Z*.99,twig,.22*origin+.78*tip],
                   [length*.055,length*.038,length*.026,.14],BARK,6,1,rough=.16,caps=(False,True))
            vec=tip-origin
            m=0
            for t,side,tilt in [(.15,1,-.37),(.18,-1,.67),(.39,1,.46),(.42,-1,-.43),(.54,0,.7),(.62,0,-.65)]:
                u=.15*s+.11*sin(j+k+t)
                span=length*(.765 if side else .69)
                direction=unit(vec/length+side*.59*h+(u+(.12 if side==0 else -.24))*Z)
                spread=unit(np.cross(Z,direction)+tilt*Z)
                if m<[6,4,3][g.level] or (m==5 and g.level>0):
                    needles(g,origin+vec*t,direction*span,spread*span*(.43+.049*cos(k*3+m)),TIP if (k+m+j)%3==0 else SPRIG)
                m+=1
    for j in range(7):
        r=rz(51.42*j)
        needles(g,spine(42.),Z*(10.+1.03*sin(j))+r@X*4.2,r@Y*3.1,TIP)
        needles(g,spine(38.),Z*6.5+r@X*9.,r@Y*4.8,SPRIG)
    return list(g.batches('pine',['canopy']))
