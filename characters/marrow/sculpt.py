"""Anatomy in bind space. Each limb has a ball joint and two long bones."""
import numpy as np
from math import sin, cos, pi
from geometry import *
from motion import lower,upper,TAIL,rest
from mill import cabinet,mill

def curve(g,path,r,tile,n=8,steps=2,rough=.045,**opts):
    r=np.broadcast_to(np.asarray(r,float),len(path))
    g.tube([(*v,w) for v,w in zip(path,r)],tile,n,steps,rough,**opts)

def anatomy(g):
    rng=np.random.default_rng(65)
    g.bone='core'
    g.lump([-5,0,1],[20.,12.,10.8],BLOOD,24,13,.085,ry(5))
    g.lump([-13,0,3],[14.,11.3,10.9],MUSCLE,21,11,.142,ry(-14))
    # Split the pelvis along the spine. An exposed chain of centra continues
    # out the back, with the dorsal process left standing on each joint.
    spine=[np.array([8.-4.3*i,.5*sin(i),10.+4.8*sin(i*.47)-max(0,i-6)**1.6*1.64]) for i in range(10)]
    curve(g,spine,[2.95,2.85,2.47,2.33,2.31,2.55,2.61,2.22,1.41,.39],VEIN,9,2)
    for j,p in enumerate(spine[1:-1],1):
        R=facing(spine[j+1]-spine[j-1],Y)
        g.spin(p,[(-1.95,2.66),(-1.57,2.96),(0,2.52),(1.46,2.9),(1.91,2.6)],IVORY,R,12)
        if j==1:continue
        curve(g,[p,p+Z*2.8-X*.6,p+Z*(6+.55*sin(j))-X*2.8,p+Z*6.-X*4.2],
              [1.4,1.7,.64,.08],IVORY,8)
    for s in [-1,1]:
        g.bone='lung'+str(s)
        g.lump([-7.,6.7*s,5.8],[13.8,6.7,8.45],GUM if s==1 else FASCIA,22,12,.141,ry(11))
        # Loop of intestine folded back on itself. Vary depth and thickness
        # at each bend, then weave dark vein and artery along the saddle.
        path=[(4.,7.,3.),(2.,10.8,4.),(-1.,12.2,7.9),(-6.,11.5,8.4),
              (-8.7,13.,4.5),(-6.,13.1,1.4),(-1.,12.6,.7),(-.4,12.4,-3.2),(-6.,13.,-4.4),
              (-14.,11.7,-2.3),(-20.,8.47,1.2),(-17.6,10.1,4.74),(-13.,12.1,4.81),(-12.,10.6,10.1),(-16.,7.,10.3),(-17.,2.,6.)]
        path=np.array(path)*[1,s,1]
        curve(g,path,[1.68+sin(i*1.06+s)*.35 for i in range(len(path))],INTESTINE,10,2,.085)
        for n in range(1):
            path=[]
            for i in range(10):
                a=1.16+i*.28
                path.append([-8.+12.*cos(a),s*(8.+(4.34-n*.65)*sin(a)),5.53+2.53*n+2.3*sin(i*1.5+.48)])
            curve(g,path,[1,1.3,.51,.45,.7,.84,.56,.67,.7,.9],VEIN if n else BLOOD,7,2)
        # Ribs flaring backwards from the spine like the prongs of a trap.
        g.bone='core'
        for i,x in enumerate([5.6,1.3,-3.2,-7.9,-12.2,-16.8]):
            z=11.9+sin(.73*i)*2.3
            bend=(i-2)*.39
            path=np.array([(x,0,z-1.5),(x+.5,3.4,z+1),(x+.2,7.6,z+1.45),
                           (x-.73,11.8,z+.34),(x-1.43,14.7,z-2.4),
                           (x-1.74,16.1+bend,z-5.35),(x-1.61,17.97+bend,z-5.15)])
            path[:,1]*=s
            path[-1,2]+=rng.uniform(-2.,1.)
            curve(g,path,[1.64,1.71,1.36,1.3,.92,.62,.123],IVORY,11,3,.042,flat=.73)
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
def process(g,a,u,outer,j):
    # Sweep each vertebral spur back toward the pelvis. Paired muscle slips
    # ascend its flanks and end under the lateral projections of the bone.
    root=a+u*2.32
    h=(0,12.2,14.6,15.35,15.1,13.9,11.3,8.9)[j]
    k=.95 if j<6 else .74
    def p(height,sweep=0,y=0):
        return root+outer*(height*h)+u*sweep+Y*y*k
    curve(g,[p(.13),p(.36,.45),p(.59,.02),p(.82,-1.),p(.96,-2.8),p(1,-4.32)],
          np.array([2.87,3.03,2.09,1.4,.64,.15])*k,IVORY,12,3,.049,ref=Y,flat=.81,caps='soft')
    curve(g,[p(.04),p(.28,.52),p(.425,.47),p(.55,.26)],
          np.array([2.65,3.76,3.02,1.86])*k,BLOOD,11,3,.082,caps='soft')
    for s in (-1,1):
        curve(g,[p(.06,.6,2.5*s),p(.26,1.51,3.37*s),p(.44,1.03,2.69*s),p(.65,.37,1.18*s),p(.81,-.86,.51*s)],
              np.array([1.56,1.85,1.53,.77,.24])*k*(.69 if j==7 else 1.),SINEW,9,3,.053,caps='soft')
        curve(g,[p(.19,0,1.67*s),p(.35,-.75,3.23*s),p(.48,-1.94,4.5*s),p(.56,-3.46,4.76*s)],
              np.array([1.53,1.24,.72,.11])*k,IVORY,9,3,.046,caps='soft')

def boom(g):
    for j,(a,b) in enumerate(zip(TAIL,TAIL[1:])):
        g.bone=f'tail{j}'
        d=b-a
        u=unit(d)
        R=facing(u,Y)
        outer=-R[:,0]
        r=4.84-j*.245
        g.drum(a,1.06*r,2*r,IRON,rx(90),14)
        g.spin(a,[(.12,r),(.51,r*1.07),(3.9,r*.9),(6.34,r*.71),(np.linalg.norm(d),r*.72)],
               IVORY if j%3==1 else MUSCLE,R,13)
        g.drum(a+3.87*u,r*.993,.8,STEEL,R,14)
        for s in [-1,1]:
            g.drum(a+Y*s*r,r*.82,.97,STEEL,rx(90),12)
            g.drum(a+Y*s*(r+.59),r*.48,.74,LEATHER,rx(90),8)
            g.drum(a+Y*s*(r+1.04),r*.28,.41,BRASS,rx(90),6)
            # Tendon wraps the iron joints, pierced at either end.
            offset=s*(r-.18)*Y
            curve(g,[a+offset,a+.36*d+offset+u+outer*1.4,b-.9*u+offset,b],
                  [1.21,1.27,.97,.65],SINEW if j%2 else BLOOD,8,2,caps='soft')
        if 1<=j<=7:process(g,a,u,outer,j)
        if j==8:
            g.spin(a,[(.3,2.9),(3.,4.23),(6.,3.8),(7.1,2.7)],LEATHER,R,18)
            g.drum(a+4.*u,4.31,1.24,CLOTH,R,18)
            g.drum(a+6.56*u,3.46,.81,STEEL,R,18)
            curve(g,[a+6.74*u,b,b+.5*X-2.4*Z,b-.8*X-3.5*Z],[1.83,1.46,.81,.11],IVORY,10,2)
            for s in (-1,1):
                g.drum(a+4.*u+Y*s*4.1,1.91,.67,BRASS,rx(-90*s),14)
                g.drum(a+4.*u+Y*s*4.55,1.46,.56,IRON,rx(-90*s),12)
                g.drum(a+4.*u+Y*s*4.92,.94,.47,STEEL,rx(-90*s),6)

def legs(g):
    g.bone='keel'
    g.hull((-3,0,-8),[(-4,13,7),(-2.7,16,10.3),(1.9,16,10.3),(3.4,14,8.9)],IRON,.31)
    for i in range(6):
        j=i%3
        s=1 if i>=3 else -1
        a,b,c=rest(i)
        g.bone='femur'+str(i)
        beyond=unit(c*[.67,1.,0.])
        delta=b-a
        D=unit(delta)
        side=unit(np.cross(D,Z))
        top=unit(np.cross(side,D))
        def u(t,o=0.,z=0.):return a+t*delta+side*o+top*z
        g.lump(a,[4.2,4.61,4.32],MUSCLE,14,9,.09)
        curve(g,[a,u(.22,0,.6),u(.5,0,1.),u(.76,0,1.),b],
              [3.41,3.73,3.31,2.71,2.13],SINEW,16,4,.081,caps='soft')
        curve(g,[a,u(.31,-.37,3.37),u(.62,-.41,3.53),u(.9,0,1.55),b],[1.,1.09,.97,.91,.87],IVORY,8,2)
        for k in (-1,1):
            curve(g,[a,u(.3,k*2.,-1.74),u(.66,k*2.31,-1.36),b],[1.6,1.48,.97,.74],GUM,10,3)
        # A short split in the fascia exposes the crimson belly and bone.
        curve(g,[u(.12,0,1.5),u(.34,.82,3.38),u(.51,1.08,3.9),u(.72,.57,2.3)],
              [.81,.99,.59,.26],BLOOD,9,3,.077,caps='soft')
        g.bone='shin'+str(i)
        d=c-b
        D=unit(d)
        side=unit(np.cross(D,beyond))
        rim=unit(np.cross(side,D))
        R=np.stack([-side,rim,D],axis=1)
        def v(t,o=0.,z=0.):return b+t*d+side*o+rim*z
        # Lower leg is a heavy cylinder with hydraulic lines and a translucent
        # infected joint enveloping the pin on the inside.
        pin=facing(side,Z)
        g.lump(b-1.5*rim,[3.7,3.8,3.9],FASCIA,10,6,.1)
        g.drum(b,3.86,7.6,IRON,pin,16)
        for k in [-1,1]:
            g.drum(b+side*3.84*k,2.84,.74,STEEL,pin,14)
            g.drum(b+side*4.31*k,1.71,.67,BRASS,pin,6)
        g.drum(v(.51),1.61,np.linalg.norm(d),STEEL,R,12)
        # Flared lip & recessed annular seal for the hydraulic rod.
        L=np.linalg.norm(d)
        g.spin(v(.26),[(-.215*L,3.25),(-.206*L,3.41),(.19*L,3.41),(.204*L,3.24),(.213*L,2.87),(.213*L,2.39)],CLOTH,R,22)
        g.spin(v(.476),[(-.036*L,2.63),(-.021*L,2.92),(-.009*L,2.96),(.008*L,2.84),(.019*L,2.53)],LEATHER,R,24)
        g.spin(v(.523),[(-.035*L,2.05),(-.012*L,2.21),(.005*L,2.13),(.012*L,1.84),(.011*L,1.56)],STEEL,R,24)
        for h,r in [(.092,3.72),(.42,3.62),(.494,2.68),(.81,2.12)]:
            g.drum(v(h),r,1.59,IRON,R,14)
            if g.level<2:g.drum(v(h),r+.12,.45,STEEL,R,14)
        g.box(v(.26,0,3.33),[3.42,1.,5.71],LEATHER,R)
        for k in [-1,1]:
            curve(g,[v(.05,k*1.4,-.34),v(.23,k*4.39,-2.13),v(.44,k*4.7,-3.3),
                     v(.67,k*2.6,-3.7),v(.83,k*1.2,-.93)],[.79,.84,.73,.87,.68],MUSCLE if k>0 else LEATHER,7,2)
        curve(g,[v(.5),v(.63,.26,1.38),v(.72,.31,2.71),v(.95,.23,3.74)],
              [1.64,1.42,.73,.09],IVORY,12,3)
        g.bone='claw'+str(i)
        g.drum(c+Z*1.06,2.48,4.38,CLOTH,I,12)
        g.drum(c+Z*1.36,2.61,.68,IRON,I,12)
        g.hull(c,[(-4.99,3.2,2.75,.87),(-3.94,3.32,2.89,.91),(-1.54,2.99,2.34,.34),(.3,2.,2.21)],IRON)
        g.spin(c+Z*2.97,[(-.64,2.51),(-.34,2.62),(.12,2.61),(.38,2.21),(.37,1.46)],LEATHER,I,20)
        for k in (-1,1):
            curve(g,[c+[1.1,1.3*k,-1.35],c+[2.43,1.49*k,-1.39],c+[3.23,1.61*k,-1.62]],
                  [1.3,1.43,1.23],GUM,14,3,.029)
            curve(g,[c+[1.48,1.34*k,-1.35],c+[3.3,1.63*k,-1.68],c+[5.31,1.91*k,-2.82],c+[6.08,1.95*k,-3.84],c+[6.15,1.94*k,-4.62]],
                  [1.34,1.15,.79,.42,.078],IVORY,13,4,.024)
    boom(g)
    return list(g.batches('piston',list(lower('PROWL',0))))

def torso(g):
    anatomy(g)
    mill(g)
    return list(g.batches('viscera',list(upper('PROWL',0))))
def model(level):
    return dict(lower=legs(Geometry(level)),upper=torso(Geometry(level)),head=cabinet(Geometry(level)))
