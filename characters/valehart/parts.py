"""Small metal fittings shared by the head, deck and leg assemblies."""
from geometry import *

def place(u,v,y):
    """Pixel landmarks on an 876 by 1044 side study, at a chosen depth."""
    a,b=np.radians([-84,3])
    x=((u-383)/17.8-y*np.cos(a))/-np.sin(a)
    z=((595-v)/17.8+np.sin(b)*(x*np.cos(a)+y*np.sin(a)))/np.cos(b)
    return np.array([x,y,z])

def wire(g,xyz,r,tile,steps=3,n=7):
    g.tube([(*p,r) for p in xyz],tile,n,steps,rough=.013)

def bolt(g,p,R,size=.4,tile=DETAIL,plus=True):
    p=np.asarray(p)
    if g.level==0:
        g.spin(p,[(-.38*size,.94*size),(.21*size,size),(.44*size,.78*size)],tile,R,8 if g.bone.startswith('upper') else 10)
    else:
        g.drum(p,size,.71*size,tile,R,8)
    if g.level<2:
        for i in range(1+int(plus)):
            g.plate(p+R@Z*(.49*size),1.24*size,.28*size,DARK,R@rz(90*i))

def hole(g,p,R,r):
    if g.level<2:
        g.drum(p,r*1.21,.092,STEEL,R,12)
    g.drum(np.array(p)+R@Z*.047,r,.067,COAL,R,11)

def ribbon(g,p,R,w,h,d,tile):
    """Thin parallel traces and tinned pads on an offcut of circuit board."""
    g.box(p,(w,h,d),BOARD,R,b=.21)
    g.plate(p+R@Z*(.5*d+.019),w*.98,h*.99,tile,R)
    for j in range(5):
        base=p+R@[(j-2)*w*.15,-h*.36,d*.5+.072]
        g.box(base,(w*.08,h*.2,.077),DETAIL if j%2==0 else BRASS,R,0)


def flex(g,path,r,tone,joint,weights,steps=3,n=8,bend=None):
    # The deck owns the stationary end. Weights follow the control rings
    # even as a coarser level uses fewer subdivisions of the same path.
    g.parts.setdefault(joint,[])
    if bend:g.parts.setdefault(bend[0],[])
    keys=[k for k in g.parts if k.startswith('upper')]
    ii,jj=keys.index('upper'),keys.index(joint)
    kk=keys.index(bend[0]) if bend else 0
    def curved(w,t):
        # Smooth the change of influence across each ring so the conductors
        # do not crease as the length of the straight section changes.
        x=t*(len(w)-1)
        i=min(len(w)-2,int(x))
        a,b=w[i],w[i+1]
        u=x-i
        s=.5*(b-w[max(0,i-1)]) if b!=a else 0.
        e=.5*(w[min(i+2,len(w)-1)]-a) if b!=a else 0.
        return a+u*(s+u*(3*(b-a)-2*s-e+u*(2*(a-b)+s+e)))
    def bind(t):
        w=np.clip(curved(weights,t),0.,1.)
        b=np.clip(curved(bend[1],t),0.,1.-w) if bend else 0.
        return [ii,jj,kk,0,max(0,1-w-b),w,b,0.]
    g.tube([(*p,r) for p in path],tone,n,steps,rough=.012,bind=bind)


def stud_screw(g,p,R,r,angle,tile=DETAIL,plus=False):
    # Low-profile machine screw driven through a dark, uneven washer.
    N=R@Z
    g.drum(p,r*1.36,r*.59,IRON if tile==DETAIL else COAL,R,8)
    bolt(g,p+N*r*.398,R@rz(angle),r,tile,plus)
