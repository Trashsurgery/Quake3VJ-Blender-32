"""Nine ribcages, an everted mouth, foreclaws and twin swords."""
from form import *
from brawler import chest,limbs
from equipment import weapon
from face import skull
from motion import center,rest,SIZE,COUNT,lower,upper

def legs(g):
    for i in range(COUNT*2):
        j=i//2
        s=(-1,1)[i%2]
        a,b,c=rest(i)
        x,y,z=center(j)
        g.bone='femur'+str(i)
        v=unit(a-b)
        g.tube([[*a,2.24],[*(a*.48+b*.52+1.07*Z),2.27-.074*j],[*b,1.56]],MUSCLE,13,4,.097)
        g.tube([[*a,1.1],[*(a*.5+b*.5+2.83*Z),.84],[*(b+Z),.77],[*(b-1.3*v+2.46*Z),.118]],IVORY,7,2,.066)
        g.bone='shin'+str(i)
        g.lump(b,[1.89,1.86,2.14],GUM,14,8,.089)
        path=[b,.79*b+.21*c+Y*s*1.32,.43*b+.57*c+1.69*s*Y,c]
        cord(g,path,[1.58,1.8,1.21,.76],IVORY,14,3,rough=.067)
        if g.level<2:cord(g,[b,.37*b+.63*c-.38*s*Y,c],[1.44,.83,.54],MUSCLE,10)
        R=facing(c-b,X)
        p=path[1]
        g.spin(p-.22*s*Y,[(-1.84,2.48),(-1.44,2.53),(.22,2.56),(1.46,2.52),(1.85,2.46)],CLOTH,R,20)
        for sign in (-1,1):
            # Rolled leather piping wraps inward to the tibia at each seam.
            rows=[(-.24,2.42),(-.19,2.6),(-.1,2.68),(.1,2.68),(.18,2.61),(.205,2.49),(.215,1.7),(.16,.71)]
            if sign<0:rows=[(-z,r) for z,r in rows[::-1]]
            g.spin(p-.22*(s*Y)+1.67*sign*R[:,2],rows,LEATHER,R,20,False)
        g.bone='claw'+str(i)
        g.lump(c,[1.,.9,1.22],LEATHER,11,6,.043)
        path=[c,c+Y*s*.61-Z*1.28,c+Y*s*1.03-2.97*Z,c+Y*s*1.03-3.745*Z]
        g.tube([[*p,r] for p,r in zip(path,[1.13,.94,.52,.183])],GUN,11,2,0.)
    for j in range(COUNT):
        g.bone='pod'+str(j)
        a=center(j)
        f=1.-j*.038
        # Each armored segment hides the spigot of the one behind it.
        g.lump(a,[8.6,10.2*f,8.61*f],MUSCLE,17,10,.103,phase=j*.63)
        g.lump(a-1.94*Z,[8.41,8.81*f,6.32*f],INTESTINE,13,7,.098,phase=j)
        g.lump(a+Z*4.9*f,[6.34,9.11*f,4.11*f],LEATHER,14,8,.047,ry(5.1))
        g.spin(a+Z*8.51*f,[(0.,2.91),(1.23,2.56),(1.87,2.12)],IVORY,I,11)
        if j>=2:
            cord(g,[a+9.3*f*Z,a+(11.7*Z-1.61*X)*f,a+(14.83*Z-4.37*X)*f],
                 [1.82,1.17,.14],IVORY,9,2,rough=.08)
        for s in (-1,1):
            # Curved rib, lamellar armor lip and a blood vessel at the base.
            def v(x,y,z):return a+np.array([x,y*s*f,z*f])
            cord(g,[v(.3,0,7.4),v(.75,3.84,8.8),v(.44,7.9,6.84),v(-.36,10.26,3.1),v(-2.13,10.89,-.6),v(-4.92,11.83,-2.2)],
                 [1.56,1.62,1.19,1.01,.62,.11],IVORY,9,2,rough=.084)
            cord(g,[v(-4.2,0.,7.),v(-4.75,4.6,7.53),v(-5.,8.11,4.64),v(-5.64,9.14,1.03)],
                 [.61,.64,.48,.33],CLOTH,7,2)
            if g.level==0:
                cord(g,[v(-4.,7.,1.),v(-2.,9.74,1.9),v(1.,10.52,1.),v(4.1,7.88,2.92)],
                     [.47,.62,.41,.46],VEIN,6,2)
    # Paired barbs for the end of the segmented back.
    a=center(COUNT-1)
    for s in (-1,1):
        path=np.array([[-2,3.,0.],[-7,6.,1.],[-12,7.71,1.],[-17.,6.4,3.],[-20.,3.3,6.]])*[1,s,1]+a
        cord(g,path,[2.76,2.48,1.81,1.26,.13],IVORY,10,3,rough=.069)
        cord(g,[path[0],path[1]+Z*1.23,path[2]+Z,path[3]],[1.51,1.17,.87,.38],BLOOD,7,2)
    fangs(g)
    return list(g.batches('rings',list(lower('CRAWL',0.))))

def fangs(g):
    g.bone='pod0'
    g.lump([12.,0.,-1.1],[7.53,8.21,8.73],MUSCLE,17,10,.097)
    g.lump([16.4,0.,-2.34],[4.26,7.38,8.83],THROAT,15,10,.052)
    for s in [-1,1]:
        g.bone='jaw'+str(s)
        g.lump([15.76,6.6*s,-2.3],[5.17,4.11,7.66],GUM,13,8,.078)
        def pos(z,x=0.,y=0.):
            f=np.sqrt(max(.02,1.-(z/9.7)**2))
            return np.array([18.54+x+3.63*f,s*(1.13+4.28*f+y),z-2.07])
        zs=np.linspace(-8.65,8.24,11)
        cord(g,[pos(z,-1.,.34) for z in zs],1.97,GUM,10,2)
        for j,z in enumerate(zs):
            length=2.88+.86*sin(j*1.44+s)
            cord(g,[pos(z,-.54,.13),pos(z,1.,-.21),pos(z*.96,2.,-1.41),pos(z*.86,1.71,-length)],
                 [.84,.96,.68,.109],IVORY,7,2,rough=.044)
        # Jointed sickles at the corners of the abdominal jaws.
        p=np.array([[12.,8.,1.],[17.,10.28,-1.8],[23.,12.96,-4.33],[28.,11.68,-5.33],[33.,7.1,-4.63],[34.41,4.88,-3.14]])*[1,s,1]
        cord(g,p,[2.23,2.15,1.78,1.08,.68,.11],STEEL,11,3,rough=.036,flat=.54,ref=Z)
        g.drum(p[1],2.55,3.71,IRON,rx(-s*90),14)
        badge(g,p[1]+Y*s*2.01,1.97,rx(-s*90))
        for j in range(3):
            q=np.array([18.74-1.36*j,s*(5.82+1.41*j),3.38-.9*j])
            g.lump(q,[1.74,1.64,1.51],THROAT,10,6,.09)
            g.lump(q+[.95,.64*s,0.],[1.09,1.12,1.2],HOT,8,5,.03)
            g.lump(q+[1.66,.85*s,.04],[.41,.54,.84],BLACK,8,5,.017)
    g.bone='pod0'
    for s in [-1,1]:
        cord(g,[[19.,0.,-3.],[23.,0.,-3.],[27.,s*.61,-4.],[29.,s*1.48,-6.],[33.,s*1.72,-6.8]],
             [1.44,1.05,.87,.51,.11],BLOOD,9,3)
def model(level):
    g=Geometry(level)
    chest(g)
    for s,k in [(-1,'r'),(1,'l')]:
        limbs(g,s,k)
        weapon(g,k)
        g.bone=k+'arm'
        # The brachial wound is on the side opposite the old ink.
        if s==1:
            g.lump([.41,2.26,-3.7],[1.54,.97,3.67],MUSCLE,13,7,.114)
            for j in range(4):
                z=-6.1+j*1.38
                cord(g,[[-1.,2.09,z],[-.53,3.24,z],[1.47,3.3,z+.43],[1.84,1.9,z+.58]],
                     .138,STEEL,7,2)

    for j in range(3):
        g.bone=f'beard{j}'
        start=.89-j*.19
        end=.82-j*.185 if j<2 else .098
        cord(g,[[0,0,.38],[0,0,-.72],[0,0,-1.55],[0,0,-2.41]],
             [start,start*.96,start*.81,end],HAIR,10,2,rough=.061,ref=Y,flat=.78)
        if j!=2:
            g.drum([0.,0.,-1.64],start+.04,.35,BRASS,I,11)
            g.drum([0.,0.,-1.94],start+.02,.35,CLOTH,I,11)
    g.bone='spine'
    section(g,[(-3.81,5.51,6.67),(-1.74,5.82,6.91),(.76,4.91,6.34),(2.17,4.64,5.91)],CLOTH,20,.81)
    for j in range(3):
        cord(g,[[-3.,-3.,j-1.2],[.31,-6.3,j-1.2],[3.64,-5.,j-.41],[5.29,0.,j-.73],
                [4.17,4.43,j-.85],[.26,6.27,j-1.36],[-3.,4.21,j-.91]],.51,SEAM if j==1 else CLOTH,8,2)
    badge(g,[5.61,-.62,.11],1.92,FWD)
    for items in g.parts.values():
        for p,_,_,_ in items:p*=SIZE
    head=skull(Geometry(level))
    for k,v,t in head:v[:,:3]*=SIZE
    return dict(lower=legs(Geometry(level)),upper=list(g.batches('cuts',list(upper('CRAWL',0)))),head=head)
