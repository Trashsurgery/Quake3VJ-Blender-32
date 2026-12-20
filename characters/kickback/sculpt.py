"""Kickback. Driver, chainsaw, shell drum shotgun and twin exhausts."""
from form import *
from legs import chassis,strand,axis
from saw import saw
from face import skull
from identity import DUKE
from equipment import harness
from motion import upper,ARM_LENGTH,FEED

def chest(g):
    g.bone='torso'
    # Section stations meet at the bound neck opening. There is no second
    # chest or neck shell poking through the fabric when seen from behind.
    n=[40,28,20][g.level]
    a=np.arange(n)*2*pi/n-pi
    ca,sa=np.cos(a),np.sin(a)
    def curve(v,e=.82):return np.sign(v)*abs(v)**e
    def band(h,d,w,x=0,e=.82):
        return np.c_[x+d*curve(ca,e),w*curve(sa,e),np.full(n,h)]
    rows=[]
    for z,d,w in [(-.58,2.93,4.02),(.52,3.13,4.45),(1.9,3.52,5.04),(2.71,3.68,5.28),
                  (3.27,3.91,5.57),(4.27,3.72,5.46),(5.23,3.94,5.82),(6.5,3.84,5.89),
                  (7.45,4.2,6.26),(9.58,4.33,7.19),(10.5,4.61,7.67),(11.28,4.82,8.13),
                  (12.76,4.99,8.64),(14.12,4.94,8.91),(15.76,4.42,8.89),(16.88,3.81,7.69)]:
        p=band(z,d,w)
        y=abs(p[:,1])
        pec=np.exp(-((z-13.16)/2.57)**2)
        p[:,0]+=pec*(.87*np.exp(-((y-4)/3.14)**2)-.40*np.exp(-(y/.94)**2))*ca
        p[:,0]+=.14*np.exp(-((z-13.86)/3.57)**2)*np.exp(-((y-4.5)/2.9)**2)*np.maximum(-ca,0)
        p[:,0]-=.28*np.exp(-((z-10.52)/.56)**2)*np.maximum(ca,0)
        p[:,1]+=.41*sa*pec
        p[:,2]-=1.76*max(0,(z-13.95)/2.93)*np.maximum(0,ca)**2.7
        if z<10:p[:,2]+=.34*np.sin(1.28*z+ca*3)*sa+.21*sa**2
        rows.append(p)
    edge=band(18.43,4.31,4.43,.55)
    edge[:,2]-=3.56*np.maximum(0,ca)**2+.87*np.minimum(0,ca)**2
    rows.append(.51*rows[-1]+.49*edge+np.c_[.19*ca,.14*sa,.21*sa**2])
    rows.append(edge)
    g.rings(rows,CLOTH,caps=False)
    ridge=np.c_[ca,sa,.86-.57*ca]
    inset=np.c_[-.31*ca,-.33*sa,.18+.05*ca]
    g.rings([edge,edge+ridge*.19,edge+ridge*.21+inset*.69,edge+inset],SEAM,caps=False)
    throat=[edge+inset]
    for h,d,w,x in [(18.82,3.36,3.92,.36),(19.54,2.87,3.13,.48),
                    (20.36,2.58,2.83,.53),(21.94,2.47,2.6,.66),(22.58,2.09,2.4,.69)]:
        t=band(h,d,w,x,.88)
        f=(h-18.82)/3.76
        t[:,2]-=1.31*max(0,1-f*3)*np.maximum(0,ca)**3
        k=.28*np.exp(-((abs(a)-(.35+1.05*f))/.26)**2)*sin(pi*(.28+.72*f))
        t[:,:2]+=k[:,None]*np.c_[ca,sa]
        t[:,0]+=.23*np.exp(-((abs(t[:,1])-1.9)/1.3)**2)*np.maximum(0,ca)**2*max(0,1-f*3)
        throat.append(t)
    p=np.array(throat)
    normal=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    radial=unit((p-[.69,0,0])*[1,1,0])
    blend=np.clip((p[:,:,2]-19.1)/1.2,0,1)*np.clip((.5-p[:,:,0])/1.4,0,1)
    normal=unit(normal+(radial-normal)*blend[:,:,None])
    g.rings(throat,SKIN,normals=normal,caps=False)
    harness(g)


    for pts,ns,_,_ in g.parts['torso']:pts[:]=pts*1.81+[0.,0.,6.1]
    for pts,ns,_,_ in g.parts['pendant']:pts[:]*=1.81

def limbs(g,s,side):
    w=1.
    g.bone='link_'+side
    tile=ARM if not DUKE and s<0 else SKIN
    def muscles(b,z,a):
        flex=np.exp(-((z+5.7)/2.16)**2)
        b[:,0]+=(.44*np.maximum(0,np.cos(a))**3-.33*np.maximum(0,-np.cos(a))**2)*flex
        radial=np.linalg.norm(b[:,:2],axis=1)
        limit=np.interp(z,[-10.9,-8.7,-7.6,-6.07,-5.39,-4.74,-3.12],[1.96,2.57,2.80,2.99,3.04,3.19,4.0])
        b[:,:2]*=np.minimum(1,limit/radial)[:,None]
        return b
    section(g,[(-10.88,1.39,1.54),(-9.67,2.09,2.16),(-8.54,2.27,2.23),(-7.62,2.76,2.61),
               (-6.07,3.09,2.81),(-5.39,3.12,2.91),(-4.74,3.16,2.93),(-3.12,2.96,2.95),(-1.24,3.54,3.44),
               (.12,3.58,3.49),(1.73,3.21,3.03),(2.88,2.29,2.36),(3.51,1.09,1.36)],tile,24,.92,
               detail=muscles)

    for z in [-5.79,-6.74,-8.71]:
        g.drum([0,0,z],3.32 if z!=-8.71 else 3.01,.97,PAINT if z==-6.74 else IRON,I,16)
    g.drum([0,0,-9.62],2.76,6.32,GUN,rx(90),14)
    for k in (-1,1):
        g.drum([0,k*3.29,-9.62],2.12,.71,STEEL,rx(90),10)
        g.drum([0,k*3.85,-9.62],1.12,.57,GOLD,rx(90),6)
    for pts,ns,_,_ in g.parts[g.bone]:pts[:]*=1.81

def cannon(g):
    """A plated breech houses the forearm pin and a moving ten-shell drum."""
    g.bone='gun'
    g.hull([3.5,0,0],[(-4.4,5.6,4.1),(-3.1,7.16,5.26),(3.6,7.13,5.13),(5.4,5.62,3.81)],IRON,.27)
    g.box([4.51,0.,4.69],[12.6,8.7,1.15],STEEL,b=.21)
    g.box([5.38,0.,5.53],[7.79,5.9,1.37],LEATHER,b=.24)
    g.box([8.74,0,-3.65],[8.62,6.98,2.62],TEAM,b=.37)
    for s in (-1,1):
        g.box([4.38,5.21*s,2.37],[8.56,.51,2.71],PAINT,b=.22)
        for j in range(3):
            g.box([1.58+j*2.46,5.72*s,2.51],[.35,.43,2.16],ENAMEL,ry(18))
    g.drum([6.41,5.84,-1.21],5.86,7.86,GUN,FWD,22)
    for x in (2.31,10.48):
        g.drum([x,5.84,-1.21],6.17,.87,STEEL,FWD,22)
        g.drum([x,5.84,-1.21],5.39,1.29,IRON,FWD,22)
    badge(g,[11.24,5.84,-1.21],3.61)
    g.bone='feed'
    for j in range(FEED):
        r=rx(j*360/FEED)
        p=r[:,1]*6.14
        g.drum(p,1.29,6.47,BRASS,FWD,9)
        g.drum(p-X*2.71,1.51,.68,GOLD,FWD,9)
        g.drum(p+X*2.12,1.33,2.32,CLOTH,FWD,9)
        g.box(p,[1.36,2.84,3.96],GUN,r,b=.24)
    g.bone='barrel'
    c=np.array([19.,0.,1.8])
    g.drum(c,3.03,24.21,STEEL,FWD,20)
    g.drum([29.7,0.,1.8],3.54,6.27,GUN,FWD,20)
    g.drum([32.92,0.,1.8],2.71,.37,BLACK,FWD,18)
    for x in (11.6,12.94,24.85,27.1,32.6):
        g.trim([x,0,1.8],3.67,.93,1.03,IRON if x!=32.6 else GOLD,FWD,18)
    for j in range(8):
        a=rx(45*j)
        g.box(c+a[:,1]*3.2+[10.18,0.,0.],[3.8,1.22,1.09],STEEL,a,b=.23)
    g.drum([18.,0.,-2.39],1.81,20.36,GUN,FWD,12)
    g.drum([28.01,0.,-2.39],1.51,1.46,STEEL,FWD,14)
    g.bone='pump'
    g.box([20.83,0.,-2.93],[8.74,5.23,4.04],ENAMEL,b=.3)
    for j in range(5):
        g.box([17.52+j*1.67,0.,-3.16],[.73,5.61,4.44],IRON,b=.38)
    g.bone='flash'
    g.spin([0,0,0],[(-1.45,.49),(-.61,1.78),(.12,1.57),(3.2,.14)],HOT,FWD,10)

def bass(g):
    # A ragged ring of teeth grows through the edges of the bass drum.
    g.bone='torso'
    c=np.array([10.21,0,1.26])
    g.drum([0.,0.,1.4],8.1,10.01,IRON,I,18)
    for z in [-2.7,3.28,5.46]:
        g.drum([0,0,z],8.81,1.24,TEAM if z==3.28 else STEEL,I,20)
    g.box([5.38,0.,1.64],[4.22,17.11,12.04],PANTS,b=.23)
    g.spin(c,[(-4.19,6.24),(-2.73,7.33),(0.,7.48),(.37,6.66),(.44,5.7),(-1.41,5.22)],GUN,FWD,26,False)
    g.trim(c+.44*X,7.1,.49,1.04,BRASS,FWD,26)
    g.spin(c,[(-.21,5.94),(.18,5.77),(-.14,5.11),(-1.64,3.11)],CONE,FWD,23,False)
    for j in range(4):
        ang=np.linspace(j*pi/2-.034,(j+1)*pi/2+.03,7)
        strand(g,[c+np.array([.59,6.21*cos(a),6.21*sin(a)]) for a in ang],.88,GUM,9,2,rough=.13)
    for j in range(19):
        a=j*2*pi/19
        d=Y*cos(a)+Z*sin(a)
        b=c+d*6.13+1.04*X
        strand(g,[b,b+.58*X-.88*d,b+.81*X-(1.89+.52*sin(j*4.27))*d],[.63,.45,.08],BONE,7,2,rough=.23)
    g.bone='bass'
    g.drum(c-.96*X,3.35,1.89,RUBBER,FWD,20)
    badge(g,c+.15*X,3.12)

def backpack(g):
    g.bone='torso'
    g.box([-9.38,0,19.71],[8.39,17.24,23.94],PANTS,b=.38)
    for s in (-1,1):
        g.drum([-9.36,s*8.02,22.42],3.97,25.35,GUN,I,16)
        for z in (12.,14.3,30.5,34.4):
            g.drum([-9.36,s*8.02,z],4.27,1.39,BRASS if z==34.4 else STEEL,I,16)
        strand(g,[[-5.,s*4.91,7.2],[-11.,s*12.67,8.71],[-17.1,s*13.91,15.7],[-15.,s*9.32,22.1],
            [-9.,s*8.9,27.2]],1.02,RUBBER,9,3,rough=.017)
        # The rollover shoes share the landing load with the heels.
        g.box([-15.13,s*6.77,16.1],[5.69,2.31,12.59],IRON,ry(-8.65),b=.37)
        for z in (11.72,16.42,20.91):
            g.box([-15.14-(z-16.1)*.152,s*6.77,z],[5.89,2.47,.88],STEEL,ry(-8.65),b=.27)
        for j in range(3):g.box([-14.,s*4.42,13.93+2.29*j],[1.67,6.53,.9],STEEL,ry(19))
        # Join the waist to the pack with a compression hose and a steel collar.
        strand(g,[[0.,7.32*s,-2.31],[-4.42,9.23*s,5.79],[-6.23,9.64*s,13.7],[-8.72,10.1*s,19.64]],
               [1.35,1.26,1.26,1.35],RUBBER,8,3,rough=0)
        # Recessed exhaust throat inside a rolled steel rim.
        c=np.array([-9.36,s*8.02,34.48])
        g.spin(c,[(0.,3.90),(2.97,3.61),(3.29,3.88),(4.07,3.85),
                  (4.24,3.52),(4.24,3.01),(3.89,2.86),(.84,2.73)],IRON,I,16,False)
        g.drum(c+Z*.83,2.85,.24,BLACK,I,16)
        g.trim(c+Z*3.57,3.96,.34,.41,STEEL,I,16)
    badge(g,[-13.81,0,25.1],4.11,rz(180)@FWD)

def model(level):
    g=Geometry(level)
    chest(g)
    g.level=level
    limbs(g,-1,'saw')
    limbs(g,1,'shell')
    bass(g)
    backpack(g)
    cannon(g)
    g.level=min(level+1,2)
    saw(g)
    return dict(lower=chassis(Geometry(level)),upper=list(g.batches('rig',list(upper('STOMP',0)))),head=skull(Geometry(level)))
