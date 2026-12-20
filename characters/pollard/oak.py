"""Heavy pollard crown, trunk flutes, bracket fungi and a single buried eye."""
from geometry import *
from motion import CROOKS,EYE,LENS

def vein(g,path,widths,tile=BARK,n=8,rough=.15,samples=2,phase=0,bind=None):
    g.tube([[*p,r] for p,r in zip(path,np.broadcast_to(widths,len(path)))],tile,n,samples,rough,
           phase=phase,bind=bind)

def growth(g,c,d,r):
    # Exposed heartwood on a pollarded bough.
    axis=facing(np.array(d),X)
    p=np.array(c)
    g.spin(p,[(-2.13,r*1.07),(-.59,r*1.13),(.16,r*1.02),(.29,r*.89)],ROT,axis,19)
    g.drum(p+.37*axis[:,2],r*.88,.5,CUT,axis,21)

def fungus(g,c,s,rot=I):
    c=np.asarray(c)
    g.lump(c,[s,s*.89,.34*s],GILL,12,6,.105,rot)
    g.lump(c+rot@Z*(.2*s),[.96*s,.87*s,.316*s],FUNGUS,13,6,.14,rot)

def bole(g):
    g.bone='bole'
    # Swollen stump with exposed buttresses. Some bark fingers on the
    # front have grown back over the recoil scar.
    n=[30,23,15][g.level]
    a=np.arange(n)*2*pi/n
    bands=[]
    for i,(z,x,y,dx,dy) in enumerate([(-4.2,15.6,15.3,-2.,0.),(-.64,19.6,18.95,-2.,0.),
          (3.74,17.24,17.82,-2.3,-.72),(8.21,15.28,16.75,-1.3,-.6),
          (13.66,14.93,17.42,-2.9,-.41),(19.42,13.7,17.16,-3.4,-.1),
          (23.54,13.,16.1,-2.7,.51),(27.73,11.53,14.91,-2.17,.18),
          (29.11,10.71,14.13,-2.58,-.29)]):
        warp=1+.079*np.sin(5*a+i*.58)+.078*np.cos(8*a-i*.32)+.07*np.cos(3*a+.54*i)
        height=z+.47*np.cos(4*a+i*.7)+(1.07*np.sin(2*a+.6)+.71*np.cos(6*a))*min(i,5)*.33
        bands.append(np.stack([dx+x*np.cos(a)*warp,dy+y*np.sin(a)*warp,height],axis=1))
    g.rings(bands,BARK,capmat=CUT)
    # Moss follows the deeply scored grain.
    for j in range(11):
        a=2*pi*j/11+.52
        d=np.array([cos(a),sin(a),0.])
        t=np.array([-sin(a),cos(a),0.])
        p=np.array([-2.,.28,0.])
        path=[p+d*18.91-1.47*Z,p+d*16.46+2.2*t+5.4*Z,p+d*16.1+1.64*t+12.21*Z,
              p+d*16.44-t*1.8+18.63*Z,p+d*14.39+t*1.13+24.84*Z,p+d*11.28+t*3.31+28.06*Z]
        vein(g,path,[3.12,2.76,2.23,2.94,2.39,1.03],ROT if j%3==1 else BARK,10,.21,3,j)
        if g.level!=2:
            vein(g,[q+d*1.96-t*.71 for q in path],[1.3,1.08,.79,.95,.79,.11],MOSS if j%3==0 else WOOD,6,.23,2,j)
    for s in (-1,1):
        # Heavy wood swollen around the deck and down over the track guards.
        for i,p in enumerate([
            [[2.,8.*s,10.],[6.,16.*s,6.9],[11.8,22.2*s,1.52],[11.33,24.*s,-4.61],[14.3,24.96*s,-7.54]],
            [[-8.,8.*s,15.],[-13.86,15.34*s,8.4],[-19.2,16.03*s,1.49],[-25.9,15.22*s,-.91],[-27.,13.*s,-8.82]],
            [[0.,7.*s,11.],[-2.,15.81*s,6.1],[-5.29,21.7*s,1.3],[-5.01,24.16*s,-3.84],[-8.66,24.45*s,-7.61]]]):
            vein(g,p,[4.61,3.74,2.42,1.67,.16],BARK,12,.21,3,i)
            if g.level!=2:
                q=np.array(p[2])
                vein(g,[p[1],q+Y*s*.7,q+[4.,s*1.31,-.37],q+[6.,s*1.06,-2.54]],[1.39,1.06,.53,.09],ROT)
    # Snapped horns around an uneven heartwood hollow.
    for i,(p,d,r) in enumerate([([6.,-7.72,27.64],[.61,-.11,1.],5.01),
              ([-9.11,8.24,27.1],[-.18,.11,1.],5.9),([3.6,5.21,27.18],[.15,.39,1.],4.4)]):
        p=np.array(p)
        u=unit(np.array(d))
        h=[9.,6.63,4.46][i]
        vein(g,[p-h*u,p,p+u*h],[r*1.53,r*1.15,r],BARK,14,.17,3,i)
        growth(g,p+u*h,u,r)
        for j in range(3):
            dot=p+u*h*.61+rz(j*111)@X*r*.86
            vein(g,[dot,dot+u*h*.48,dot+u*h*.83-X*.61],[1.08,.57,.07],WOOD,7,.13)
    g.spin([-2.,-1.,30.],[(0.,7.3),(1.04,6.94),(1.4,5.81),(1.,4.6)],ROT,I,23)
    g.drum([-2.,-1.,31.23],4.73,.74,DARK,I,23)
    for p,r in [([7.,-15.,21.91],3.5),([9.,-16.,18.86],2.71),([10.,-15.11,16.71],2.11),
                ([-16.,9.,19.01],4.51),([-16.,11.3,21.84],3.21),([-15.61,7.,15.9],3.44),
                ([6.91,16.11,11.43],3.51),([5.13,17.,9.19],2.41),([6.01,17.74,7.38],1.66)]:
        if g.level<2 or r>2.6:fungus(g,p,r,rx(8*sin(p[2]))@ry(-8.41))

def leaf(g,root,vector,normal,tile=LEAF):
    # Folded and counter-wound to retain the underside of every oak spray.
    along=unit(vector)
    side=unit(np.cross(normal,along))
    n=unit(np.cross(along,side))
    span=np.linalg.norm(vector)
    pts=np.array([root+vector*u+side*span*v*.51+n*span*(.11*abs(v)-.055*u*u)
              for u in (0.,.48,1.) for v in (-1,0,1)])
    uv=texture(tile,np.array([[u,v] for u in (0.,.48,1.) for v in (0.,.5,1.)]))
    t=np.array([(k,k+3,k+4) for k in [0,1,3,4]]+[(k,k+4,k+1) for k in [0,1,3,4]])
    ns=unit(np.array([n-side*.19*v+along*.11*u for u in (0.,.48,1.) for v in (-1,0,1)]))
    g.emit(pts,t,uv,ns)
    g.emit(pts,t[:,::-1],uv,-ns)

def canopy(g):
    arms=[
      [[-5,-8,16],[-7,-16,21],[-12,-21,23],[-10,-27,30],[-13,-36,32],[-9,-42,41]],
      [[-6,12,14],[-6,19,20],[1,23,22],[2,26,31],[-4,31,37],[1,39,41]],
      [[-9,-2,22],[-16,-4,29],[-15,-9,35],[-21,-7,41],[-21,3,46],[-17,9,54]]]
    forks=[
        [([6,-36,37],[9,-43,41]),([-18,-40,41],[-18,-37,48]),([-4,-21,38],[-8,-27,48])],
        [([-8,39,34],[-10,43,32]),([5,31,47],[5,24,51]),([10,28,25],[14,36,27])],
        [([-29,12,46],[-32,20,47]),([-15,-16,47],[-11,-17,55]),([-29,-6,35],[-36,-9,40])]]
    rng=np.random.default_rng(8491)
    for i,path in enumerate(arms):
        g.bone='bough'+str(i)
        vein(g,path,[6.14,5.32,4.14,3.21,1.99,.61],BARK,14,.2,3,i)
        sides=np.array(path,float)
        vein(g,sides+[2.11,.11,.71],[2.34,1.92,1.43,1.13,.81,.19],ROT,9,.13,3,i)
        for j,(via,tip) in enumerate(forks[i]):
            start=sides[[4,3,2][j]]
            via,tip=np.array(via),np.array(tip)
            middle=start*.48+via*.52+[2.39,1.11,2.43]
            vein(g,[start,middle,via,tip],[2.71,2.08,1.21,.31],BARK,10,.22,3,i+j)
            if j==2:
                p=via*.31+tip*.69
                vein(g,[middle,p,p+[-4,3,7]],[1.21,.71,.09],ROT,8,.17,2)
        # Fit tips on separate flexible joints but keep the attachment seated.
        g.bone='twigs'+str(i)
        for j,(start,end) in enumerate([(sides[-2],sides[-1])]+[(np.array(q),np.array(t)) for q,t in forks[i]]):
            d=unit(end-start)
            for k in range(3 if g.level==0 else 2):
                axis=unit(d*.41+rng.normal(0,.97,3))
                q=start*.32+end*.68
                tip=q+axis*rng.uniform(4.,8.81)
                def bend(t):
                    w=min(1.,t/.67)
                    w=w*w*(3.-2.*w)
                    return [g.names.index('bough'+str(i)),g.names.index('twigs'+str(i)),0,0,1.-w,w,0,0]
                vein(g,[q-d*1.61,q+axis*2.61,tip],[.77,.52,.14],BARK,7,.13,3,k,bind=bend)
                for l in range([5,4,3][g.level]):
                    R=rz((i+j+k)*32.+137.51*l)
                    v=unit(R@X+Z*(.2+.77*sin(2.11*l))+axis*.64)
                    span=rng.uniform(8.26,14.83)*(1.+.09*g.level)
                    leaf(g,q*.27+tip*.73-axis*1.31,v*span,unit(.82*Z+v*.28+.74*(R@Y)*(-1)**l))

def collar(g,path,radii,tile):
    # Periodic geometry and derivatives across both UV seams.
    p=np.asarray(path)
    tangent=unit(np.roll(p,-1,0)-np.roll(p,1,0))
    v=unit(np.cross(tangent,X))
    u=np.cross(v,tangent)
    a=2*pi*np.arange(len(p))[:,None]/len(p)
    b=2*pi*np.arange(12)[None,:]/12-pi
    amp=np.asarray(radii)[:,None]*(1+.05*np.cos(3*b+5*a)+.033*np.sin(7*a-2*b))
    rings=p[:,None]+amp[:,:,None]*(np.cos(b)[:,:,None]*u[:,None]+np.sin(b)[:,:,None]*v[:,None])
    du,dv=[np.roll(rings,-1,i)-np.roll(rings,1,i) for i in (1,0)]
    normals=unit(np.cross(du,dv))
    close=lambda mat: np.concatenate((mat,mat[:1]))
    # Mirror the length of the wood grain at both ends of each half
    # instead of joining unlike atlas borders along the front of the eye.
    arc=1.-np.abs(np.linspace(-1,1,len(path)+1))
    uv=np.stack(np.meshgrid(np.linspace(0,1,13),arc),axis=-1)
    g.rings(close(rings),tile,close(normals),caps=False,uv=uv)

def socket(g):
    g.bone='bole'
    c=EYE
    g.lump(c-2.21*X,[4.76,8.71,7.21],ROT,20,11,.123)
    g.spin(c,[(-1.88,7.66),(.14,7.94),(1.61,7.14),(2.31,6.35),(.91,4.79)],SOCKET,FWD,28,False)
    for j,tile in enumerate((ROT,WOUND)):
        angles=np.arange(64)*pi/32
        path=[c+X*(1.73+j*.89)+(Y*cos(t)+(1.-.12*j)*Z*sin(t))*(7.21-1.61*j)+Z*(.96*cos(t)+.3*sin(t*3)) for t in angles]
        collar(g,path,[.93+(1.11-.99*j)*sin(t)**2 for t in angles],tile)
    for s in (-1,1):
        g.bone='lid'+str(s)
        # An eyelid is a longitudinal section of a sphere. The eye is left
        # spherical so gaze motion does not break the seal.
        n=[33,14,11][g.level]
        bands=[]
        angles=np.linspace(-1.38,1.38,n)
        for a in np.linspace(.916,2.53,13):
            bands.append([c+5.38*(Y*sin(v)+cos(v)*(X*cos(a)+s*Z*sin(a))) for v in angles])
        p=np.array(bands)
        if s<0:p=p[:,::-1]
        m,n=p.shape[:2]
        ids=(np.arange(m-1)[:,None]*n+np.arange(n-1)).reshape(-1,1)
        face=np.vstack([ids+[0,1,n+1],ids+[0,n+1,n]])
        uv=texture(WOUND,np.array([[u,v] for u in np.linspace(0,1,m) for v in np.linspace(0,1,n)]))
        g.emit(p.reshape(-1,3),face,uv,unit(p.reshape(-1,3)-c))
        vein(g,p[0],.32,SOCKET,7,.031,1)
        g.bone='bole'

def eye(level):
    g=Geometry(level)
    g.bone='eye'
    # Spherical eyeball and a slightly domed iris front.
    a=np.linspace(-1.53,.84,19)
    g.spin([0.,0.,0.],[(LENS*sin(t),LENS*cos(t)) for t in a],WHITE,FWD,48)
    b=np.linspace(.805,1.541,13)
    g.spin([0.,0.,0.],[((LENS+.031)*sin(t),(LENS+.031)*cos(t)) for t in b],IRIS,FWD,48)
    return list(g.batches('eye',['eye','tag_pupil']))
