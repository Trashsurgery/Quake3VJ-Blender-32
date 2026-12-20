"""Cross-body harness, throwing stars, forged cuffs and a beveled katana."""
from form import *

def harness(g):
    path=[(1.84,-5.28,1.46),(4.18,-3.07,2.94),(4.91,1.17,4.61),(4.52,4.68,6.56),
          (4.35,6.76,9.36),(5.21,6.39,12.59),(5.11,5.72,15.17),(2.76,5.66,17.61),
          (.06,5.41,18.51),(-3.26,4.86,17.72),(-4.81,3.87,14.56),(-5.09,1.88,11.68),
          (-4.44,-1.07,8.31),(-3.91,-3.52,5.81),(-1.36,-5.69,2.36),(1.84,-5.28,1.46)]
    cord(g,path,1.31,TEAM,12,3,flat=.45,ref=Z)
    cord(g,[(x+.35,y,z) for x,y,z in path[:8]],.31,CLOTH,8,3)
    for j in range(4):
        xyz=np.array([5.72,6.34-.256*j,11.44+1.51*j])
        g.drum(xyz,.54,.24,BRASS,FWD,10)
        for a in [21,111]:
            section(g,[(-1.12,.09,.096),(0,.17,.39),(1.12,.09,.096)],STEEL,8,.87,xyz+.21*X,rx(a))
        g.drum(xyz+.42*X,.21,.13,BLACK,FWD,10)
    cord(g,[(-2.31,-7.4,12.59),(.33,-8.47,12.36),(2.77,-8.23,12.21),(4.39,-7.01,12.31),(5.26,-5.31,12.5),(5.47,-2.43,12.31),(4.84,0,12.31),
           (5.57,3.42,12.26),(5.34,5.77,12.48),(4.52,7.22,12.27),(1,8.42,12.26),(-2.41,7.93,12.36),(-4.31,5.33,12.43)],.33,LEATHER,10,3)
    cord(g,[(-2.31,-7.4,12.59),(-4.56,-4.93,12.4),(-4.81,.48,12.51),(-4.31,5.33,12.43)],.37,LEATHER)
    g.spin([-5.36,1.73,11.99],[(-.99,1.13),(.34,1.47),(.53,1.62)],LEATHER,rz(180)@FWD,22)
    badge(g,[-5.96,1.73,11.99],1.72,rz(180)@FWD)
def cuff(g,s):
    section(g,[(-7.17,1.78,1.84),(-6.92,1.92,1.97),(-5.68,2.04,2.05),(-3.28,2.61,2.56),(-3.04,2.53,2.51)],GUN,18,.79)
    for z,r in [(-6.99,2.),(-6.38,2.09),(-3.36,2.69)]:
        section(g,[(z-.22,r,r-.05),(z+.17,r+.09,r+.07)],STEEL if z!=-7.14 else LEATHER,16)
    for a in range(0,360,60):
        R=rz(a)
        p=np.array([0,0,-6.7])+R[:,0]*1.8
        g.drum(p,.57,.63,LEATHER,R@FWD,9)
        cord(g,[p,p+R[:,0]*.76,p+R[:,0]*1.42+.22*Z,p+R[:,0]*1.85+1.22*Z],
            [.52,.46,.32,.074],STEEL,9)
    badge(g,[2.29,0,-4.82],1.03)
def weapon(g):
    g.bone='tag_grip'
    g.spin([0,0,0],[(-1.72,.59),(-1.65,.731),(2.32,.67),(2.57,.48)],GRIP,FWD,14)
    for i in range(5):
        g.drum([-1.42+.72*i,0,0],.76,.29,RUBBER,FWD@rx(24),10)
    for x in [-1.65,1.92,2.56]:g.drum([x,0,0],.86,.39,GOLD,FWD,14)
    g.drum([2.38,0,0],2.22,.46,BRASS,FWD,26)
    g.trim([2.65,0,0],2.29,.26,.49,GOLD,FWD,28)
    for j in range(14):
        a=j*pi/7
        ball(g,(2.63,1.77*sin(a),1.77*cos(a)),(.24,.172,.198),GOLD,n=7,m=5)
    g.box([3.16,0,0],(1.64,.52,1.97),BRASS)
    # Concave upper bevel and a bright cutting edge, drawn around a gentle arc.
    path=[]
    for u in np.linspace(0,1,[20,13,8][g.level]):
        x=3.61+21.2*u
        z=1.65*u**2-.54*u
        w=1-.24*u-.668*max(0,1-10*(1-u))
        path.append([(x,-.187,z+.21*w),(x,-.102,z-.89*w),(x,.102,z-.89*w),
                     (x,.187,z+.21*w),(x,.069,z+.81*w),(x,-.069,z+.81*w)])
    g.rings(path,STEEL)
    for s in [-1,1]:
        for a,b in zip(path,path[1:]):
            p,q=(1,0) if s<0 else (2,3)
            def stripe(row,f):
                return np.array(row[p])*(1-f)+np.array(row[q])*f+.019*s*Y
            pts=[stripe(a,.02),stripe(b,.02),stripe(b,.26),stripe(a,.26)]
            g.polygon(pts[::-1] if s>0 else pts,BONE)
