"""The two weapon hands, two harnesses and their common spring-loaded medallion."""
from form import *

def harness(g):
    # The gunner's chain passes around his own collar, then fits the recess
    # between the ammunition strip and the independently rotating centre disk.
    path=[(6.01,-3.66,15.74),(5.12,-3.41,16.38),(4.49,-3.0,17.51),
          (3.83,-2.16,18.68),(2.41,-1.46,19.08),(.31,-1.35,19.14),
          (-1.81,-1.36,19.16),(-3.37,-2.72,19.18),(-3.83,-4.91,19.21),
          (-3.32,-7.35,19.08),(-1.51,-8.54,19.49),(.38,-8.65,19.64),
          (2.41,-8.04,19.35),(3.78,-6.77,18.86),(4.68,-5.78,17.96),
          (5.49,-5.11,16.97),(6.01,-3.66,15.74)]
    cord(g,path,.104,STEEL,8,4)
    g.spin(path[0],[(-.29,.133),(-.18,.205),(.18,.205),(.29,.133)],GUN,rx(90),10)
    for j in (-1,1):
        R=rx(14*j)
        top=np.array(path[0])+[.09,.14*j,-.19]
        c=top-.87*R[:,2]+X*(.075*j)
        g.box(c,(.134,.81,1.71),STEEL,R,.68)
        g.drum(top-.26*R[:,2]+.142*X,.115,.109,GUN,R@FWD,9)
        for k in range(3):g.box(c+.079*X+R[:,2]*(.136-.19*k),(.046,.514-.045*k,.057),GUN,R)
    # Full cartridge ladder and retainer, following the left contour in front view.
    path=[(-3.81,-3.61,1.45),(-4.89,-4.76,8.9),(-5.44,-5.79,12.38),(-5.41,-6.24,14.22),(-4.95,-6.49,15.81),
          (-3.92,-6.85,17.54),(-2.39,-7.52,18.79),(.39,-7.83,19.01),(2.68,-7.68,18.74),(3.94,-7.18,17.62),
          (5.32,-6.77,15.39),(5.81,-6.28,13.34),(5.18,-5.47,10.41),
          (4.66,-4.72,8.46),(4.01,-3.72,4.55),(3.81,-3.23,1.32)]
    cord(g,path,1.66,LEATHER,12,3,ref=Y,flat=.29)
    for k in [-1,1]:
        cord(g,[(x,y+1.51*k,z) for x,y,z in path],.124,BRASS,6,3)
    for j in range(6):
        p=np.array([5.44-.25*max(0,j-1),-6.73+.48*j,15.11-1.86*j])
        R=rx(-75)
        g.box(p,(1.66,3.21,1.53),RUBBER,rx(15),.26)
        c=p+.79*X
        g.spin(c,[(-1.64,.28),(-1.24,.5),(-1.09,.54),(.93,.54),(1.1,.42),(1.31,.42),(1.47,.59),(1.69,.57)],BRASS,R,12)
        g.drum(c+R[:,2]*1.52,.609,.176,GOLD,R,12)
        g.spin(c,[(-2.08,.167),(-1.62,.354),(-1.36,.406)],STEEL,R,10)
        g.box(c+[.43,0,0],(.309,1.27,1.25),LEATHER,rx(15))
    # Woven sash from the hip to the sword shoulder. Stars are pinned to it.
    path=[(3.39,3.62,1.39),(4.66,4.19,6.22),(5.11,5.42,9.76),(5.76,6.32,12.87),
          (5.38,6.78,15.52),(3.11,7.54,17.95),(.21,7.73,18.79),(-3.98,6.74,17.57),
          (-5.39,6.14,14.48),(-5.17,4.46,11.5),(-4.2,3.16,7.8),(-3.52,3.06,1.41)]
    cord(g,path,1.35,TEAM,12,3,ref=Y,flat=.42)
    for k in [-1,1]:
        cord(g,[(x,y+k*1.13,z) for x,y,z in path],.175,CLOTH,6,3)
    for j in range(4):
        xyz=np.array([6.03-.31*abs(j-2),5.47+.436*j,9.99+1.79*j])
        g.drum(xyz,.52,.84,BRASS,FWD,10)
        for a in [23,113]:
            section(g,[(-1.16,.09,.104),(0,.2,.46),(1.16,.09,.104)],STEEL,8,.87,xyz+.44*X,rx(a))
        g.drum(xyz+.69*X,.26,.19,BLACK,FWD,10)
    # The two halves pull against the brass lug of the same rotating chest lock.
    for s in [-1,1]:
        cord(g,[(5.25,s*5.39,10.27),(5.57,s*3.51,10.69),(5.66,s*1.92,11.53)],.38,LEATHER)
        cord(g,[(-4.19,s*5.22,9.23),(-5.01,s*3.71,10.16),(-5.17,s*1.81,10.94)],.34,TEAM)
    for x,R in [(5.13,FWD),(-4.93,rz(180)@FWD)]:
        g.drum([x,0,11.69],3.24,1.51,GUN,R,24)
        g.trim(np.array([x,0,11.69])+R[:,2]*.97,3.23,.35,.71,GOLD,R,28)
        for j in range(8):
            a=j*pi/4
            g.drum(np.array([x,2.99*sin(a),11.69+2.99*cos(a)])+R[:,2]*1.09,.157,.28,RUBBER,R,7)
    badge(g,[-5.85,0,11.69],2.67,rz(180)@FWD)
    # A shoulder socket, clear of the pistol, carries the stock game weapon.
    g.box([1.83,-10.55,17.63],(4.24,2.83,2.38),GUN,ry(-10),.47)
    g.drum([3.89,-10.55,17.99],.93,.34,BRASS,FWD)
    g.drum([4.04,-10.55,17.99],.61,.29,RUBBER,FWD)
    g.bone='tag_hub'
    badge(g,[0,0,0],2.71,FWD,YIN)
    # Three brass vanes rotate with the black and ivory core.
    for k in range(3):
        R=rx(k*120)
        g.hull([.14,0,0],[(1.79,.14,.23),(2.57,.15,.56)],BRASS,.45,R)

def watch(g,s):
    section(g,[(-8.62,1.71,1.81),(-8.38,1.81,1.94),(-6.16,2.09,2.14),(-5.79,2.1,2.11)],RUBBER,16,.79)
    for z in [-7.99,-6.38]:section(g,[(z-.21,2.07,2.16),(z+.17,2.11,2.19)],LEATHER,16,.78)
    if s<0:
        R=rx(90)
        g.drum([0,-2.19,-7.26],1.57,.68,GUN,R,16)
        g.drum([0,-2.56,-7.26],1.26,.23,GLASS,R,16)
        for p in [(0,-2.71,-6.42),(.57,-2.71,-7.35)]:g.strut([0,-2.71,-7.26],p,.073,BONE)
def pistol(g):
    g.bone='pistol'
    g.box((0,0,-.52),(1.83,1.61,5.92),GRIP,ry(10),.36)
    g.box((-.51,0,-3.16),(2.13,1.84,.61),GUN)
    g.box((3.21,0,1.63),(10.61,2.07,1.67),GUN,b=.24)
    g.box((5.35,0,.66),(5.15,1.63,1.06),RUBBER)
    g.drum([7.16,0,.52],.64,2.46,STEEL,FWD,16)
    g.drum([8.43,0,.52],.38,.17,HOT,FWD,16)
    cord(g,[(2.91,0,1.4),(2.74,0,-.48),(1.08,0,-.92),(.15,0,-.91)],.27,GUN,8)
    cord(g,[(1.84,0,.94),(1.56,0,.34),(1.72,0,-.08)],.153,STEEL,9,3)
    g.drum([6.43,0,2.46],.83,5.63,GUN,FWD,16)
    g.drum([9.25,0,2.46],.63,.17,BLACK,FWD,16)
    g.trim([9.39,0,2.46],.87,.24,.53,STEEL,FWD)
    g.bone='slide'
    g.hull([3.07,0,0],[(1.73,5.4,1.19),(2.88,5.42,1.21),(3.46,5.39,.87)],STEEL,.22)
    g.box((7.8,0,3.61),(.49,.49,.53),RUBBER)
    for s in [-1,1]:
        g.box((-1.58,.67*s,3.56),(.73,.61,.72),RUBBER)
        g.box((4.77,1.19*s,2.57),(5.62,.23,.66),GUN)
        for j in range(6):
            g.box((-1.71+j*.47,s*1.19,2.46),(.23,.17,1.21),RUBBER,ry(13))
def spikes(g,s):
    section(g,[(-7.17,1.78,1.84),(-6.92,1.92,1.97),(-5.68,2.04,2.05),(-3.28,2.61,2.56),(-3.04,2.53,2.51)],GUN,18,.79)
    for z,r in [(-6.99,2.),(-6.38,2.09),(-3.36,2.69)]:
        section(g,[(z-.22,r,r-.05),(z+.17,r+.09,r+.07)],STEEL if z!=-7.14 else LEATHER,16)
    for a in range(0,360,60):
        R=rz(a)
        p=np.array([0,0,-6.7])+R[:,0]*1.8
        g.drum(p,.57,.63,LEATHER,R@FWD,9)
        cord(g,[p,p+R[:,0]*.76,p+R[:,0]*1.42+.22*Z,p+R[:,0]*1.85+1.22*Z],
            [.52,.46,.32,.074],STEEL,9)
    badge(g,[2.29,0,-4.82],1.03,tile=YIN)
def katana(g):
    g.bone='tag_grip'
    g.spin([0,0,0],[(-1.72,.59),(-1.65,.731),(2.32,.67),(2.57,.48)],GRIP,FWD,14)
    for i in range(5):
        g.drum([-1.42+.72*i,0,0],.76,.29,RUBBER,FWD@rx(24),10)
    for x in [-1.65,1.92,2.56]:g.drum([x,0,0],.86,.39,GOLD,FWD,14)
    g.drum([2.38,0,0],2.22,.46,BRASS,FWD,26)
    g.trim([2.65,0,0],2.29,.26,.49,GOLD,FWD,28)
    for j in range(12):
        a=j*pi/6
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
def cuff(g,s):
    (watch if s<0 else spikes)(g,s)
def weapon(g):
    pistol(g)
    katana(g)
