"""Cross-body harness, throwing stars, forged cuffs and a beveled katana."""
from form import *

def harness(g):
    path=[(1.84,-5.28,1.46),(4.18,-3.07,2.94),(4.91,1.17,4.61),(4.52,4.68,6.56),
          (4.35,6.76,9.36),(5.21,6.39,12.59),(5.11,5.72,15.17),(2.76,5.66,17.61),
          (.06,5.41,18.51),(-3.26,4.86,17.72),(-4.81,3.87,14.56),(-5.09,1.88,11.68),
          (-4.44,-1.07,8.31),(-3.91,-3.52,5.81),(-1.36,-5.69,2.36),(1.84,-5.28,1.46)]
    cord(g,path,1.31,TEAM,12,3,flat=.45,ref=Z,caps=False)
    cord(g,[(x+.35,y,z) for x,y,z in path[:8]],.31,CLOTH,8,3,caps=False)
    for j in range(4):
        xyz=np.array([5.72,6.34-.256*j,11.44+1.51*j])
        g.drum(xyz,.54,.24,BRASS,FWD,10,'top')
        for a in [21,111]:
            R=rx(a)
            if g.level==2:
                g.hull(xyz+.21*X,[(-1.12,.09,.096),(0,.17,.39),(1.12,.09,.096)],STEEL,.21,R)
            else:
                section(g,[(-1.12,.09,.096),(0,.17,.39),(1.12,.09,.096)],STEEL,8,.87,xyz+.21*X,R)
        g.drum(xyz+.42*X,.21,.13,BLACK,FWD,10,'top')
    cord(g,[(-2.31,-7.4,12.59),(.33,-8.47,12.36),(2.77,-8.23,12.21),(4.39,-7.01,12.31),(5.26,-5.31,12.5),(5.47,-2.43,12.31),(4.84,0,12.31),
           (5.57,3.42,12.26),(5.34,5.77,12.48),(4.52,7.22,12.27),(1,8.42,12.26),(-2.41,7.93,12.36),(-4.31,5.33,12.43)],.33,LEATHER,10,3)
    cord(g,[(-2.31,-7.4,12.59),(-4.56,-4.93,12.4),(-4.81,.48,12.51),(-4.31,5.33,12.43)],.37,LEATHER)
    # Back insignia is on the outside of the carrying pot.
def cuff(g,s):
    section(g,[(-8.66,1.66,1.68),(-8.29,1.81,1.82),(-5.68,2.04,2.05),(-3.28,2.61,2.56),(-3.04,2.53,2.51)],GUN,18,.79,caps=False)
    for z,r in [(-8.3,1.89),(-7.14,2.),(-6.38,2.09),(-3.36,2.69)]:
        section(g,[(z-.22,r,r-.05),(z+.17,r+.09,r+.07)],STEEL if z!=-7.14 else LEATHER,16,caps=False)
    for a in range(0,360,60):
        R=rz(a)
        p=np.array([0,0,-6.7])+R[:,0]*1.8
        g.drum(p,.57,.63,LEATHER,R@FWD,8,'top')
        cord(g,[p,p+R[:,0]*.76,p+R[:,0]*1.42+.22*Z,p+R[:,0]*1.85+1.22*Z],
            [.52,.46,.32,.074],STEEL,8,2,caps='top')
    badge(g,[2.29,0,-4.82],1.03)
def hilt(g):
    # A single tang continues through the guard and the clenched hand.
    # Leave a length of binding exposed between little finger and pommel.
    # The two diagonals meet on the flanks of the hilt. Let the texture
    # carry the fine braid at every level, with a relief at the crossings.
    n=[12,8,8][g.level]
    a=np.arange(n)*2*pi/n
    rows=[]
    for t in np.linspace(0.,1.,[11,6,2][g.level]):
        r=.713+.057*np.cos(2*a)*np.cos(10*pi*t)
        rows.append(np.c_[np.full(n,-5.57+3.98*t),r*np.cos(a),r*np.sin(a)])
    g.rings(rows,GRIP,caps=False)
    g.drum([.06,0,0],.66,3.47,RUBBER,FWD,12,False)
    g.spin([0,0,0],[(-6.43,.62),(-6.21,.93),(-5.61,.93),(-5.45,.766)],BRASS,FWD,14,'bottom')
    g.drum([-5.91,0,0],.952,.29,GUN,FWD,14,False)
    g.stud([-6.449,0,0],.543,.097,GUN,rz(180)@FWD,12,MARK)
    g.drum([-5.45,0,0],.82,.18,GOLD,FWD,14,False)
    g.drum([1.95,0,0],.84,.53,BRASS,FWD,14)
    # Raised brass rim and recessed blackened tsuba, separate from the drive.
    g.drum([2.59,0,0],3.09,.41,GUN,FWD,26)
    g.spin([0,0,0],[(2.43,2.76),(2.26,2.76),(2.26,3.07),(2.4,3.21),
           (2.74,3.21),(2.84,3.04),(2.84,2.76),(2.74,2.76)],GOLD,FWD,28,False)
    g.spin([0,0,0],[(2.08,.84),(2.19,1.23),(2.42,1.36)],GOLD,FWD,16,False)
    if g.level<2:
        for j in range(8):
            a=(j+.5)*pi/4
            g.drum([2.35,2.39*sin(a),2.39*cos(a)],.197,.15,BRASS,FWD,7,'bottom')

def weapon(g):
    g.bone='tag_grip'
    hilt(g)
    from motion import LINKS,RAD,ANGLE,arc
    # Rounded sprockets and a brushed-steel channel follow the same
    # centerline used to evaluate each of the cutters.
    g.hull([4.88,0,0],[(-2.19,1.47,1.03),(-1.5,1.85,1.55),(1.48,1.89,1.55),
           (2.15,1.48,1.05)],GUN,.34)
    g.drum([3.16,0,0],2.78,.64,GUN,FWD,24)
    g.trim([3.51,0,0],2.83,.29,.47,GOLD,FWD,24)
    for s in (-1,1):
        r=rx(-90*s)
        g.drum([5.34,1.61*s,0],1.61,.41,BRASS,r,16,'top')
        g.stud([5.34,1.87*s,0],1.41,.16,GUN,r,18,PORT)
        g.box([3.9,1.57*s,0],[.42,.17,2.78],CLOTH)
        for j in [-1,1]:
            g.drum([3.96,1.69*s,1.1*j],.19,.22,STEEL,r,6,'top')
    for t in [0,ANGLE]:
        center,r=arc(t)
        g.drum(center,RAD-.17,.91,GUN,rx(90),20)
        for side in [-1,1]:
            g.drum(center+Y*.51*side,.82,.39,BRASS,rx(90),10)
            g.drum(center+Y*.81*side,.51,.27,STEEL,rx(90),6)
    rows=[]
    for t in np.linspace(0.,ANGLE,[24,16,10][g.level]):
        p,r=arc(t)
        rows.append([p+r@[0,y,z] for y,z in [(-.43,-1.57),(.43,-1.57),(.43,1.57),(-.43,1.57)]])
    # Side faces use continuous brushed steel along the rail, never across it.
    for i in range(4):
        p=np.array(rows)[:,[i,(i+1)%4],:].reshape(-1,3)
        uv=[(u,v) for u in np.linspace(0,1,len(rows)) for v in (0.,1.)]
        g.emit(p,[(j,j+1,j+3) for j in range(0,len(p)-2,2)]+
               [(j,j+3,j+2) for j in range(0,len(p)-2,2)],texture(RAIL if i%2 else STEEL,uv))
    for s in (-1,1):
        pts=[]
        for t in np.linspace(.012,ANGLE-.012,14):
            p,r=arc(t)
            pts.append(p+r@[0.,s*.43,0.])
        cord(g,pts,.205,BRASS,6,1)
        for t in [.054,.13,.21]:
            p,r=arc(t)
            g.drum(p+Y*s*.51,.55,.23,GUN,rx(90),9)
            g.drum(p+Y*s*.66,.21,.16,GOLD,rx(90),6)
    for i in range(LINKS):
        g.bone=f'link_{i}'
        shoe(g,i)

def shoe(g,i):
    # Extrude both the side profile and cutter along the transverse axle.
    # The chamfered cheek shares its rim vertices. The rivet is inlaid in
    # the side, saving the hidden internal shaft on all 38 shoes.
    def extrude(rows,half,tile):
        p=np.array(rows)
        uv=(p-p.min(0))/np.ptp(p,axis=0)
        for s in [-1,1]:
            a=np.c_[p[:,0],np.full(len(p),half*s),p[:,1]]
            g.polygon(a[::s],tile,uv[::s])
        g.rings([np.c_[p[:,0],np.full(len(p),s*half),p[:,1]] for s in (-1,1)],tile,caps=False)
    # Clockwise from +Y, normal +Y for the positive cap.
    side=[(-.81,-.31),(-.81,.29),(.81,.29),(.81,-.31)]
    extrude(side,.57,GUN if i%7 else FLESH)
    if g.level<2:
        for s in [-1,1]:
            g.plate([0,s*.59,.004],.556,.53,PIN,rx(-90*s))
    if i%2==0:
        extrude([(-.62,.26),(-.33,.72),(.87,1.02),(.71,.27)],.485,STEEL)
