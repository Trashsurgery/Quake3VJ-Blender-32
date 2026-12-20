"""Three palms, torn sleeves of skin, iron bindings and hand-laid tendons."""
from form import *
from motion import lower,POSE

def finger(g,start,lateral,reach,width,thumb=False):
    c=np.array(start)
    r=rz(lateral)
    def p(x,z):return c+r@np.array([x,0,z])
    path=[p(-.81,-.97),p(1.,-.62),p(reach*.51,-.37),p(reach*.81,-.98),p(reach,-2.51)]
    cord(g,path,np.array([1.36,1.28,1.09,.98,.82])*width,SKIN,10,2,rough=.05)
    for x,z,size in [(1.,-.59,1.28),(.57*reach,-.47,1.03)]:
        ball(g,p(x,z),(size*1.12,width*size,size*1.12),PALM,r,10,6)
    # Livid pad flattened against the floor under a thick horn nail.
    section(g,[(-3.85,.71,.63*width),(-3.63,.92,.79*width),
               (-3.22,1.01,.91*width),(-2.46,.94,.89*width),(-2.01,.76,.72*width)],
            PALM,10,.75,p(reach,0),r)
    mat=BRUISE if thumb else NAIL
    ball(g,p(reach+.653,-2.39),(.48,.74*width,1.16),mat,r@ry(-23),10,5)
    if g.level<2:
        for j in (-1,1):
            v=r[:,1]*.29*j
            g.strut(p(reach+.85,-1.97)+v,p(reach+1.21,-2.92)+v,.065,LINE,6)
        for j in [0.,.39]:
            y=r[:,1]*width*.79
            a=reach*.53+j
            cord(g,[p(a,.19)-y,p(a,.66),p(a,.19)+y],.097,LIVID,5)

def hand(g,s,key):
    g.bone=key+'hand'
    section(g,[(-3.85,2.61,3.14,.7),(-3.57,3.71,4.07,1.02),(-2.74,4.06,5.21,1.23),
        (-1.32,4.51,5.64,1.23),(.56,4.38,5.11,1.01),(1.76,3.63,4.58,.32),
        (2.87,3.21,3.46,-.33),(3.61,1.96,2.86,-.81)],PALM,18,.72)
    ball(g,(.4,0,1.1),(3.93,4.41,2.87),SKIN,n=15,m=7)
    inward=-s if s else 1
    for j,(x,y,l) in enumerate([(3.27,-3.69,4.19),(4.17,-1.21,6.28),(4.23,1.33,7.64),(3.71,3.72,6.2)]):
        y*=inward
        finger(g,[x,y,0],inward*[-26,-9,7,21][j],l,1.04 if j else .93)
        cord(g,[(-1.07,y*.37,3.11),(1.24,y*.61,3.31-abs(y)*.19),
               (3.,y*.9,2.15-abs(y)*.19),(x+1.46,y*1.13,.22)],[.69,.61,.56,.38],SKIN,7)
    finger(g,[.16,inward*4.2,0],inward*63,5.12,1.16,True)
    cord(g,[(2.57,1.,2.36),(1.41,.8,3.52),(.92,-.31,3.9),(-1.22,-.62,3.8)],.18,VEIN,6)

def limb(g,s,key):
    hand(g,s,key)
    k=1. if s else 14.48/16.29
    g.bone=key+'arm'
    section(g,[(z*k,w,w*.92,x) for z,w,x in [(-18.53,1.66,0),(-16.36,4.29,0),(-14.21,4.46,.26),
             (-11.2,4.04,.08),(-7.03,4.92,0),(-3.,5.76,0),(.57,5.91,0),(3.36,4.68,-.29),(4.91,2.41,-.65)]],
             LIVID,19,.88)
    for j in range(5):
        R=rz(j*72)
        path=[R@np.array([x,0,z*k]) for x,z in [(3.1,2.1),(4.53,-3.6),(4.39,-7.3),(3.22,-11.91),(2.46,-15.36)]]
        cord(g,path,[1.89,2.36,1.91,1.43,.83],SKIN if j in (2,3) else MEAT,10,2,rough=.08)
        if g.level<2:
            cord(g,[p+v*R[:,0]+.31*R[:,1] for p,v in zip(path,[2.,2.16,1.76,1.23,.47])],
                [.15,.43,.31,.21,.086],SCAR if j%2 else VEIN,6)
    for z in [-12.4,-10.9]:
        Z0=z*k
        section(g,[(Z0-.67,5.04,5.14),(Z0+.62,5.24,5.26)],LEATHER,18)
        if g.level<2:
            for j in range(7):
                R=rz(j*360/7)
                g.drum(R@np.array([5.15,0,Z0]),.28,.23,BRASS,R@FWD,8)
    g.bone=key+'fore'
    section(g,[(z*k,w,w*.91,x) for z,w,x in [(-18.11,1.79,0),(-16.34,3.33,0),(-14.31,3.26,0),
            (-11.2,3.57,.13),(-8.,3.76,.4),(-5.,4.46,0),(-2.39,4.79,0),(1.06,4.57,0),
            (3.28,3.91,.18),(4.71,2.61,.52)]],SKIN,19)
    for j in range(5):
        R=rz(72*j+34)
        path=[R@np.array([x,0,z*k]) for x,z in [(3.22,2.),(4.19,-3.4),(3.68,-6.1),(3.11,-11.8),(2.36,-15.6)]]
        cord(g,path,[1.42,1.91,1.13,1.,.38],SKIN if j%2 else LIVID,9,2,rough=.085)
        cord(g,[p+v*R[:,0] for p,v in zip(path,[1.19,1.79,1.16,.72,.18])],
            [.21,.29,.33,.24,.17],BONE if j%2 else VEIN,6)
    # Stitched leather restraint with a pressed steel cuff.
    z=-13.04*k
    section(g,[(z-1.46,3.82,3.86),(z-1.14,4.15,4.11),(z+.92,4.39,4.42),
               (z+1.36,4.22,4.13)],LEATHER,18,.85)
    section(g,[(z-.71,4.28,4.19),(z+.73,4.48,4.57)],TEAM,18,.84)
    for j in range(8):
        R=rz(j*45)
        g.drum(R@np.array([4.43,0,z]),.36,.46,BRASS if j%2 else STEEL,R@FWD,8)

def chassis(g):
    g.bone='trunk'
    g.lump((-2.,0,-.86),(11.8,13.87,8.63),LIVID,24,13,.072)
    g.lump((-2.,0,-4.65),(9.2,10.8,6.24),MEAT,18,9,.079)
    for i in range(6):
        z=-3.57-i*1.18
        cord(g,[(-6.2,-7.36+i*.47,z),(-9.65,-3.2,z-.26),(-10.73,0,z+.07),
                (-9.65,3.2,z-.26),(-6.2,7.36-i*.47,z)],[.69,.87,1.02,.89,.61],BONE,9)
    for s,key in [(-1,'r'),(1,'l'),(0,'rear')]:
        limb(g,s,key)
    return list(g.batches('haul',list(lower(POSE,0.))))
