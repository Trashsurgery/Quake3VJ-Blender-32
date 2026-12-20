"""Belt, cloth, articulated knees, independent footwear and tread."""
from form import *
from identity import DUKE
from motion import lower, POSE

def trousers(g,s):
    w=1 if DUKE else .93
    section(g,[(-15.29,1.72,1.81),(-14.31,2.49,2.31),(-13.24,2.75,2.48),(-12.96,2.65,2.42),
               (-12.34,2.83,2.52),(-11,2.59,2.51),(-8.67,3.09,2.99),(-5.37,3.45,3.52),
               (-3.16,3.6,3.51),(-.8,3.7,3.53),(.66,3.22,3.17),(1.73,2.21,2.55)],PANTS,22,.85,
               detail=lambda b,z,a:b*[w,w,1])
    if g.level<2:
        cord(g,[(.2,s*w*3.33,-.45),(.2,s*w*3.5,-4.8),(.29,s*w*3.04,-8.44),
                (.23,s*w*2.49,-11.41),(.26,s*w*2.36,-13.8)],.13,FOLD,6,2)
        for j in range(3):
            z=-10.91-j*1.26
            cord(g,[(1.45*w,-1.9*w,z+.29),(2.72*w,-.88*w,z+.28),(2.74*w,.82*w,z-.212),(1.3*w,2.06*w,z-.45)],
                [.069,.198,.225,.067],PANTS,7)
    if DUKE:
        for z,r in [(-4.5,3.62),(-7.86,3.32)]:
            section(g,[(z-.48,r,r-.04),(z+.43,r+.09,r+.03)],LEATHER,18,.78)
        # A holster on the right, two magazine pockets on the left.
        R=rz(67*s)
        c=np.array([1.38,3.24*s,-5.97])
        if s<0:
            g.hull(c,[(-3.52,.66,1.32),(-1.8,.79,1.74),(2.5,.93,1.86)],TEAM,.32,R)
            g.box(c+R@np.array([0,0,2.45]),(1.84,3.9,.47),GUN,R)
            g.box(c+R@np.array([0,-1.,3.25]),(1.36,2.2,2.14),RUBBER,R@rx(25))
            g.box(c+R@np.array([.93,0,1.68]),(.27,1.23,2.1),LEATHER,R)
            g.drum(c+R@np.array([1.08,0,.95]),.27,.13,BRASS,R@FWD,10)
        else:
            for j in (-1,1):
                p=c+R@np.array([0,j*1.14,0])
                g.box(p,(1.7,2.21,4.28),TEAM,R,.32)
                g.box(p+R@np.array([.17,0,1.26]),(1.91,2.19,1.97),LEATHER,R,.31)
                g.drum(p+R@np.array([1.14,0,.92]),.23,.15,STEEL,R@FWD,10)
    else:
        section(g,[(-4.9,3.46,3.32),(-3.63,3.49,3.38)],TEAM,18,.79)
        g.box([0,s*3.21,-3.56],(3.78,1.52,5.86),LEATHER,ry(-14),.36)
        g.box([-.59,s*3.4,-1.9],(3.96,1.54,1.88),TEAM,ry(-12))
        g.drum([-.5,s*4.22,-2.09],.39,.16,BRASS,rx(-s*90),10)
def calf(g,s):
    if DUKE:
        section(g,[(-14.99,1.67,1.77),(-12.12,1.99,1.89),(-10.43,2.1,2.),(-6.4,2.56,2.51,-.33),
               (-4.29,2.77,2.67,-.34),(-2.75,2.51,2.43),(-1.2,2.68,2.45),(.38,2.5,2.33),
               (1.44,1.94,1.83)],PANTS,18,.8)
        section(g,[(-15.4,2.,2.03),(-11,2.15,2.11),(-9.57,2.36,2.21),(-6.48,2.59,2.64,-.25),
                   (-5.49,2.87,2.81,-.26)],LEATHER,18,.77)
        for z,r in [(-12.34,2.32),(-6.09,2.94)]:
            section(g,[(z-.51,r,r),(z+.33,r+.03,r+.09)],RUBBER,16,.8,(-.18,0,0))
            g.box([1.14,2.18*s if z<-10 else 2.72*s,z],(1.84,.31,1.12),GUN,rz(-17*s))
        ball(g,(1.87,0,-.32),(1.43,2.61,2.79),LEATHER)
        g.hull([2.96,0,-.05],[(-2.09,.36,1.02),(-1.04,.62,1.89),(1.17,.68,1.98),(2.1,.45,1.29)],GUN,.37)
        for j in range(3):g.box((3.6,0,-.83+j*.81),(.25,3.13,.33),RUBBER)
        if g.level<2:
            for j in range(5):
                z=-11.54+j*1.04
                for k in [-1,1]:
                    cord(g,[(1.98,k*1.07,z),(2.36,0,z+.47),(2.1,-k*1.07,z+.9)],.109,SOLE2,6,1)
    else:
        section(g,[(-15.32,1.56,1.57),(-12.99,1.69,1.65),(-9.61,1.86,1.81),
                   (-6.48,2.39,2.19,-.33),(-4.51,2.56,2.43,-.48),(-2.34,2.16,2.21),(-.83,2.28,2.17),(.05,2.3,2.26),(1.69,1.61,1.65)],PANTS,18,.83)
        for j in range(11 if g.level==0 else 7):
            z=-12.07+j*(9.08/(10 if g.level==0 else 6))
            r=np.interp(z,[-14,-9,-5,-3],[1.88,2.18,2.73,2.54])
            x=np.interp(z,[-14,-9,-5,-3],[.0,-.13,-.38,-.11])
            k=.72 if g.level==0 else 1.16
            section(g,[(-k,r-.12,r-.21),(.03,r+.17,r+.03),(k,r+.057,r+.04)],WRAP if j%3 else CLOTH,
                    16,.91,(x,0,z),rx((-1)**j*7)@ry(6*sin(4*j)))
        if g.level==0:
            for j in range(4):
                z=-4.5-j*1.93
                cord(g,[(.6,-2.16,z+.25),(2.08,-.85,z-.11),(2.1,.62,z-.71),(.22,2.24,z-1.25)],.137,SEAM,6)
def boot(g,s):
    if DUKE:
        section(g,[(-3.3,4.93,2.58,1.99),(-2.46,5.13,2.79,1.96),(-2.1,5.04,2.74,1.93)],RUBBER,18,.57)
        section(g,[(-2.34,5.09,2.7,1.94),(-1.04,4.9,2.62,1.86),(-.42,4.57,2.51,1.63),
                  (.09,3.24,2.33,.58),(1.76,2.41,2.23,.04),(2.96,2.12,2.06,.06)],LEATHER,20,.64)
        section(g,[(-2.36,1.78,2.74,5.33),(-1.48,1.67,2.7,5.32),(-.68,1.39,2.41,5.18),(-.16,1.07,2.15,4.91)],GUN,16,.57)
        if g.level<2:
            for j in range(7):g.box([-2.19+j*1.38,0,-2.91],(.83,5.57,.78),SOLE)
    else:
        # Preserve the support angles of the full shoe on the rounded
        # heel and split toes, even when reducing the perimeter elsewhere.
        def support(points,z,a,heel=False):
            if g.level==0:return points
            target=pi-pi/9 if heel else pi/7
            pair=np.isclose(np.abs(a),pi-2*pi/len(a) if heel else 2*pi/len(a))
            u=np.cos(a[pair]);v=np.sin(a[pair])
            cx=(points[:,0].max()+points[:,0].min())*.5
            cy=(points[:,1].max()+points[:,1].min())*.5
            power=.64 if heel else .74
            points[pair,0]=cx+(points[pair,0]-cx)*abs(cos(target)/u)**power
            points[pair,1]=cy+(points[pair,1]-cy)*abs(sin(target)/v)**power
            return points
        section(g,[(-3.3,4.31,2.33,1.55),(-2.64,4.67,2.43,1.64),(-2.21,4.38,2.41,1.48)],SOLE,18,.64,
                detail=lambda p,z,a:support(p,z,a,True))
        section(g,[(-2.71,3.67,2.42,.94),(-1.5,3.58,2.32,.89),(-.63,3.13,2.15,.68),(.95,2.13,1.92),(2.11,2.16,2.1)],PANTS,16,.71)
        for y,w in [(-1.48,.91),(.86,1.49)]:
            section(g,[(-2.91,1.66,w,4.67,y*s),(-2.21,1.82,w,4.74,y*s),(-1.54,1.57,w,4.69,y*s),(-.99,1.33,w*.88,4.32,y*s)],PANTS,14,.74,detail=support)
        for i in [-1,1]:
            cord(g,[(1.59,2.19*i,-1.92),(2.43,1.12*i,-.38),(2.97,0,-.29),(3.69,-1.68*i,-1.42)],.214,LEATHER)

def model_legs(g):
    g.bone='pelvis'
    section(g,[(-4.14,2.14,4.33),(-3.67,3.19,5.68),(-2.14,3.96,6.31),(-.15,4.23,6.32),
               (1.32,4.07,6.06),(2.77,3.71,5.26)],PANTS,24,.79)
    section(g,[(.1,4.34,6.45),(.38,4.46,6.47),(2.18,4.39,6.12),(2.48,4.19,5.94)],LEATHER if DUKE else CLOTH,24,.73)
    if DUKE:
        badge(g,[4.65,0,1.26],1.66)
        for s in [-1,1]:
            for i in range(3):
                R=rz(s*(34+i*25))
                p=R@np.array([4.52+.96*i,0,1.23])
                g.box(p,(1.23,2.06,2.82),TEAM,R,.34)
                g.box(p+.68*R[:,0],(.36,1.,2.36),RUBBER,R)
                g.drum(p+.94*R[:,0],.21,.13,BRASS,R@FWD,8)
    else:
        ball(g,[4.21,2.61,1.42],(1.13,1.76,1.57),CLOTH,ry(-14))
        for j in [0,1]:
            cord(g,[(4.34,2.51,1.59),(4.85,3.4+j*1.4,.91),(5.,4.4+j*1.7,-1.27),(4.55,5.7+j*1.81,-4.06-j*2.19)],
                  [.64,.89,.87,.69],CLOTH if not j else SEAM,10,3,flat=.38,ref=Y)
    for s,side in [(-1,'r'),(1,'l')]:
        g.bone=side+'thigh'
        trousers(g,s)
        g.bone=side+'shin'
        calf(g,s)
        g.bone=side+'foot'
        boot(g,s)
    return list(g.batches('stride',list(lower(POSE,0))))
