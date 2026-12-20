"""Belt, cloth, articulated knees, independent footwear and tread."""
from form import *
from motion import lower, POSE

def trousers(g,s):
    w=.93
    section(g,[(-15.29,1.72,1.81),(-14.31,2.49,2.31),(-13.24,2.75,2.48),(-12.96,2.65,2.42),
               (-12.34,2.83,2.52),(-11,2.59,2.51),(-8.67,3.09,2.99),(-5.37,3.45,3.52),
               (-3.16,3.6,3.51),(-.8,3.7,3.53),(.66,3.22,3.17),(1.73,2.21,2.55)],PANTS,22,.85,
               detail=lambda b,z,a:b*[w,w,1])
    if g.level<2:
        cord(g,[(.2,s*w*3.33,-.45),(.2,s*w*3.5,-4.8),(.29,s*w*3.04,-8.44),
                (.23,s*w*2.49,-11.41),(.26,s*w*2.36,-13.8)],.13,FOLD,6,2)
        for j in range(3 if g.level==0 else 2):
            z=-10.91-j*1.26
            cord(g,[(1.45*w,-1.9*w,z+.29),(2.72*w,-.88*w,z+.28),(2.74*w,.82*w,z-.212),(1.3*w,2.06*w,z-.45)],
                [.069,.198,.225,.067],PANTS,7,caps=False)
    section(g,[(-4.9,3.46,3.32),(-3.63,3.49,3.38)],TEAM,18,.79,caps=False)
    g.box([0,s*3.21,-3.56],(3.78,1.52,5.86),LEATHER,ry(-14),.36)
    g.box([-.59,s*3.4,-1.9],(3.96,1.54,1.88),TEAM,ry(-12))
    g.drum([-.5,s*4.22,-2.09],.39,.16,BRASS,rx(-s*90),10)
def calf(g,s):
    # Continuous puttee below the knee. Use shared ridges instead of stacks
    # of closed intersecting drums. Keep a boot socket under the bottom hem.
    section(g,[(-15.37,1.59,1.63),(-12.49,1.87,1.72),(-3.14,2.31,2.21,-.23),
               (-1.84,2.35,2.29),(.48,2.21,2.22),(1.64,1.7,1.65)],PANTS,16,.84)
    count=[10,7,5][g.level]
    for j in range(count):
        k=10.86/count
        z=-13.29+j*k
        r=np.interp(z,[-14,-9,-5,-3],[1.93,2.18,2.73,2.54])
        x=np.interp(z,[-14,-9,-5,-3],[.0,-.13,-.38,-.11])
        def slope(b,h,a):
            b[:,2]+=.28*np.cos(a+.6*j)
            return b
        section(g,[(0,r-.14,r-.17),(.24*k,r+.17,r+.06),(1.39*k,r+.047,r+.035)],
                WRAP if j%3 else CLOTH,14,.91,(x,0,z),detail=slope,caps=False)
    # Three hinged plates over the wraps and a pinned upper knee.
    g.drum([0,.25*s,-.43],2.94,5.31,GUN,rx(90),16)
    g.drum([0,2.85*s,-.43],1.94,.73,STEEL,rx(-90*s),14,'top')
    g.stud([0,3.36*s,-.43],1.16,.39,BRASS,rx(-90*s),8,PIN)
    g.box([2.41,0,-.45],[1.29,4.64,4.21],TEAM,b=.37)
    badge(g,[3.11,0,-.42],1.57)
    for j in range(3):
        z=-3.86-3.09*j
        g.hull([1.86,0,z],[(-1.42,.54,1.03),(.88,.77,1.63),(1.55,.51,1.21)],TEAM if j!=1 else GUN,.32)
        g.box([2.65,0,z+.92],[.31,2.79,.28],GOLD)
        if g.level==0:
            for side in (-1,1):
                g.drum([2.59,.91*side,z+.43],.141,.28,BRASS,FWD,6,'top')
def boot(g,s):
    # Split tabi. The ground plane remains 3.30 units below the ankle.
    section(g,[(-3.3,4.34,2.34,1.56),(-2.96,4.65,2.48,1.57),(-2.54,4.56,2.45,1.59),
               (-2.34,4.39,2.39,1.51)],SOLE,18,.59,caps='top')
    # UVs of a flat sole, facing down. A bevel protects the tread perimeter.
    n=max(8,2*round(18*[1,.7,.47][g.level]/2))
    a=np.arange(n)*(-2*pi/n)+pi
    p=np.c_[np.cos(a),np.sin(a)]
    p=np.sign(p)*np.abs(p)**.59
    g.polygon(np.c_[1.56+4.34*p[:,0],2.34*p[:,1],np.full(n,-3.3)],TREAD,.5+.49*p)
    section(g,[(-2.73,3.57,2.39,.94),(-1.49,3.54,2.32,.89),(-.62,3.12,2.15,.68),
               (.85,2.06,1.93),(2.21,2.16,2.09)],PANTS,16,.71,caps=False)
    section(g,[(-2.76,4.61,2.49,1.58),(-2.57,4.59,2.47,1.58)],LEATHER,18,.61,caps=False)
    for y,w in [(-1.52,.86),(.92,1.42)]:
        section(g,[(-2.83,1.59,w*.98,4.61,y*s),(-2.21,1.81,w,4.71,y*s),
                   (-1.62,1.69,w*.99,4.48,y*s),(-1.08,1.29,w*.84,4.15,y*s),
                   (-.84,.64,w*.61,3.79,y*s)],GUN,14,.67)
        section(g,[(-2.43,1.81,w,4.68,y*s),(-2.19,1.85,w+.014,4.71,y*s)],BRASS,14,.71,caps=False)
    section(g,[(.46,2.42,2.),(1.,2.25,2.08),(1.52,2.29,2.16)],LEATHER,16,.79,caps=False)
    g.stud([2.28,0,.86],.55,.19,BRASS,FWD,9,PIN)
    for i in (-1,1):
        cord(g,[(.53,2.25*i,-2.12),(1.89,1.58*i,-.33),(2.72,.34*i,-.11),(3.13,-1.31*i,-.48),
                (3.84,-2.12*i,-1.76)],.222,LEATHER,7,caps=False)

def model_legs(g):
    g.bone='pelvis'
    section(g,[(-4.14,2.14,4.33),(-3.67,3.19,5.68),(-2.14,3.96,6.31),(-.15,4.23,6.32),
               (1.32,4.07,6.06),(2.77,3.71,5.26)],PANTS,24,.79)
    section(g,[(.1,4.34,6.45),(.38,4.46,6.47),(2.18,4.39,6.12),(2.48,4.19,5.94)],CLOTH,24,.73)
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
