"""Lacquered queue, forged bracers, star harness and a beveled sword."""
from geometry import *
GRIP,RUBBER,STEEL,BONE,GOLD=SOOT,WOOL,EDGE,BAND,BRASS
def weapon(g):
    parent=g
    g=Geometry(parent.level)
    g.bone='tag_grip'
    g.spin([0,0,0],[(-3.07,.59),(-2.91,.78),(2.32,.67),(2.57,.48)],GRIP,FWD,14)
    for i in range(6):
        g.drum([-2.59+.78*i,0,0],.76,.29,RUBBER,FWD@rx(24),10)
    for x in [-3.09,1.92,2.56]:g.drum([x,0,0],.86,.39,GOLD,FWD,14)
    g.drum([2.38,0,0],2.22,.46,BRASS,FWD,26)
    g.trim([2.65,0,0],2.29,.26,.49,GOLD,FWD,28)
    for j in range(14):
        a=j*pi/7
        g.lump((2.63,1.77*sin(a),1.77*cos(a)),(.24,.172,.198),GOLD,7,5,.025)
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



    parent.bone='tag_grip'
    for p,n,uv,t in g.parts['tag_grip']:
        parent.emit(p*1.466,t,uv,n)

def medal(g,c,r,R=FWD):
    p=np.asarray(c)
    g.spin(p,[(-.28,.96*r),(.08,r),(.38,.92*r)],BRASS,R,22)
    g.spin(p,[(.37,.89*r),(.46,.86*r)],CREST,R,22)

def master(g):
    g.bone='crown'
    for s in (-1,1):
        # The two high arches drop sharply over the inner corners of the iris.
        brow=[(10.18,3.08*s,4.67,.19),(8.91,4.7*s,5.36,.53),
              (7.82,6.62*s,6.26,.67),(6.16,8.23*s,6.81,.58),
              (4.6,9.24*s,6.71,.39),(3.33,9.75*s,6.38,.089)]
        g.tube(brow,WOOL,12,3,.082)
        if g.level<2:
            g.tube([[x+.34,y,z+.29,r*.27] for x,y,z,r in brow[1:-1]],TAPE,7,2)
        # Thin Fu Manchu strands turn down at the corners of the muzzle.
        moustache=[(12.39,.12*s,-.92,.168),(12.23,1.61*s,-.81,.43),
           (11.42,3.33*s,-.7,.55),(10.44,5.23*s,-.71,.52),(10.31,5.97*s,-1.47,.43),
           (10.71,6.04*s,-2.83,.32),(11.25,6.32*s,-4.46,.12)]
        g.tube(moustache,WOOL,11,3,.072)
        if g.level<2:g.tube([[x+.35,y,z+.14,r*.24] for x,y,z,r in moustache[1:6]],TAPE,6,2)
    g.tube([[11.91,0,-2.2,.77],[11.31,0,-3.43,1.02],[10.76,0,-4.91,1.31],
            [11.31,.49,-6.36,1.48],[12.04,1.52,-7.76,1.13],[12.9,3.08,-9.06,.16]],
           WOOL,14,3,.094,ref=Y,flat=.81)
    g.drum([11.13,.22,-5.58],1.46,.74,BRASS,ry(-18),16)
    g.lump([12.56,0.,-5.13],[.33,.33,.39],STEEL,10,6,.04)
    if g.level<2:
        for j in range(-3,4):
            g.tube([[11.72,j*.28,-4.46,.09],[12.09,.72+j*.31,-6.52,.167],
                    [12.91,1.96+j*.24,-8.02,.15],[13.01,3.23+j*.18,-9.27+abs(j)*.18,.07]],
                   TAPE if j in [-2,0,2] else WOOL,6,2,.021)
def bracer(g,s):
    c=np.array([6.37,16*s,1.69])
    r=ry(122)
    g.spin(c,[(-4.91,3.43),(-4.67,4.2),(-3.66,4.48),(-.3,4.16),(1.04,4.13),(1.55,3.99)],SEAM,r,24,False)
    for z,d in [(-4.53,4.48),(-3.41,4.55),(.68,4.22),(1.36,4.16)]:
        g.drum(c+r[:,2]*z,d,.38,STEEL if z!=-3.41 else SOOT,r,20)
    for angle in (0,60,120,180,240,300):
        axis=r@rz(angle)
        aim=axis[:,0]
        p=c+aim*4.14
        g.drum(p,.68,.72,SOOT,axis@FWD,10)
        g.tube([[*p,.49],[*(p+.92*aim),.54],[*(p+1.61*aim-.32*r[:,2]),.37],
                [*(p+1.97*aim-1.15*r[:,2]),.088]],STEEL,8,2,.056)
    p=c+np.array([.79,4.21*s,1.21])-2.24*r[:,2]
    medal(g,p,1.28,rz(s*67)@FWD)

def star(g,c,a):
    g.drum(c-.57*X,.76,1.48,BRASS,FWD,14)
    for k in range(4):
        R=rx(a+90*k)
        g.hull(c+.23*X,[(-.17,.26,.53),(.48,.29,.64),(1.12,.23,.41,.06,-.07),
                        (1.83,.085,.097,.02,-.51)],EDGE,.27,R)
    g.drum(c+.54*X,.33,.24,SOOT,FWD,12)
    g.drum(c+.69*X,.21,.12,BRASS,FWD,9)

def harness(g):
    g.bone='coat'
    # A diagonal red baldric carries four forged stars down one lapel.
    path=[[-2.78,-8.01,3.36,1.82],[-7.72,-4.,5.03,1.95],[-9.73,1.64,9.82,2.05],
          [-8.72,7.42,15.11,2.14],[-4.33,10.91,18.01,2.06],[.69,11.42,20.14,1.75],
          [5.64,11.44,18.67,1.78],[8.05,10.34,15.02,1.85],[8.34,8.96,11.49,2.03],
          [8.71,7.07,7.99,1.95],[8.69,5.23,5.24,1.82],[7.92,1.34,3.71,1.36],
          [6.33,-4.14,3.21,1.41],[3.32,-8.31,2.84,1.58],[-2.78,-8.01,3.36,1.91]]
    g.tube(path,RIBBON,13,3,.094,ref=Y,flat=.63)
    for i in range(4):
        c=np.array([9.89+.24*i,10.45-1.51*i,15.57-3.29*i])
        star(g,c,17-8*i)
    g.box([-10.57,1.2,9.76],[1.83,4.53,4.84],SOOT)
    medal(g,[-11.61,1.2,9.76],2.36,rz(180)@FWD)
    # Braided cord disappears under the opposing lapel.
    g.tube([[-5.7,-9.37,15.16,.46],[-.16,-12.64,14.74,.43],[4.91,-11.49,14.16,.42],
            [8.14,-10.3,13.72,.44],[8.81,-7.07,13.59,.39]],SOOT,9,2,.097)
    for s in [-1,1]:
        g.bone='sleeve'+('left' if s==1 else 'right')
        c=np.array([.31,s*15.62,11.])
        r=rx(s*10)
        g.spin(c,[(-.41,4.19),(.24,4.26),(.69,4.24)],SOOT,r,20,False)
        g.spin(c,[(-.24,4.23),(.21,4.31)],RIBBON,r,20,False)

def sash(g):
    g.bone='coat'
    medal(g,[8.38,.0,1.38],1.96)
    # Pair of trailing belt ends on the left hip.
    for i in [0,1]:
        path=[(5.21,-7.86,1.69),(4.92,-10.89,.13),(5.83,-12.57,-4.63),
              (6.44,-13.42,-8.16),(6.36,-13.84,-12.56)]
        pts=[[x-i*3.87,y-i*1.14,z-.69*i,r] for (x,y,z),r in zip(path,[1.71,1.97,1.76,1.69,1.71])]
        g.tube(pts,RIBBON,12,3,.082,X,flat=.29)
        for j in range(4):
            p=np.array(pts[-1][:3])+(.71*j-1.2)*X
            g.tube([[*p,.28],[*(p-1.35*Z-.21*Y),.17],[*(p-(2.17-.16*j)*Z),.085]],BRASS,6,1,.023)
    g.lump([4.61,-10.24,.75],[2.36,1.97,2.04],RIBBON,12,8,.15)
