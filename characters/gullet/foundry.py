"""Riveted iron respirator, twin leather bellows, gauge and water-jacketed gun."""
from form import *

def plant(g):
    g.bone='spine'
    g.box([-10.,0,6.18],(8.96,24.67,14.94),TEAM,b=.27)
    g.box([-13.61,0,6.69],(5.43,15.42,12.06),GUN,b=.22)
    g.box([-16.27,0,7.2],(1.53,14.44,11.83),TEAM,b=.21)
    for z in [1.49,13.07]:
        g.box([-15.34,0,z],(2.65,14.88,.94),STEEL)
    for j in range(7):
        g.box([-17.1,0,3.32+1.07*j],(1.31,9.61,.66),SOOT,ry(20))
    for s in [-1,1]:
        g.strut([-16.,s*6.,1.],[ -16.,s*6.,12.89],.62,COPPER,10)
        for z in (2.2,11.8):g.strut([-17.,s*6,z],[ -17.,s*6,z+.63],.67,BRASS,9)
    g.plate([-17.85,0.,10.54],6.1,4.43,PLATE,rz(180)@FWD)
    for s,k in [(-1,'r'),(1,'l')]:
        g.bone='spine'
        c=np.array([-10.,s*10.86,0.])
        g.spin(c,[(-.43,2.58),(1.46,4.29),(9.96,4.23),(10.41,4.32)],TEAM,n=22)
        for h in [1.46,3.5,10.39]:
            g.drum(c+Z*h,4.56,.68,GUN,n=20)
            if g.level<2:
                for j in range(7):
                    a=j*pi/6
                    R=rz(np.degrees(a)*s)
                    g.drum(c+Z*h+R[:,0]*4.48,.29,.41,BRASS,R@FWD,7)
        for side in [-1,1]:
            p=c+X*side*4.21
            g.drum(p+Z*14.86,.25,10.94,STEEL,n=9)
            g.drum(p+Z*12.62,.4,4.81,BRASS,n=9)
        # Clamped air and blood returns disappear into the rear of the scalp.
        path=[c+Z*5.3-X*3.31,c+Z*5.31-X*6.,c+Z*7.38-X*7.43,
            c+Z*14.18-X*6.19,c+Z*16.84-X*4.2,[-10.63,s*5.23,17.51],[-6.08,s*4.33,15.8]]
        cord(g,path,.93,RUBBER,12,3)
        for p in [path[2],path[3]]:
            g.drum(p,1.13,.78,COPPER,n=10)
        g.drum([-7.92,s*4.77,16.51],1.47,1.92,BRASS,FWD,13)
        for j in range(1,6):
            g.bone='tag_pump' if s==1 and j==5 else k+'fold'+str(j)
            g.spin([0.,0.,0.],[(-1.68,2.56),(-.86,3.92),(-.49,3.86),(.41,2.51)],LEATHER,n=18)
            g.drum([0,0,-.7],3.94,.23,PORT,n=16)
        g.drum([0.,0.,.22],4.23,1.11,TEAM,n=21)
        g.drum([0.,0.,.92],4.36,.34,BRASS,n=21)
        g.drum([0.,0.,1.61],2.23,1.29,GUN,n=16)
        g.drum([0.,0.,2.43],1.65,.67,BRASS,n=16)
        if g.level<2:
            for j in range(7):
                a=j*2*pi/7
                g.drum([3.44*cos(a),3.44*sin(a),1.13],.34,.51,STEEL,n=6)
    g.bone='tag_wheel'
    g.trim([0.,-.08,0.],5.39,1.12,1.76,TEAM,rx(90),26)
    g.trim([0.,-.39,0.],5.14,.41,.52,BRASS,rx(90),24)
    for a in range(0,360,60):
        R=ry(a)
        g.strut([0.,.55,0],R[:,0]*4.71+.55*Y,.48,STEEL,9)
    g.drum([0,.24,0],1.86,3.27,GUN,rx(90),16)
    g.drum([0,-1.38,0],1.29,.81,BRASS,rx(90),8)
    g.drum([3.44,-.21,0],.62,1.96,COPPER,rx(90),10)
    g.bone='spine'
    gauge=np.array([-3.36,13.4,11.66])
    R=rz(23)@FWD
    cord(g,[(-9.,14.24,7.92),(-8.17,16.38,8.43),(-5.46,16.77,8.38),(-5.,14.13,11.02)],
         .63,COPPER,9)
    for dx,d,w,mat in [(-2.26,4.24,3.89,TEAM),(-.69,4.64,1.09,BRASS),(-.29,4.18,.39,MARK)]:
        g.drum(gauge+R[:,2]*dx,d,w,mat,R,28)
    g.bone='tag_gauge'
    g.strut([0,-.52,1.03],[0,1.42,-2.66],.176,BLOOD,7)
    g.drum([.07,0,0],.46,.67,GUN,FWD,10)
    g.bone='spine'
    for s in [-1,1]:
        cord(g,[(-11.61,s*14.7,4.37),(-9.,s*16.51,5.),(-6.7,s*16.42,4.82),
                (-3.72,s*14.58,2.05),(0.,s*11.38,1.79)],[.81,1.22,1.33,1.51,.91],MEAT,10,2,rough=.12)
        g.drum([-7.84,s*16.41,4.86],1.56,.87,STEEL,FWD,14)

def water_jacket(g):
    g.bone='sleeve'
    g.drum([2.28,0.,0.],3.64,6.22,MEAT,FWD,21)
    g.box([4.1,0.,0.],(5.35,5.51,5.44),GUN,b=.2)
    g.box([4.83,-3.34,1.2],(3.49,3.17,2.21),TEAM,b=.2)
    g.drum([5.81,-4.91,1.31],1.24,1.91,STEEL,FWD,14)
    # Sinew encircles the throat plate. The steel clips cross between gum and trunnion.
    for a in range(0,360,45):
        R=rx(a)
        p=lambda x,y,z:R@np.array([x,y,z])
        cord(g,[p(-1.,5.82,-.59),p(2.11,5.05,.73),p(3.92,4.21,.64),
             p(4.24,3.43,.2)],[1.26,1.11,.67,.57],GUM if a%2 else LIVID,9,2,rough=.08)
        cord(g,[p(1.31,4.81,0),p(2.77,5.98,0),p(4.29,4.66,0),p(5.57,2.01,0)],.203,STEEL,6)
    g.bone='tag_breech'
    g.box([6.91,0,0],(5.61,5.51,4.83),TEAM)
    g.box([6.33,0,2.43],(5.96,5.09,.87),STEEL)
    g.box([6.03,0,3.1],(3.42,2.01,.66),GUN)
    for s in [-1,1]:
        for j in range(4):
            g.drum([5.47+j*1.1,2.75*s,-1.27],.33,.49,STEEL,rx(90),8)
    c=np.zeros(3)
    g.spin(c,[(7.47,2.39),(9.32,2.51),(23.91,2.33),(25.09,1.96)],TEAM,FWD,26)
    # Longitudinal flutes over the condenser jacket.
    for a in range(0,360,20 if g.level<2 else 40):
        r=rx(a)
        g.strut([10.35,0,0]+r[:,1]*2.41,[23.19,0,0]+r[:,1]*2.27,.213,COOL,6)
    for x,d,w,m in [(9.71,2.75,1.76,BRASS),(11.08,2.62,.62,GUN),(22.78,2.54,.68,GUN),
        (23.89,2.56,1.37,BRASS),(25.04,1.98,1.01,GUN),(26.1,1.08,2.89,SOOT)]:
        g.drum(X*x,d,w,m,FWD,22)
    g.drum([22.,0,2.63],.66,1.46,BRASS,n=10)
    g.box([22.26,0,3.63],(1.12,.44,.97),GUN)
    g.spin(c,[(26.39,.83),(28.27,1.91),(29.2,1.96),(29.2,1.39),(27.72,.81)],GUN,FWD,22,False)
    g.drum([27.66,0,0],1.04,.21,VOID,FWD,16)
    g.trim([29.2,0,0],1.97,.29,.39,STEEL,FWD,22)
    # Canvas feed return loops down from the breech into the wound.
    g.bone='belt'
    path=[]
    for i in range(17):
        a=pi*i/16
        p=np.array([6.7-4.65*i/16,7.55-5.37*cos(a),.21-10.1*sin(a)])
        path.append(p)
        r=rx(np.degrees(np.arctan2(-10.1*cos(a),5.37*sin(a))))
        g.box(p,(3.58,1.42,.75),CLOTH,r,.11)
        g.spin(p,[(-2.21,.47),(-1.95,.47),(1.17,.42),(1.58,.27)],BRASS,FWD,9)
        g.spin(p,[(1.41,.28),(1.78,.29),(2.43,.146)],COPPER,FWD,6)
    for s in [-1,1]:
        cord(g,[p+s*X*1.07 for p in path],.22,CLOTH,6,1)
    g.bone='spine'
    g.box([10.96,12.58,.42],(5.93,4.99,6.28),TEAM,b=.19)
    g.box([11.2,12.53,3.1],(6.37,5.31,.81),STEEL,b=.21)
    g.plate([13.96,12.58,.64],3.73,3.63,CREAM)
    cord(g,[(7.36,11.24,5.52),(10.71,13.47,4.11),(11.21,14.47,3.57),(9.71,14.96,1.45),
         (7.49,12.63,-1.07)],[1.32,1.04,.77,.94,1.64],MEAT,10,2,rough=.09)
