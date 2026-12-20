"""Recoil stump, buried gun, wood wounds and an old riveted winch truck."""
from oak import *
from motion import upper,MUZZLE
from crawler import crawler,rivet

def graft(g):
    g.bone='cradle'
    x=X
    # The overgrown bedding is fixed to the gun elevation axis.
    g.box([7.8,0,-1.61],[14.66,11.2,9.35],IRON,b=.29)
    g.spin([0,0,0],[(3.42,6.34),(6.26,7.43),(13.3,7.14),(16.72,5.72)],PAINT,FWD,24)
    g.drum([16.51,0,0],5.43,2.3,IRON,FWD,22)
    g.trim([18.,0,0],5.11,.74,1.3,BRASS,FWD,24)
    g.drum([18.3,0,-4.19],1.8,17.27,IRON,FWD,14)
    g.drum([26.43,0,-4.19],1.93,1.82,PAINT,FWD,14)
    g.drum([27.42,0,-4.19],1.31,.62,BRASS,FWD,10)
    g.bone='barrel'
    g.spin([0.,0.,0.],[(1.,3.98),(17.,3.91),(26.,3.72),(28.31,3.36),
            (39.,3.09),(41.,3.24),(43.,3.68),(MUZZLE-.33,3.79),(MUZZLE,3.52),
            (MUZZLE,2.84),(MUZZLE-1.11,2.51)],PAINT,FWD,24,False)
    g.spin([0,0,0],[(MUZZLE-.21,2.72),(MUZZLE-5.5,2.47)],COAL,FWD,22,False)
    g.drum([MUZZLE-5.83,0,0],2.57,.87,DARK,FWD,22)
    for dz,r,h,k in [(19.91,4.2,1.23,IRON),(23.61,4.08,1.08,STEEL),(24.75,4.08,.69,BRASS),
            (39.87,3.68,.87,STEEL),(43.1,4.11,1.31,IRON),(48.91,4.16,1.21,STEEL)]:
        g.trim([dz,0,0],r,.81,h,k,FWD,24)
    for j in range(2):
        for i in range(8):
            r=rx(i*45.)
            g.box(r[:,1]*3.74+X*(44.21+j*2.11),[1.1,.51,2.27],COAL,r,b=.28)
    # A brief hand-shaped flame mostly lives inside the hollow barrel.
    g.bone='flash'
    g.spin([0,0,0],[(-4.,.65),(-2.92,1.45),(.19,1.71),(5.3,.14)],FIRE,FWD,12)
    for j in range(5):
        d=rx(j*72)@Y
        vein(g,[-2.32*x,.32*x+.92*d,3.44*x+1.7*d],[.31,.55,.09],FIRE,6,.23,1)
    # Broken bark and the rolled collar of exposed cambium.
    g.bone='knot'
    c=11.37*X
    g.spin(c,[(-5.29,10.13),(-1.68,9.64),(1.39,8.83),(2.86,7.96),(3.,6.71)],ROT,FWD,27,False)
    g.spin(c,[(.32,8.81),(2.03,8.13),(3.42,7.89),(4.2,6.69),(3.62,5.46)],WOUND,FWD,27,False)
    angles=np.arange(68)*pi/34
    path=[c+X*(3.53+.52*sin(5.*a))+(Y*cos(a)+Z*sin(a))*(7.03+.35*cos(a*7.)) for a in angles]
    collar(g,path,[.64+.57*sin(a*3.)**2 for a in angles],SOCKET)
    for j in range(11):
        a=2*pi*j/11
        d=Y*cos(a)+Z*sin(a)
        t=np.cross(X,d)
        p=c+7.12*d
        if j not in (1,2):
            vein(g,[p-5.36*x+1.6*d,p+1.69*d+t*.18,p+x*3.31+.48*d,p+x*(6.3+2.*sin(5*a))-.86*d+t*.31],
                 [1.98,1.3,.73,.12],WOOD if j%3 else BARK,8,.21)
        if j in (6,7,8,10):
            b=p+3.46*x+.24*d
            h=2.23+2.21*sin(a*4.)**2
            vein(g,[b,b+.84*x-Z,b+1.03*x-1.88*Z,b+1.14*x-Z*h],[.51,.39,.27,.138],SAP,7,.13)
            g.lump(b+1.14*x-h*Z,[.31,.36,.61],SAP,8,5,.11)
    # Torn red tissue at the casing and small rivulets under the tear.
    for j in (1,-1):
        vein(g,[[6.3,7.1*j,-5.4],[11.71,7.73*j,-3.5],[15.24,6.18*j,-3.01],
                [17.5,4.91*j,-2.31],[19.26,2.74*j,-2.57]],
             [1.62,1.39,.94,.58,.1],WOUND,9,.15,3)
        vein(g,[[7.1,8.24*j,-3.4],[10.34,8.6*j,-1.7],[12.4,8.03*j,-1.73],[15.12,7.7*j,-.77]],
             [.38,.59,.32,.09],SAP,7,.13,3)
    # Brass trapped where the tree has grown into a retired shell rack.
    g.bone='bole'
    for j in range(3):
        c=np.array([3.42+j*2.91,-17.31-j*.34,7.32+1.76*sin(j*4.)])
        r=ry(19.-j*15.)@rx(16.+j*12.)
        g.spin(c,[(-3.49,1.13),(-2.74,1.21),(2.83,1.19),(3.37,1.23),(4.17,.71)],BRASS,r,11)
        g.spin(c,[(3.66,.74),(5.13,.86),(6.46,.23)],IRON,r,11)
    vein(g,[[-4.,-12.,12.],[.18,-18.43,7.44],[7.33,-19.4,5.43],[12.54,-15.,8.]], [2.73,2.3,1.64,1.28],BARK,11,.17,3)

def winch(g):
    g.bone='bole'
    g.hull([-18.,0,6.],[(-6.18,6.84,11.48),(-4.,7.39,12.74),(4.31,7.39,12.74),(6.1,6.41,11.93)],PAINT,.23)
    for j in (-1,1):
        g.box([-23.31,10.17*j,8.23],[6.83,1.43,10.46],IRON,b=.19)
        g.box([-22.,11.34*j,7.98],[2.63,2.56,11.91],PAINT,b=.22)
        g.drum([-23.,9.51*j,10.39],4.73,1.37,IRON,rx(90),16)
        g.drum([-23.,10.54*j,10.39],4.31,1.07,STEEL,rx(90),15)
        g.drum([-23.,12.48*j,10.39],2.3,1.86,BRASS,rx(90),11)
        vein(g,[[-22.,10.54*j,8.5],[-22.,14.3*j,9.3],[-18.,19.61*j,6.76],[-13.31,17.04*j,1.8]],[.62,.61,.59,.56],ROPE,8,.04)
    g.drum([-23.,0.,10.39],3.63,19.03,IRON,rx(90),18)
    for i in range(14):
        g.trim([-23.,-8.85+i*1.26,10.39],3.94,.73,1.08,ROPE,rx(90),14)
    for y in np.linspace(-9.81,9.81,8):rivet(g,np.array([-25.55,y,3.42]),-X,.48)
    # Smoke stack grows out of the side of the engine case.
    c=np.array([-16.8,-14.41,7.13])
    g.spin(c,[(-6.42,2.11),(.92,2.44),(3.15,2.88),(11.11,2.87),(13.42,1.53),(18.,1.53)],IRON,I,16)
    for dz in (3.12,6.81,11.39):
        g.drum(c+Z*dz,3.09,.81,OXIDE,I,16)
    g.drum(c+Z*18.36,2.11,.56,STEEL,ry(-19),15)

def model(level):
    g=Geometry(level)
    g.names=list(upper('HAUL',0.))
    bole(g)
    canopy(g)
    socket(g)
    graft(g)
    g.level=max(1,level)
    winch(g)
    return {'lower':crawler(level),'upper':list(g.batches('oak',g.names)),'head':eye(level)}
