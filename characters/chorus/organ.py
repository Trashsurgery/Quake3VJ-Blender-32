"""The Reed Men. Wind chest, conductor, moving speakers and walking carriage."""
from geometry import *
from motion import root,SIDES

def wood(g,pts,radii,tile=WOOD,n=8,rough=.14,bind=None,caps=False):
    g.tube([[*p,r] for p,r in zip(pts,radii)],tile,n,2,rough,bind=bind,caps=caps)

def legs(g):
    g.bone='coat'
    g.hull([-3.57,0,-15.6],[(-3.,9.04,18.45),(-2.45,9.41,19.),(-.81,9.47,19.),(.11,9.06,18.47)],WOOD,.31)
    for z in (-18.44,-16.52):
        g.box([-3.57,0,z],[19.09,38.41,.47],BRASS,b=.29)
    # Inset bottom plate covers the trencher hem below the carriage.
    g.hull([-1.,0,-19.18],[(-.92,10.52,15.48),(-.67,10.89,16.),(.81,10.92,16.25)],COBALT,.36)
    for s in (-1,1):
        g.box([-1.,s*9.,-20.17],[17.42,1.24,.38],BRONZE)
        for h in (-1,1):
            g.drum([6.52*h-1.,s*9.,-20.37],.82,.49,BRASS,rx(180),8,(False,True))
    for s,label in SIDES:
        for h,name in ((1,'foot'),(-1,'heel')):
            a,b,c=root(h,s)
            a+=Z*7.21
            d=unit(b-a)
            e=unit(c-b)
            path=name+'_'+label
            r=rz((42. if h==1 else 138.)*s)
            u,v=r[:,0],r[:,1]
            g.bone='link_'+path
            wood(g,[a,a+2*d-1.51*Z,b-2.27*d,b],[2.61,2.26,1.95,2.34],n=11)
            g.strut(a+d,a+d*2.41,3.07,BRONZE,10)
            g.strut(a+d*2.31,a+d*3.01,2.93,BRASS,12)
            g.bone='shaft_'+path
            hinge=facing(v,Z)
            g.drum(b,2.87,5.61,COBALT,hinge,13,False)
            for j in (-1,1):
                g.drum(b+v*j*2.92,2.85,.77,BRASS,hinge,13)
                g.drum(b+v*j*3.41,1.53,.72,BRONZE,hinge,8)
                g.drum(b+v*j*3.88,.73,.31,GLOW,hinge,8)
            wood(g,[b,b+e*3.+.39*u,b+e*6.5],[2.46,2.04,1.67],n=10)
            g.strut(b+e*4.84,b+e*7.62,2.03,BRONZE,11)
            for x in (4.83,7.22):g.strut(b+x*e,b+(x+.61)*e,2.25,BRASS,12)
            g.bone='end_'+path
            g.strut(c-e*.91,c-e*10.13,1.37,IRON,12,False)
            g.strut(c-e*.64,c-e*3.28,1.7,BRASS,11,(False,True))
            g.bone=path
            g.drum(c,1.98,5.13,IRON,hinge,13)
            for j in (-1,1):
                g.drum(c+v*j*2.62,1.61,.53,BRASS,hinge,11)
                g.drum(c+v*j*2.95,.77,.52,BRONZE,hinge,7)
            # Splayed roots end in three felt-capped soundboard pedals.
            for j in (-1,0,1):
                tip=c+u*(7.01-abs(j)*1.55)+v*3.29*j-Z*1.69
                wood(g,[c+.59*u+v*1.04*j,c+2.09*u+.74*Z+v*1.57*j,
                        tip-1.77*u+.59*Z,tip],[1.12,1.19,1.01,.65],n=8,rough=.092)
                g.drum(tip-Z*.36,1.23,1.16,TAPE,I,10,(True,False))
                g.drum(tip+Z*.11,1.27,.56,BRASS,I,10)
                g.spin(tip,[(.33,.95),(.71,.66),(.92,.23)],IVORY,I,9,(False,True))

def driver(g,s,label):
    # A fixed bezel and compliant roll suspend a paper diaphragm.
    c=np.array([8.,23.3*s,-9.43])
    r=rz(11*s)
    a=r[:,0]
    ax=r@FWD
    g.bone='coat'
    g.box(c-7.51*a,[10.37,15.19,15.74],WOOD,r,b=.22)
    for z in (-7.17,7.17):
        g.box(c-7.51*a+Z*z,[11.23,15.86,1.94],COBALT,r,b=.23)
        g.box(c-7.51*a+Z*z,[11.64,16.09,.53],BRASS,r,b=.25)
    # The rear of each cabinet carries a vent backed with speaker cloth.
    back=c-12.62*a
    rear=r@ry(-90)
    g.drum(back,4.83,.39,GRILLE,rear,18,(False,True))
    g.trim(back-.41*a,4.99,.49,.62,BRASS,rear,20)
    for j in range(-2,3):
        height=2*np.sqrt(4.75**2-(1.48*j)**2)
        g.box(back-.32*a+j*1.48*r@Y,[.38,.47,height],BRONZE,r)
    for sign in (-1,1):
        for h in (-1,1):
            channel=back+5.64*sign*r@Y+Z*(4.83*h)
            g.drum(channel,.46,.59,BRASS,rear,8,(False,True))
            g.drum(c-2.31*a+5.85*sign*r@Y+Z*(5.34*h),.48,.54,BRASS,ax,8,(False,True))
    # Enamel baffle, rounded brass edge and six recessed bronze fasteners.
    g.spin(c,[(-3.42,6.86),(-2.34,7.32),(-.21,7.43),(.38,7.21),
              (.46,6.46),(.30,6.26),(-.53,6.19)],COBALT,ax,32,False)
    g.spin(c,[(-.29,7.45),(.2,7.49),(.53,7.29),(.53,7.05),(.39,6.96)],BRASS,ax,32,False)
    if g.level<2:
        for j in range(6):
            angle=pi*(j+.5)/3
            p=c+.48*a+6.72*(r@Y*cos(angle)+Z*sin(angle))
            g.drum(p,.226,.16,BRASS,ax,8,(False,True))
            if not g.level:
                g.plate(p+.086*a,.318,.085,TAPE,ax@rz(27+64*j))
    # The outer lip stays put. Weight the inner roll into the cone so its
    # surround follows the beat without detaching at maximum excursion.
    n=[32,20,12][g.level]
    angles=np.arange(n)*2*pi/n
    radial=np.cos(angles)[:,None]*(r@Y)+np.sin(angles)[:,None]*Z
    fixed,driver=g.names.index('coat'),g.names.index('cone'+label)
    def surround(bands,tile):
        rings=[]; weights=[]
        for depth,radius,w in bands:
            rings.append(c+a*depth+radius*radial)
            weights.append(np.tile([fixed,driver,0,0,1-w,w,0,0],(n,1)))
        uv=np.array([np.c_[.5+.47*radius/6.44*np.cos(angles),.5+.47*radius/6.44*np.sin(angles)]
                     for _,radius,_ in bands])
        g.rings(rings,tile,caps=False,weights=np.array(weights),uv=np.concatenate([uv,uv[:,:1]],axis=1))
    surround([(.32,6.42,0),(.53,6.14,.08),(.70,5.84,.29),(.62,5.53,.6),
              (.24,5.17,.91),(.16,4.97,1.)],TAPE)
    surround([(.16,4.97,1.),(-.06,4.68,1.),(-.62,3.82,1.),(-.87,3.47,1.)],GRILLE)
    g.bone='cone'+label
    g.spin(c,[(-1.39,3.61),(-.68,3.72),(-.44,3.41),(-.18,2.91)],COBALT,ax,19,(False,True))
    g.trim(c-.05*a,2.81,.41,.33,BRASS,ax,19)
    g.spin(c,[(-.4,2.53),(.23,1.91),(.37,1.11)],GRILLE,ax,19)
    g.trim(c+.49*a,1.26,.26,.49,BRONZE,ax,19)
    g.spin(c,[(.21,1.06),(.56,.94),(.74,.64),(.81,.29)],GLOW,ax,17,(False,True))

def carriage(g):
    legs(g)
    for s,label in SIDES:driver(g,s,label)

def pipes(g):
    g.bone='coat'
    g.box([-11.23,0.,7.01],[9.12,21.1,17.19],WOOD,b=.26)
    # A pleated leather wind reservoir links the moving lid to the chest.
    g.bone='reservoir'
    for j in range(5):
        z=15.26+j*.93
        g.hull([-11.23,0.,z],[(-.47,3.77,9.05),(-.04,4.48,10.22),(.47,3.77,9.05)],RIBBON,.21)
    g.box([-11.23,0.,19.74],[9.34,21.16,.92],WOOD)
    g.box([-11.23,0.,19.92],[9.61,21.36,.24],BRASS)
    g.bone='coat'
    g.box([-12.83,0.,6.86],[9.45,43.61,15.47],COBALT,b=.18)
    for z in (1.23,13.97):
        g.box([-12.83,0.,z],[9.84,44.27,1.31],BRONZE,b=.19)
        g.box([-12.83,0.,z],[10.17,44.86,.54],BRASS,b=.19)
    for s,label in SIDES:
        # Register pipes travel inside their bronze sleeves.
        for i in range(4):
            x=-12.71-.44*i
            y=s*(6.21+i*4.46)
            h=[26.8,34.32,31.51,24.12][i]
            c=np.array([x,y,13.91])
            r=rx(-s*(8.8+i*4.73))
            u=r[:,2]
            g.bone='coat'
            g.spin(c,[(-3.,2.22),(.5,2.77),(1.3,2.64),(2.,2.19),(9.,2.1)],BRONZE,r,15)
            for dz in (1.83,7.4):g.drum(c+dz*u,2.36,.93,BRASS,r,15)
            g.bone='pipe'+label+str(i)
            # An open lip, dark bore and pitched mouth cut into the golden wall.
            g.spin(c,[(3.0,1.73),(h-4.11,1.74),(h-2.91,1.84),(h-.37,2.41),
                 (h,2.39),(h,1.98),(h-2.63,1.31)],WEB+16*(i%3),r,17,False,turned=True)
            g.drum(c+u*(h-2.56),1.44,.28,TAPE,r,17,(False,True))
            for dz in (h-3.97,h-.41):g.trim(c+u*(dz+.29),2.07 if dz<h-1 else 2.46,.35,.56,BRONZE,r,17)
            for sign in (-1,1):
                g.box(c+(h-6.71)*u+sign*1.61*X,[.46,2.27,1.01],TAPE,r,b=.2)
                g.box(c+(h-7.49)*u+sign*1.66*X,[.52,2.46,.44],IVORY,r,b=.2)
        # Air hoses curve into a pair of ribbed bellows.
        g.bone='coat'
        p=np.array([-13.04,20.13*s,9.23])
        wood(g,[p,p+6.22*Y*s,p+8.71*Y*s-5*Z,p+7.43*s*Y-9.13*Z,p-10.*Z],
             [1.33,1.07,1.11,1.06,1.31],TAPE,9,.013)
        for z in (9.23,-.77):
            g.drum([-13.04,21.83*s,z],1.42,.96,BRONZE,rx(-90*s),12)
            g.drum([-13.04,22.37*s,z],1.48,.31,BRASS,rx(-90*s),11)
        for z in (3.24,8.91,11.13):
            g.drum([-17.97,s*18.52,z],1.06,1.36,BRASS,FWD,10)
    # Small playable keyboard and a row of illuminated register stops at the rear.
    g.bone='coat'
    g.box([-17.61,.0,6.67],[2.14,27.6,9.14],BRONZE,b=.18)
    g.box([-18.59,0.,6.18],[.26,25.76,6.74],TAPE,b=.16)
    for i in range(14):
        y=(i-6.5)*1.81
        g.bone='key'+str(i%7)
        g.box([-18.34,y,6.18],[1.92,1.71,6.29],IVORY,b=.12)
        g.bone='coat'
        if i%7 not in (2,6):g.box([-19.17,y+.91,7.54],[1.33,.94,3.91],TAPE,b=.12)
    for i in range(3):
        c=np.array([-18.32,(i-1)*5.07,11.81])
        g.bone='coat'
        g.box(c+[.68,0,1.64],[.46,2.47,5.58],TAPE)
        for j in (-1,1):
            g.box(c+[.52,1.17*j,1.64],[.37,.21,5.77],BRASS)
        g.bone='stop'+str(i)
        g.drum(c,1.53,2.8,BRASS,FWD,12)
        g.drum(c-1.62*X,.92,.73,GLOW,FWD,11)

def baton(g):
    g.bone='baton'
    g.spin([0,0,0],[(-3.41,.48),(-2.97,.86),(.71,.76),(2.45,.61)],BRONZE,I,11)
    for z in (-2.87,1.42,2.04):g.drum(Z*z,.91,.39,BRASS,I,10)
    g.spin([0,0,0],[(2.21,.49),(8.6,.39),(21.85,.27)],IVORY,I,11)
    g.spin([0,0,0],[(20.45,.36),(21.38,.91),(22.07,.94),(23.14,.18)],GLOW,I,12)
    g.drum(Z*20.73,.61,.72,BRASS,I,9)

def insignia(g):
    g.bone='crown'
    r=ry(-9.)@rx(-7.)@rz(-8)
    c=np.array([-2.22,0,5.74])+r@np.array([7.94,0.,1.71])
    g.drum(c,1.84,.64,BRONZE,r@FWD,16)
    g.trim(c+r@X*.56,1.88,.27,.64,BRASS,r@FWD,16)
    for j in range(5):
        g.box(c+r@np.array([.34,(j-2)*.44,0.]),[.31,.29,2.44-abs(j-2)*.69],GLOW,r,b=.15)
