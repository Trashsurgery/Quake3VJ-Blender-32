from geometry import *
from motion import rest
from organs import TILES
MUSCLE,FASCIA,GUM,IVORY,STEEL,IRON,CLOTH,LEATHER,BLOOD,VEIN,IRIS,BRASS,SEAL,INTESTINE,MARROW,THROAT=TILES

def curve(g,path,r,tile,n=8,steps=2,rough=.045,**opts):
    r=np.broadcast_to(np.asarray(r,float),len(path))
    g.tube([(*v,w) for v,w in zip(path,r)],tile,n,steps,rough,**opts)

def legs(g):
    g.bone='keel'
    g.lump([-2.,0,-6],[16.,10.3,5.5],BLOOD,18,9,.09)
    for i in range(8):
        j=i%4
        s=1 if i>=4 else -1
        a,b,c=rest(i)
        g.bone='femur'+str(i)
        beyond=unit(c*[.8,1,0])
        g.lump(a,[4.3,3.55,3.9],MARROW,11,7)
        # Proximal muscle with an ivory tendon laid down one edge.
        delta=b-a
        D=unit(delta)
        side=unit(np.cross(D,Z))
        top=unit(np.cross(side,D))
        def u(t,o=0.,z=0.):return a+t*delta+side*o+top*z
        curve(g,[a,u(.19,0,.25),u(.42,0,1),u(.65,0,1.2),u(.89,0,.28),b],
              [3.,3.5,3.26,2.06,1.79,1.87],MUSCLE,12,2,.073)
        curve(g,[u(.1),u(.28,-.35,3.52),u(.55,-.6,3.47),u(.77,-.25,2.35),b],
              [1.4,1.21,.79,.71,1.01],IVORY,8,2)
        if g.level<2:
            curve(g,[a,u(.35,1.9,-1.43),u(.6,1.81,-1.25),b],[1.,1.04,.62,.33],FASCIA,7,2)
            curve(g,[a,u(.21,-1.,-2.68),u(.57,-.52,-2.13),b],[1.1,.97,.76,1.24],VEIN,7)
        g.bone='shin'+str(i)
        d=c-b
        D=unit(d)
        side=unit(np.cross(D,beyond))
        rim=unit(np.cross(side,D))
        def v(t,o=0.,z=0.):return b+t*d+side*o+rim*z
        g.lump(b,[2.25,2.6,2.81],FASCIA,16,10,.069)
        # Ossified blade starts thick and splits into two cords at the ankle.
        curve(g,[b,v(.11,0,1),v(.26,0,2),v(.43,0,2.5),v(.69,.36,1.22),v(.9,.22,.67),c],
              [1.85,2.35,2.01,1.45,1.03,.73,1.],IVORY,10,2,.051)
        curve(g,[b,v(.18,.3,.3),v(.37,.54,.3),v(.57,.45,.62),v(.74,.29,1.16),c],
              [2.06,2.5,1.91,1.33,.85,.56],MUSCLE,10)
        if g.level<2:
            curve(g,[b,v(.19,-1.46,-.25),v(.4,-1.51,.46),v(.62,-.67,1.),c],
                  [1.1,1.42,.97,.74,.43],FASCIA,7,2)
        # Sickles and dark dried tips.
        curve(g,[b,v(-.05,.25,.74),v(-.1,.65,1.68),v(-.16,.43,1.73)],
              [1.8,1.09,.54,.12],IVORY,8,2)
        if j==3:
            center=v(.281,0,1.36)
            front=unit(np.array([.92,s*.7,0.]))
            R=facing(-D,front)
            # Armband around the forward shin. A raised enamel disc faces out.
            g.drum(center,3.73,6.31,CLOTH if s==1 else BLOOD,R,21)
            for offset in (-3.17,3.17):
                g.drum(center+D*offset,3.81,.4,LEATHER,R,21)
                g.drum(center+D*(offset*.888),3.78,.14,BRASS,R,21)
            N=unit(front-D*(D@front))
            radial=unit(np.cross(-D,N))
            B=np.stack([radial,-D,N],axis=1)
            g.drum(center+N*3.56,2.64,.77,IRON,B,24)
            g.drum(center+N*3.96,2.51,.19,SEAL,B,24)
        elif j==0 or (i==2 and g.level!=2):
            for f in [.41,.535]:
                g.drum(v(f,0,1.32),2.86-(f-.41)*4,1.01,LEATHER,facing(D,X),14)
        else:
            for k in range(3-g.level):
                h=.26+.089*k
                curve(g,[v(h,0,3),v(h+.03,-.14,4.27),v(h+.092,-.06,4.97-k*.29)],
                      [1.-.13*k,.57,.09],IVORY,6,1)
        g.bone='claw'+str(i)
        g.lump(c,[1.22,1.25,1.53],MARROW,14,9,.036)
        out=unit(beyond+.32*X)
        curve(g,[c,c+out*.8-1.27*Z,c+out*1.24-2.79*Z,c+out*1.26-4.21*Z,c+out*1.26-5*Z],
              [1.07,1.18,.83,.44,.175],LEATHER,12,2,0.)
        curve(g,[c,c-.8*out-1.04*Z,c-out*1.34-2.83*Z,c-out*1.06-4.31*Z],[.87,.91,.54,.13],IVORY,10)

def torso(g):
    g.bone='coat'
    g.lump([-2.2,0.,3.7],[13.,11.6,9.24],MUSCLE,18,10,.091)
    g.lump([7.61,0.,3.4],[5.02,7.23,12.82],THROAT,22,12,.026)
    g.lump([-7.6,0.,1.03],[9.66,10.12,9.23],BLOOD,19,10,.09)
    for s in (-1,1):
        g.bone='coat'
        # Constricting sleeves rise into two shoulder apertures around the scouts.
        curve(g,[(0,s*9.,6.),(0,s*13.6,8.6),(1.28,s*17.1,9.32),(2.8,s*18.1,12.63)],
              [5.13,5.96,5.4,3.75],LEATHER,14,2,.051)
        g.spin([1.76,s*17.21,9.94],[(-1.2,4.25),(-.9,5.6),(.28,5.62),(.61,4.76)],CLOTH,rx(-s*12),16)
        g.spin([1.76,s*17.21,9.94],[(.29,5.68),(.5,5.69)],BRASS,rx(-s*12),16,False)
        g.lump([.11,s*12.,11.83],[6.1,6.81,6.7],GUM,14,9,.125)
        for n in range(4):
            p=np.array([[-5.,9.6,15.62],[-5.46,12.76,14.08],[-3.,15.68,10.84],
                        [1.46,17.38,10.95],[4.1,15.32,13.6],[5.,12.4,15.6]])*[1,s,1]
            p[:,2]-=n*1.35
            curve(g,p,[1.56,1.3,1.28,1.57,1.34,.91],INTESTINE if n%2 else MUSCLE,9,2,.142)
        for n in range(5):
            z=12.75-n*3.56
            p=np.array([[-8.,s*2.,z],[-11.56,s*6.69,z+.8],[-9.46,s*11.04,z+.91],
                        [-5.,s*12.82,z-.31],[-.84,s*11.3,z-2.5]])
            curve(g,p,[1.67,1.31,1.06,.94,.155],IVORY,9,2,.063)
            curve(g,p-[0.,0.,1.2],[1.77,1.86,1.67,1.32,.54],GUM,8,2,.132)
        from hands import hand
        hand(g,1 if s<0 else 2,s)
        g.bone='jaw'+str(s)
        def at(z,forward=0.,out=0.):
            w=np.sqrt(max(.05,1.-((z-3.1)/12.5)**2))
            return np.array([10.94+w*3.12+forward+.21*sin(z),s*(2.1+2.76*w+out),z])
        levels=np.linspace(-8.56,14.54,14)
        curve(g,[at(z,-2.12,1.69) for z in levels],[3.1+sin(z)*.18 for z in levels],GUM,13,2,.083)
        curve(g,[at(z,.17,.58) for z in levels],1.54,MUSCLE,12,2,.08)
        for j,z in enumerate(np.linspace(-7.51,13.46,12)+s*.46):
            r=1.22+.13*cos(3.1*j+s)
            reach=3.64+.96*sin(j*1.7+s)
            # Teeth arch back from the lures at the base of the mouth.
            opening=max(0.,1.-max(0.,abs(z-1.6)-3.8)/3.8)
            reach=reach*(1.-opening)+(2.08+.27*sin(j*1.7+s))*opening
            curve(g,[at(z,-.07,.41),at(z,1.43,.1),at(z,2.01,-1.64+.68*opening),at(z+.38,1.57,-reach)],
                  [r,r*.83,.69,.104],IVORY,8,2,.048)
            if j%2==0:
                p=at(z,-4.1,5.)
                curve(g,[p-X*4.,p,p+2.61*X+2.*Z,p+4.1*X+2.44*Z],[1.09,1.27,.55,.117],IVORY,8,2,.043)
        for j in range(3):
            p=at(-7.94+1.1*j,.1,1.9)
            curve(g,[p,p-.9*Z,p-3.1*Z,p-(3.76+1.61*j)*Z],[.46,.33,.14,.18],BLOOD,7,2)
        for j in range(5):
            g.bone=f'filament{s}_{j}'
            width=1.41-j*.164
            curve(g,[[0.,s*.84,0],[1.61,s*.84,0],[3.18,s*.84,0]],[width,width*.963,width*.88],FASCIA,10,2)
            g.lump([3.18,s*.84,0.],[width]*3,GUM,9,6,.066)
            if j==4:
                g.lump([3.18,s*.84,0.],[1.98,1.79,1.81],GUM,12,7,.055)
                g.spin([4.54,s*.84,.34],[(0.,1.42),(.42,1.35),(.96,.87)],IRIS,FWD,16)
