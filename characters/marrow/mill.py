"""Widescreen cathode ray tube, jaw linkage, carriage and 24-tooth cutter."""
from math import sin,cos,pi
from geometry import *

def monitor(g,panel):
    # Build the casting and the rubber seal around one continuously curved
    # faceplate. Use matching ring counts to keep the rebate shut at each LOD.
    n=(40,28,20)[g.level]
    a=np.arange(n)*(2*pi/n)
    def ring(x,w,h):
        def curve(t):return np.sign(t)*np.abs(t)**.46
        return np.stack([np.full(n,x),w*curve(np.cos(a)),h*curve(np.sin(a))],axis=1)
    def rim(tile,*rows):
        g.rings([ring(*row) for row in rows],tile,caps=False)
    rim(IRON,(4.56,11.07,5.54),(5.8,11.94,5.95),(7.36,11.82,5.85),(7.85,11.55,5.59))
    rim(STEEL,(7.85,11.55,5.59),(8.0,11.36,5.41),(8.0,10.77,5.13),(7.86,10.58,4.97))
    rim(LEATHER,(7.86,10.58,4.97),(7.72,10.41,4.83),(7.32,10.14,4.54))
    rim(BRASS,(7.32,10.14,4.54),(7.3,10.,4.47),(7.18,9.96,4.39))
    for s in (-1,1):
        for z in (-1,1):
            g.drum([8.,s*10.86,z*2.63],.27,.24,IRON,FWD,6)
    # Map the front orthographically so both eyes stay round on the glass.
    steps=(5,4,3)[g.level]
    points=[ring(7.18+.91*(1-t*t),9.96*t,4.39*t) for t in np.arange(steps,0,-1)/steps]
    pts=np.vstack([*points,[8.09,0,0]])
    tris=[]
    for k in range(steps):
        for j in range(n):
            x=k*n+j
            y=k*n+(j+1)%n
            if k+1<steps:tris.extend([(x,y,y+n),(x,y+n,x+n)])
            else:tris.append((x,y,steps*n))
    uv=np.column_stack([.25+.0229*pts[:,1],.875-.0258*pts[:,2]])
    normals=unit(np.column_stack([np.ones(len(pts)),pts[:,1]*.016,pts[:,2]*.088]))
    panel.emit(pts,tris,uv,normals)

def cabinet(g):
    g.bone='visor'
    g.drum([-2.,0,-5.44],6.53,5.11,LEATHER,I,16)
    g.hull([0.,0.,0.],[(-6.42,4.51,9.47),(-4.69,6.11,10.94),(4.61,6.11,11.41),(5.8,5.43,10.67)],CLOTH,.28)
    g.hull([0.,0.,0.],[(5.34,6.63,11.95),(6.11,6.76,12.11),(6.72,6.16,11.25)],IRON,.22)
    g.box([3.31,0.,6.67],[10.3,22.6,1.48],CLOTH,ry(-6),b=.27)
    g.box([7.94,0.,6.68],[1.8,22.1,.91],STEEL)
    panel=Geometry(g.level)
    panel.bone=g.bone
    monitor(g,panel)
    g.box([-6.08,0,.1],[1.4,13.58,8.44],IRON)
    for z in (-3,-1.5,0,1.5,3):
        g.box([-6.81,0.,z],[.98,11.3,.68],STEEL,ry(-23))
    for s in (-1,1):
        R=rx(-90*s)
        g.drum([-.93,10.9*s,0],4.24,3.1,IRON,R,16)
        g.drum([-.93,12.6*s,0],3.56,.96,STEEL,R,14)
        g.drum([-.93,13.2*s,0],2.64,.76,CLOTH,R,13)
        g.drum([-.93,13.72*s,0],1.28,.55,BRASS,R,6)
        g.tube([[-3.,s*7.81,-3.2,1.88],[-5.,s*10.21,.64,1.64],[-3.,s*10.6,5.,1.44],
                [-4.61,s*9.2,8.31,1.07],[-8.04,s*9.81,10.69,.18]],SINEW,9,3,.13)
        g.tube([[-1.,s*8.81,4.1,1.22],[-1.,s*9.,7.52,1.31],[-2.31,s*7.21,10.96,.16]],IVORY,9,2,.05)
    names=['visor','tag_lamp']
    return [*g.batches('resonator',names),*panel.batches('screen',names)]

def cutter(g):
    g.bone='rotor'
    R=rx(90)
    g.spin(np.zeros(3),[(-.62,9.81),(-.42,11.15),(.42,11.15),(.62,9.81)],STEEL,R,36)
    rng=np.random.default_rng(641)
    for s in [-1,1]:
        B=rx(-90*s)
        g.trim(Y*s*.69,9.83,.21,.17,IRON,B,32)
        g.drum(Y*s*.72,5.84,.42,IRON,B,24)
        g.drum(Y*s*.98,4.98,.39,CLOTH,B,24)
        g.drum(Y*s*1.26,3.51,.91,BRASS,B,16)
        for j in range(6):
            a=j*pi/3
            n=X*cos(a)+Z*sin(a)
            g.drum(Y*s*.65+7.87*n,.87,.23,LEATHER,B,12)
            if g.level<2:g.drum(Y*s*1.15+4.21*n,.39,.41,STEEL,B,6)
        # Clots stuck to one side make rotation legible at low frame rates.
        for j in [1,6,8,9,17,22]:
            a=j*pi/12
            R=ry(-a*180/pi)
            g.lump(Y*s*.606+R@(X*9.21),[rng.uniform(1.24,1.99),.174,rng.uniform(.27,.62)],BLOOD,8,4,.15,R)
    for j in range(24):
        a=j*pi/12
        R=ry(-a*180/pi)
        tile=BLOOD if j in [1,2,6,8,9,10,17,22] else STEEL
        # Individual raked teeth extruded through the plate.
        outline=np.array([[10.61,-.71,-1.18],[13.57,-.71,-2.07],[11.81,-.71,.64],[10.61,-.71,1.04]])@R.T
        back=outline+1.42*Y
        g.polygon(outline,tile)
        g.polygon(back[::-1],tile)
        for i in range(4):
            k=(i+1)%4
            g.polygon([outline[i],back[i],back[k],outline[k]],tile if i!=2 else IRON)

def mill(g):
    g.bone='core'
    g.lump([9.,0,1.2],[9.41,11.67,11.56],MUSCLE,25,16,.069)
    g.lump([13.6,0.,.1],[4.51,10.77,10.36],THROAT,25,14,.045)
    g.box([5.,0,9.6],[16.,22.2,4.91],IRON,b=.32)
    g.drum([9.,0.,12.],7.8,3.01,CLOTH,I,21)
    rng=np.random.default_rng(812)
    for s in [-1,1]:
        g.bone="core"
        M=rx(-90*s)
        g.drum([11.,11.31*s,.6],5.27,5.56,IRON,M,17)
        g.drum([11.,14.18*s,.6],4.63,.92,CLOTH,M,17)
        g.drum([11.,14.86*s,.6],2.51,.79,STEEL,M,12)
        g.drum([11.,15.36*s,.6],1.52,.92,LEATHER,M,6)
        g.tube([[-18.,9.8*s,5.6,1.04],[-12.3,16.2*s,3.26,1.14],
                [-2.,16.62*s,-.9,1.15],[6.8,16.11*s,.18,1.31],[11.,12.91*s,3.5,1.06]],LEATHER,8,3,.041)
        for i in range(3):
            p=np.array([-.92-3.1*i,15.41*s,1.3])
            g.tube([[*(p-X*.7+Z*2.1),.34],[*(p+Y*s*1.77+Z),.34],[*(p+Y*s*1.6-Z*2.56),.34],[*(p-Z*4),.34]],STEEL,7,2)
        g.bone='jaw'+str(s)
        g.tube([[10.,s*9.,1.,4.37],[16.,s*9.6,1.3,3.52],[20.,s*10.,.51,3.91],[24.,s*9.4,-1.,2.9]],
               MUSCLE,12,3,.1)
        # Two independent jaws on the outside of the sliding axle.
        def jaw(z,d=0.,off=0.):
            k=np.sqrt(max(.01,1.-(z/12.56)**2))
            return np.array([20.46+4.94*k+d-.2*z,s*(6.4+3.14*k+off),z])
        zs=np.linspace(-11.2,10.26,11)
        g.tube([[*jaw(z,-.72),2.22+.27*sin(z)] for z in zs],GUM,15,3,.057)
        g.tube([[*jaw(z,.55,-.8),1.41] for z in zs],BLOOD,12,3,.053)
        for i,z in enumerate(zs):
            z+=rng.uniform(-.28,.28)
            a=jaw(z,1.,-.69)
            # Keep the centre fangs clear of the brass axle even on the windup.
            l=min(rng.uniform(2.3,3.76),2.26+.027*z*z)
            g.lump(a,[1.27,1.74,1.51],MUSCLE,11,7,.047)
            g.tube([[*a,1.13],[*jaw(z*.97,2.34,-1.24),.97],[*jaw(z*.92,3.18,-l*.81),.64],
                    [*jaw(z*.885,3.53,-l-.05),.34],[*jaw(z*.84,3.56,-l-.48),.08]],IVORY,12,3,.021)
        for j in range(3):
            a=jaw(-8.9+j*2.11,.92,0.)
            g.tube([[*a,.52],[*(a-2.3*Z),.23],[*(a-Z*(3.1+j*1.93)),.15]],BLOOD,7,2)
        # Inner strip of flesh sewn onto the wood.
        for j in range(3):
            z=-3+j*3.26
            a=jaw(z,-.75,1.43)
            g.tube([[*a,1.25],[*(a-4.86*X+Y*s*1.73+Z),1.08],[*(a-9.3*X+1.3*Z),.51]],FASCIA,7)
        g.bone='core'
        g.drum([15.9,3.51*s,.47],1.78,14.1,IRON,FWD,14)
        g.drum([21.8,3.51*s,.47],1.93,1.39,CLOTH,FWD,14)
        g.bone='carriage'
        g.drum([-12.37,3.52*s,0],.88,24.68,STEEL,FWD,12)
        g.drum([0,3.26*s,0],2.4,3.18,IRON,M,14)
        g.drum([0,4.92*s,0],1.67,.86,BRASS,M,12)
        g.drum([0,5.4*s,0],.84,.62,LEATHER,M,6)
    cutter(g)
    # Reduce disc runout under the lower visor without scaling the axle or changing the spin.
    for p,n,uv,t in g.parts['rotor']:
        if np.min(np.hypot(p[:,0],p[:,2]))>6.:
            p[:,[0,2]]*=.945
            n[:,[0,2]]/=.945
            n[:]=unit(n)
