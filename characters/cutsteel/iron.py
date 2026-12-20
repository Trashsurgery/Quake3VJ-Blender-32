"""Temple castings, caged shoulder speakers, jade bell and twisted pine."""
from form import *

def bell(g):
    # Rings, hanging horned casting and the covered ECG.
    g.bone='tag_bell'
    g.drum([0,0,0],.59,4.05,BRASS,rx(90),12)
    for s in (-1,1):
        g.stud([0,2.12*s,0],.653,.201,BRASS,rx(-90*s),12,PIN)
        cord(g,[[0,1.77*s,0],[-.1,2.61*s,-1.07],[-.21,2.53*s,-3.45],[-.33,1.87*s,-4.4]],
             .39,GOLD,9,3)
    p=np.array([0,0,-6.51])
    g.lump(p,[3.84,4.68,4.38],JADE,20,13,.073)
    g.drum([0,0,-2.8],2.74,1.52,GUN,I,18,'top')
    g.trim([0,0,-2.04],2.8,.34,.68,BRASS,I,20)
    g.trim([0,0,-2.94],3.01,.41,.34,GOLD,I,20)
    # Resonator on the reverse of the jade casting, clear of the front glass.
    T=rz(180)@FWD
    g.drum([-3.42,0,-6.6],2.09,1.,GUN,T,18,'top')
    g.trim([-4.066,0,-6.6],2.18,.34,.66,BRASS,T,18)
    g.plate([-3.96,0,-6.6],3.62,3.62,PORT,T)
    for s in (-1,1):
        cord(g,[[.1,3.45*s,-5],[.12,4.75*s,-3.87],[.55,5.21*s,-2.21],[1.44,5.07*s,-.51]],
             [1.06,.83,.61,.07],BONE,10,3,rough=.09)
        collar=facing(np.array([.23,.64*s,1.1]))
        g.spin([.15,4.51*s,-4.08],[(-.48,1.04),(.04,1.11),(.33,.914)],BRASS,collar,12,False)
        g.lump([2.82,1.69*s,-5.53],[1.32,1.38,.87],RUBBER,13,8,0.,rx(s*20))
        g.lump([3.59,1.63*s,-5.53],[.85,.94,.532],HOT,12,6,0.,rx(s*19))
        cord(g,[[2.17,3.23*s,-4.17],[3.35,2.21*s,-4.44],[4.18,.72*s,-4.94],[4.11,.04*s,-5.21]],
             [.25,.58,.56,.412],JADE,10,3,rough=.075)
        cord(g,[[2.4,3.41*s,-5.19],[2.94,3.64*s,-6.94],[2.42,3.18*s,-9.33],[.36,2.6*s,-10.24]],
             [1.01,.87,.68,.42],JADE,9,2)
        g.bone='tassel'
        for j in range(2):
            pos=np.array([2.14-j*1.13,(1.67-.58*j)*s,-9.66])
            cord(g,[pos,pos+[-.44,-s*.37,-2.6],pos+[.1,s*.41,-4.3+j*1.49]],[.61,.35,.14],FLESH,7,3,caps='top')
        g.bone='tag_bell'
    g.stud([4.62,0,-5.01],.49,.23,BRASS,FWD,10,PIN)
    g.box([2.875,0,-7.91],[2.99,6.49,3.86],RUBBER,b=.27)
    # Convex phosphor glass. UV v is a function of glass height only.
    cols,rows=[(11,7),(8,5),(6,4)][g.level]
    u,v=np.meshgrid(np.linspace(-1,1,cols),np.linspace(-1,1,rows))
    p=np.stack([4.397+.32*(1.-.61*u*u-.39*v*v),3.007*u,-7.92+1.62*v],axis=2)
    uv=np.stack([.5+.5*u,.5-.5*v],axis=2)
    f=[a for j in range(rows-1) for i in range(cols-1) for k in [j*cols+i]
       for a in ((k,k+1,k+cols+1),(k,k+cols+1,k+cols))]
    g.emit(p.reshape(-1,3),f,texture(SCOPE,uv.reshape(-1,2)))
    for sign in (-1,1):
        points=[[3.54,sign*2.89,-6.36],[4.32,sign*3.16,-7.91],[3.61,sign*2.83,-9.46]]
        cord(g,points,.52,FLESH,8)
        cord(g,[(4.31,sign*2.91,-6.29),(4.56,sign*2.98,-7.92),(4.31,sign*2.91,-9.55)],.148,BRASS,7)
        z=-7.92+sign*1.71
        cord(g,[[3.4,-2.96,z],[4.23,-2.12,z],[4.43,0,z],[4.21,2.26,z],[3.56,3.02,z]],
             [.64,.52,.48,.54,.54],JADE,8)
        for j in range(5):
            offset=(j-2)/2
            a=np.array([4.63-.21*offset*offset,-2.38+1.19*j,z+.123*sign])
            length=([1.64,.93,.77,.98,1.48] if sign>0 else [1.39,.69,.93,.78,1.54])[j]
            d=.09*sin(1.8*j+sign)
            cord(g,[a,a+[.214,d,-.46*sign],a+[.27,d*2,-.71*length*sign],
                   a+[.22,-.123*offset,-length*sign]],
                 [.325,.303,.22,.067],BONE,7,1,caps='top')
def breast(g):
    """A single moving yin-yang cap under the heavy brass rim."""
    g.bone='spine'
    c=np.array([7.43,0.,11.61])
    g.drum(c-2.45*X,5.1,2.2,GUN,FWD,26,False)
    g.spin(c,[(-2.12,4.75),(-1.41,5.57),(-.2,5.57),(.07,5.13),(.13,4.37),(-.91,4.01)],GUN,FWD,30,False)
    g.trim(c+.19*X,5.39,.57,.64,BRASS,FWD,30)
    g.trim(c+.24*X,4.62,.24,.51,GOLD,FWD,32)
    g.spin(c,[(-.13,4.52),(.12,4.04),(.12,3.9),(-.24,3.71),(-1.2,2.28)],CONE,FWD,28,False)
    for j in range(12):
        a=pi*j/6
        g.drum(c+[.24,5.08*cos(a),5.08*sin(a)],.21,.26,STEEL,FWD,6,'top')
        if abs(sin(a))>.46:
            b=c+[.41,4.34*cos(a),4.34*sin(a)]
            cord(g,[b,b-X*.1+np.array([0,-.56*cos(a),-.56*sin(a)]),b+X*.04+np.array([0,-1.21*cos(a),-1.21*sin(a)])],
                 [.41,.34,.087],BONE,7,2,caps='top')
    g.bone='cone'
    g.drum(c-1.01*X,2.77,1.77,RUBBER,FWD,28,'top')
    badge(g,c-.13*X,2.53)

def pauldrons(g):
    for s in (-1,1):
        g.bone='spine'
        R=rz(s*27)
        c=np.array([.2,s*10.34,15.93])
        g.hull(c,[(-2.96,2.88,4.1),(-1.11,4.02,4.93),(2.88,4.11,4.8),(4.32,2.49,3.97)],TEAM,.32,R)
        g.box(c+3.58*Z,[7.81,9.76,.68],BRASS,R,b=.26)
        g.box(c+4.13*Z,[6.99,9.31,.74],CLOTH,R,b=.26)
        # Lacquer crown seat, keeper bolts and rails along the rear face.
        g.plate(c+4.518*Z,8.37,5.88,ENAMEL,R@rz(90))
        for i in [-1,1]:
            for j in [-1,1]:
                g.drum(c+R@[2.94*i,3.96*j,4.52],.219,.16,BRASS,I,6,'top')
            g.box(c+R@[-4.05,3.48*i,.54],[.36,.53,5.69],BRASS,R,b=.23)
        g.plate(c+R@[-4.142,0,.65],5.91,3.87,PORT,R@rz(180)@FWD)
        center=c+R@[4.81,0,.72]
        g.drum(center-R[:,0]*.91,3.63,1.96,GUN,R@FWD,24,False)
        g.trim(center+R[:,0]*.34,3.59,.46,.77,STEEL,R@FWD,22)
        g.trim(center+R[:,0]*.41,3.08,.21,.49,GOLD,R@FWD,22)
        g.spin(center,[(-.2,3.21),(.21,2.71),(-.21,2.16),(-.76,.61)],CONE,R@FWD,20,False)
        g.bone=('l' if s>0 else 'r')+'driver'
        g.spin(center,[(-.83,.87),(-.2,1.21),(.09,.94)],BRASS,R@FWD,16,'top')
        g.drum(center+.106*R[:,0],.611,.12,HOT,R@FWD,14,'top')
        g.bone='spine'
        for i in [-1,1]:
            for j in [-1,1]:
                a=center+R@[.36,i*2.28,j*2.3]
                if g.level<2:g.stud(a,.29,.16,BRASS,R@FWD,8,PIN)
        for j in (-1,0,1):
            g.box(center+R@[.786,0,j*1.42],[.421,7.03-abs(j)*.58,.34],STEEL,R)
            for i in [-1,1]:
                end=center+R@[.56,i*(3.35-abs(j)*.29),j*1.42]
                if g.level==0:
                    g.box(end,[.95,.48,.58],BRASS,R,.24)
                else:
                    g.plate(end+R[:,0]*.46,.47,.52,BRASS,R@FWD)
        for j in range(3):
            loc=c+R@[0,s*(4.49+.38*j),1.71-j*1.2]
            plate=R@rx(s*18)
            g.box(loc,[6.42-j*.27,1.,1.65],CLOTH,plate)
            g.plate(loc+plate@[0,s*.526,0],5.96-j*.27,1.15,ENAMEL,plate@rx(-s*90))
            g.box(loc+plate@[0,.48*s,-.51],[6.34-.27*j,.24,.37],BRASS,plate)
        cord(g,[c+[-1,2*s,1],c+[-4.69,3.04*s,2.22],[-7,8.2*s,15.67],[-6.2,4.4*s,10.],
                [-5.,2.6*s,10.3]],.54,RUBBER,8,3)
        cord(g,[[-.11,5.13*s,3.71],[2.22,5.41*s,5.03],[3.21,6.79*s,9.12],[3.76,7.91*s,13.74]],
             [.51,.49,.43,.54],RUBBER,8,3)
    breast(g)

def needles(g,origin,along,across,tile):
    # A slight fold along each midrib gives the two sides different light.
    up=unit(np.cross(along,across))
    p=[]
    for u in [0.,.47,1.]:
        for v in [-1.,0.,1.]:
            p.append(origin+along*u+across*v+up*(.105*abs(v)-.052)*np.linalg.norm(across)
                     +Z*(.38*sin(pi*u)))
    p=np.array(p)
    n=unit(np.array([up-.091*v*unit(across)+.20*Z for u in range(3) for v in [-1.,0.,1.]]))
    st=texture(tile,np.array([[u,v] for u in (0,.47,1.) for v in (0.,.5,1.)]))
    t=np.array([(k,k+3,k+4) for k in [0,1,3,4]]+[(k,k+4,k+1) for k in [0,1,3,4]])
    g.emit(p,t,st,n)
    g.emit(p,t[:,::-1],st,-n)


def pine(g):
    # Curving, windswept trunk winds out of a brass-backed carrying pot.
    g.bone='spine'
    g.hull([-5.91,0,10.71],[(-3.38,1.83,4.16),(2.77,2.98,6.14),(3.66,3.26,6.42)],TEAM,.28)
    g.box([-5.98,0,14.6],[6.61,13.08,1.14],BRASS,b=.28)
    back=rz(180)@FWD
    g.drum([-8.41,0,11.68],2.11,1.21,BRASS,back,18,'top')
    badge(g,[-9.06,0,11.68],1.86,back)
    for s in [-1,1]:
        cord(g,[(-8.87,s*4.95,14.56),(-8.58,s*4.32,12.54),(-7.96,s*3.28,7.75),
                (-6.41,s*2.,7.3)],[.29,.31,.24,.21],BRASS,7,2,caps=False)
        g.stud([-9.35,s*4.93,14.61],.39,.13,BRASS,back,8,PIN)
    g.bone='pot'
    trunk=np.array([[-6,0,13.4],[-7.68,-1.3,17.4],[-8,1.62,20.8],[-8.3,.54,23.41],
                    [-8.38,-4.64,27.21],[-8.84,-6.71,31.68],[-9.14,-4.19,35.42],[-8.96,-.86,37.2]])
    cord(g,trunk,[2.6,2.06,1.88,1.76,1.28,.98,.64,.22],BARK,14,3,rough=.22)
    for s in (-1,1):
        cord(g,trunk+np.array([[-1,s*1.5,0],[-1,s*1.3,0],[-1,s*.98,0],[-1,s*.88,0],
                                [-.96,s*.64,0],[-.6,s*.39,0],[-.41,s*.19,0],[-.1,0,0]]),
             [.91,.68,.6,.56,.41,.36,.21,.112],BARK,8,2,rough=.16)
    rng=np.random.default_rng(9706)
    for j,(i,y,z,scale) in enumerate([(2,13,24,.88),(3,9,26.7,.89),(4,-15.7,26.51,1.),
            (5,-12.6,31.88,.87),(6,3.66,34.53,1.2),(7,-3.21,37.6,.84),(6,-7.82,36.53,.93)]):
        tip=np.array([-8+2.14*sin(j*2),y,z])
        origin=trunk[i]
        cord(g,[origin,.48*origin+.52*tip-Z*1.26,tip-Z*.3,tip+Z*.42],
             [1.08,.68,.41,.16],BARK,8,2,rough=.22)
        # Seed each branch independently so the foliage matches across levels.
        rng=np.random.default_rng(9706+j*17)
        n=[13,10,7][g.level]
        for k in range(n):
            a=2*pi*k/n+.39*j
            d=np.array([cos(a),sin(a),rng.uniform(-.1,.38)])
            e=np.array([-sin(a),cos(a),.48*(-1)**k])
            length=scale*rng.uniform(5.,8.2)
            needles(g,tip-.46*d+Z*rng.uniform(-.46,.31),length*d,e*length*.53,SPRUCE)
            if k%3==0 and g.level<2:
                shoot=tip+length*d*.64
                cord(g,[tip-.12*Z,.35*shoot+.65*tip+.49*Z,shoot],[.34,.24,.086],BARK,5,1)
