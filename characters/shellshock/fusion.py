"""Cross-sections of Shellshock's fused trunk, dorsal column and arm grafts.

Coordinates are relative to the driver's old belt line in unscaled sculpt
space. The sections below it are inside the crawling animal. Binding this
part to the moving torso tag lets the legs and the arms play separate clips.
"""
import numpy as np
from math import sin,cos,pi
from geometry import *
from motion import upper
from form import cord

BONES=list(upper('HUNT',0))

def smooth(u):
    u=np.clip(u,0,1)
    return u*u*(3-2*u)

def blended(names,weights):
    n=len(weights)
    return np.c_[np.tile([BONES.index(k) for k in names]+[0]*(4-len(names)),(n,1)),
                 weights,np.zeros((n,4-len(names)))]

def bind(g,name,side=0,anchor=0.):
    # Every flange of an individual vertebra receives identical weights.
    # The muscle and cartilage between them are allowed to stretch.
    for p,ns,uv,t in g.parts.pop(name,[]):
        x,y,z=p.T
        h=z if anchor==0. else np.full(len(z),anchor)
        belt=smooth((h-.55)/9.3)
        rib=1. if isinstance(side,int) and side!=0 else smooth((y+2.6)/5.2)
        if side<0:rib=0.
        soft=smooth((h-.6)/4.4)*(1.-smooth((h-10.)/6.5))
        if name=='centrum':
            soft*=.24
        elif name=='wall':
            soft*=.71
        elif name=='cloth':
            soft*=.42
        elif name=='strand':
            soft*=.96
        if name=='sternal':
            attrs=blended(('sacrum','spine','sternum'),
                  np.c_[1.-belt,belt*(1.-soft),belt*soft])
        else:
            attrs=blended(('sacrum','spine','rib-1','rib1'),
                  np.c_[1.-belt,belt*(1.-soft),belt*soft*(1.-rib),belt*soft*rib])
        g.parts['spine'].append((p,ns,np.c_[uv[:,:2],attrs],t))

def flesh(g,path,r,tile,*,steps=2,n=9,flat=1.,ref=None,caps=False,phase=.0):
    cord(g,path,r,tile,n,steps,ref=ref,flat=flat,rough=.053,phase=phase,caps=caps)

def thorax(g):
    # front and back contours do not share a centerline. The right iliac
    # crest has slipped towards the jaw. Its lower half flares into the sac.
    rows=[ # z, anterior, posterior, width, lateral dislocation
        (-7.4,5.2,-10.4,5.9,-.3),(-4.7,7.39,-12.3,8.18,-.5),
        (-1.5,8.74,-12.11,9.04,-.83),(.59,8.82,-10.63,8.97,-.97),
        (2.54,7.38,-8.97,8.21,-1.21),(4.49,6.34,-7.12,7.59,-1.13),
        (6.05,5.36,-6.21,7.01,-1.04),(7.78,4.72,-5.57,6.85,-.77),
        (9.26,4.48,-5.11,7.18,-.54),(10.67,4.64,-4.94,7.54,-.36),
        (12.5,4.73,-4.61,8.17,-.23),(14.56,4.72,-4.48,8.8,-.04),
        (15.97,4.32,-4.16,8.9,0.),(16.94,3.88,-3.57,7.51,0.),
        (17.72,3.04,-3.04,4.52,0.),(18.31,2.57,-2.57,3.17,0.)]
    n=[36,28,20][g.level]
    def band(z,front,back,width,y,theta):
        a=np.cos(theta)
        b=np.sin(theta)
        w=np.sin(np.clip((z+5)/22,0,1)*pi)
        split=np.exp(-((theta+.38)/.26)**2)
        fluted=.27*np.sin(9*theta+z*.61)+.18*np.cos(15*theta-.21*z)
        depth=(front+back)*.5+np.sign(a)*abs(a)**.86*((front-back)*.5)
        top=.51*np.sin(3*theta+.14*z)+.33*np.sin(6*theta+.73*z)
        return np.stack([depth+w*(fluted*a-.68*split),
                         y+np.sign(b)*abs(b)**.83*width+fluted*b*w,
                         z+top*w],axis=-1)
    g.bone='wall'
    theta=np.arange(n)*2*pi/n-pi
    g.rings([band(*row,theta) for row in rows],SCAR,caps=False)
    bind(g,'wall')
    # The intact left front of the vest tapers to a diagonal ripped
    # edge, which dives behind the exposed insertions on the right.
    m=[24,18,13][g.level]
    theta=np.linspace(-1.61,2.89,m)
    jag=np.interp(theta,[-1.61,-.97,-.62,-.23,.09,.44,1.01,1.68,2.37,2.89],
                  [15.7,14.52,14.24,11.92,7.6,5.83,6.88,9.1,11.3,15.5])
    jag+=.43*np.sin(14*theta)+.31*np.cos(21*theta)
    g.bone='cloth'
    r=np.array(rows)
    def fabric(h):
        row=[np.interp(h,r[:,0],a) for a in r.T]
        return band(*row,theta)+.23*np.stack([np.cos(theta),np.sin(theta),theta*0],-1)
    dress=np.array([fabric(jag+f*(17.61-jag)) for f in [0,.04,.18,.39,.59,.81,1.]])
    dress[0,:,:2]*=.914
    dress[-1,:,:2]*=.91
    idx=np.arange(m-1)[None,:]+m*np.arange(len(dress)-1)[:,None]
    idx=idx.reshape(-1,1)
    uv=np.stack(np.meshgrid(np.linspace(0,1,m),np.linspace(0,1,len(dress))),-1)
    g.emit(dress.reshape(-1,3),np.concatenate([idx+[0,1,m+1],idx+[0,m+1,m]]),
           texture(CLOTH,uv.reshape(-1,2)))
    bind(g,'cloth')
    column(g)
    cage(g)
    diaphragm(g)
    ruptures(g)

def column(g):
    # A dorsal arch bends through ninety degrees into the crawler's
    # existing caudal vertebrae. Each central canal leans independently.
    path=np.array([[-14.82,-.18,2.09],[-12.13,.14,3.46],[-9.92,.47,4.25],
           [-8.02,.37,5.83],[-6.71,-.07,7.72],[-5.91,-.51,9.92],
           [-5.36,-.54,12.02],[-4.95,-.22,13.99],[-4.51,.16,15.76],
           [-3.81,.2,17.34],[-2.76,0.,18.52]])
    g.bone='wall'
    flesh(g,path,[1.51,1.69,1.68,1.68,1.54,1.51,1.34,1.26,1.12,.93,.69],SCAR,n=11,caps=True)
    for sign in [-1,1]:
        bundle=path.copy()
        heavy=1. if sign<0 else .75
        bundle[:,1]+=sign*np.array([.98,1.86,2.24,2.58,2.44,2.29,2.48,2.66,2.69,1.98,.84])
        bundle[:,0]+=.25
        flesh(g,bundle,np.array([1.,1.4,1.65,1.87,1.67,1.38,1.39,1.41,1.56,.96,.25])*heavy,
              STRIATION if sign<0 else MUSCLE,n=9,flat=.83)
        if g.level<2:
            edge=bundle.copy()
            edge[1:-1,0]-=.79*heavy
            edge[1:-1,1]+=sign*.56
            edge[1:-1,2]+=.69
            edge[0]+=np.array([1.83,0.,-1.64])
            flesh(g,edge,[.16,.51,.78,.5,.48,.61,.34,.44,.56,.39,.11],
                  LIGAMENT if sign>0 else VEIN,n=6,steps=1)
    bind(g,'wall')
    for i,p in enumerate(path[1:-1],1):
        g.bone='centrum'
        D=unit(path[i+1]-path[i-1])
        N=unit(np.cross(D,Y))
        A=unit(np.cross(N,D))
        size=1.2-.046*i
        # Crown and paired articular wings, then an uneven spinous process.
        R=np.stack([A,N,D],axis=1)
        rings=[]
        for z,r,w in [(-.84,.97,.56),(-.53,1.58,.88),(.02,1.04,1.16),(.63,1.49,.9),(.87,1.21,.47)]:
            shape=[(0,1.26),(-.67,.93),(-1.21,.31),(-1.,-.61),(-.53,-.92),
                   (.27,-1.),(1.22,-.51),(1.12,.48),(.56,.92)]
            rings.append([p+size*R@np.array([a*r,b*w,z]) for a,b in shape])
        g.rings(rings,IVORY)
        off=.42*sin(2.3*i)
        height=[3.85,4.08,4.76,3.65,2.87,3.24,3.48,2.81,2.17][i-1]
        flesh(g,[p,p+N*1.16+D*.17,p+N*(height*.71)+A*off+D*.51,
                 p+N*height+A*off*1.69+D*(1.39 if i!=4 else .46)],
              [1.02*size,.87*size,.59*size,.083],IVORY if i%4!=0 else CHITIN,
              n=8,ref=A,flat=.73,caps=True)
        bind(g,'centrum',anchor=p[2])

def cage(g):
    # Unequal costal arches. They run posterior to anterior along the
    # outside obliques, some disappearing into flesh, others broken open.
    rails=[
    [(-9.49,.1,4.53),(-9.21,3.61,4.81),(-7.37,6.91,3.88),(-3.82,8.63,2.45),
     (.1,9.13,1.09),(2.71,9.58,.15),(4.82,10.38,-.83)],
    [(-7.31,.3,6.6),(-7.21,3.52,7.05),(-5.12,6.71,5.98),(-1.29,8.56,4.38),
     (2.14,8.48,2.79),(4.86,8.32,2.45),(6.86,8.97,3.36)],
    [(-6.,.1,9.26),(-6.09,3.26,9.76),(-4.71,5.68,8.68),(-1.2,7.87,7.11),
     (2.22,7.41,5.91),(4.68,6.55,5.58),(6.67,6.51,6.73)],
    [(-5.15,.1,11.6),(-5.47,3.47,11.99),(-3.65,6.83,11.17),(-.13,8.44,9.82),
     (3.12,7.71,8.16),(4.85,5.89,8.31),(6.16,4.43,9.36)],
    [(-4.64,.1,13.91),(-4.73,3.51,14.23),(-3.47,6.88,13.61),(-.52,8.53,12.63),
     (2.71,8.04,11.),(4.28,6.43,10.66),(5.62,4.79,11.83)]]
    for s in (-1,1):
        for i,route in enumerate(rails):
            if s>0 and i==4:continue
            g.bone='arch'
            route=np.array(route)*[1,s,1]
            route[1:,1]-=.95 if s<0 else .6
            if s<0:
                route[3:,2]+=[.4,.6,.15,-.97] if i==1 else [-.27,.11,.73,1.14]
                if i==4:route[-2:]+=[[.33,-.91,.46],[1.19,-.86,1.34]]
            elif i>=2:
                route[-2:]+=[[.11,-1.04,-.4],[.83,-2.36,-2.13]]
            if s<0 and i==2:route[-1]=[7.29,-6.93,8.78]
            if (s,i)==(-1,1):
                route[-2:]=[[4.14,-9.16,4.34],[5.65,-9.11,6.81]]
            if (s,i)==(-1,4):
                route[-1]=[5.32,-7.46,12.31]
            if (s,i)==(1,2):
                route[-3:]=[[1.37,8.07,6.18],[2.78,8.88,7.29],[2.91,8.98,8.86]]
            route[1:4,2]+=np.array([.31,-.14,.34])*sin(i*2.6+s)
            size=[.98,1.07,.86,1.02,.81][i]
            flesh(g,route,np.array([.76,1.01,.87,.78,.66,.46,.091])*size,IVORY,flat=.76,
                  n=9,caps=True,phase=i*.47)
            if g.level!=2:
                under=route[:-1].copy()
                under[1:-1,2]-=1.03
                under[3:,1]-=.24*s
                flesh(g,under,[.36,.83,.77,.69,.52,.19],STRIATION if i%2 else GUM,n=7)
            bind(g,'arch',side=s)
    # A fan of overlapping scapular blades erupts from the right
    # latissimus. They emerge more steeply towards the nape.
    g.bone='strand'
    for i,(x,y,z) in enumerate([(-4.3,-3.51,12.9),(-3.48,-5.59,14.17),(-2.75,-7.63,15.55)]):
        p=np.array([x,y,z])
        flesh(g,[p,p+[-.61,-.81,1.28],p+[-1.32,-1.52,3.09],
                   p+[-2.56,-2.54,4.29],p+[-3.39,-3.2,5.27-i*.61]],
              [1.,1.77,1.46,.76,.094],CHITIN,n=10,steps=2,ref=Y,flat=.52,caps=True)
    bind(g,'strand',side=-1)

def diaphragm(g):
    # The throat continues behind the sternum beneath the last dog tag.
    # Intercostal cords cross the fissure at different depths. The lower
    # sternum pulls to the right where the old vest has split.
    g.bone='sternal'
    for s in (-1,1):
        path=np.array([[8.88,3.53,-1.91],[8.56,3.62,.7],[7.63,3.42,2.58],
               [6.42,2.69,4.38],[5.55,2.59,6.29],[4.89,2.1,8.44],
               [4.47,1.86,10.3],[4.26,2.43,12.24]])
        path[:,1]=path[:,1]*s+[-.35,-.64,-.81,-1.,-1.23,-1.06,-.78,-.36]
        if s>0:path[5:,0]-=1.32
        flesh(g,path,[1.33,1.64,1.53,1.52,1.31,1.27,1.44,1.21],
              STRIATION if s<0 else GUM,n=12,ref=Y,flat=.92)
        ridge=path.copy()
        ridge[:,0]+=[.17,1.26,1.42,1.38,1.09,1.07,1.11,.27]
        ridge[:,1]-=s*.53
        ridge[0,0]-=.9
        flesh(g,ridge,[.36,.67,.73,.57,.49,.33,.47,.082],LIGAMENT if s<0 else INTESTINE,n=7)
        if g.level<2:
            p=path.copy()
            p[1:-1,0]+=.86
            p[1:-1,1]+=s*1.04
            flesh(g,p,[.4,.43,.39,.31,.21,.29,.22,.11],VEIN,n=6)
    for i in range(4):
        x,z=8.83-1.03*i,.87+1.95*i
        flesh(g,[(x-.21,-3.58,z-.06),(x+.17,-1.95,z+.09),
                 (x-.22,-.94,z+.63),(x-.27,.37,z+.78),(x-.68,1.97,z+1.14)],
              [.61,.44,.22,.31,.56],BLOOD if i==1 else MUSCLE,n=7)
    bind(g,'sternal')
    # External obliques spread across the broken ribs, through the
    # lower ammunition loops and straight down into the jaw hinges.
    for s in (-1,1):
        g.bone='strand'
        p=np.array([[7.66,5.82,-1.24],[7.47,6.25,.44],[6.39,6.33,2.64],
                   [4.81,6.34,4.37],[3.77,6.21,6.28],[3.71,6.56,8.68],
                   [3.89,6.52,11.34],[3.37,6.48,13.65]])
        p[:,1]*=s
        if s<0:p[:,1]-=.93
        else:
            p[4:]+=np.array([[.57,-.36,.16],[.96,-1.,-.51],[.37,-1.05,.0],[-.37,-.65,-.32]])
        flesh(g,p,[1.48,1.55,1.39,1.25,1.33,1.18,1.42,1.23],STRIATION,n=10)
        p[1:7,0]+=.92
        p[1:7,1]+=.36*s
        p[0,0]-=1.31
        flesh(g,p,[.21,.78,.41,.37,.54,.31,.59,.11],FASCIA,n=7,caps=True)
        if s<0:
            flesh(g,[(6.97,-5.83,1.8),(6.18,-6.15,4.18),(5.38,-5.2,6.59),
                     (5.38,-4.2,8.62),(5.44,-3.36,10.69),(5.21,-3.71,12.53),
                     (5.64,-5.59,13.42),(4.12,-6.66,14.33)],
                  [.57,.91,1.29,1.69,1.48,.91,.73,.37],MUSCLE,n=10)
            for j in range(3):
                z=6.23+1.79*j
                x=5.29
                y=-5.36+.74*j
                flesh(g,[(x,y,z-.47),(x+1.23,y+.92,z+.07),(x+1.94,y+1.53,z+.83),
                         (x+2.16,y+1.43,z+1.78)],
                      [.78,.64,.44,.084],IVORY,n=8,caps=True)
        else:
            flesh(g,[(5.72,5.67,3.52),(5.69,4.97,5.71),(5.39,4.09,6.67),
                     (5.88,3.26,7.71),(5.56,2.14,8.41),(3.88,.77,9.73)],
                  [.87,1.23,1.04,.68,.46,.38],INTESTINE,n=8)
        bind(g,'strand',side=s)

def ruptures(g):
    # Ruptured vessels follow the pull of the deltoid and fork under
    # the remnants of the right ammunition belt. The last two cords
    # pass through the leather and disappear under the lower clasp.
    g.bone='strand'
    routes=[
        ([(2.71,-6.44,16.26),(4.62,-6.06,15.79),(5.19,-5.52,15.57),
          (6.22,-5.71,14.76),(6.47,-5.18,14.12),(6.21,-4.52,13.41),
          (5.67,-4.64,12.22),(4.71,-4.35,11.82)],
         [.19,.31,.39,.37,.34,.39,.51,.41],MUSCLE),
        ([(2.11,-6.77,16.11),(4.37,-6.33,15.74),(5.65,-6.43,14.62),
          (5.71,-6.19,13.43),(5.26,-6.36,12.77),(4.14,-5.83,12.1)],
         [.25,.29,.26,.14,.26,.41],BLOOD),
        ([(4.89,-2.01,11.48),(5.48,-2.51,11.78),(5.84,-2.72,12.35),
          (6.6,-3.56,13.1),(6.79,-4.33,13.28),(6.41,-4.68,13.81)],
         [.36,.31,.21,.26,.27,.16],FASCIA),
        ([(5.1,-3.83,12.03),(5.26,-2.21,13.44),(5.31,-1.64,14.68),
          (4.99,-2.38,15.92),(4.18,-2.86,16.31)],
         [.72,.44,.41,.27,.14],GUM),
        ([(4.32,-3.11,11.73),(5.64,-3.26,10.04),(6.07,-3.27,8.42),
          (6.79,-4.26,6.83),(6.87,-4.59,5.01),(6.27,-4.98,3.63)],
         [.33,.44,.29,.23,.38,.51],VEIN),
        ([(5.1,-3.57,10.54),(5.59,-4.48,9.54),(5.4,-5.46,9.31),
          (5.79,-6.38,8.38),(5.04,-6.56,7.32)],
         [.34,.21,.18,.14,.29],BLOOD)]
    for j,(path,r,tile) in enumerate(routes):
        if g.level==2 and j not in (0,2,4):continue
        flesh(g,path,r,tile,n=7,caps=True,steps=1 if g.level else 2)
    # Taut strands tear away from the right lip of the open sternum.
    for j in range([4,3,2][g.level]):
        a=1.78*j
        x=8.17-.86*j
        flesh(g,[(x,-3.47,1.1+a),(x+.44,-2.74,1.95+a),
                 (x+.52,-1.84,2.37+a),(x+.51,-1.55,2.58+a)],
              [.37,.28,.13,.073],LIGAMENT if j in (0,3) else GUM,n=6,caps=True)
    bind(g,'strand',side=-1)
    # Fresh fascia undercuts the old left shoulder strap and feeds
    # into the dorsal column, trapping the lower corner of its badge.
    g.bone='arch'
    flesh(g,[(-3.6,2.09,16.97),(-4.39,2.73,15.63),(-5.31,3.06,14.91),
             (-5.88,3.45,13.09),(-6.31,4.37,12.22),(-5.64,5.31,11.45),
             (-4.13,5.12,10.61),(-2.73,4.39,9.53)],
          [.34,.68,.61,.74,.55,.38,.73,.91],GUM,n=8,caps=True)
    flesh(g,[(-4.57,3.17,15.08),(-5.42,3.54,14.21),(-6.28,3.42,12.87),
             (-6.54,4.54,12.1),(-5.79,5.02,11.34),(-3.86,4.27,10.33)],
          [.23,.32,.24,.14,.11,.08],LIGAMENT,n=6,caps=True)
    bind(g,'arch',side=1)

def insertions(g):
    # These cords span three independently driven joints. Proximal
    # fibres follow the thorax, distal hooks disappear into the collar.
    for s,key in [(-1,'r'),(1,'l')]:
        g.bone='graft'
        path=np.array([[-1.82,5.96,14.96],[-2.81,8.15,15.45],[-2.17,10.22,14.38],
                      [-1.16,11.72,12.72],[.42,12.84,10.45],[1.82,13.72,8.24],
                      [3.36,14.32,7.02],[4.84,15.28,7.32],[5.71,14.91,8.21]])
        path[:,1]*=s
        if s==1:
            path=path[3:].copy()
            path[0]+=[1.4,0,-.75]
        flesh(g,path,[.79,1.19,1.27,1.36,1.21,1.12,.98,.65,.21][-len(path):],
              STRIATION if s<0 else MUSCLE,n=9)
        path[1:-1,0]-=.71
        path[1:-1,1]+=.48*s
        flesh(g,path,[.22,.53,.61,.52,.6,.42,.43,.25,.13][-len(path):],LIGAMENT,n=7)
        if s<0:
            flesh(g,[(2.87,-5.78,12.72),(3.26,-7.4,13.55),(3.48,-9.46,14.65),
                     (3.45,-11.24,14.13),(3.3,-11.98,11.9),(3.91,-11.19,10.3),
                     (4.57,-10.53,8.81),(5.54,-10.58,8.37)],
                  [.44,.58,.46,.51,.47,.42,.69,.26],STRIATION,n=8)
        for p,ns,uv,t in g.parts.pop('graft'):
            h=smooth((abs(p[:,1])-6.)/4.14)
            q=smooth((12.85-p[:,2])/5.34)
            attrs=blended(('spine',key+'deltoid',key+'graft'),np.c_[(1-h)*(1-q),h*(1-q),q])
            g.parts['spine'].append((p,ns,np.c_[uv[:,:2],attrs],t))
