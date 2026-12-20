"""Kerf, a rooted forestry automaton built around a gutted PA cabinet."""
from math import pi,cos,sin
import numpy as np
from geometry import *
from roots import roots,crown,axis,strand
from saw import saw
from motion import upper,ARM_LENGTH

def splinter(g,a,b,size,tile,rng):
    d=b-a
    n=axis(d)[:,0]
    strand(g,[a,a+.51*d+n*size*.32,b],[size,size*.69,rng.uniform(.12,.48)*size+.031],tile,7,2,rough=.13)

def monitor(g):
    # The heart monitor sits behind the living edge of the split.
    rng=np.random.default_rng(48)
    r=FWD
    u,v,n=r.T
    origin=n*10.73
    def pos(a,b,d):return origin+r@[a,b,d]
    g.box(pos(0,0,-1.34),[13.28,9.13,5.41],IRON,r,.33)
    g.box(pos(0,0,.97),[12.29,8.46,1.3],BRASS,r,.31)
    g.box(pos(0,0,1.57),[11.76,8.04,.49],CABLE,r,.31)
    # Curved glass with cut corners.
    pts,st=[],[]
    for j,y in enumerate(np.linspace(-1,1,9)):
        for x in np.linspace(-1,1,13):
            pts.append(pos(5.34*x*(1.-.103*y**6),3.47*y*(1.-.141*x**6),2.69-.414*(x*x+y*y)))
            st.append((.5+.5*x,.5-.5*y))
    tr=[tri for j in range(8) for i in range(13*j,13*j+12) for tri in [(i,i+1,i+14),(i,i+14,i+13)]]
    g.emit(pts,tr,texture(CRT,st))
    # Equally spaced horizontal and vertical spans with curved corners.
    side=[12,10,8][g.level]
    h=np.linspace(-1.,1.,side,endpoint=False)
    x=np.r_[h,h*0+1,-h,h*0-1]
    y=np.r_[h*0-1,h,h*0+1,-h]
    a=np.arctan2(y,x)
    X1=x*(1-.104*y**6)
    Y1=y*(1-.15*x**6)
    def rim(rows,tile,motion=False):
        bands=[]
        weights=[]
        for w,l,depth,rough in rows:
            d=rough*(.28*np.cos(9*a)+.107*np.sin(17*a)-.14*np.sin(5*a))
            bands.append([pos((w+e)*xx,(l+e)*yy,depth-.31*(xx**2+yy**2-1)+e*.7)
                          for xx,yy,e in zip(X1,Y1,d)])
            weights.append([[*[0,0],0,0,(1+b)*.5,(1-b)*.5,0,0] for b in y])
        g.rings(bands,tile,caps=False,weights=None)
    rim([(5.98,4.06,1.44,0),(5.78,3.81,2.48,0),(5.23,3.32,2.22,0),(5.14,3.25,1.57,0)],BRASS)
    rim([(7.49,5.,-.91,.64),(8.06,5.74,.81,.9),(7.62,5.48,2.29,.85),
         (6.71,4.77,2.97,.51),(5.86,4.01,2.93,.4),(5.39,3.57,2.24,.12),(5.36,3.54,1.42,0)],GUM,True)
    # Flattened enamel crowns with crooked necks and chipped tips.
    def fang(x,y,dx,dy,L,w,j,broken=False):
        g.bone='palm'
        along=u*dx+v*dy
        tangent=np.cross(n,along)
        root=pos(x,y,2.61)
        tilt=rng.uniform(-.35,.36)
        if g.level!=2 or L>1.9:
            strand(g,[root-.34*along-1.02*n,root-.13*along+.035*n,root+.32*along+.39*n],
                   [w*1.39,w*1.27,w*1.01],GUM,9,1,rough=.08)
        curve=[]
        for t,radius,bend,lift in [(0.,.78,0.,0.),(.20,1.,.13,.61),(.48,.78,.21,.89),
                      (.79,.43,.14,.87),(1.,.11,0,.68)]:
            if g.level and t==.79:continue
            if g.level==2 and t==.48:continue
            if t==1:radius=.48 if broken else .09
            loc=root+along*(L*t)+tangent*(tilt*t+(-1)**j*w*bend)+n*lift
            curve.append((*loc,max(.075,radius*w)))
        g.tube(curve,IVORY,8,1,.071,ref=tangent,phase=j*.74,flat=.77)
    for s in [-1,1]:
        for j,x0 in enumerate([-4.31,-2.83,-1.24,.32,2.25,4.03]):
            if s==-1 and j==3:continue
            L=([1.62,2.51,1.54,1.19,2.26,1.66] if s==1 else [2.11,1.48,1.74,0,1.38,2.16])[j]
            fang(x0+rng.uniform(-.09,.09),s*(4.28-.2*(abs(x0)/4)**3+rng.uniform(-.08,.11)),
                 -.041*x0,-s,L,rng.uniform(.57,.79),j,j==3 or s<0 and j==1)
        for j,b in enumerate([-2.78,-1.44,-.11,1.33,2.71]):
            length=[1.09,1.53,2.04,1.76,1.22][j]+rng.uniform(-.2,.2)
            fang(s*(6.12-.04*b*b),b,-s,-.16*b,length,rng.uniform(.52,.67),j,s<0 and j==3)
        if g.level!=2:
            for j,z in enumerate([-.93,1.06]):
                g.bone='palm'
                strand(g,[pos(s*7.51,z,.53),pos(s*8.22,z,1.83),pos(s*7.63,z+.19,2.9),
                          pos(s*6.86,z+.2,3.21),pos(s*6.53,z+.26,2.46)],.137,STEEL,6,2,rough=0)

def head(g):
    # Welded box casting with a wide rolled lid and paired hooded inspection lamps.
    g.bone='canopy'
    g.hull((0,0,0),[(.12,2.73,3.26),(1.22,3.38,4.1),(7.72,3.68,4.3),(8.36,3.31,4.)],PAINT,.23)
    g.box((.05,0,7.78),(8.53,9.41,.8),IRON,b=.26)
    g.hull((0,0,0),[(8.07,4.23,4.59),(8.6,4.15,4.42),(9.04,3.09,3.56,-.39)],PAINT,.26)
    g.box((3.54,0,5.34),(1.56,8.11,4.26),IRON,b=.21,front=CABLE)
    g.box((4.12,0,7.39),(2.92,8.83,.67),STEEL,ry(6),b=.16)
    g.box((3.49,0,2.23),(2.75,6.75,3.17),PAINT,b=.31,front=VENT)
    g.box((4.62,0,2.28),(.62,5.04,2.73),IRON,front=CABLE)
    if g.level<2:
        for i in range(-2,3):
            g.box((5.08,.93*i,2.24),(.4,.4,2.69),STEEL,ry(8))
    g.box((4.15,0,.86),(2.44,6.56,.59),PAINT)
    for s in (-1,1):
        out=rx(-90*s)
        g.drum((4.19,2.09*s,5.38),1.75,1.16,CABLE,FWD,16)
        g.trim((5.03,2.09*s,5.38),1.59,.34,.63,PAINT,FWD,16)
        g.trim((5.09,2.09*s,5.38),1.22,.23,.4,BRASS,FWD,16)
        g.drum((4.88,2.09*s,5.38),1.01,.21,LAMP,FWD,16)
        g.drum((-.52,4.28*s,4.34),2.54,1.34,IRON,out,12)
        g.drum((-.52,4.97*s,4.34),2.06,.41,STEEL,out,12)
        g.drum((-.52,5.29*s,4.34),.9,.35,IRON,out,6)
        if g.level==0:
            g.box((4.45,s*3.21,2.12),(1.13,.74,2.95),IRON,ry(12))
            g.drum((5.12,s*3.16,2.23),.31,.38,BRASS,FWD,6)
            g.box((-2.67,3.63*s,6.12),(1.28,1.83,3.04),IRON)
    g.box((-3.4,0,4.46),(1.23,5.77,4.74),PAINT,rz(180),front=VENT)
    if g.level<2:
        g.box((-1.6,0,10.03),(.59,4.48,.53),IRON)
        for s in (-1,1):
            g.box((-1.6,s*1.97,9.42),(.59,.59,1.43),IRON)
            g.drum((4.38,s*3.55,7.39),.24,.23,BRASS,FWD,6)


    # Enlarge the iron head over its original mounting boss and add
    # a pair of bark fasteners that have grown through the case.
    for pts,ns,_,_ in g.parts['canopy']:
        pts[:]=pts*1.46+[3.8,0.,0.]
    g.drum([3.8,0,.47],4.96,3.18,CABLE,I,18)
    g.drum([3.8,0,.63],5.24,.75,BRASS,I,18)
    for s in (-1,1):
        strand(g,[[-7.,s*3.,-1.],[-3.,s*4.5,2.],[-1.,s*6.,6.],[.36,s*5.87,10.],[3.2,s*6.,11.1]],
               [2.4,1.66,1.12,.83,.27],BARK,11,3,rough=.24)
    crown(g)
    return list(g.batches('pine',['canopy']))

def speaker(g,center,r,flange,piston,side=False):
    # A cloth surround, recessed paper cone and domed dust cap. The
    # anchored outer ring of the cone does not move with the central pin.
    g.bone=flange
    names=list(upper('CREEP',0))
    center=np.asarray(center)
    def pos(x,y,z):return center+r*np.array([x,y,z])
    n=20 if side else 30
    def ring(offset,radius,w,h,tile):
        g.trim(center+X*(offset*r),radius*r,w*r,h*r,tile,FWD,n)
    def shell(rows,tile):
        g.spin(center,[(u*r,v*r) for u,v in rows],tile,FWD,n,False)
    shell([(-.5,.87),(-.27,.994),(-.02,1.),(.012,.97),(.012,.78),(-.36,.74)],IRON)
    ring(.036,.976,.12,.066,STEEL)
    ring(.062,.854,.058,.079,BRASS)
    if not g.level:
        for a in np.arange(8)*pi*.25+.3927:
            g.drum(pos(.071,.904*cos(a),.904*sin(a)),r*.047,.48,IRON,FWD,6)
    shell([(-.048,.82),(.031,.749),(.031,.708),(-.073,.665)],CABLE)
    n=[n,round(n*.63),round(n*.39)][g.level]
    a=np.arange(n)*2*pi/n
    radial=np.c_[0*a,np.cos(a),np.sin(a)]
    w=[]
    p=[]
    uv=[]
    for depth,rad,bias in [(-.067,.75,0),(-.094,.627,.31),(-.32,.32,1),(-.33,.145,1)]:
        p.append(center+(depth*X+rad*radial)*r)
        w.append(np.tile([names.index(flange),names.index(piston),0,0,1-bias,bias,0,0],(n,1)))
        b=np.arange(n+1)*2*pi/n
        uv.append(np.c_[.5+rad*.64*np.cos(b),.5-rad*.64*np.sin(b)])
    g.rings(p,CONE,caps=False,weights=np.asarray(w),uv=np.asarray(uv))
    g.bone=piston
    ring(-.214,.42,.04,.071,IRON)
    g.spin(center,[(-.337*r,.37*r),(-.175*r,.307*r),(-.113*r,.134*r)],CABLE,FWD,n)
    ring(-.099,.197,.047,.052,BRASS)
    g.drum(pos(-.115,0,0),.132*r,.081*r,ENAMEL,FWD,12)
    g.bone=flange
    if side:
        for z in (-.44,0,.44):
            g.box(pos(.138,0,z),[.65,r*(1.91-abs(z)*.48),.64],STEEL,b=.32)
            if not g.level:
                for s in (-1,1):
                    g.box(pos(.10,(.87-abs(z)*.25)*s,z),[.94,.74,.76],IRON)
    else:
        rng=np.random.default_rng(164)
        # The old steel surround is bursting open into a ring of teeth.

        # A continuous annulus wraps the moving speaker without bridging its cone.
        a=np.arange(69)*2*pi/69
        rim=[]
        for radius,depth,rough in [(1.01,.017,.07),(1.076,.105,.11),(1.045,.209,.15),(.96,.257,.13),(.881,.233,.09),(.834,.167,.05),(.838,.047,.025)]:
            dr=rough*(.17*np.sin(7*a)+.11*np.cos(13*a)+.22*np.cos(23*a))
            rim.append([pos(depth+.032*sin(5*x)+.5*f,(radius+f)*cos(x),(radius+f)*sin(x)) for x,f in zip(a,dr)])
        g.rings(rim,GUM,caps=False)
        for j,a in enumerate(np.arange(23)*2*pi/23):
            d=Y*cos(a)+Z*sin(a)
            b=Z*cos(a)-Y*sin(a)
            height=rng.uniform(1.9,3.71)
            start=center+d*r*.88+X*r*.204
            end=start+X*rng.uniform(.3,1.07)-d*height+b*rng.uniform(-.41,.39)
            w=rng.uniform(.64,1.01)
            dr=rng.uniform(-.36,.36)
            start+=X*.036*r
            g.tube([(*(start+.51*d-.73*X),1.21*w),(*start,1.19*w),(*(start-.21*d+.26*X),.91*w)],GUM,9,1,.069,ref=b)
            rows=[]
            for t,rad,bend in [(0,.81,0),(.18,.93,.035),(.49,.69,.26),(.76,.48,.16),(1.,.39 if j in (3,11,21) else .091,.01)]:
                point=start*(1-t)+end*t+b*(dr*t+bend*(-1)**j)+X*(.63*sin(t*pi)+.54*t)
                rows.append((*point,max(.075,rad*w)))
            g.tube(rows,IVORY,8,1,.06,ref=b,phase=.58*j,flat=.79)
        for y,z,l in [(-.24,-.935,3.91),(.4,-.87,5.31),(.83,-.42,2.37)]:
            a=pos(.183,y,z)
            strand(g,[a,a+.28*X-l*.62*Z,a-l*Z],[.39,.117,.205],BLOOD,7,2)

def shoulder(g,s,key):
    rng=np.random.default_rng(169+s)
    g.bone='pod_'+key
    g.hull([0,0,0],[(-6.71,4.68,6.15),(-5.5,5.91,6.81),(5.75,5.91,6.81),(6.53,5.54,6.35)],PAINT,.22)
    g.box([0,0,6.53],[12.88,14.38,1.17],STEEL,b=.24)
    g.box([0,0,-6.42],[12.55,14.07,1.19],IRON,b=.24)
    g.box([-.2,s*6.69,.2],[.81,9.23,10.04],IRON,rz(s*90),front=NUMBER if s<0 else VENT)
    g.box([-5.91,0,.2],[.95,10.16,10.61],IRON,rz(180),front=VENT if s<0 else NUMBER)
    if g.level<2:
        for y in (-1,1):
            for z in (-1,1):
                g.drum([5.86,5.46*y,5.28*z],.58,.66,STEEL,FWD,6)
    # Both pods have sprung their lids under pressure from new growth.
    for k in (-1,1):
        a=np.array([-3.25,k*2.61,6.6])
        b=a+np.array([-4.5,k*1.2,3.97])
        strand(g,[a,a+[.52,.51,2.7],b,b+[-1.64,-.28,3.59]],[1.77,1.61,.94,.42],BARK,9,3,rough=.21)
        if k==s:
            from roots import needles
            for j in range(6):
                direction=unit(np.array([-.75,.66*k,.06+j*.24]))*rng.uniform(5.4,8.6)
                cross=unit(np.cross(Z,direction)+Z*.51*(-1)**j)
                needles(g,b+Z*(j-3)*.69,direction,cross*3.81,SPRIG)
    for z in (-1,1):
        g.box([3.86*z,0,7.25],[1.04,11.36,.78],IRON)
        for y in (-1,1):g.drum([3.86*z,y*4.98,7.7],.59,.49,BRASS,I,6)
    g.drum([-1.53,0,6.85],4.06,1.14,IRON,I,14)
    speaker(g,[7.81,0,0],5.91,'pod_'+key,'cone_'+key,True)
    # The upper cylinder is lost inside a flexible insulating boot at the
    # hinge and terminates in a steel pin through the wrist.
    g.bone='link_'+key
    g.drum([0,0,-8.65],2.67,11.68,IRON,I,12)
    g.drum([0,0,-6.04],3.54,3.61,PAINT,I,12)
    g.drum([0,0,-7.73],3.62,1.04,STEEL,I,12)
    g.drum([0,0,-ARM_LENGTH],3.29,8.11,IRON,rx(-90*s),14)
    for k in (-1,1):
        g.drum([0,4.1*k,-ARM_LENGTH],2.35,1.45,STEEL,rx(-90*k),12)
        g.drum([0,4.87*k,-ARM_LENGTH],1.14,1.,BRASS,rx(-90*k),6)
    for m in (-1,1):
        strand(g,[[-.13,1.62*m,-4.],[-4.83,2.77*m,-6.],[-6.01,3.84*m,-10.],
               [-4.48,2.48*m,-13.],[-1.2,2.*m,-ARM_LENGTH]],.67,CABLE,8,3,rough=.015)

def forearm(g):
    g.bone='palm'
    g.drum([4.,0.,0.],4.41,8.36,IRON,FWD,16)
    g.drum([5.63,0,0],4.8,5.56,PAINT,FWD,16)
    g.drum([7.75,0,0],5.21,1.11,STEEL,FWD,16)
    # Bark fingers pin the ECG tube into the circular wrist socket.
    for s in (-1,1):
        strand(g,[[2.,2.71*s,-.8],[5.81,5.24*s,-.12],[8.7,7.81*s,-1.24],
               [11.84,7.65*s,-2.81],[12.,6.99*s,-4.61]],
               [1.65,1.47,1.65,.82,.35],TEAR if s>0 else BARK,10,3,rough=.18)
    monitor(g)

def trunk(g):
    g.bone='wood'
    # A bole growing through the back, wired to the amplifier.
    strand(g,[[-3,0,-11],[-4,0,-3],[-7,0,4],[-8,0,12],[-10,0,22],[-10,0,30]],
           [7.92,8.33,8.16,7.1,5.91,4.04],BARK,23,3,rough=.21)
    g.drum([0,0,-1.51],7.91,6.55,IRON,I,21)
    for z in (-3.7,-2.2,-.2):
        g.drum([0,0,z],8.44,.92,PAINT,I,20)
    g.hull([0.,0.,0.],[(-.2,5.64,8.29),(2.41,7.55,10.54),(18.53,7.55,11.35),(20.78,6.34,10.34)],PAINT,.25)
    g.box([0,0,20.54],[15.1,22.8,1.77],STEEL,b=.21)
    g.box([7.99,0,10.45],[1.11,18.57,17.72],IRON)
    g.box([-14.22,0,9.02],[4.75,13.48,15.8],PAINT,b=.26)
    g.box([-16.7,0,10.81],[1.,9.81,8.69],IRON,rz(180),front=VENT)
    g.box([-16.56,0,4.32],[.94,9.53,3.76],IRON,rz(180),front=STAMP)
    for s in (-1,1):
        # Retaining shoes across the cracked top casting.
        g.box([.11,8.33*s,21.52],[11.52,1.08,.73],IRON,b=.18)
        for x in (-4.8,4.8):
            g.drum([x,8.32*s,21.99],.65,.44,BRASS,I,6)
        g.drum([-.51,12.3*s,16.28],4.88,9.21,IRON,rx(-90*s),14)
        g.drum([-11.7,7.11*s,13.52],1.81,20.86,IRON,I,12)
        for z in (6.53,18.4,22.92):
            g.drum([-11.72,7.1*s,z],2.,1.43,STEEL,I,12)
        g.drum([-11.7,7.11*s,24.01],1.36,.39,CABLE,I,12)
        strand(g,[[-14.,s*5,4.],[-18.,s*8.2,5.6],[-20.62,9.7*s,14.6],
          [-16.,9.88*s,21.8],[-12.,7.2*s,20.3]],.79,CABLE,8,4,rough=.03)
        strand(g,[[-8.,6.*s,13.],[-6.2,11.4*s,7.41],[-.6,11.84*s,6.2],
            [4.8,10.81*s,11.9],[8.97,9.8*s,17.],[8.19,6.1*s,20.15]],
            [4.31,3.26,2.8,2.46,1.64,.28],BARK,13,3,rough=.21)
        strand(g,[[8.,7.7*s,0.], [8.71,9.81*s,5.73],[9.66,9.42*s,13.],
             [8.46,7.15*s,17.]], [1.63,1.79,1.06,.8],TEAR,10,3,rough=.16)
        strand(g,[[-10.,6.52*s,-1.],[-14.2,10.*s,1.71],[-11.,13.*s,6.81],
             [-7.44,14.2*s,9.81],[-4.,11.21*s,14]],.84,CABLE,9,4,rough=.015)
        for j in range(4):
            z=3.52+2.03*j
            strand(g,[[8.37,8.65*s,z],[10.28,9.47*s,z+.31],
                   [9.64,11.31*s,z+.1],[7.23,11.14*s,z-.13]],.25,STEEL,7,2,rough=.01)
    speaker(g,[11.71,0.,10.],9.52,'wood','bass')
    shoulder(g,-1,'saw')
    shoulder(g,1,'scope')
    forearm(g)
    saw(g)
    return list(g.batches('graft',list(upper('CREEP',0))))

def model(level):
    return dict(lower=roots(Geometry(level)),upper=trunk(Geometry(level)),head=head(Geometry(level)))
