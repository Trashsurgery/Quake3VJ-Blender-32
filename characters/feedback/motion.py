"""The rear travels by contraction. Forelimbs have independent recovery and purchase."""
from math import pi, sin, cos
import numpy as np
from transmitter import HORN_ROOT,BELL,ORIGIN,METER_PIN,SOCKET
from geometry import I,X,Y,Z,rx,ry,rz,unit

# Legacy order is significant. The two clips at the end have independent unshifted
# local indices in the performance file and never occupy a base-game animation ID.
CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',12,10,False),('TORSO_ATTACK',5,15,False),('TORSO_ATTACK2',6,14,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',7,4,True),('TORSO_STAND2',8,4,True),
    ('LEGS_WALKCR',8,8,True),('LEGS_WALK',12,11,True),('LEGS_RUN',10,17,True),
    ('LEGS_BACK',8,11,True),('LEGS_SWIM',8,8,True),('LEGS_JUMP',4,10,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',4,10,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',10,5,True),('LEGS_IDLECR',6,4,True),('LEGS_TURN',6,9,True)]
EXTRA=[('HAUL',16,12,True),('HOWL',12,9,True)]
SIDES=[(-1,'right'),(1,'left')]
SPINE=['belly','trunk','haunch','coil','base','gut','whip']
CENTRES=np.array([0.,10.,20.,30.,41.,53.,64.])

def transform(p=(0.,0.,0.),r=I):
    a=np.eye(4)
    a[:3,:3]=r
    a[:3,3]=p
    return a

def around(p,delta,r):
    return transform(np.array(p)+delta-r@p,r)

def binding(region,vertices):
    """Return joint names and the same blend weights for both MD3 and glTF."""
    x=vertices[:,0]
    if region.startswith('pincer'):
        return [region],np.ones((len(x),1))
    if region.startswith('cuff'):
        return ['palm'+region[4:]],np.ones((len(x),1))
    if region.startswith('bearing'):
        return ['hook'+region[7:]],np.ones((len(x),1))
    if region=='spine':
        joints=SPINE
        d=-x
        knots=CENTRES
    elif region.startswith('grasp'):
        side=region[5:]
        joints=['belly','hook'+side,'palm'+side,'tine'+side]
        d=x+.24*(abs(vertices[:,1])-21)
        knots=np.array([-5.,3.,17.,35.])
        # The heel of a planted pad cannot inherit elbow motion.
        d=np.where(vertices[:,2]<=-23.9,np.maximum(knots[2],d),d)
    else:
        return [region],np.ones((len(x),1))
    w=np.zeros((len(x),len(joints)))
    j=np.clip(np.searchsorted(knots,d)-1,0,len(knots)-2)
    f=np.clip((d-knots[j])/(knots[j+1]-knots[j]),0.,1.)
    w[np.arange(len(x)),j]=1-f
    w[np.arange(len(x)),j+1]=f
    return joints,w

def bake(region,v,frames):
    xyz=np.zeros((len(frames),len(v),3))
    normal=np.zeros_like(xyz)
    names,weights=binding(region,v)
    for j,key in enumerate(names):
        if not np.any(weights[:,j]):continue
        m=np.asarray([f[key] for f in frames])
        r=m[:,:3,:3].transpose(0,2,1)
        w=weights[None,:,j,None]
        xyz+=w*(v[:,:3]@r+m[:,None,:3,3])
        normal+=w*(v[:,3:6]@r)
    return xyz,unit(normal)

def flex_normals(xyz,normal,index):
    """Re-evaluate the normals where two moving skin regions meet.

    Normalizing a blend of two rotated normals misses shear at flexion.
    Rebuild just those neighbourhoods that turn away from their face in
    the quantized mesh. Caps and the insides of the hooks can be very small.
    """
    for p,ns in zip(xyz,normal):
        a,b,c=p[index].transpose(1,0,2)
        directions=unit(np.cross(b-a,c-a))
        for _ in range(6):
            cosine=(directions*ns[index].mean(axis=1)).sum(axis=1)
            bad=cosine<.11
            if not bad.any():break
            adj=np.zeros_like(ns)
            for ids in index[bad].T:
                np.add.at(adj,ids,directions[bad]*(.36-cosine[bad,None]))
            ns[:]=unit(ns+adj)
    return normal

def fall(name,t):
    if not name.startswith('BOTH'):return 0.,0
    # A last shock, the weight takes over, the chassis bottoms and settles.
    return (1. if 'DEAD' in name else float(np.interp(t*6.,np.arange(7),[0,.05,.26,.66,1.04,.93,1.]))),int(name[-1])

def howling(t):
    # One intake, a held open vowel at beat two and a smaller aftershock.
    return float(np.interp(t*12,np.arange(13),[0,-.07,-.21,-.08,.24,.84,1.,.76,.31,.46,.18,.03,0]))

SUPPORT=.56
REACH=6.81
PULL_SCALE={'LEGS_WALK':.82,'LEGS_WALKCR':.5,'LEGS_RUN':1.05,'LEGS_BACK':.7,
            'LEGS_SWIM':.73,'LEGS_TURN':.37,'HAUL':1.0}
# Distance per complete stroke in the centered model's local units.
PULL_TRAVEL=2*REACH/SUPPORT

def pull(p):
    # A constant-speed power stroke, then a raised curled recovery. At least
    # one rake is planted at every instant, including wraps at the loop seam.
    p%=1
    if p<=SUPPORT:return 1-2*p/SUPPORT,0
    u=(p-SUPPORT)/(1-SUPPORT)
    return -cos(pi*u),sin(pi*u)**2

def lower(name,t):
    drop,n=fall(name,t)
    swim=name=='LEGS_SWIM'
    creep=name in ('LEGS_WALKCR','LEGS_IDLECR')
    reverse=-1 if name in ('LEGS_BACK','LEGS_JUMPB') else 1
    stride=PULL_SCALE.get(name,0.)
    q=t*2*pi
    if n:q=0
    charge=howling(t) if name=='HOWL' else 0
    jump=sin(pi*t) if 'JUMP' in name else 0.
    land=sin(pi*t) if 'LAND' in name else 0.
    a=reverse*q
    sway=sin(a)*(.46+1.91*stride)
    turn=1. if name=='LEGS_TURN' else 0.
    after=sin(2*q-.38)*stride
    press=sin(pi*t)**2 if n and 'DEATH' in name else 0.
    drive=1.23*stride*sin(2*a+.6)**3+charge*2.33-1.45*drop-.84*press
    out={}
    for i,(d,key) in enumerate(zip(CENTRES,SPINE)):
        k=d/64
        wave=a-k*5.62
        dx=drive*(1-k)+(.27+1.4*stride)*sin(wave*2)*k+6*drop*k
        # Compress the mantle as the amplifier pitches over it. The
        # drives, palm contacts and outer chassis retain separate roots.
        dx-=(3.32*drop+3.9*creep+2.49*land+1.04*stride)*(1.-k)**3
        dy=(.62+stride*1.41+k*(1.48+4.75*stride))*sin(wave)+drop*k*(n-2)*6
        # A shorter delayed wave opens out towards the mains lead.
        dy+=k*k*(1.13*stride*sin(wave*2+.39)+2.44*charge*sin(wave-1.7))
        roll=k*jump*9.24+k*stride*1.11*(.5-.5*cos(2*wave))+(2.68*k if swim else 0.)
        roll+=k*press*(2.4+1.3*sin(wave))+k*max(0.,charge)*1.37
        if n:dy*=drop
        out[key]=around(np.array([-d,0,-14]),[dx,dy,roll],rz(k*(2+5*stride)*cos(wave)))
    for s,side in SIDES:
        reach,lift=pull(t+(.5 if s<0 else 0))
        # Keep palm and tines locked together during the power stroke.
        # The wrist can flex again as the pincer leaves the ground.
        flex=lift if stride and not swim else 1.
        reach*=stride*reverse
        lift=lift*stride
        idle=.39*sin(a+s*1.4)*lift
        slide=reach*REACH+idle-(4.01+s*(n-2)*3.58)*drop+1.17*jump*reverse
        curl=s*(1.96*lift+3.33*drop-.35*reach*flex)
        height=7.21*lift+5.1*jump+press*(.9+.7*s*(n-2))
        if swim: height+=2+1.79*s*cos(a)
        # Offsetting the elbow during recovery lets the arms buckle outward.
        out['hook'+side]=transform((drive+.31*slide,sway+s*(2.2*lift-.43*reach),2.68*lift-2.72*drop+.41*sin(a)-.98*creep-1.14*land+1.22*charge))
        out['palm'+side]=around(np.array([18,22*s,-22.]),[slide,curl,height],rz(-s*(11.34*lift+7.5*drop)))
        out['tine'+side]=around(np.array([31,21*s,-22.]),[slide+.53*lift,curl-s*3.16*lift,height+2.5*lift],
                                 rz(-s*(16.7*lift+7.5*drop+4*jump*reverse))@ry(-8.42*lift-6.6*jump))
        # Opposing hooks open ahead of the fingers and brake as the wrist plants.
        pry=lift*(15.3+6.7*sin(a*s+.3))+12.8*charge+10.45*jump+drop*(7.1+4.1*s)
        if not n:pry+=2.2+2.1*sin(a+s*1.3)
        out['pincer'+side]=out['palm'+side]@around(np.array([21.81,27.34*s,-17.06]),[0,0,0],ry(-pry))
        out['tag_grip_'+side]=out['palm'+side]@transform([19,22*s,-23.87])
    out['tag_tail']=out['whip']@transform([-62,-1.7,-23.14])
    z=-8.1-2.64*creep+.91*after+.33*sin(q)+2.7*jump-1.94*land+1.27*charge-.54*drop
    # The shoulder on the loaded side dives as the opposite elbow clears.
    pitch=2.11*creep+2.28*land-3.7*reverse*jump+1.37*after
    if swim:pitch-=2.9

    out['tag_torso']=transform((drive,sway,z),rz((6.31*stride+8.21*turn)*sin(q))@rx(2.65*stride*cos(q))@ry(pitch))
    return out

def upper(name,t):
    drop,n=fall(name,t)
    q=t*2*pi
    breathe=sin(q) if not n else 0.
    gesture=sin(.5*q)**2 if name=='TORSO_GESTURE' else 0.
    howl=howling(t) if name=='HOWL' else sin(.5*q)**4*.83 if name=='TORSO_ATTACK2' else 0.
    snap=float(np.interp(t*4,range(5),[0,1,.48,-.075,0])) if name=='TORSO_ATTACK' else 0.
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0
    haul=float(name=='HAUL')
    hammer=haul*(.5+.5*cos(2*q))**4
    flinch=sin(t*pi)**2 if n and 'DEATH' in name else 0.
    sign=n-2
    lean=(15.7 if sign else 27.)*drop-6.8*flinch
    surge=1.26*howl-2.13*snap+.43*gesture-.88*hammer
    body=around(np.array([0.,0.,-3.8]),
                [.19*breathe+surge+5.68*drop,sign*drop*1.2,.45*breathe+1.27*gesture+.89*howl-.74*hammer+.74*drop],
                rz(sign*4.5*drop+gesture*5*sin(q))@ry(.96*breathe-3.7*gesture-7.7*howl-4.15*snap+lean)@
                rx(1.29*breathe+sign*drop*20+haul*1.92*sin(q-.53)))
    # The attack of the throat leads the heavy speaker ring. Independent
    # valve meter overshoot and bell lag keep the silhouette breathing.
    bark=gesture*(.48+.47*sin(2*q+.67))
    vowel=max(howl,0.)
    pulse=.44*breathe+.96*hammer+1.41*snap+vowel*(3.37+1.08*cos(q*4))+1.81*bark-.49*drop
    diaphragm=body@transform([pulse,0,0])
    gape=howl+.43*gesture+.35*snap+.18*hammer+.54*drop
    jaw=body@around(np.array([15,0,5.48]),[.24*breathe+.41*gape,0,-.19-.39*breathe-3.17*gape],
                    ry(-9.4*gape-1.9*breathe))
    lag=howling((t-1./12)%1) if name=='HOWL' else howl
    horn=body@around(HORN_ROOT,[0,0,0],ry(-14.2*lag-1.51*breathe-7.1*bark+drop*18)@
                     rz(10.77*gesture+5.61*lag-2.81*hammer-8*drop))
    volts=-14.-8.6*breathe-23*hammer-27*snap-33*gesture-43*vowel+61*drop
    needle=body@around(METER_PIN,[0.,0.,0.],rx(np.clip(volts,-57.,56.)))
    neck=rz(-4.53*breathe+gesture*22*sin(2*q)-haul*4.7*sin(q-.6)+sign*drop*17)@ry(
        -3.62+1.42*breathe-6.5*gesture-4*lag+drop*15+4.6*snap)@rx(2.34+1.9*breathe+6*howl-sign*drop*6.2)
    face=body@transform([7.77-.53*snap,.37*breathe,25.78+.36*breathe+.43*lag-.32*hammer],neck)
    mount=body@transform(SOCKET+[-1.54*snap,0,-4.54*aim],ry(44*aim-7.6*snap))
    # The four groups fold outwards like the barbs in a lamprey's mouth.
    # Each pivot is tangent to the tissue ring, in driver space.
    bite={}
    for j,sector in enumerate(('east','top','west','bottom')):
        turn=rx(90*j+11.9)
        pivot=ORIGIN+14.22*X+3.17*(turn@Y)
        open_angle=32*howl+16.8*bark+11.11*snap-5.2*hammer+3.2*breathe-8*drop
        bite['bite'+sector]=diaphragm@around(pivot,[0.,0.,0.],turn@rz(open_angle)@turn.T)
    return {**bite,'cabinet':body,'diaphragm':diaphragm,'mandible':jaw,'horn':horn,'needle':needle,
            'tag_head':face,'tag_torso':transform(),'tag_weapon':mount,
            'tag_gullet':diaphragm@transform(ORIGIN+14.5*X),
            'tag_screen':face@transform([7.15,0,0]),'tag_signal':horn@transform(BELL),
            'tag_valve':body@transform([-3.,17.36,33.2])}

# Reuse a whole action or its last pose. The cfg keeps each action's own
# frame count, loop flag and fps. Head tracks remain independently indexed.
SHARED={
    'LEGS_LANDB': 'LEGS_LAND',
    'BOTH_DEAD1': 'BOTH_DEATH1',
    'BOTH_DEAD2': 'BOTH_DEATH2',
    'BOTH_DEAD3': 'BOTH_DEATH3'
}

def score():
    frames={'lower':[],'upper':[],'head':[{'tube':transform(),'tag_head':transform()}]}
    cfg=['// Feedback    first  frames  loop  fps','footsteps flesh','sex n',
         'headoffset 0 0 0','fixedlegs','fixedtorso','']
    clips={}
    start=0
    starts={}
    for name,num,fps,loop in CLASSIC+EXTRA:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        source=SHARED.get(name)
        if (name,num,fps,loop) in CLASSIC:
            if source:
                offset=clips[source]['count']-num
                first=starts[source]+offset
            else:
                first=start
                start+=num
            starts[name]=first
            cfg.append(f'{first:4} {num:3} {num if loop else 0:3} {fps:3}  // {name}')
        for part,fn,skip in [('lower',lower,'TORSO_'),('upper',upper,'LEGS_')]:
            if name.startswith(skip): continue
            poses=[fn(name,i/(num if loop else max(1,num-1))) for i in range(num)]
            if source:
                first=clips[source][part]+offset
                # Never discard a new movement or attachment change by accident.
                for i,pose in enumerate(poses):
                    ref=frames[part][first+i]
                    if offset<0 or pose.keys()!=ref.keys() or any(not np.array_equal(pose[k],ref[k]) for k in pose):
                        raise ValueError(f'{name} differs from {source}. Remove {name} from SHARED.')
                clip[part]=first
            else:
                clip[part]=len(frames[part])
                frames[part].extend(poses)
    return frames,clips,'\n'.join(cfg)+'\n'
