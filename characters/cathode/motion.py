"""The rear travels by contraction. Forelimbs have independent recovery and purchase."""
from math import pi, sin, cos
import numpy as np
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
EXTRA=[('DRAG',16,12,True),('GULP',12,9,True)]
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
    return (1. if 'DEAD' in name else t*t*(3-2*t)),int(name[-1])

SUPPORT=.56
REACH=6.81
PULL_SCALE={'LEGS_WALK':.82,'LEGS_WALKCR':.5,'LEGS_RUN':1.05,'LEGS_BACK':.7,
            'LEGS_SWIM':.73,'LEGS_TURN':.37,'DRAG':1.0}
# Distance per complete stroke in the centered model's local units.
PULL_TRAVEL=2*REACH/SUPPORT

def pull(p):
    # A constant-speed power stroke, then a raised curled recovery. At least
    # one rake is planted at every instant, including wraps at the loop seam.
    p%=1
    if p<=SUPPORT:return 1-2*p/SUPPORT,0
    u=(p-SUPPORT)/(1-SUPPORT)
    return -cos(pi*u),sin(pi*u)**2

def swell(t,start,crest,end):
    """Smooth attack and release with a specified time of impact."""
    if not start<t<end:return 0.
    u=(t-start)/(crest-start) if t<crest else (end-t)/(end-crest)
    return u*u*(3-2*u)

def lower(name,t):
    drop,n=fall(name,t)
    swim=name=='LEGS_SWIM'
    creep=name in ('LEGS_WALKCR','LEGS_IDLECR')
    reverse=-1 if name in ('LEGS_BACK','LEGS_JUMPB') else 1
    stride=PULL_SCALE.get(name,0.)
    q=t*2*pi
    if n:q=0
    gulp=name=='GULP'
    charge=swell(t,.21,.50,.84) if gulp else 0
    brace=swell(t,0,.22,.44) if gulp else 0
    collapse=swell(t,0,.3,.83) if n and 'DEATH' in name else 0
    jump=sin(pi*t) if 'JUMP' in name else 0.
    land=sin(pi*t) if 'LAND' in name else 0.
    a=reverse*q
    sway=sin(a)*(.46+1.44*stride)
    drive=.59*stride*sin(2*a+.6)+charge*2.63-1.31*drop-1.42*brace+.66*collapse
    out={}
    for i,(d,key) in enumerate(zip(CENTRES,SPINE)):
        k=d/64
        wave=a-k*5.62
        dx=drive*(1-k)+(.27+1.4*stride)*sin(wave*2)*k+6*drop*k
        dy=(.62+stride*1.41+k*(1.48+4.75*stride))*sin(wave)+drop*k*(n-2)*6
        roll=k*jump*6.54+k*stride*.66*(.5-.5*cos(2*wave))+(1.43*k if swim else 0.)
        if gulp:
            # Passing bolus, then a smaller twitch at the torn ends.
            pulse=swell(t,.21+.44*k,.49+.31*k,.83+.17*k)
            dx+=1.56*k*pulse
            dy-=k*3.52*pulse
            roll+=k*(1-k)*6.2*pulse
        if n:dy*=drop
        out[key]=around(np.array([-d,0,-14]),[dx,dy,roll],rz(k*(2+5*stride)*cos(wave)))
    for s,side in SIDES:
        reach,lift=pull(t+(.5 if s<0 else 0))
        # Keep palm and tines locked together during the power stroke.
        # The wrist can flex again as the pincer leaves the ground.
        flex=lift if stride and not swim else 1.
        reach*=stride*reverse
        lift=lift*stride
        idle=.52*sin(a+s*1.4)*flex if stride else 0.
        slide=reach*REACH+idle-3.82*drop+1.74*charge-.42*brace
        curl=s*(1.18*lift+2.76*drop-.35*reach*flex+charge*1.75)
        height=5.44*lift+3.4*jump+1.43*charge+.38*brace+.9*collapse
        if swim: height+=2+1.79*s*cos(a)
        # Offsetting the elbow during recovery lets the arms buckle outward.
        out['hook'+side]=transform((drive+.31*slide,sway+s*(2.2*lift-.43*reach),1.15*lift-1.53*drop+.21*sin(a)))
        out['palm'+side]=around(np.array([18,22*s,-22.]),[slide,curl,height],rz(-s*9.45*lift))
        out['tine'+side]=around(np.array([31,21*s,-22.]),[slide+.53*lift,curl-s*3.16*lift,height+2.5*lift],
                                 rz(-s*(13.2*lift+2.44*sin(q)*flex*(stride>0)+8*charge)))
        out['tag_grip_'+side]=out['palm'+side]@transform([19,22*s,-23.87])
    # A second bite follows the swallow. The anterior corner opens first.
    gape=.17+.14*sin(a*2-.8) if not n else .17+.5*drop
    if gulp:gape+=swell(t,.32,.667,.92)*1.02
    jaw=around(np.array([-24,-14,-12]),[0,-.26*gape,-.33*gape],ry(5.4*gape))
    out['flank']=out['haunch']@jaw
    out['tag_flank']=out['flank']@transform([-18.,-16.,-11.78])
    out['tag_tail']=out['whip']@transform([-62,-1.7,-23.14])
    z=-8.1-1.42*creep+.51*sin(2*q+.3)*stride+.33*sin(q)+1.85*jump-1.23*land+1.57*charge-.72*brace-1.31*drop+.45*collapse
    out['tag_torso']=transform((drive,sway,z),rz(4.6*stride*sin(q))@rx(1.53*stride*cos(q)))
    return out

def upper(name,t):
    drop,n=fall(name,t)
    q=t*2*pi
    breathe=sin(q) if not n else 0.
    gesture=sin(.5*q)**2 if name=='TORSO_GESTURE' else 0.
    feeding=name in ('GULP','TORSO_ATTACK2')
    bite=swell(t,.21,.5,.85) if feeding else 0.
    load=swell(t,0,.207,.43) if feeding else 0.
    gape=swell(t,.035,.36,.61) if feeding else 0.
    echo=swell(t,.47,.676,.958) if feeding else 0.
    snap=swell(t,0,.25,1.) if name=='TORSO_ATTACK' else 0.
    drag=1. if name=='DRAG' else 0.
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0
    recoil=swell(t,0,.29,.58) if n and 'DEATH' in name else 0.
    surge=3.66*bite-1.66*load-1.21*echo-2.51*snap+gesture*.58
    crop=transform((.21*breathe+.54*surge,0,.46*breathe+1.54*gesture-1.25*drop+.72*recoil),
                   ry(1.4*breathe-2.61*gesture-3*load+3*echo+drop*4)@rx(2.1*breathe+drop*(n-2)*13))
    lift=.36*breathe+2.44*gape+1.03*bite+1.74*gesture+drag*(.45-.45*cos(q*2))+.85*recoil
    neck=rz(-4*breathe+gesture*22*sin(2*q)-drag*2.79*sin(q)+6*load-4*echo+drop*(n-2)*9)@ry(
        -6.5+2.7*breathe-8*gesture+6*bite-11*gape+3.75*echo+drop*13.6-5*snap-4*recoil)@rx(
        2.4+2.51*breathe+10*bite-5*load+drop*(n-2)*15)
    face=transform([6.77+surge,1.06*breathe,5.59+lift+1.48*drop],neck)
    # Hinge under the chassis. The palate follows the set and the mandible
    # stays rooted in the throat so that tension is visible between them.
    palate=transform([.22*breathe+.46*surge+.6*load,0,.25*breathe+.8*gape+.21*gesture])
    opening=14.41*gape+7.4*gesture+1.81*breathe-5.22*echo+4.1*snap
    throat=around(np.array([10.,0,-7.3]),[.32*breathe+.79*surge+1.57*load,0,.23*breathe+.24*gesture+.36*drop+.94*gape+.45],
                  ry(opening)@rx(2.6*breathe+5*drop*(n-2)))
    # Rotate each high cable about the line through its two sockets.
    coils={}
    for s,side in SIDES:
        p=np.array([-13.,7.26*s,12.96])
        d=unit(np.array([-.22,10.37*s,14.78])-p)
        x,y,z=d
        skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        angle=(.68*breathe+s*(2.1*drag*sin(2*q-.73)+3.5*gesture-5*load+7.2*echo-2.7*snap+4*drop))*pi/180
        coils['coil'+side]=crop@around(p,0,sin(angle)*skew+(1-cos(angle))*skew@skew+I)
    mount=transform([7.51-3*snap,-15.67,14.85-6.14*aim],ry(44*aim-10*snap))
    return {'crop':crop,'palate':palate,'throat':throat,**coils,'tag_head':face,'tag_torso':transform(),
            'tag_weapon':mount,'tag_gullet':throat@transform([17.1,0,-10.85]),
            'tag_screen':face@transform([9.29,0,0]),'tag_signal':coils['coilleft']@transform([-10.,15.8,28.13])}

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
    cfg=['// Cathode    first  frames  loop  fps','footsteps flesh','sex n',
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
