"""Alibi motion. Distances are in Quake III units, forward is +X."""
from math import sin,cos,pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit,facing

FLOOR=-24.
def transform(p=(0.,0.,0.),r=I):
    m=np.eye(4)
    m[:3,:3]=r
    m[:3,3]=p
    return m
def around(p,d,r):
    return transform(p+d-r@p,r)
def rot(a,b):
    a,b=unit(a),unit(b)
    x,y,z=np.cross(a,b)
    k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return I+k+k@k/(1+a@b)
def point(m,v):return m[:3,:3]@v+m[:3,3]

from fedora import brim_tag
from face import SIDES, socket, eye_pivot, SCALE, LID_STEPS

# Skull origins relative to their local frame. The lower faces sit just outside the coat.
SIZES=[.633,.433,.484]
CENTER=np.array([5.1,0.,6.1])
TOP=np.array([2.2,.0,25.45])
SCOUT=np.array([7.72,-1.43,11.1])
CARRIER=np.array([7.91,1.34,-8.55])
STRIDE=17.77777777777778
SUPPORT=.595
def smooth(x):
    f=min(1.,max(0.,x))
    return f*f*(3.-2.*f)

def impulse(t,center,width):
    return cos(.5*pi*min(1,abs(t-center)/width))**2

def blink(t,center):
    return smooth((t-center+.058)/.058)*(1.-smooth((t-center-.014)/.079))

CALLS=(.24,.49,.74)  # carrier, scout, lookout in the four-beat bar

def voice_pose(t,center):
    # A breath before the note, then an open vowel and a soft throat release.
    jaw=impulse(t,center,.137)*(.91+.09*cos(40*pi*(t-center)))
    sac=.29*impulse(t,center-.103,.091)+impulse(t,center+.026,.18)
    return jaw,sac

def lids(index,base,b,voice=(0.,0.)):
    scale=SIZES[index]
    jaw,puff=voice
    hinge=(np.array([3.6,0.,4.92])-CENTER)*scale
    out={'crown':base,'jaw':base@around(hinge,np.zeros(3),ry(12.9*jaw))}
    for sign,side in SIDES:
        out['throat'+side]=base@transform(scale*np.array([3.02*puff,sign*2.38*puff,-2.92*puff-1.18*jaw]))
    for s,side in SIDES:
        _,r=socket(s)
        origin=(eye_pivot(s)/SCALE-CENTER)*scale
        for key,travel in [('lid',52.),('veil',-82.5)]:
            out[key+side]=base@around(origin,np.zeros(3),r@rx(travel*b)@r.T)
    return out

PALM=np.array([10.52,16.,-.21])

def head(t,voice=(0.,0.)):
    return {'tag_brim':transform(*brim_tag()),
            **lids(0,transform(),t,voice)}

def planting(side,t):
    phase=(t+(0 if side==1 else .5))%1.
    u=max(0.,(phase-SUPPORT)/(1.-SUPPORT))
    return STRIDE*(SUPPORT*.5-phase+u-sin(2*pi*u)/(2*pi)),sin(pi*u)**2

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else smooth(t)

def lower(name,t):
    dead=fall(name,t)
    jump=sin(pi*t*.5)**2 if 'JUMP' in name else 1-smooth(t*1.58) if 'LAND' in name else 0.
    impact=impulse(t,2/3,.33) if 'LAND' in name else 0.
    crouch=name.endswith('CR')
    if name=='DASH':t=(t*2)%1.
    q=2*pi*t if not name.startswith('BOTH') else 0.
    speed={'LEGS_RUN':1.15,'LEGS_IDLE':0.,'LEGS_IDLECR':0.,'LEGS_TURN':.6,
           'LEGS_WALKCR':.69,'LEGS_BACK':-.78}.get(name,1.)
    if name.startswith('BOTH') or 'JUMP' in name or 'LAND' in name:speed=0.
    m=abs(speed)
    drop=2.55*crouch+3.34*dead+1.85*jump+1.69*impact
    burst=impulse(t,CALLS[0],.15) if name=='CHORUS' else 0.
    breath=.072*(1-cos(q))*(1-dead)
    voice=voice_pose(t,CALLS[0]) if name=='CHORUS' else (0.,breath)
    bounce=.57*m*(1-cos(q*2-.4))-.22*(1-m)*(1-cos(q*2))
    if name=='LEGS_SWIM':bounce=.65*sin(q-.4)
    sway=m*sin(q-.27)
    body=transform([-.22*m*sin(2*q),1.15*sway,bounce-drop],
        rz(-3.7*speed*cos(q))@ry(1.41*m*sin(q*2)-4*dead)@rx(2.32*sway))
    hem=body@around(np.array([0.,0.,-5]),np.zeros(3),rz(3.5*m*cos(q-.7))@rx(-2.8*sway))
    scout=body@transform(CARRIER+[1.53*burst,.36*sin(q),.48*burst+.22*sin(q*2)],
                rz(11+5.5*sin(q)-burst*7)@ry(-2.3-11*burst+2.37*sin(q*2))@rx(-4.5-sin(q)*3))
    out={'tag_torso':body,'tag_carrier':scout,'coat':body,'train':hem,
         **lids(2,scout,dead or blink(t,CALLS[0] if name=='CHORUS' else .72),voice)}
    for side,label in SIDES:
        d,h=planting(side,t)
        d*=speed
        h*=m
        if name=='LEGS_TURN':
            # Load one foot while resetting the other under its hip.
            d=.74*h
        if name=='LEGS_SWIM':
            # Recover together, splay the knees, then sweep the pads back.
            h=.5-.5*cos(q)
            d=-2.3-3.2*sin(q-.47)
        heel=np.array([-.9,6.1*side,-22.4])
        r=ry(-9*h+14*jump)@rz(side*(5*h+13*jump))
        delta=np.array([d-3*jump,side*(h+.6*jump),4.2*h+3.8*jump])
        if name=='LEGS_SWIM':
            # Keep the ankles centred inside the skirt. The open toes
            # supply the width of the kick underneath the moving hem.
            delta[1]=side*(.34+1.48*h)
            delta[2]=1.89+.82*h
            r=ry(4.-9.*h)@rz(side*(7.+20.*h))
        step=around(heel,delta,r)
        # Two links keep the rear knee pitched out during transfer.
        hip=np.array([-2.,side*4.8,-12.])
        knee=np.array([-3.1,side*6.8,-17.])
        a,b=point(body,hip),point(step,heel)
        mid=.5*(a+b)+np.array([-.71,.92*side,.24+1.4*h])
        leg=rot(heel-knee,b-mid)
        out['ankle'+label]=transform(b-leg@heel,leg)
        out['foot'+label]=step
        out['tag_foot_'+label]=step@transform(heel)
    return out

def upper(name,t):
    dead=fall(name,t)
    dash=name=='DASH'
    q=(4 if dash else 2)*pi*t if not name.startswith('BOTH') else 0.
    call=name in ('CHORUS','TORSO_GESTURE')
    scan=name in ('STAKEOUT','TORSO_STAND','TORSO_STAND2')
    shot=name in ('TORSO_ATTACK','TORSO_ATTACK2')
    pulse=impulse(t,CALLS[1],.158)*call
    top=impulse(t,CALLS[2],.164)*call
    # Attack with a short kick into the shoulder, followed by a slower recovery.
    flinch=impulse(t,.28,.28)+.32*impulse(t,.57,.31) if shot else 0.
    twist=flinch*(-6. if name=='TORSO_ATTACK2' else 2.5)
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    lean=dead*(18 if name.endswith('1') else -22 if name.endswith('3') else 2)
    chest=around(np.array([0.,0.,2.4]),np.zeros(3),
             rz(4.7*sin(q)+scan*5.3*sin(q)+twist)@ry(-1.7*sin(2*q)-4.2*pulse-10*flinch+44*dead)@rx(2.9*sin(q)+lean))
    turn=sin(q)*(21 if scan else 9.6)
    hat=chest@transform(TOP+[.52*top,-.22*sin(q),.29*sin(2*q)+1.32*top],
                rz(turn-5)@ry(-2.-11*top-3*sin(q*2)+3*flinch+8*dead)@rx(-4.+4.61*sin(q)+top*7))
    scout=chest@transform(SCOUT+[1.92*pulse,-.42*sin(q),.44*pulse+.15*sin(q*2)],
                rz(-9-turn*.54)@ry(-2.-11*pulse-2*sin(q*2))@rx(7.+2.6*sin(q)))
    voice=voice_pose(t,CALLS[1]) if call else (.22*flinch,.052*(1-cos(2*q))+.14*flinch)
    out={'tag_head':hat,'tag_scout':scout,'coat':chest,
            **lids(1,scout,dead or blink(t,CALLS[1] if call else .32),voice)}
    for s,label in SIDES:
        pivot=np.array([0.,s*12.,16.3])
        elbow=np.array([.25,s*16.,5.9])
        signal=s==1 and name in ('STAKEOUT','TORSO_GESTURE','CHORUS')
        wave=(smooth((t-.07)/.29)*smooth((.95-t)/.30)) if signal else 0.
        swing=s*sin(q)*(15 if dash else 11)
        upper=chest@around(pivot,np.zeros(3),rx(s*(2.5*sin(q)-lean*.5+25*wave))@ry(swing+aim*20-35*wave-3*flinch))
        cuff=upper@around(elbow,np.zeros(3),ry(5.*s*sin(q)-wave*23-flinch*4))
        out['sleeve'+label]=upper
        out['cuff'+label]=cuff
        if s==1:
            # The sleeve leads. Fan the pads and sweep the raised hand twice.
            lift=smooth((t-.15)/.23)*smooth((.92-t)/.22) if signal else 0.
            arc=sin(6*pi*(t-.36))*lift
            wrist=cuff@around(np.array([9.52,16.,-.17]),np.zeros(3),
                              rz(-23*arc)@ry(-65*lift+2.8*sin(q)))
            out['wrist']=wrist
            out['tag_palm']=wrist@transform(PALM)
            for i in range(4):
                f=i-1.5
                root=PALM+[.6,f*.78,-.51]
                spread=lift*(1+.10*sin(6*pi*t-i*.52))
                out['finger'+str(i)]=wrist@around(root,np.zeros(3),rx(10*f*spread)@ry(-15*spread))
        else:
            out['tag_weapon']=cuff@transform([10.7,s*16.,.4],ry(aim*18-swing))
    return out

CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',16,12,False),('TORSO_ATTACK',5,15,False),('TORSO_ATTACK2',6,14,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',20,8,True),('TORSO_STAND2',24,8,True),
    ('LEGS_WALKCR',20,8,True),('LEGS_WALK',20,14,True),('LEGS_RUN',22,27,True),
    ('LEGS_BACK',20,14,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',16,8,True),('LEGS_IDLECR',14,7,True),('LEGS_TURN',20,16,True)]

CLASSIC=[(k,max(4,round(n*.65)),max(6,round(f*.65)),loop) if n>=14 else (k,n,f,loop) for k,n,f,loop in CLASSIC]
EXTRA=[(name,48,24,True) for name in ('TAIL','STAKEOUT','CHORUS','DASH')]
ROAM=['TAIL','STAKEOUT','CHORUS','TAIL','DASH','TAIL','CHORUS','TAIL']

# Reuse a whole action or its last pose. The cfg keeps each action's own
# frame count, loop flag and fps. Head tracks remain independently indexed.
SHARED={
    'LEGS_JUMPB': 'LEGS_JUMP',
    'LEGS_LANDB': 'LEGS_LAND',
    'BOTH_DEAD1': 'BOTH_DEATH1',
    'BOTH_DEAD2': 'BOTH_DEATH2',
    'BOTH_DEAD3': 'BOTH_DEATH3'
}

def score():
    frames={'lower':[],'upper':[],'head':[head(i/LID_STEPS) for i in range(LID_STEPS+1)]}
    cfg=['// Alibi','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
            if name.startswith(skip):continue
            if part=='upper':
                peak=CALLS[2] if name in ('CHORUS','TORSO_GESTURE') else .655 if name in ('STAKEOUT','DASH') else .23
                clip['lids']=[]
                for i in range(num):
                    t=i/(num if loop else max(1,num-1))
                    lid=round(LID_STEPS*blink(t,peak))
                    if name=='CHORUS' and abs(t-peak)<.21:
                        # Keep the original lid lookup contract. Additional head poses
                        # combine eyelids, jaw and pouch, leaving frame zero neutral.
                        lid_pose=head(lid/LID_STEPS,voice_pose(t,peak))
                        lid=len(frames['head'])
                        frames['head'].append(lid_pose)
                    clip['lids'].append(lid)
            if part=='lower' and name=='STAKEOUT':
                clip[part]=clips['TAIL'][part]
                continue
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

def bake(v,frames):
    mats=np.array([list(f.values()) for f in frames])
    xyz=np.zeros((len(frames),len(v),3))
    ns=np.zeros_like(xyz)
    for j in range(4):
        mask=v[:,12+j]>0
        if not mask.any():continue
        ids=v[mask,8+j].astype(int)
        for key in np.unique(ids):
            rows=np.nonzero(mask)[0][ids==key]
            r=mats[:,key,:3,:3].transpose(0,2,1)
            w=v[None,rows,12+j,None]
            xyz[:,rows]+=w*(v[rows,:3]@r+mats[:,key,None,:3,3])
            ns[:,rows]+=w*(v[rows,3:6]@r)
    return xyz,unit(ns)
def flex_normals(xyz,normal,index):
    """Re-evaluate the normals where two moving skin regions meet.

    Normalizing a blend of two rotated normals misses shear at flexion.
    Rebuild just those neighbourhoods that turn away from their face in
    the quantized mesh. Caps and the folds in the coat can be very small.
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
