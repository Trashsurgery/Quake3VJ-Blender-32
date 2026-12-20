"""Anatomical pivots, two-link leg solve and separate hand and prop keys."""
from math import sin, cos, pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit
from identity import NAME
FLOOR=-24.
STRIDE=32.
SHOULDER=10.20
SCALE=.97
MARK='REAP'
POSE='VOW'
WALK='STRIDE'
DASH='RUSH'
ROAM=[POSE,WALK,MARK,WALK,DASH,WALK,MARK,POSE]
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


def drive(name):
    return {WALK:1,DASH:2,'LEGS_WALK':1,'LEGS_RUN':1.23,'LEGS_WALKCR':.66,
            'LEGS_BACK':-1,'LEGS_TURN':.27,'LEGS_SWIM':.55}.get(name,0)
def progress(name,t):
    if not name.startswith('BOTH'):return 0
    return 1 if 'DEAD' in name else t*t*(3-2*t)
def placement(s,t):
    f=(t+.027+(.5 if s==1 else 0))%1
    # The gait's support intervals overlap. The returning foot traces a cycloid.
    u=max(0,(f-.554)/.446)
    return STRIDE*(.277-f+u-sin(2*pi*u)/(2*pi)),sin(pi*u)**2,u
def beat(t,a,b):
    return sin(pi*min(1,max(0,(t-a)/(b-a))))**2

def lower(name,t):
    d=progress(name,t)
    fa=-1 if name.endswith('2') else 1
    q=2*pi*t
    cycles=drive(name)
    run=name in ('LEGS_RUN',DASH)
    if name==DASH:t=(t*2)%1
    swing=0. if d else sin(2*pi*t)
    w=sin(q/2)**2
    attack=name==MARK
    crouch=name.endswith('CR')
    hop=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    stride=1 if name==DASH else cycles
    slip=swing*(1.24 if cycles else .38)
    # Brace, take the weight of the chain on the back leg, then drive
    # through the front knee. The hips reach the stop before the blade.
    gather=beat(t,.03,.434)*attack
    recoil=beat(t,.52,.86)*attack
    bend=(2.9*w+2.*beat(t,.32,.76)+.66*recoil)*attack+(7.5 if crouch else 0)
    push=beat(t,.293,.733)*attack
    sway=-slip-2.36*push+1.36*gather+.48*recoil
    absorb=beat((t+.037)%.5,0,.205)
    flight=beat(t%.5,.117,.47)
    gait=(1.21*absorb-.12*flight)*min(1,abs(stride)) if cycles else 0.
    if name in ROAM:gait*=min(1,12*t,12*(1-t))
    spring=beat(t,0,.39)*('JUMP' in name)
    drop=(22.16 if fa<0 else 16.51 if name.endswith('3') else 17.77)*d+bend+(1.24 if run else .65)*gait+1.45*w*(name==POSE)+3.41*w*('LAND' in name)+1.6*spring+.66*beat(t,0,.52)*('LEGS_IDLE' in name)
    twist=rz((6.7 if cycles else 1.4)*swing+15*push-7.6*gather-4*recoil)@ry(d*fa*26)@rx(-2.1*sway)
    hip=np.array([2.66*push-1.92*gather+.83*recoil-2*crouch-1.6*d,sway,(5.25)-drop])
    root=transform(hip,twist)
    out={'tag_torso':root,'pelvis':root}
    for s,side in [(-1,'r'),(1,'l')]:
        a=point(root,[0,3.23*s,0])
        dist,lift,u=placement(s,t)
        if not cycles:dist,lift,u=placement(s,0.)
        x=dist*(stride or 1)-hop*(3+s*4)
        rise=lift*(8.45 if run else 5.25)*abs(stride)+hop*(3.7+s*1.6)
        ankle=np.array([x, s*7.21,-20.7+rise])
        if d:ankle=(1-d)*ankle+d*np.array([(-1 if fa>0 else 1)*(22+s*1.6),s*7.8,-20.7])
        toe=lift*(22*sin(2*pi*u)+4.)*np.clip(stride,-1.,1.)
        foot=rz(s*18)@ry(toe+hop*13.)
        if name=='LEGS_TURN':
            ankle[0]=s*2.13+dist*.15
            ankle[2]=-20.7+2.47*lift
            foot=rz(18*s+20*lift)@ry(7.*lift)
        if name=='LEGS_SWIM':
            ankle=np.array([-8+s*6.*cos(q),6*s,-14.+s*3.*sin(q)])
            foot=rz(16*s)@ry(34+16*s*sin(q))
        if name.startswith('LEGS_JUMP'):
            ankle[2]=-20.7+rise*(1-spring)**2
            foot=rz(18*s)@ry(11.*hop*(1-spring)**2)
        # Knee follows the thigh's bend plane, with extra turnout at low stance.
        L=np.linalg.norm(ankle-a)
        direction=unit(ankle-a)
        pole=np.array([1,s*(.27+(.105)*bend+d*.45),.0])
        quad=unit(pole-direction*(pole@direction))
        k=(a+ankle)*.5+quad*np.sqrt(max(.16,14.18**2-(.5*L)**2))
        if d:k[2]=max(-20.0,k[2])
        for name0,start,end,span in [('thigh',a,k,14.18),('shin',k,ankle,14.18)]:
            r=rot(-Z,end-start)@rz(s*(18))
            out[side+name0]=transform(start,r)
        out[side+'foot']=transform(ankle,foot)
        out['tag_'+side+'sole']=out[side+'foot']@transform([0,0,-3.3])
    return out

# Chain path around an arc with concentric outer/inner tracks and
# semicircular return guides. Parameterization conserves chain pitch.
LINKS=38
RAD=1.79
RAIL=27.4
ANGLE=.254
R=RAIL/ANGLE
BASE=X*6.31
def arc(a):
    return BASE+R*(X*sin(a)+Z*(1-cos(a))),ry(-a*180/pi)
def path(u):
    d=(u%1)*(2*RAIL+2*pi*RAD)
    if d<(R-RAD)*ANGLE:
        p,r=arc(d/(R-RAD))
    else:
        d-=(R-RAD)*ANGLE
        if d<pi*RAD:
            p,r=arc(ANGLE)
            r=r@ry(d/RAD*180/pi)
        elif d<pi*RAD+(R+RAD)*ANGLE:
            p,r=arc(ANGLE-(d-pi*RAD)/(R+RAD))
            r=r@ry(180)
        else:
            p=BASE
            r=ry(180+(d-pi*RAD-(R+RAD)*ANGLE)/RAD*180/pi)
    return p+RAD*r[:,2],r

def sword_pose(name,t,step,focus,d):
    """Pose the shoulder, then swing the wrist and sword as one assembly.

    Elevation, spread and yaw set the elbow. Heading, pitch and roll set
    the guard. The last angle is the small deviation of the wrist from
    a square grip. There is no inverse-solve singularity at the crest.
    """
    rest=np.array([23.,26.,0., -37.,-14., 4.,23.])
    stock=np.array([27.,31.,0., 28.,-9.,-14.,23.])
    if name.startswith('BOTH'):
        finish={1:[10.,57.,0., 103.,64.,0.,20.],
                2:[-10.,61.,0., 72.,-58.,9.,20.],
                3:[-15.,57.,0., 128.,64.,0.,20.]}[int(name[-1])]
        a=stock*(1-d)+d*np.array(finish)
    elif name in ['TORSO_ATTACK','TORSO_ATTACK2']:
        # Ten stock keys need a shorter arc than the two-second VJ cut.
        # Spread the rotation across successive frames to limit shortening
        # under MD3's linear vertex interpolation.
        swing=np.array([stock,
            [40,34,  0, 14, 16,-12,22],
            [57,37,  0,  3, 49, -9,21],
            [66,32,  0, -5, 65,  0,21],
            [65,26, -8,-30, 44, 24,23],
            [55,21,-19,-44, 12, 47,23],
            [44,21,-11,-39, -5, 33,21],
            [36,28, -6,-18, -9, 15,21],
            [30,31, -3,  9,-10, -3,22],stock])
        k=min(8,int(t*9))
        a=swing[k]+(t*9-k)*(swing[k+1]-swing[k])
    elif name==MARK:
        # Gather, draw up past vertical, then turn the edge into a
        # diagonal cut. The elbow leads the tip through the recovery.
        keys=np.array([rest,
            [35,31,0, -18, 8, 3,20],
            [59,39,0,   8,69,-3,19],
            [65,41,0,  14,99,-9,20],
            [68,35,0,   5,94, 4,22],
            [67,26,-9,-29,51,33,23],
            [58,17,-29,-61, 9,61,23],
            [46,16,-29,-69,-11,57,23],
            [38,18,-16,-65,-14,47,20],
            [31,19,-6,-53,-8,29,19],
            [25,23,0,-40,-14,10,21],rest],float)
        times=np.array([0,6,11,15,18,21,24,27,30,34,40,48])/48.
        # Cubic Hermite with stationary endpoints for seamless cue changes.
        k=min(len(times)-2,np.searchsorted(times,t,side='right')-1)
        dt=times[k+1]-times[k]
        u=(t-times[k])/dt
        slopes=np.zeros_like(keys)
        slopes[1:-1]=(keys[2:]-keys[:-2])/(times[2:]-times[:-2])[:,None]
        a=keys[k]+(keys[k+1]-keys[k])*u*u*(3-2*u)+dt*u*(1-u)*(
          slopes[k]*(1-u)-slopes[k+1]*u)
    elif name in (WALK,DASH):
        swing=step*(1. if name==DASH else .68)
        a=rest+swing*np.array([12,3,0,8,7,2,0])+swing*swing*np.array([3,1,0,13,7,1,0])
        # Clear the rising knee while keeping the hand quiet on footfall.
        lift=beat((t*(2 if name==DASH else 1))%1.,.29,.86)
        a+=lift*np.array([4,7,0,10,7,5,0])*(1. if name==DASH else .58)
    elif name.startswith('TORSO_'):
        a=stock+step*np.array([1,1,0,2,-1,1,0])+focus*np.array([12,4,-9,-34,43,-4,-2])
    else:
        a=rest+step*np.array([1,1,0,0,-1,1,0])+focus*np.array([11,5,-7,-18,39,21,-2])
    elevation,spread,yaw,heading,pitch,roll,slant=a
    arm=rz(yaw)@ry(-elevation)@rx(spread)
    blade=rz(heading)@ry(-pitch)@rx(roll)
    fore=blade@ry(-slant)@rz(29)
    return arm,fore,blade

def upper(name,t):
    q=2*pi*t
    d=progress(name,t)
    if name.startswith('BOTH'):q=0
    attack=name in (MARK,'TORSO_ATTACK','TORSO_ATTACK2')
    pose=name in (POSE,'TORSO_GESTURE')
    aim=name in ('TORSO_STAND','TORSO_ATTACK','TORSO_ATTACK2','TORSO_DROP','TORSO_RAISE')
    aimscale=(1-t if name=='TORSO_DROP' else t if name=='TORSO_RAISE' else 1)*aim
    step=sin(q*(2 if name==DASH else 1))
    walk=name in (WALK,DASH)
    wind=sin(q/2)**2
    focus=pose*wind
    load=wind*attack
    pulse=attack*sum(beat(t,x,x+.125) for x in (.322,.572))
    strike=attack*beat(t,.27,.78)
    prep=attack*beat(t,0,.46)
    # The second beat holds the blade. Unwind in three stages from
    # hips to shoulder to wrist, checking the swing on the third beat.
    reap=name==MARK
    check=beat(t,.52,.82)*reap
    hang=beat(t,.125,.505)*reap
    if reap:
        prep=beat(t,.019,.566)
        strike=beat(t,.315,.803)
    bellbeat=beat(t,.28,.65)*pose
    yaw_hold=beat(t,.38,.83)*reap
    turn=4.3*step+24*prep-36*strike+7*focus+8*check+5*hang
    if reap:turn-=8.6*beat(t,.311,.631)
    if name.startswith('TORSO_STAND'):turn*=.51
    df=-1 if name.endswith('2') else 1
    torso=transform([0,0,.15*sin(2*q)],rz(turn)@ry(2.4+step*1.2+6*(name==DASH)*wind+4*strike+d*(74. if df>0 else -55.))@rx(-1.6*step+3.4*focus)@rz(-13*d if name.endswith('3') else 0))
    nod=ry(6+1.67*sin(q*2)+10.8*focus-7*strike+4.7*check-3.9*hang+6.8*bellbeat)
    skull=torso@transform([.76,0,20.16],rz(-turn*.69+step*5.-21*focus-14*hang+9*check)@nod)
    out={'tag_head':skull,'spine':torso}
    kick=(.5+.5*cos(4*q))**4*(.27+.28*wind)*(1-d)
    lag=(3.4*beat(t,.42,.73)-2.6*beat(t,.62,.96))*reap
    breath=.5*sin(q) if not d else 0.
    for s,driver in [(-1,'rdriver'),(1,'ldriver')]:
        throb=(.5+.5*cos(4*q-.41*s))**5*(1-d)
        out[driver]=torso@transform(rz(s*27)@X*(.27*throb))
    out['pot']=torso@around(np.array([-6.,0.,13.]),np.zeros(3),ry((23*d if df<0 else -14*d)+1.62*breath+lag)@rx(-lag+step*(1.66 if walk else .67)))
    out['cone']=torso@transform(kick*X)
    out['tag_cone']=out['cone']@transform([7.4,0,11.3])
    for s,side in [(-1,'r'),(1,'l')]:
        swing=step*(18 if name==DASH else 12)*s*walk
        start=np.array([0,s*SHOULDER,15.4])
        elevate=7+swing+12*d
        elbow=26+5*step
        spread=17.+3*step*s
        yaw=0.
        if s<0:
            elevate+=aimscale*28+load*7+22*focus+6*bellbeat+5*check
            elbow+=21*focus+12*load-5*aimscale
            spread+=14*focus+17*load+18+aimscale*13
            yaw=aimscale*6+11*focus-7*load
            if name.startswith('TORSO_'):
                spread+=13
                elbow+=22.
            if d:
                arm_drop={1:6.,2:17.,3:32.}[int(name[-1])]
                elevate=(1-d)*elevate+d*arm_drop
                elbow=(1-d)*elbow
                spread+=d*(57-spread)
            r=rz(yaw*.32)@ry(-elevate)@rx(s*spread)
            f=rz(yaw)@ry(-elevate-elbow)@rx(s*(spread*.25-7.5))
        else:
            r,f,blade=sword_pose(name,t,step,focus,d)
        arm=torso@transform(start,r)
        joint=start-9.6*r[:,2]
        fore=torso@transform(joint,f)
        end=joint-8.15*f[:,2]
        out[side+'arm']=arm
        out[side+'fore']=fore
        pivot=end-(1.82 if s<0 else 2.67)*f[:,2]
        def grasp(m):
            axis=m[:3,1]
            # The grip stays coaxial with the pin. Roll the wrist toward
            # the gauntlet using the projected elbow direction.
            forward=unit(np.cross(axis,fore[:3,2]))
            return transform(m[:3,3],np.stack([forward,axis,np.cross(forward,axis)],axis=1))
        if s<0:
            # The bell hangs from a pinned ring. A damped swing trails
            # changes of wrist direction while the stock gun mounts in front.
            yaw=-9.-11*sin(q-.4)+12*focus+23*strike-10*hang+9*check
            hung=torso@transform(pivot,rz(yaw)@ry(-5+6*sin(q-.41)+10*strike+8*bellbeat-9*check-d*df*85)@rx(-20+5*cos(q-.67)-d*36+7*hang-8*yaw_hold+5*step*walk))
            out['tag_bell']=hung
            out[side+'hand']=grasp(hung)
            out['tassel']=hung@around(np.array([1.52,0.,-9.77]),np.zeros(3),
                rx((9*sin(q-.92)+17*check-20*strike)*(1-d))@ry((7*cos(q-1.)+17*bellbeat-14*hang)*(1-d)))
            out['tag_weapon']=torso@transform(pivot+1.84*X,rz(6*aimscale)@ry(23*(1-aimscale)+4*pulse))
        else:
            # The hilt extends along blade X through all four fingers.
            prop=torso@transform(pivot,blade)
            out['tag_grip']=prop
            out[side+'hand']=prop@transform(r=rz(-90))
            tip,r=arc(ANGLE)
            out['tag_tip']=prop@transform(tip+RAD*r[:,0],r)
            # Limit arc travel per sample so links interpolate around each
            # return instead of folding through the sprocket at high speed.
            phase=t-(.56 if reap else .32)*sin(q)/(2*pi)
            if name.startswith('BOTH'):phase=0.
            if name.startswith('TORSO_'):
                phase=.008*sin(2*q)
                if attack:phase=.19*t-.11*sin(q)/(2*pi)
                if pose:phase=t-.12*sin(q)/(2*pi)
            for j in range(LINKS):
                p,r=path(j/LINKS+phase)
                out[f'link_{j}']=prop@transform(p,r)
    return out

CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',24,14,False),('TORSO_ATTACK',10,21,False),('TORSO_ATTACK2',10,20,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',16,8,True),('TORSO_STAND2',16,8,True),
    ('LEGS_WALKCR',20,8,True),('LEGS_WALK',16,14,True),('LEGS_RUN',18,27,True),
    ('LEGS_BACK',16,14,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',16,8,True),('LEGS_IDLECR',14,7,True),('LEGS_TURN',20,16,True)]


EXTRA=[(name,48,24,True) for name in dict.fromkeys(ROAM)]
def head():
    return dict(skull=transform(),tag_eyes=transform([4.04,0,5.1]))
# Reuse a whole action or its last pose. The cfg keeps each action's own
# frame count, loop flag and fps. Head tracks remain independently indexed.
SHARED={
    'BOTH_DEAD1': 'BOTH_DEATH1',
    'BOTH_DEAD2': 'BOTH_DEATH2',
    'BOTH_DEAD3': 'BOTH_DEATH3',
    'LEGS_JUMPB': 'LEGS_JUMP',
    'LEGS_LANDB': 'LEGS_LAND',
    'TORSO_ATTACK2': 'TORSO_ATTACK'
}

def score():
    frames={'lower':[],'upper':[],'head':[head()]}
    cfg=['// '+NAME,'footsteps mech','sex m','headoffset 0 0 0','']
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
    the quantized mesh. Edge details can be very small.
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
