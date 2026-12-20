"""Anatomical pivots, two-link leg solve and separate hand and prop keys."""
from math import sin, cos, pi
from functools import lru_cache
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit
from identity import DUKE, NAME
FLOOR=-24.
STRIDE=32.
SHOULDER=9.25 if DUKE else 8.62
SCALE=1 if DUKE else .87
MARK='SALVO' if DUKE else 'DRAW'
POSE='CHECK' if DUKE else 'GUARD'
WALK='PROWL' if DUKE else 'STALK'
DASH='CHARGE' if DUKE else 'FLURRY'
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

@lru_cache(None)
def contact_cloud(s):
    # Use the envelope of all three footwear meshes as the foot rolls over
    # its toe or heel during a fall. Feet otherwise share a flat sole plane.
    from legs import boot
    from geometry import Geometry
    vertices=[]
    for lod in range(3):
        g=Geometry(lod)
        boot(g,s)
        vertices.extend(v for v,*_ in g.parts[g.bone])
    return np.vstack(vertices)
def ease(t,a,b):
    x=min(1,max(0,(t-a)/(b-a)))
    return x*x*(3-2*x)

def pose_hold(t,a,b,c,d):
    return ease(t,a,b)*(1-ease(t,c,d))

# Frames of mechanical release. Keys drive the shot, audio and sidecar.
SHOTS=(16,28)
def recoil(t,delay,width):
    return sum(pose_hold(t*48,i+delay,i+delay+1,i+delay+1.05,i+delay+width) for i in SHOTS)

def lower(name,t):
    if 'DEAD' in name:t=1.
    d=progress(name,t)
    fa=1 if name.endswith('1') else -1
    q=2*pi*t
    sidefall=d*name.endswith('3')
    cycles=drive(name)
    run=name in ('LEGS_RUN',DASH)
    if name==DASH:t=(t*2)%1
    swing=sin(2*pi*t)
    w=sin(q/2)**2
    attack=name==MARK
    crouch=name.endswith('CR')
    hop=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    stride=1 if name==DASH else cycles
    pivot=name=='LEGS_TURN'
    swim=name=='LEGS_SWIM'
    # Knees take the load on the beat. The hips pass over the support foot.
    slip=swing*(1.54 if cycles else .43)
    if name==MARK:slip+=.69*pose_hold(t,.02,.31,.69,.98)
    if name==POSE:slip-=.73*pose_hold(t,.07,.38,.54,.91)
    if d:slip*=1-d
    bend=(1.75 if DUKE else 3.6)*w*attack+(7.5 if crouch else 0)
    push=.63*pose_hold(t,.075,.31,.66,.95)*attack
    if attack:
        bend=1.66*pose_hold(t,.055,.27,.69,.93)+.52*recoil(t,2,7)
        push-=.23*recoil(t,1.8,6)
    sway=-slip-1.3*push
    drop=((23.165 if DUKE else 22.925) if fa>0 else (23.213 if DUKE else 21.71))*d+bend+(.9 if run else .5)*swing**2*abs(stride)+.72*w*(name==POSE)+2.7*w*('LAND' in name)
    if cycles:
        # Match the upright key when a travelling cue cuts to a still cue.
        bob=(.55 if not run else 1.06)*cos(4*pi*t-.53)
        drop+=abs(stride)*(bob-(.55 if not run else 1.06)*cos(.53)*cos(2*pi*t)**8)
    if 'JUMP' in name:drop+=1.19*beat(t,0,.34)
    if 'LAND' in name:
        drop+=1.59*beat(t,0,.71)
        hop*=1-ease(t,0,.3333)
    twist=rz(31*sidefall+(9.6 if cycles else 1.4)*swing-7*push)@ry(d*fa*26+2.1*push)@rx(-1.51*sway)
    hip=np.array([1.8*push-2*crouch-1.6*d,sway,(6.35 if DUKE else 5.25)-drop])
    root=transform(hip,twist)
    out={'tag_torso':root,'pelvis':root@transform(r=ry(57*d)) if d and fa>0 and not DUKE else root}
    for s,side in [(-1,'r'),(1,'l')]:
        a=point(root,[0,3.23*s,0])
        dist,lift,u=placement(s,t)
        if not cycles:dist,lift,u=placement(s,0.)
        x=dist*(stride or 1)-hop*(3+s*4)
        rise=lift*(8.45 if run else 5.25)*abs(stride)+hop*(3.7+s*1.6)
        if pivot:
            x=dist*.127+2.37*s
            rise=lift*2.16
        if swim:
            x=6.6*s*swing-3
            rise=4.71+2.53*s*cos(q)
        ankle=np.array([x, s*(5.34+(.44*lift if cycles else 0)),-20.7+rise])
        if d:
            target=rz(31*sidefall)@np.array([-fa*(26.84+s*.29-(2.9 if sidefall and s==1 else 0)),s*7.11,-17.69 if fa==1 else -20.36])
            ankle=(1-d)*ankle+d*(target-1.6*X)
        foot=rz(s*(10 if DUKE else 18))@ry(max(0,sin(2*pi*u))*lift*18*min(1,abs(stride))+hop*8.)
        if cycles:
            pitch=(18 if run else 12)*sin(2*pi*u)*lift*min(1,abs(stride))
            if cycles<0:pitch=-pitch
            if swim:pitch=19+4*s*swing
            foot=rz(s*(10+lift*(23 if pivot else 3)))@ry(pitch)
        if d:foot=rz(31*sidefall)@ry((113 if fa==1 else -81)*d)@rz(s*(12+19*d))
        if d:ankle[2]=FLOOR-(contact_cloud(s)@foot[2]).min()
        # Knee follows the thigh's bend plane, with extra turnout at low stance.
        L=np.linalg.norm(ankle-a)
        direction=unit(ankle-a)
        pole=np.array([1,s*(.27+(.105 if not DUKE else .062)*bend+d*.45),.0])
        quad=unit(pole-direction*(pole@direction))
        k=(a+ankle)*.5+quad*np.sqrt(max(.16,14.18**2-(.5*L)**2))
        if d:k[2]=max(-19.48,k[2])
        for name0,start,end,span in [('thigh',a,k,14.18),('shin',k,ankle,14.18)]:
            r=rot(-Z,end-start)@rz(s*(10 if DUKE else 18))
            out[side+name0]=transform(start,r)
        # Roll the cloth gradually from the fixed waistband to the knee.
        # All three joints share the trousers' unrotated pelvis coordinates.
        axis=unit(twist.T@(k-a))
        halfway=unit(axis-Z)
        for key,dir0,fraction in [('yoke',halfway,.5),('pocket',unit(halfway+axis),.75),('pants',axis,1.)]:
            R=twist@rot(-Z,dir0)@rz(s*10*fraction)
            out[side+key]=transform(a,R)@transform([0,-3.23*s,0])
        out[side+'foot']=transform(ankle,foot)
        out['tag_'+side+'sole']=out[side+'foot']@transform([0,0,-3.3])
    return out

def upper(name,t):
    if 'DEAD' in name:t=1.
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
    # Check: lift, roll inwards for inspection, catch the audience looking.
    # Salvo: get on target before either shot and recover on separate clocks.
    focus=pose*pose_hold(t,.047,.398,.578,.943)
    salute=pose*pose_hold(t,.27,.45,.535,.73)
    load=attack*pose_hold(t,.032,.299,.727,.984)
    strike=attack*pose_hold(t,.09,.318,.731,.969)
    kick=attack*recoil(t,0,3.45)
    pulse=attack*recoil(t,.4,5.86)
    lag=attack*recoil(t,1.58,6.6)
    if attack and aim:
        # Ten stock keys have their own sampling grid.
        kick=beat(t,.24,.431)+beat(t,.46,.65)
        pulse=beat(t,.24,.466)+beat(t,.455,.686)
        lag=beat(t,.32,.58)+beat(t,.54,.794)
    turn=(6.21 if walk else 2.19)*step-11.3*load+5*focus-3*salute+3.3*lag
    inspect=pose*pose_hold(t,.115,.36,.441,.634)
    glance=pose*pose_hold(t,.448,.635,.738,.961)
    if pose:turn+=3.6*glance
    breathe=.21*sin(q)-.042*sin(2*q)
    if name.startswith('BOTH'):breathe=0
    df=1 if name.endswith('1') else -1
    torso=transform([-.49*lag,0,breathe],rz(turn)@ry(2.4+step*1.2+6*(name==DASH)*wind+4*strike-2.4*lag+d*((64 if df>0 else -68.5)-2.4))@rx(-1.6*step+3.4*focus))
    nod=ry(4+1.73*sin(q*2)+9.1*inspect-9.7*glance-3.9*lag-5.2*strike)
    skull=torso@transform([.76,0,19.55],rz(-turn*.72+step*3.3+21*inspect-13*glance-4.9*strike)@nod@rx(-5.6*glance+3*inspect)@rz(43*d*df)@ry(-14*d*(df<0)))
    out={'tag_head':skull,'spine':torso}
    settle=sin(q*2)*(.26 if not walk else 1)
    out['pendant']=torso@transform([5.59,0,13.01],rx(-7.2*step-4.1*settle+9*lag+4*salute)@ry(-7-8*abs(settle)-19*lag))
    for s,side in [(-1,'r'),(1,'l')]:
        swing=s*(step*(23 if name==DASH else 16)-4.13*(1-cos(q*(2 if name==DASH else 1))))*walk
        start=np.array([0,s*SHOULDER,15.4])
        elevate=7+swing+12*d
        elbow=26+3.5*step+walk*(7*s*step+11*abs(step))
        spread=17.+3*step*s
        yaw=0.
        wrist=0.
        if s<0:
            elevate+=aimscale*63+load*(3 if aim else 18)-5*pulse
            elbow+=16*focus+8*load-5*aimscale
            spread+=9*focus-9*aimscale
            yaw=aimscale*16+22*focus
        else:
            spread+=max(0,-swing)*.49
            elevate+=max(0,-swing)*.44
            elevate+=65.5*load+33*focus-3.6*pulse+1.6*lag
            elbow+=1.4*load+65*focus+11*pulse-3.4*lag
            spread+=-9*load+3*focus-3*salute
            yaw=-6.8*load-11*focus-2*salute
            wrist=11*pulse-3*lag+6*salute
        if d:
            fall_brace=beat(t,.11,.91)
            elevate+={(True,1):27,(True,-1):41,(False,1):12,(False,-1):-13}[df>0,s]*fall_brace
            elbow+=(11+5*s)*fall_brace
            elevate=(1-d)*elevate+d*df*(8 if s==1 else 11)
            elbow=(1-d)*elbow
            spread+=d*((82 if name.endswith('3') else 51 if s==1 else 34)-spread)
        r=rz(yaw*.32)@ry(-elevate)@rx(s*spread)
        f=rz(yaw)@ry(-elevate-elbow)@rx(s*(spread*.25-7.5))
        arm=torso@transform(start,r)
        joint=start-9.6*r[:,2]
        fore=torso@transform(joint,f)
        end=joint-8.15*f[:,2]
        hand=torso@transform(end,f@ry(-wrist))
        out[side+'arm']=arm
        middle=rz(yaw*.66)@ry(-elevate-elbow*.5)@rx(s*(spread*.625-3.75))
        out[side+'elbow']=torso@transform(joint,middle)@transform(9.6*Z)
        out[side+'ext']=fore@transform(9.6*Z)
        out[side+'fore']=fore
        out[side+'hand']=hand
        if s<0:
            out['tag_weapon']=torso@transform(end-1.6*f[:,2]+.9*X,rz(7*aimscale)@ry(37*(1-aimscale)+4*pulse))
        else:
            # Hinge around the wrist, not the middle of the fist.
            palm=f@ry(-wrist)@rz(9*salute)
            if d:
                # Rotate the wrist with the fall and keep the palm attached.
                palm=ry(-d*df*90)@rz(32*d)@ry((1-d)*57-90)
            prop=torso@transform(end,palm)@transform(-1.72*Z,ry(90))
            out['lhand']=torso@transform(end,palm)
            out['tag_grip']=prop
            out['tag_tip']=prop@transform([9.39,0,2.46])
            out['slide']=prop@transform([-1.13*kick-.32*pose*beat(t,.32,.431),0,0])
            out['trigger']=prop@transform([-.226*kick,0,0])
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
    return dict(skull=transform(),tag_eyes=transform([3.55,0,4.58]))
def score():
    frames={'lower':[],'upper':[],'head':[head()]}
    cfg=['// '+NAME,'footsteps '+('boot' if DUKE else 'default'),'sex m','headoffset 0 0 0','']
    clips={}
    # Reuse a range only when *all* authored transforms match. A tag can
    # move independently of the skin, particularly during weapon changes.
    aliases={'LEGS_JUMPB':'LEGS_JUMP','LEGS_LANDB':'LEGS_LAND',
             'TORSO_ATTACK2':'TORSO_ATTACK'}
    for name,num,fps,loop in CLASSIC+EXTRA:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        stock=(name,num,fps,loop) in CLASSIC
        target='BOTH_DEATH'+name[-1] if name.startswith('BOTH_DEAD') else aliases.get(name)
        # Both parts of a death have a common config index. A held pose
        # references the last sample in that same death's frame range.
        for part,fn,skip in [('lower',lower,'TORSO_'),('upper',upper,'LEGS_')]:
            if name.startswith(skip):continue
            samples=[fn(name,i/(num if loop else max(1,num-1))) for i in range(num)]
            stream=frames[part]
            if target:
                base=clips[target]
                index=base[part]+base['count']-num
                if index<base[part] or not all(a.keys()==b.keys() and
                        all(np.array_equal(a[k],b[k]) for k in a)
                        for a,b in zip(stream[index:index+num],samples,strict=True)):
                    raise ValueError(f'{name} no longer matches {target}. Give it a separate range.')
                clip[part]=index
            else:
                clip[part]=len(stream)
                stream.extend(samples)
        if stock:
            if name=='LEGS_WALKCR':
                correction=len(frames['upper'])-clips['TORSO_GESTURE']['upper']
            start=clip['lower']+correction if name.startswith('LEGS_') else clip['upper']
            cfg.append(f'{start:4} {num:3} {num if loop else 0:3} {fps:3}  // {name}')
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
