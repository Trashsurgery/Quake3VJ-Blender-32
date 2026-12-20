"""Anatomical pivots, two-link leg solve and separate hand and prop keys."""
from math import sin, cos, pi
from functools import lru_cache
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit
from identity import NAME
FLOOR=-24.
STRIDE=32.
SHOULDER=11.67
MARK='RIPOSTE'
POSE='PARLEY'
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
    slip=swing*(1.24 if cycles else .38)
    bend=(3.32)*w*attack+(7.5 if crouch else 0)
    push=beat(t,.43,.89)*attack
    sway=-slip-1.3*push
    drop=(22.95 if fa>0 else 22.48)*d+bend+(.9 if run else .5)*swing**2*abs(stride)+.72*w*(name==POSE)+2.7*w*('LAND' in name)
    twist=rz(31*sidefall+(6.7 if cycles else 1.4)*swing+13*push)@ry(d*fa*26)@rx(-2.1*sway)
    hip=np.array([1.8*push-2*crouch-1.6*d,sway,5.81-drop])
    root=transform(hip,twist)
    out={'tag_torso':root,'pelvis':root}
    for s,side in [(-1,'r'),(1,'l')]:
        a=point(root,[0,3.23*s,0])
        dist,lift,u=placement(s,t)
        if not cycles:dist,lift,u=placement(s,0.)
        x=dist*(stride or 1)-hop*(3+s*4)
        rise=lift*(8.45 if run else 5.25)*abs(stride)+hop*(3.7+s*1.6)
        ankle=np.array([x, s*(6.15 if s<0 else 6.76),-20.7+rise])
        if d:
            target=rz(31*sidefall)@np.array([-fa*(26.84+s*.29-(2.9 if sidefall and s==1 else 0)),s*7.11,-17.69 if fa==1 else -20.36])
            ankle=(1-d)*ankle+d*(target-1.6*X)
        foot=rz(s*(10 if s<0 else 18))@ry(max(0,sin(2*pi*u))*lift*18*min(1,abs(stride))+hop*8.)
        if d:foot=rz(31*sidefall)@ry((113 if fa==1 else -81)*d)@rz(s*(12+19*d))
        if d:ankle[2]=FLOOR-(contact_cloud(s)@foot[2]).min()
        # Knee follows the thigh's bend plane, with extra turnout at low stance.
        L=np.linalg.norm(ankle-a)
        direction=unit(ankle-a)
        pole=np.array([1,s*(.27+(.082 if s>0 else .057)*bend+d*.45),.0])
        quad=unit(pole-direction*(pole@direction))
        k=(a+ankle)*.5+quad*np.sqrt(max(.16,14.18**2-(.5*L)**2))
        if d:k[2]=max(-19.48,k[2])
        for name0,start,end,span in [('thigh',a,k,14.18),('shin',k,ankle,14.18)]:
            r=rot(-Z,end-start)@rz(s*(10 if s<0 else 18))
            out[side+name0]=transform(start,r)
        out[side+'foot']=transform(ankle,foot)
        out['tag_'+side+'sole']=out[side+'foot']@transform([0,0,-3.3])
    return out

def upper(name,t):
    if 'DEAD' in name:t=1.
    q=2*pi*t
    d=progress(name,t)
    if name.startswith('BOTH'):q=0.
    move=name in (WALK,DASH)
    volley=name in (MARK,'TORSO_ATTACK','TORSO_ATTACK2')
    look=name in (POSE,'TORSO_GESTURE')
    stand=name in ('TORSO_STAND','TORSO_ATTACK','TORSO_ATTACK2','TORSO_DROP','TORSO_RAISE')
    step=sin(q*(2 if name==DASH else 1))
    aim=(1-t if name=='TORSO_DROP' else t if name=='TORSO_RAISE' else 1)*stand
    lift=sin(.5*q)**2
    talk=look*lift
    glance=look*beat(t,.04,.79)
    left=volley*beat(t,.22,.69)
    cut=volley*beat(t,.49,.96)
    ready=volley*beat(t,0.,.645)
    pulse=volley*(beat(t,.155,.28)+beat(t,.365,.49))
    df=1 if name.endswith('1') else -1
    turn=4.2*step+11*ready-17*left+25*cut-5*talk
    pitch=2.4+1.7*step+8*cut-3*pulse+lift*6*(name==DASH)
    torso=transform([0,0,.18*sin(2*q)],rz(turn)@ry(pitch+d*((63.5 if df>0 else -68)-2.4))@rx(-1.46*step+4*talk))
    # Separate eyelines drive a brief exchange before the other head spots a target.
    gunner=torso@transform([.75,-5.12,20.42],rz(-6+4*step-.69*turn+49*glance-27*d)@
                ry(5.58-5.1*pulse+5*glance+2*sin(2*q)-11*d*(df<0)))
    monk=torso@transform([.75,5.12,20.42],rz(6-5*step-.72*turn-47*look*beat(t,.23,.98)+27*d)@
                ry(5.34+4.3*left+2.4*step-6*cut-13*d*(df<0)))
    out={'tag_head':gunner,'tag_monk':monk,'spine':torso,
         'tag_hub':torso@transform([6.08,0,11.69],rx(7*step+110*talk+136*left-68*cut)),
         'tag_weapon':torso@transform([4.09,-10.55,17.98],ry(22*(1-aim)+5*pulse))}
    for s,side in [(-1,'r'),(1,'l')]:
        shoulder=np.array([0,s*SHOULDER,15.5])
        swing=step*(24 if name==DASH else 16)*s*move
        if s<0:
            # The pistol swings out of the blade's plane after the second shot.
            high=(aim+(1-aim)*ready)
            if volley:high=ready
            elevate=8+swing*.64+54*high+24*talk+2*pulse
            elbow=28+11*high+59*talk+18*pulse
            spread=18+9*cut+6*step**2*move-9*high
            yaw=12*high-10*talk-32*cut
            wrist=8*pulse
        else:
            elevate=7+swing+max(0,-swing)*.87+32*left+55*cut+19*talk
            elbow=29+3.6*step+37*left+13*cut+39*talk
            spread=18+10*name.startswith("TORSO")+max(0,-swing)*.41+33*left-10*cut+3*talk
            yaw=-16*talk-54*cut+8*left
            wrist=7*left
        if d:
            elevate=elevate*(1-d)+d*df*7
            elbow*=1-d
            spread+=d*((76 if name.endswith('3') else 48 if s>0 else 43)-spread)
        r=rz(yaw*.32)@ry(-elevate)@rx(s*spread)
        f=rz(yaw)@ry(-elevate-elbow)@rx(s*(spread*.27-7.25))
        joint=shoulder-9.6*r[:,2]
        end=joint-8.15*f[:,2]
        out[side+'arm']=torso@transform(shoulder,r)
        mid=rz(yaw*.66)@ry(-elevate-elbow*.5)@rx(s*(spread*.635-3.625))
        out[side+'elbow']=torso@transform(joint,mid)@transform(9.6*Z)
        out[side+'fore']=torso@transform(joint,f)
        out[side+'ext']=out[side+'fore']@transform(9.6*Z)
        out[side+'hand']=torso@transform(end,f@ry(-wrist))
        pivot=end-1.72*f[:,2]
        if s<0:
            prop=rz(yaw)@ry(90-elevate-elbow-wrist)@rx(-7)
        else:
            prop=rz(-42+42*name.startswith("TORSO")*(1-max(left,cut,talk))+max(0,-swing)*1.28+72*left-28*cut-9*talk)@ry(23+2*step-61*left-7*cut-22*talk)@rx(-23+32*cut)
        if d and s>0:
            prop=rz(-42+20*d)@ry(23-12*d)@rx(-23+9*d)
        if s<0:
            out['pistol']=torso@transform(pivot,prop)
            out['slide']=out['pistol']@transform([-pulse*1.18,0,0])
            out['tag_muzzle']=out['pistol']@transform([9.39,0,2.46])
        else:
            out['tag_grip']=torso@transform(pivot,prop)
            out['tag_tip']=out['tag_grip']@transform([24.8,0,1.12])
    return out

CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',24,14,False),('TORSO_ATTACK',14,25,False),('TORSO_ATTACK2',14,25,False),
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
    cfg=['// '+NAME,'footsteps boot','sex m','headoffset 0 0 0','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={'LEGS_JUMPB':'LEGS_JUMP',
           'LEGS_LANDB':'LEGS_LAND',
           'TORSO_ATTACK2':'TORSO_ATTACK'}
    for name,num,fps,loop in CLASSIC+EXTRA:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        for part,fn,skip in [('lower',lower,'TORSO_'),('upper',upper,'LEGS_')]:
            if name.startswith(skip): continue
            keys=[fn(name,i/(num if loop else max(1,num-1))) for i in range(num)]
            other=clips.get(reuse.get(name),{})
            first=other.get(part)
            if name.startswith('BOTH_DEAD'):
                fall_clip=clips['BOTH_DEATH'+name[-1]]
                first=fall_clip[part]+fall_clip['count']-1
            if first is not None:
                stored=frames[part][first:first+num]
                if len(stored)==num and all(a.keys()==b.keys() and
                        np.allclose(list(a.values()),list(b.values()),atol=1.e-12,rtol=0)
                        for a,b in zip(keys,stored)):
                    clip[part]=first
                    continue
            clip[part]=len(frames[part])
            frames[part].extend(keys)
        if (name,num,fps,loop) in CLASSIC:
            # The game subtracts the upper-only frame span from leg rows.
            if name.startswith('LEGS_'):
                start=clip['lower']+len(frames['upper'])-clips['TORSO_GESTURE']['upper']
            else:
                start=clip['upper']
            if name.startswith('BOTH_') and start!=clip['lower']:
                raise ValueError('shared fall ranges must align: '+name)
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
