"""Resonator motion score. Matrices use column vectors. Times are in clip cycles."""
from math import pi, sin, cos, sqrt
import numpy as np
from geometry import rx,ry,rz,unit,I,X,Y,Z

# Ordered exactly like animNumber_t. Six order gestures may reuse TORSO_GESTURE
# via CG_ParseAnimationFile's legacy 25-row fallback.
CLASSIC=[
    ('BOTH_DEATH1',11,17,False),('BOTH_DEAD1',1,17,False),
    ('BOTH_DEATH2',11,16,False),('BOTH_DEAD2',1,16,False),
    ('BOTH_DEATH3',11,18,False),('BOTH_DEAD3',1,18,False),
    ('TORSO_GESTURE',20,14,False),('TORSO_ATTACK',6,16,False),
    ('TORSO_ATTACK2',8,18,False),('TORSO_DROP',5,16,False),
    ('TORSO_RAISE',5,16,False),('TORSO_STAND',12,6,True),('TORSO_STAND2',10,7,True),
    ('LEGS_WALKCR',12,13,True),('LEGS_WALK',14,15,True),
    ('LEGS_RUN',12,20,True),('LEGS_BACK',12,18,True),('LEGS_SWIM',10,12,True),
    ('LEGS_JUMP',7,16,False),('LEGS_LAND',5,18,False),
    ('LEGS_JUMPB',7,16,False),('LEGS_LANDB',5,18,False),
    ('LEGS_IDLE',10,5,True),('LEGS_IDLECR',8,5,True),('LEGS_TURN',8,15,True)]
# These dual tracks follow all classic frames, invisible to the stock animation table.
DANCES=[('PULSE',16,16,True),('SWEEP',24,12,True)]
SIDES=[(-1,'right'),(1,'left')]

def transform(p=(0.,0.,0.),r=I):
    m=np.eye(4)
    m[:3,:3]=r
    m[:3,3]=p
    return m

def ik(root,end,pole,L1,L2):
    """Solve two link lengths in a plane and orient the local -Z link axes."""
    a=unit(end-root)
    d=np.clip(np.linalg.norm(end-root),abs(L1-L2)+.05,L1+L2-.015)
    distal=root+a*d
    h=unit(pole-a*np.dot(a,pole))
    along=(d*d+L1**2-L2**2)/(2*d)
    joint=root+a*along+h*sqrt(max(0,L1**2-along**2))
    def orient(v):
        z=unit(v)
        y=unit(Y-z*np.dot(z,Y))
        if np.linalg.norm(y)<.001: y=X
        return np.column_stack([np.cross(y,z),y,z])
    return transform(root,orient(root-joint)),transform(joint,orient(joint-distal)),distal

def smooth(f):
    f=min(1,max(0,f))
    return f*f*(3.-2.*f)

def fall(name,t):
    if not name.startswith('BOTH'): return 0,0
    return int(name[-1]),1. if 'DEAD' in name else smooth(t)

def legs(name,t):
    q=2*pi*t
    beat=.5-.5*cos(q*2)
    dy=.2*sin(q)
    dx=0.
    z=3.93+.20*sin(q)
    yaw=lean=roll=0.
    death,f=fall(name,t)
    walk=name in ('LEGS_WALK','LEGS_WALKCR','LEGS_RUN','LEGS_BACK')
    run=name in ('LEGS_RUN','LEGS_BACK')
    crouch=name in ('LEGS_WALKCR','LEGS_IDLECR')
    if crouch:
        z-=11.85
        dx=-5.1
        lean=12.
    if walk:
        z-=(2.72 if run else 1.36)+(1.7 if run else .68)*cos(q*2)
        dy=.81*sin(q)
        yaw=7.*sin(q)
        lean+=6 if run else 2
    if name=='LEGS_TURN':
        yaw=10*sin(q)
    if 'JUMP' in name:
        z-=4.5*sin(pi*t)
        lean=-7 if name.endswith('B') else 7
    if 'LAND' in name:
        z-=6.8*sin(pi*t)
        lean=9*sin(pi*t)
    if name=='LEGS_SWIM':
        z=1.3
        lean=25
    if name in ('PULSE','SWEEP'):
        dy=(1.64 if name=='PULSE' else 2.95)*sin(q)
        z=3.05-(3.9 if name=='PULSE' else 2.4)*beat
        yaw=sin(q)*(8 if name=='PULSE' else 16)
        roll=-4.6*sin(q)
        lean=3.*beat
    if death:
        dx=[0,-5,4,-2][death]*f
        dy=(3 if death==3 else 0)*f
        z=4-19.7*f-2.4*sin(pi*f)
        lean=[0,-92,88,-82][death]*f
        yaw=(43 if death==3 else 0)*f
        roll=(-17 if death==3 else 0)*f
    root=np.array([dx,dy,z])
    spine=rz(yaw)@ry(lean)@rx(roll)
    out={'waist':transform(root,spine),'tag_torso':transform(root+spine@Z*4.63,spine)}
    for s,label in SIDES:
        hip=root+spine@Y*(3.81*s)
        x=-1.92*s
        y=5.77*s
        lift=tip=0.
        if walk:
            phase=q+(pi if s<0 else 0)
            # The sole moves at constant ground speed during stance. The
            # cycloidal return starts and ends at the same horizontal speed.
            cycle=(phase/(2*pi))%1.
            recovery=max(0.,2*cycle-1.)
            swing=recovery-sin(2*pi*recovery)/(2*pi)
            x=(11.66 if run else 7.68)*(1-4*cycle+4*swing)*(-1 if name=='LEGS_BACK' else 1)
            y=4.4*s
            lift=(9 if run else 4.7)*max(0,-sin(phase))**1.5
            tip=lift*1.67
        if 'JUMP' in name:
            x+=(6.68 if s==1 else -6)*t
            lift=(8.9 if s==1 else 3.76)*t
            tip=lift*2.2
        if name=='LEGS_SWIM':
            x=-7+6*s*sin(q)
            lift=6.42+3.35*s*sin(q)
            tip=25
        if 'TURN' in name:
            lift=2.5*max(0,s*sin(q))
        if name in ('PULSE','SWEEP'):
            y=s*7.33
            x=s*2.65
            lift=max(0,-s*sin(q))**4*(.9 if name=='PULSE' else 3.3)
        if death:
            x+=f*(16.76 if death!=2 else -22.2)
            y+=f*(4.62*s+(6 if death==3 else 0))
            lift=(2.1 if death!=2 else 5.2)*f+.95*sin(pi*f)
            tip=f*(-62 if death!=2 else 63)
        knee=X if not death else unit(X*(1-f*.88)+Z*f*(1 if death!=2 else -1))
        thigh,shin,ankle=ik(hip,np.array([x,y,-20.15+lift]),knee+Y*.12*s,12.8,13.)
        out['thigh'+label]=thigh
        out['shin'+label]=shin
        out['boot'+label]=transform(ankle,rz(s*(11 if not walk else 3))@ry(tip))
        out['tag_foot_'+label]=transform(ankle-Z*3.85)
    return out

def torso(name,t):
    q=2*pi*t
    death,f=fall(name,t)
    hit=0.
    pitch=roll=yaw=0.
    rise=.28*sin(q)
    step=0.
    dance=name in ('PULSE','SWEEP')
    if name=='TORSO_ATTACK':
        hit=sin(pi*min(t*1.47,1))**2
        pitch=-6*hit
    if name=='TORSO_ATTACK2':
        hit=sin(pi*t)**2
        yaw=sin(q)*27.
        pitch=10*hit
    if name=='TORSO_DROP': step=smooth(t)
    if name=='TORSO_RAISE': step=smooth(1-t)
    if death:
        rise=0
        roll=sin(pi*f)*9
        yaw=17*sin(pi*f)
    if dance:
        yaw=sin(q)*(16 if name=='PULSE' else -21)
        pitch=4-4*cos(2*q)
        roll=sin(q)*6.
    gesture=sin(pi*t)**2 if name=='TORSO_GESTURE' else 0.
    spine=transform((0,0,rise),rz(yaw)@ry(pitch)@rx(roll))
    neck=rz(-yaw*.8+gesture*26*sin(2*q))@ry(-pitch+.8*sin(q)+15*gesture+f*19)
    out={'enclosure':transform(),'tag_head':transform((.62,0,17.65),neck)}
    excursion=(.16+.15*sin(2*q)) if not dance else .98*(.5-.5*cos(2*q))**3
    excursion+=.24*hit
    axis=X
    out['woofer']=transform(axis*excursion)
    out['tag_bass']=transform(np.array([7.29,0,9.8])+axis*(excursion-.54))
    for s,label in SIDES:
        shoulder=np.array([0.,10.62*s,13.62])
        pod=shoulder+np.array([-.41,1.8*s,.67+gesture+(.68*s*sin(q) if dance else 0)])
        cone=rz(23*s)
        pump=.16+.155*cos(2*q+s*.63)
        if dance: pump=.63*(.5+.5*sin(2*q+s*1.1))**2
        out['pod'+label]=transform(pod)
        out['speaker'+label]=transform(pod+cone@X*pump)
        out['tag_audio_'+label]=transform(pod+cone@X*(5.8+pump),cone)
        # Primary grip and forward supporting hand. Idle gauntlet is one-handed.
        goal=np.array([9.42,-9.64,6.54]) if s<0 else np.array([11.8,3.12,5.95])
        relaxed=np.array([3.7,s*12.98,-4.12])
        if name in ('TORSO_STAND2','TORSO_ATTACK2'):
            goal=relaxed.copy()
            if s<0:
                goal=np.array([10.84+6*hit,-9.5+5*hit,3.28+6.5*hit])
        goal=(1-step)*goal+step*relaxed
        if name=='TORSO_ATTACK': goal+=np.array([-2.3,0,.45])*hit
        if gesture:
            target=np.array([12.3+3*sin(2*q),s*(17.6+2.7*cos(2*q)),23.+4*sin(2*q+s)])
            goal=goal*(1-gesture)+target*gesture
        if death:
            goal=(1-f)*goal+f*np.array([1.61*s,17.7*s,-1.16+4*s])
        if name=='PULSE':
            goal=np.array([7+4.8*cos(2*q),s*(14.25+3.7*cos(q)),2.5+8.62*s*sin(q)+4*cos(2*q)])
        if name=='SWEEP':
            goal=np.array([9.5+5.6*s*cos(q),s*(14.42+4.36*cos(q)),10.4+12.63*s*sin(q)])
        pole=np.array([-1.16 if dance else -.53-1.36*gesture,s*.77,-1.])
        upper,arm,hand=ik(shoulder,goal,pole,9.4,9.56)
        # Keep the bicep grille facing forward as the elbow swings sideways.
        upper[:3,1]=unit(np.cross(upper[:3,2],X))
        upper[:3,0]=np.cross(upper[:3,1],upper[:3,2])
        out['bicep'+label]=upper
        out['bracer'+label]=arm
        out['hand'+label]=transform(hand,ry(-16 if dance else 0))
        out['tag_hand_'+label]=transform(hand,arm[:3,:3])
        if s<0:
            weapon=ry(66*step-24*gesture)
            out['tag_weapon']=transform(hand+weapon@np.array([-4.6,0,2.93]),weapon)
    out={n:spine@m for n,m in out.items()}
    out['tag_torso']=transform()
    return out

def settle(frames,model,stop):
    """Find the support point of the entire chassis throughout each fall."""
    for index in range(stop):
        lower=frames['lower'][index]
        upper=frames['upper'][index]
        parent=transform()
        floor=0.
        for part,pose in [('lower',lower),('upper',upper),('head',frames['head'][0])]:
            for name,link,v,_ in model[part]:
                m=parent@pose[link]
                floor=min(floor,(v[:,:3]@m[2,:3]).min()+m[2,3])
            if part=='lower': parent=lower['tag_torso']
            if part=='upper': parent=parent@upper['tag_head']
        for link in lower.values(): link[2,3]+=-24.-floor

def score(model=None):
    frames={'lower':[],'upper':[],'head':[{'helmet':transform(),'tag_head':transform()}]}
    cfg=['// R-08   start  length  loop  fps','footsteps mech','sex n','headoffset 0 0 0','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={'LEGS_LANDB':'LEGS_LAND'}
    for name,num,fps,loop in CLASSIC+DANCES:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        for part,fn,skip in [('lower',legs,'TORSO_'),('upper',torso,'LEGS_')]:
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
    if model is not None: settle(frames,model,clips['TORSO_GESTURE']['upper'])
    return frames,clips,'\n'.join(cfg)+'\n'
