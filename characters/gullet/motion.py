"""Suspended throat, positively driven bellows and a three-hand crawling gait."""
from math import sin, cos, pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit
from identity import NAME
FLOOR=-24.
STRIDE=21.
MARK='VOLLEY'
POSE='INHALE'
WALK='HAUL'
DASH='SCRABBLE'
ROAM=[WALK,POSE,MARK,WALK,DASH,WALK,MARK,WALK]
HITS=(.317,.401,.485,.568,.651,.735)
EYE_CENTER=np.array([8.,-2.,14.65])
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
    return {WALK:1,DASH:2,'LEGS_WALK':1,'LEGS_RUN':1.1,'LEGS_WALKCR':.68,
        'LEGS_BACK':-1,'LEGS_TURN':.22,'LEGS_SWIM':.5}.get(name,0)
def progress(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else t*t*(3-2*t)
def beat(t,a,b):
    return sin(pi*min(1.,max(0,(t-a)/(b-a))))**2
def placement(t):
    f=t%1
    u=max(0.,(f-.69)/.31)
    return .345-f+u-sin(2*pi*u)/(2*pi),sin(pi*u)**2
def rhythm(name,t):
    return 2*pi*t*(2 if name==DASH else 1)
def recoil(name,t):
    return sum(beat(t,a-.019,a+.066) for a in HITS) if name in (MARK,'TORSO_ATTACK','TORSO_ATTACK2') else 0.

def lower(name,t):
    if 'DEAD' in name:t=1.
    d=progress(name,t)
    speed=drive(name)
    step=t*(2 if name==DASH else 1) if speed else 0.
    q=rhythm(name,t)
    w=0 if name.startswith('BOTH') else sin(pi*t)**2
    crouch=name.endswith('CR')
    jolt=recoil(name,t)
    up=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    sway=1.61*sin(2*pi*step)
    tilt=9*d*(1 if name.endswith('2') else -1 if name.endswith('3') else 0)
    bow=1.44*w*(name==MARK)+6.2*crouch+1.85*w*('LAND' in name)
    heave=1.6*w*(name==POSE)+(.86*abs(speed or .37))*sin(1.5*q)**2
    z=2.65+heave-bow-15.59*d
    rs=rz(-4.6*sin(2*pi*step)+tilt)@rx(-2.2*sway+.6*tilt)
    body=transform([-.78*jolt+.39*sin(6*pi*step),sway,z],rs)
    out={'tag_torso':body,'trunk':body}
    for i,(s,key) in enumerate([(-1,'r'),(1,'l'),(0,'rear')]):
        pos,h=placement(step+.013+i/3)
        x=pos*STRIDE*(1 if name==DASH or not speed else speed)
        rise=h*(8 if name=='LEGS_RUN' or name==DASH else 5.32)+up*(2.8+s)
        if s:
            shoulder=[-.9,11.*s,0]
            end=[6.4+x+5*d,18.8*s+s*5*d,-20.15+rise]
            pole=[-.87,s*(1.01+.26*d),.71+1.15*d]
            length=16.29
        else:
            shoulder=[-8.7,0,-2.61]
            end=[-15.4+x-7*d,0,-20.15+rise]
            pole=[-.96,-.31,.82+d]
            length=14.48
        start=point(body,shoulder)
        wrist=np.array(end)
        axis=unit(wrist-start)
        bend=unit(pole-axis*np.dot(pole,axis))
        elbow=(start+wrist)*.5+bend*np.sqrt(max(.12,length**2-.25*np.dot(wrist-start,wrist-start)))
        elbow[2]=max(-17.5,elbow[2])
        for a,b,suffix in [(start,elbow,'arm'),(elbow,wrist,'fore')]:
            r=rot(-Z,unit(b-a))
            out[key+suffix]=transform(a,r@rz(13*s if s else 180))
        palm=transform(wrist,rz((14+13*d)*s if s else 181)@ry(-rise*1.94))
        out[key+'hand']=palm
        out['tag_'+key+'palm' if s else 'tag_tail']=palm@transform([3.,0,-3.85])
    return out

def upper(name,t):
    if 'DEAD' in name:t=1.
    d=progress(name,t)
    q=0 if name.startswith('BOTH') else rhythm(name,t)
    w=sin(q/2)**2
    show=w*(name in [POSE,'TORSO_GESTURE'])
    volley=name in (MARK,'TORSO_ATTACK','TORSO_ATTACK2')
    aim=beat(t,.04,.975)*volley
    jolt=recoil(name,t)
    drop=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    roll=-3.14*sin(q)-7.8*show+2.7*jolt
    turn=4.23*sin(q)+14*show*sin(q)+7*aim*sin(q)
    r=rz(turn)@ry(-1.46*sin(2*q)-6.1*show-1.8*jolt)@rx(roll)
    base=transform([-.69*jolt,0,.51*sin(q)+.41*show],r)
    eye=base@transform(EYE_CENTER,rz(-4+11*sin(2*q)+18*show)@ry(7.8-10*sin(q)+15.8*show+20*d))
    out={'tag_head':eye,'spine':base}
    out['jaw']=base@transform([2.4,0.,.7],ry(3.1*sin(q)+9*show+3.3*jolt-3*d))
    out['sac']=base@transform([-3.,0,10.+1.01*sin(q)+1.12*show])
    # Use a short stroke while changing weapons. A whole turn across just
    # three intervals makes the wheel collapse during MD3 interpolation.
    wheel=360*t*(2 if name in (DASH,MARK) else 1)
    if name.startswith('BOTH'):wheel=66*d
    if name in ('TORSO_DROP','TORSO_RAISE'):wheel=54*drop
    out['tag_wheel']=base@transform([-10.,-15.74,7.83],ry(wheel))
    out['tag_gauge']=base@transform([-3.36,13.4,11.66],rz(23)@rx(18+40*sin(q)-76*aim-20*jolt+82*d))
    for s,key in [(-1,'r'),(1,'l')]:
        h=(1.1+.63*aim)*s*sin(q*(2 if name==MARK else 1))+1.1*show-1.12*d
        for j in range(1,6):
            out['tag_pump' if key=='l' and j==5 else key+'fold'+str(j)]=base@transform([-10.,s*10.86,10.6+1.63*j+j*h/5])
    gun=base@transform([10.,0.,1.35],ry(9.9-13.6*aim-4.93*jolt+2.6*sin(q)+3*drop+11.05*d))
    out['sleeve']=gun
    breech=gun@transform([-1.67*jolt,0,0])
    out['tag_breech']=breech
    out['tag_muzzle']=breech@transform([29.2,0,0])
    out['belt']=gun@transform([-.62*jolt,0,-.43*jolt+.59*d],rz(1.9*sin(2*q)+3*jolt))
    out['tag_weapon']=gun@transform([4.65,-4.84,1.36],ry(-9.9+3*drop))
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
    return dict(globe=transform(),tag_eyes=transform([4.36,0,0]))
def score():
    frames={'lower':[],'upper':[],'head':[head()]}
    cfg=['// '+NAME,'footsteps boot','fixedlegs','fixedtorso','sex m','headoffset 0 0 0','']
    clips={}
    # The engine reads a separate timing row for each action. Share a range
    # only when every matrix (including attachments) agrees at every sample.
    # BOTH actions use a common index in upper and lower, so compare the pair.
    ranges={}
    for name,num,fps,loop in CLASSIC+EXTRA:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        tracks={}
        for part,fn,excluded in [('lower',lower,'TORSO_'),('upper',upper,'LEGS_')]:
            if name.startswith(excluded):continue
            tracks[part]=[fn(name,i/(num if loop else max(1,num-1))) for i in range(num)]

        def store(parts):
            # Dict order is also the skin joint order. Include it in the key.
            key=tuple((p,tuple(tracks[p][0]),np.array([list(row.values()) for row in tracks[p]]).tobytes())
                      for p in parts)
            if key not in ranges:
                ranges[key]=len(frames[parts[0]])
                for p in parts:
                    assert len(frames[p])==ranges[key]
                    frames[p].extend(tracks[p])
            for p in parts:
                clip[p]=ranges[key]

        if name.startswith('BOTH_'):
            store(('lower','upper'))
        else:
            for p in tracks:
                store((p,))
        if (name,num,fps,loop) in CLASSIC:
            # UI and cgame subtract the torso span from every leg-only start.
            if name=='LEGS_WALKCR':
                skip=len(frames['upper'])-clips['TORSO_GESTURE']['upper']
            start=clip['lower']+skip if name.startswith('LEGS_') else clip['upper']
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
