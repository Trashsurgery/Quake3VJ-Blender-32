"""Pollard motion. Distances are in Quake III units, forward is +X."""
from math import sin,cos,pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit,facing

FLOOR=-24.
STRIDE=120.
LINKS=32
HALF=15.
RADIUS=15.*2/pi
PLANE=FLOOR+1.25+RADIUS
TRACK=16.91
PIN=np.array([-1.,0.,-12.])
EYE=np.array([13.15,6.93,20.12])
LENS=5.18
PIVOT=np.array([5.16,-5.19,8.24])
MUZZLE=49.21
CROOKS=[[-5.,-8.,16.],[-6.,12.,14.],[-9.,-2.,22.]]
def mast(s):return np.array([18.81,22.22*s,10.32])
def hook(s):return np.array([30.4,22.22*s,-4.66])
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


def travel(name,t):
    # Closed turns of both sprockets and track shoes. The salvo momentarily
    # checks the engine. Heavy ploughing surges twice in the same two seconds.
    k={'LEGS_WALK':1,'LEGS_RUN':2,'LEGS_BACK':-1,'LEGS_WALKCR':1,'LEGS_TURN':1,'LEGS_SWIM':1,
         'HAUL':1,'LIFT':1,'SALVO':1,'HEAVE':1}.get(name,0)
    if name=='SALVO':return t+.68*sin(2*pi*t)/(2*pi)
    if name=='HEAVE':return t-.40*sin(4*pi*t)/(4*pi)
    return k*t

def rail(s,phase):
    d=(phase%1)*STRIDE
    c=np.array([0.,s*TRACK,PLANE])
    if d<2*HALF:return c+(d-HALF)*X+Z*RADIUS,I
    d-=2*HALF
    if d<pi*RADIUS:
        r=ry(d/RADIUS*180/pi)
        return c+HALF*X+RADIUS*r[:,2],r
    d-=pi*RADIUS
    if d<2*HALF:return c+(HALF-d)*X-Z*RADIUS,ry(180.)
    r=ry(180.+(d-2*HALF)/RADIUS*180/pi)
    return c-HALF*X+RADIUS*r[:,2],r

def collapse(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else t*t*(3.-2.*t)

def pulse(t,c,w):
    return 0. if abs(t-c)>=w else cos(.5*pi*abs(t-c)/w)**2

def lower(name,t):
    q=2*pi*t
    dead=collapse(name,t)
    if name.startswith('BOTH'):q=0.
    phase=travel(name,t)
    fire=pulse(t,.502,.148) if name=='SALVO' else 0.
    digging=name=='HEAVE'
    run=sin(q*4.)+sin(q*7.)*.29
    angle=-.94*sin(q*2)-1.45*sin(q)-8.8*(name=='LIFT')*sin(q*.5)**2
    angle+=digging*(2.13*sin(q*.5)**2-4.37*pulse(t,.72,.18))+1.82*fire+2.89*dead
    if 'JUMP' in name:angle-=8.4*t
    if 'LAND' in name:angle-=8.4*(1.-t)
    blade=around(PIN,np.zeros(3),ry(min(2.89,angle)))
    base=transform([-.43*sin(q*2)-2.36*fire,.2*sin(q),.23*run-.46*dead-1.04*name.endswith('CR')],
                  rz(1.32*sin(q))@ry(.52*run-4.6*fire)@rx(.84*sin(q)))
    out={'tag_torso':base,'frame':transform(),'blade':blade,'tag_edge':blade@transform([35.4,0.,-21.36])}
    for s in (-1,1):
        drive=phase*(-1 if name=='LEGS_TURN' and s==1 else 1)
        for j in range(LINKS):
            c,r=rail(s,j/LINKS+drive)
            out[f'shoe{s}_{j}']=transform(c,r)
        for j,x in enumerate((-HALF,HALF,0.)):
            out[f'wheel{s}_{j}']=transform([x,s*TRACK,PLANE if j<2 else PLANE-RADIUS*.5],ry(drive*360*(2 if j<2 else 4)))
        # The lever arm rolls the sheave and pulls a continuous cable over it.
        out[f'sheave{s}']=around(mast(s),np.zeros(3),ry(min(2.89,angle)*15))
        out[f'tag_axle_{1 if s>0 else 0}']=out[f'wheel{s}_0']
    return out

def upper(name,t):
    dead=collapse(name,t)
    q=2*pi*t if not name.startswith('BOTH') else 0.
    attack=name in ('SALVO','TORSO_ATTACK','TORSO_ATTACK2')
    lift=name in ('LIFT','TORSO_GESTURE')
    stress=sin(.5*q)**2*(1. if attack else .7 if lift else .38 if name=='HEAVE' else 0.)
    discharge=pulse(t,.505,.112)*attack
    kick=pulse(t,.542,.19)*attack
    settle=pulse(t,.752,.21)*attack
    twitch=sin(4*q)*stress
    turn=sin(q)*(6.9 if lift else 3.4)
    tip=4.1*dead*(int(name[-1])-2) if dead else 0.
    base=around(np.array([0.,0.,-4.]),[-1.71*kick,0.,.27*sin(2*q)-1.39*dead],
             rz(turn-4.3*kick)@ry(1.27*sin(q*2)-4.21*kick+2.4*settle+10*dead)@rx(2.03*sin(q)+tip))
    gaze=rz(7*sin(q)-4.+9.6*stress*sin(q))@ry(4.3*sin(2*q)-3.6+11.*dead)
    out={'tag_head':base@transform(EYE,gaze),'bole':base}
    blink=max(pulse(t,.686,.092),.62*kick,dead)
    for s in (-1,1):
        out['lid'+str(s)]=base@around(EYE,np.zeros(3),ry(s*54.*blink))
    # The split knot flexes round the iron when the breech snaps back.
    lower=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    pitch=-5.1+1.5*sin(2*q)-7.9*stress-4.1*kick+2.6*settle+9.*lower+8*dead
    pivot=base@transform(PIVOT,rz(1.74*sin(q)-3.42*stress*sin(q))@ry(pitch))
    barrel=pivot@transform(-6.71*kick*X)
    out.update(cradle=pivot,barrel=barrel,
               knot=pivot@transform(-1.86*kick*X+.38*settle*Z),
               tag_bore=barrel@transform([MUZZLE,0.,0.]),
               tag_weapon=pivot@transform([18.,0.,5.36]),
               tag_scar=pivot@transform([13.76-1.86*kick,0.,-5.37]),
               flash=barrel@transform([MUZZLE-12.34+15.42*discharge,0.,0.]))
    for j,c in enumerate(CROOKS):
        side=[-1.,1.,1.][j]
        twist=(2.61*sin(q)+stress*5.32*sin(2*q)+kick*6.)*side
        shock=10.*kick-4.1*settle+2.61*twitch
        arm=base@around(np.array(c),np.zeros(3),rz(twist)@ry(-shock+1.89*sin(q))@rx(
                side*(2.11*sin(q*2)+10.21*stress-13.13*dead)))
        out['bough'+str(j)]=arm
        out['twigs'+str(j)]=arm@around(np.array(c)+[0,0,16.],np.zeros(3),
                                            rx(side*2.7*sin(2*q))@ry(1.38*sin(3*q)-2.4*twitch))
    out['tag_crown']=out['bough2']@transform([-21.,3.,46.])
    return out

CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',16,12,False),('TORSO_ATTACK',5,15,False),('TORSO_ATTACK2',6,14,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',20,8,True),('TORSO_STAND2',24,8,True),
    ('LEGS_WALKCR',23,10,True),('LEGS_WALK',24,14,True),('LEGS_RUN',36,27,True),
    ('LEGS_BACK',20,14,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',16,8,True),('LEGS_IDLECR',14,7,True),('LEGS_TURN',20,16,True)]

EXTRA=[(name,48,24,True) for name in ('HAUL','LIFT','SALVO','HEAVE')]
ROAM=['HAUL','LIFT','SALVO','HAUL','HEAVE','LIFT','SALVO','HAUL']

def score():
    frames={'lower':[],'upper':[],'head':[{'eye':transform(),'tag_pupil':transform([LENS,0.,0.])}]}
    cfg=['// Pollard','footsteps mech','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={'LEGS_JUMPB':'LEGS_JUMP',
           'LEGS_LANDB':'LEGS_LAND'}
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
    the quantized mesh. Caps and the ends of splinters can be very small.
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
