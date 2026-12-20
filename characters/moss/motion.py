"""Head-led scanning with fixed eyes, independent lids, breathing and a moving call."""
from math import pi,sin,cos
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit
from face import socket,SIDES,PIVOT,eye_pivot,LID_STEPS
from rig import MANTLE_BONES,SAC_GUIDES,SAC_SPAN,TIP,CALL_TIP,flex_bones,JOINTS,PARENTS,posture,transform,around,smooth

# Legacy order is significant. The four clips at the end have independent unshifted
# local indices in the performance file and never occupy a base-game animation ID.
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
EXTRA=[('CRAWL',24,15,True),('SCAN',24,15,True),('CALL',24,15,True),('HOP',23,22,False)]
ROAM=['SCAN','CRAWL','CALL','CRAWL','HOP','CRAWL','SCAN','CRAWL','HOP','CRAWL','CALL','SCAN']

def binding(region,v):
    if v.shape[1]>8:
        names=MANTLE_BONES if region=='mantle' else flex_bones(region)
        w=v[:,8:]
        if (w.shape[1]!=len(names) or not np.allclose(w.sum(axis=1),1.) or
            w.min() < 0 or np.max((w>0).sum(axis=1))>4):raise ValueError(region+' skin')
        return names,w
    return [region],np.ones((len(v),1))

def bake(region,v,frames):
    xyz=np.zeros((len(frames),len(v),3))
    normal=np.zeros_like(xyz)
    names,weights=binding(region,v)
    for j,key in enumerate(names):
        if not np.any(weights[:,j]):continue
        m=np.asarray([f[key] for f in frames])
        r=m[:,:3,:3].transpose(0,2,1)
        ids=np.flatnonzero(weights[:,j])
        w=weights[None,ids,j,None]
        xyz[:,ids]+=w*(v[ids,:3]@r+m[:,None,:3,3])
        normal[:,ids]+=w*(v[ids,3:6]@r)
    return xyz,unit(normal)

def flex_normals(xyz,normal,index):
    """Re-evaluate the normals where two moving skin regions meet.

    Normalizing a blend of two rotated normals misses shear at flexion.
    Rebuild just those neighbourhoods that turn away from their face in
    the quantized mesh. Caps and the edges of toe pads can be very small.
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

def signal(name,i,num,fps):
    # Short closure, a brief overlap, then a slower opening. Give each
    # action an exact closed frame, including touchdown on the short hop.
    if name.startswith('BOTH'):return fall(name,i/max(1,num-1))[0]
    peak={'SCAN':17,'CALL':10,'HOP':17,'TORSO_STAND2':16,
          'TORSO_GESTURE':6,'TORSO_STAND':7}.get(name)
    if peak is None:return 0.
    dt=(i-peak)/fps
    return smooth(-.12,0.,dt)*(1.-smooth(.049,.215,dt))

def lids(b):
    out={'tag_head':transform(),'crown':transform()}
    for s,side in SIDES:
        _,r=socket(s)
        centre=eye_pivot(s)
        for key,travel in [('lid',52.),('veil',-82.5)]:
            out[key+side]=around(centre,[0.,0.,0.],r@rx(travel*b)@r.T)
    return out

def upper(name,t):
    drop,n=fall(name,t)
    q=2*pi*t
    watch=name in ('SCAN','TORSO_STAND','TORSO_STAND2')
    jump=name=='HOP'
    call=name in ('CALL','TORSO_GESTURE')
    snap=name in ('TORSO_ATTACK','TORSO_ATTACK2')
    if jump or n:q=0.
    # Look across the path without a swivelling neck. Shoulders follow the turn.
    turn=(12.41 if watch else 3.21)*sin(q)
    if watch:turn+=2.16*sin(2*q)
    pitch=-.65-1.53*sin(q*2)-watch*4.56*(sin(q)**2)
    reach=0.
    if jump:
        pitch+=6.6*sin(2*pi*t)
        reach=1.5*sin(pi*t)**2
    if snap:
        reach=3.73*sin(pi*t)**2
        pitch+=6.21*sin(pi*t)**2
    inflate=(sin(q)**4 if call else 0.)
    pulse=.56*sin(2*q)+.18*sin(q*4)
    yaw=rz(turn*.36)
    shoulder=around([-4.,0,2.],[0.,.31*sin(q),.35*sin(q*2)-.94*drop],
                    yaw@ry(pitch*.32-2.34*inflate+3.1*drop))
    neck=rz(turn*.64)@ry(pitch*.68-4.37*inflate+8*drop)@rx(-1.87*sin(q)+drop*(n-2)*10)
    head=shoulder@transform([8.57+reach,.59*sin(q),3.01+.43*sin(q*2)+1.04*inflate-2.48*drop],neck)
    # The raised jaw carries the entire sac. Expansion follows a second
    # sculpt of the same skin, with a small amount of breathing in between.
    base=head@transform(-PIVOT)
    breath=pulse*np.array([.7,0.,-.39])
    guides={key:base@transform(breath+SAC_SPAN*inflate*axis)
            for key,axis in SAC_GUIDES.items()}
    tip=TIP+(CALL_TIP-TIP)*inflate+breath*np.abs(CALL_TIP-TIP).sum()/SAC_SPAN
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    return {'tag_torso':transform(),'tag_head':head,'neck':base,**guides,
            'tag_throat':base@transform(tip),'tag_snout':head@transform([31.09,0,6.39]),
            'tag_weapon':shoulder@transform([13.75,-25.31,2.12-5.11*aim],ry(47*aim))}

def score():
    frames={'lower':[],'upper':[],'head':[lids(i/LID_STEPS) for i in range(LID_STEPS+1)]}
    cfg=['// Moss    first  frames  loop  fps','footsteps flesh','sex m',
         'headoffset 0 0 0','fixedlegs','fixedtorso','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={'SCAN':'TORSO_STAND2'}
    for name,num,fps,loop in CLASSIC+EXTRA:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        for part,fn,skip in [('lower',posture,'TORSO_'),('upper',upper,'LEGS_')]:
            if name.startswith(skip): continue
            if part=='lower' and name in ('SCAN','CALL'):
                clip[part]=clips['CRAWL']['lower']
                continue
            if part=='upper':
                clip['lids']=[round(LID_STEPS*signal(name,i,num,fps)) for i in range(num)]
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
