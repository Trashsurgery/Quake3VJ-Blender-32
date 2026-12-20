"""Build game and VJ channels from the same world-space performance rig."""
from geometry import *
import design
import gaze
from materials import NAME
from functools import lru_cache

def mat(pair):
    m=np.eye(4)
    m[:3,:3],m[:3,3]=pair
    return m

def translate(v):
    return mat(xf(shift=v))

@lru_cache(None)
def rig(level=0):
    g=Geometry(level)
    design.sculpt(g)
    return g

PARTS=('lower','upper','head')
def joints(part):
    g=rig()
    inferred=[k for k in g.parts if k.split('_')[0]==part]
    return getattr(g,'names',{}).get(part,inferred)

def model(level):
    g=rig(level)
    assert all(k.split('_')[0] in PARTS for k in g.parts)
    result={}
    for part in PARTS:
        group=Geometry(level)
        group.parts={k:g.parts[k] for k in joints(part) if k in g.parts}
        assert all(k in group.parts for k in g.parts if k.split('_')[0]==part)
        # Keep the clear wall separate for glTF blending. The player still
        # uses the same shell atlas and surface mapping for every batch.
        glass=group.parts.pop('lower_glass',None)
        chunks=list(group.batches(part+'mesh',joints(part)))
        if glass:
            group.parts={'lower_glass':glass}
            chunks.extend(group.batches('lowerglass',joints(part)))
        if not 1<=len(chunks)<=32:raise ValueError((part,len(chunks)))
        result[part]=chunks
    return result

@lru_cache(None)
def support(part):
    """Reduce weighted world Z to one matrix product for the ground solve."""
    data=np.vstack([v for _,v,_ in model(0)[part]])
    p=np.c_[data[:,:3],np.ones(len(data))]
    a=np.zeros((len(p),len(joints(part)),4))
    for i in range(4):
        a[np.arange(len(a)),data[:,8+i].astype(int)]+=p*data[:,12+i,None]
    return a.reshape(len(p),-1)

def lowest(part,frames):
    projection=np.concatenate([frames[k][2] for k in joints(part)])
    return (support(part)@projection).min()

def eyes(index=0):
    # Frame zero remains the standalone Quake III head. Both axes pass
    # through the optical centres when the VJ player steers the pupils.
    B=design.EYE_BASIS.T
    angle=gaze.SWEEP[index]
    frame={'head':mat((B,-B@design.MID))}
    for i,bone in enumerate(gaze.EYES):
        frame[bone]=mat((B@gaze.swivel(i,angle),B@(design.CENTRES[i]-design.MID)))
    frame['tag_focus']=mat((B@rz(angle),B@(design.NECK-design.MID)))
    return frame

def key(part,name,t):
    moving=name in ('LEGS_WALK','LEGS_RUN','LEGS_WALKCR','LEGS_SWIM','LEGS_TURN','LEGS_BACK',*ROAM)
    fall=name.startswith('BOTH_')
    phase=0. if fall else (-t)%1 if name=='LEGS_BACK' else t
    q=phase*2*pi
    hit=name in ('SIGNATURE','TORSO_ATTACK','TORSO_ATTACK2')
    act=(1. if hit else .69 if name=='TORSO_GESTURE' else 0.)*sin(q*.5)**2
    gait=float(moving)
    state=design.pose(t if name=='LEGS_BACK' else phase,gait,act,reverse=name=='LEGS_BACK')
    dead=1. if 'DEAD' in name else t*t*(3-2*t) if fall else 0.
    tilt=sin(q)*(2.4 if moving else 1.2)
    # A shallow contribution from the stock body joints keeps the authored
    # stride intact and lets the stock lower and upper play independently.
    base=mat(xf(R=ry(.7*sin(2*q)-act*2.3)@rz(tilt),shift=Z*(.28*sin(2*q))))
    if name.startswith('TORSO_') and name in ('TORSO_RAISE','TORSO_DROP'):
        base=mat(xf(R=ry(8*(t if name=='TORSO_DROP' else 1-t))))
    if fall:
        sign=int(name[-1])-2
        base=mat(xf(R=ry(19*dead)@rx(-sign*12*dead)))
        design.vial.animate(state,phase,gait,False,act,dead,sign)
    if part=='upper':
        turn,elevation,_=gaze.aim(name,phase)
        face=base@mat(turn)
        vals={k:face@mat(state[k]) if k!='upper_neck' else np.eye(4) for k in joints(part)}
        eye_axis=design.EYE_BASIS@ry(-elevation)
        vals['tag_head']=face@mat(state['head'])@mat((eye_axis,design.MID))
        vals['tag_weapon']=base@mat(state.get(getattr(design,'CARRIER','upper'),xf()))@translate(design.WEAPON)
        return vals
    root=np.eye(4)
    if fall:
        root=mat(xf(R=[rx(71*dead),ry(68*dead),rx(-77*dead)][int(name[-1])-1]))
    pitch=8*(t if 'JUMP' in name else 1-t if 'LAND' in name else 0)
    if name.endswith('B'):pitch*=-1
    crouch=name.endswith('CR')
    state['lower_collar']=mul(state['lower'],xf(R=ry(6*crouch+pitch),shift=-2.46*crouch*Z))
    vals={k:root@mat(state.get(k,xf())) for k in joints('lower')}
    z=lowest('lower',vals)
    if fall:
        high=key('upper',name,t)
        world={k:root@mat(state['lower'])@m for k,m in high.items()}
        world.update({k:world['tag_head']@m for k,m in eyes().items()})
        z=min(z,lowest('upper',world),lowest('head',world))
    root[2,3]+=-24-z
    for v in vals.values():v[2,3]+=-24-z
    vals['tag_torso']=vals['lower_collar'].copy()
    return vals

def lower(name,t): return key('lower',name,t)
def upper(name,t): return key('upper',name,t)

CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',16,12,False),('TORSO_ATTACK',5,15,False),('TORSO_ATTACK2',6,14,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',12,8,True),('TORSO_STAND2',14,8,True),
    ('LEGS_WALKCR',24,16,True),('LEGS_WALK',24,21,True),('LEGS_RUN',24,32,True),
    ('LEGS_BACK',24,21,True),('LEGS_SWIM',12,10,True),('LEGS_JUMP',5,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',5,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',48,16,True),('LEGS_IDLECR',48,16,True),('LEGS_TURN',12,16,True)]

ROAM=['STRIDE','SIGNATURE','STRIDE','SIGNATURE']
EXTRA=[(name,24,12,True) for name in dict.fromkeys(ROAM)]

def score():
    frames={'lower':[],'upper':[],'head':[eyes(i) for i in range(len(gaze.SWEEP))]}
    cfg=['// '+NAME,'footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={}
    for name,num,fps,loop in CLASSIC+EXTRA+[('LOOK',48,12,True)]:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        for part,fn,skip in [('lower',lower,'TORSO_'),('upper',upper,'LEGS_')]:
            if name.startswith(skip) or (name=='LOOK' and part=='lower'): continue
            if part=='upper' and name in gaze.TRACKS:
                clip['lids']=[gaze.aim(name,i/(num if loop else num-1))[2] for i in range(num)]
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
    for part,keys in frames.items():
        for k in keys:
            if not np.isfinite(list(k.values())).all():raise ValueError('invalid transform '+part)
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
            # Inverse transpose for the drops' changing aspect ratio.
            normal_r=r/np.sum(r*r,axis=2,keepdims=True)
            ns[:,rows]+=w*(v[rows,3:6]@normal_r)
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
