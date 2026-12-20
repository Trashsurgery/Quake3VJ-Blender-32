"""Belt kinematics, turret gestures and pilot controls shared by both exports."""
from math import pi,sin,cos
import numpy as np
from chassis import rail,COUNT,PITCH,PERIMETER,SIDES,JOINTS,TRACK_Y,AXLE_Z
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
    ('LEGS_WALKCR',20,8,True),('LEGS_WALK',20,14,True),('LEGS_RUN',22,27,True),
    ('LEGS_BACK',20,14,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',4,10,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',4,10,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',10,5,True),('LEGS_IDLECR',6,4,True),('LEGS_TURN',20,16,True)]
EXTRA=[('ROLL',24,18,True),('CROAK',16,12,True)]

def transform(p=(0.,0.,0.),r=I):
    a=np.eye(4)
    a[:3,:3]=r
    a[:3,3]=p
    return a

def around(p,delta,r):
    return transform(np.array(p)+delta-r@p,r)

def binding(region,v):
    if region=='drive':
        ids=v[:,8].astype(int)
        return JOINTS,np.eye(len(JOINTS))[ids]
    return [region],np.ones((len(v),1))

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

def lower(name,t):
    moving=name in ('LEGS_WALKCR','LEGS_WALK','LEGS_RUN','LEGS_BACK','LEGS_SWIM','LEGS_TURN','ROLL')
    q=t*2*pi
    drop,n=fall(name,t)
    if n:q=0
    stroke=sin(q*.5)**4 if name=='CROAK' else 0.
    crouch=name in ('LEGS_WALKCR','LEGS_IDLECR')
    dip=sin(pi*t) if 'LAND' in name else 0.
    bounce=sin(pi*t) if 'JUMP' in name else 0.
    sway=.33*sin(2*q)+.23*sin(q*6) if moving else .12*sin(q)
    out={'keel':transform()}
    for s,side in SIDES:
        direction=s if name=='LEGS_TURN' else (-1 if name=='LEGS_BACK' else 1)
        distance=PERIMETER*t*direction if moving else 0.
        for i in range(COUNT):
            x,z,r=rail(i*PITCH+distance)
            out['pin'+side+str(i)]=transform([x,0,z],ry(r))
        for i in range(4):
            out['hub'+side+str(i)]=transform([-20+i*40/3,0,AXLE_Z],ry(1080*distance/PERIMETER))
        out['tag_track_'+side]=transform([0,s*TRACK_Y,-23.96])
    out['tag_exhaust']=transform([-23.62,-4.39,12.47])
    out['tag_torso']=transform([.3*sway,.17*sin(q),.58*sway+.55*stroke-1.15*crouch-.61*dip+bounce-.74*drop],
                                rx(sway*1.93)@ry(.72*sway-1.33*bounce))
    return out

def upper(name,t):
    drop,n=fall(name,t)
    q=2*pi*t if not n else 0.
    breathe=sin(q)
    moving=name=='ROLL'
    call=name in ('CROAK','TORSO_GESTURE','TORSO_ATTACK2')
    croak=sin(.5*q)**4 if call else 0.
    inflate=(.5-.5*cos(q+.71))**2 if call else .12+.1*sin(q)
    jerk=sin(.5*q)**2 if name=='TORSO_ATTACK' else 0.
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    recoil=1.63*jerk+.96*croak
    jolt=sin(4*q)*.34 if moving else 0
    hull=around(np.array([0.,0.,-6.]),[-recoil,.12*breathe,.34*breathe+.32*croak+jolt-.85*drop],
                rx(.53*breathe+drop*(n-2)*9)@ry(.39*sin(2*q)-2.41*jerk-2*croak+6.41*drop))
    hinge=np.array([1.,0.,4.19])
    brow=hull@around(hinge,[0.,0.,.09*breathe],ry(-.23-.21*breathe-6.66*croak-2.12*jerk+2.68*drop))
    chin=hull@around(hinge,[0.,0.,0.],ry(.39+.33*breathe+9.59*croak+1.08*jerk+drop*4))
    sac=chin@transform([.13+3.25*inflate,0.,-.49-1.98*inflate])
    saddle=hull@around(np.array([-6.,0.,15.]),[0,0,.38*breathe-.43*jolt],rz(3.1*sin(q)+2.61*moving*sin(2*q)))
    face=saddle@transform([-4.37+.36*breathe,0.,26.13+.41*breathe-1.13*drop+.47*croak],
                           rz(-10*sin(q)+10*croak)@ry(-2.56-4.33*breathe+7*croak+22*drop)@rx(2.01*sin(q+1.7)+drop*(n-2)*17))
    out={'hull':hull,'brow':brow,'chin':chin,'sac':sac,'saddle':saddle,'tag_torso':transform(),
         'tag_head':face,'tag_pilot':face@transform([0,0,4.5]),'tag_mouth':brow@transform([24.5,0,3.11]),
         'tag_throat':sac@transform([22.61,0,-3.14]),'tag_seat':saddle@transform([-6.,0.,16.21]),
         'tag_weapon':hull@transform([10.45-recoil,-24.91,8.62-7.3*aim],ry(51*aim-13*jerk))}
    for s,side in SIDES:
        drive=4.3*sin(q*s)+moving*(6.61+5.31*s*sin(q*2))-8.71*croak
        out['stick'+side]=saddle@around(np.array([1.58,6.33*s,17.36]),[0.,0.,0.],ry(drive))
    return out

def score():
    frames={'lower':[],'upper':[],'head':[{'pilot':transform(),'tag_head':transform()}]}
    cfg=['// Treadpole    first  frames  loop  fps','footsteps mech','sex n',
         'headoffset 0 0 0','fixedlegs','fixedtorso','']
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
