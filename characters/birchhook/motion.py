"""Birchhook motion. Distances are in Quake III units, forward is +X."""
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


SIDES=((-1,'right'),(1,'left'))
STRIDE=20.
GROUND=-24.
CROWN=np.array([0.,.36,24.3])
PIVOT=np.array([-1.,-4.45,14.7])
# Top outside rivet of the stationary crane plate, directly on its front face.
WEAPON=PIVOT+3.84*X+rx(135.)@Y*2.51
HOIST=np.array([2.,-22.4,26.5])
DROP=HOIST-[0.,1.12,29.]
GUN=np.array([1.82,14.1,25.92])
ATTITUDE=rz(18.)@ry(-5.5)
HINGE=np.array([0.,0.,5.2])
def impulse(t,c,w):
    if abs(t-c)>=w:return 0.
    return cos(.5*pi*(t-c)/w)**2

def leg(s):
    return np.array([[-.2,s*3.64,4.1],[-8.25,s*8.75,-6.63],[-.7,s*6.93,-21.65]])

def align(link,anchor,p,q):
    r=rot(link,anchor)
    return transform(q-r@p,r)

def fall(name,t):
    if 'DEAD' in name:return 1.
    if 'DEATH' in name:return t*t*(3-2*t)
    return 0.

def lower(name,t):
    dead=fall(name,t)
    jump=sin(pi*t*.5)**2 if 'JUMP' in name else cos(pi*t*.5)**2 if 'LAND' in name else 0.
    if name=='GALE':t=(t*2)%1.
    speed={'LEGS_RUN':1.18,'LEGS_IDLE':0.,'LEGS_IDLECR':0.,'LEGS_TURN':.49,
           'LEGS_WALKCR':.74,'LEGS_BACK':-.92}.get(name,1.)
    if name.startswith('BOTH') or 'JUMP' in name or 'LAND' in name:speed=0.
    m=abs(speed)
    q=2*pi*t if not name.startswith('BOTH') else 0.
    fire=impulse(t,.55,.164) if name=='SALVO' else 0.
    crouch=4.7*name.endswith('CR')+2.7*jump+9.4*dead+2.5*fire
    lift=.51*m*(1-cos(2*q))-.44*(1-m)*(1-cos(q))
    sway=-m*1.45*sin(q)
    body=around(HINGE,np.array([-fire-.49*m*sin(2*q),sway,lift-crouch]),
           rz(-4.3*speed*cos(q))@ry(-4.1*fire+1.75*m*sin(2*q))@rx(-sway*1.45))
    out={'tag_torso':body,'root':body}
    for side,label in SIDES:
        a,b,c=leg(side)
        u=(t+(0. if side==1 else .5))%1.
        f=max(0.,(u-.572)/.428)
        h=m*sin(pi*f)**2
        dx=STRIDE*speed*(.286-u+f-sin(2*pi*f)/(2*pi))
        foot=around(c,np.array([dx-3*jump,side*(.88*h+.93*jump),6.05*h+4.55*jump+('SWIM' in name)]),
                             ry(13*h*cos(pi*f)+12*jump)@rz(side*(4*h+8*jump)))
        hip=point(body,a)
        heel=point(foot,c)
        # Solve two rigid links on a sphere intersecting a second sphere.
        # The outside pole keeps the knee clear of the trunk as it folds.
        d=heel-hip
        axis=unit(d)
        base=(np.sum((b-a)**2)-np.sum((b-c)**2)+d@d)/(2*np.linalg.norm(d))
        pole=np.array([-1.,side*(.41+.09*h),0.])
        reach=np.sum((b-a)**2)-base*base
        if reach<0.:raise ValueError(('leg reach',name,t))
        knee=hip+base*axis+np.sqrt(reach)*unit(pole-axis*(pole@axis))
        out['thigh'+label]=align(b-a,knee-hip,a,hip)
        out['stilt'+label]=align(c-b,heel-knee,b,knee)
        out['toe'+label]=foot
        out['tag_foot_'+label]=foot@transform(c)
        out['tag_knee_'+label]=transform(knee)
        out['tag_hip_'+label]=transform(hip)
    return out

def upper(name,t):
    dead=fall(name,t)
    q=2*pi*t if not name.startswith('BOTH') else 0.
    gale=name=='GALE'
    cast=name in ('CAST','TORSO_GESTURE')
    fire=name in ('SALVO','TORSO_ATTACK','TORSO_ATTACK2')
    raisegun=impulse(t,.42,.39)*fire
    shot=impulse(t,.535,.092)*fire
    shock=impulse(t,.615,.217)*fire
    drop=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    lean=dead*(18 if name.endswith('1') else -21 if name.endswith('3') else 5.)
    bole=around(HINGE,np.zeros(3),rz(2.75*sin(q)+cast*8*sin(q)-shock*9)@
               ry(1.07*sin(2*q)-6.8*shock+57*dead)@rx(1.51*sin(q)+lean+gale*4*sin(q)))
    trunk=bole@transform(CROWN,rx(-2.1*sin(q)-5*shock)@rz(4*sin(q)))
    barrel=ATTITUDE
    crane=bole@around(PIVOT,np.zeros(3),rz((16*cast+3)*sin(q))@rx(-21*impulse(t,.31,.28)*cast+6*cast*sin(q)))
    end=point(crane,HOIST)
    arc=(11+cast*29)*sin(q)-13*shock-58*dead
    chain=transform(end,ry(arc)@rx(6.13*sin(q*2)+6*cast*sin(q)))
    rope=chain@transform(-HOIST)
    line=point(rope,DROP)
    hook=rope@around(DROP,np.zeros(3),rz(16*sin(2*q)+cast*32*sin(q)))
    pitch=bole@around(GUN,np.zeros(3),rz(3*sin(q)-4*raisegun)@ry(1.3*sin(q)-8*raisegun+9*drop))
    kick=pitch@transform(barrel@np.array([-2.55*shot,0.,0.]))
    return {'bole':bole,'tag_head':trunk,'crane':crane,'rope':rope,'hook':hook,'slide':kick,'saddle':pitch,
            'tag_hoist':crane@transform(HOIST),'tag_hook':hook@transform(DROP),
            'tag_tip':kick@transform(GUN+barrel@(X*16.22),barrel),
            'tag_pivot':kick@transform(GUN,barrel),'tag_breech':pitch@transform(GUN,barrel),
            'tag_weapon':bole@transform(WEAPON,ry(drop*13)),
            'drum':bole@around(np.array([-5.46,-3.62,13.56]),np.zeros(3),rx(30*sin(q)+cast*62*sin(q)))}

def head(w):
    base=around([0.,0.,1.2],np.zeros(3),rx(4.4*w)@ry(-2.4*w))
    return {'crown':transform(),'bough':base,'top':base@around(np.array([0.,2.,15.]),np.zeros(3),rx(8*w)),
            'tag_spire':base@transform([-2.4,3.,18.]),
            'eye':around(np.array([3.47,-.08,3.95]),np.zeros(3),rz(26*w)@ry(11*w))}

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
EXTRA=[(name,48,24,True) for name in ('STRIDE','CAST','SALVO','GALE')]
ROAM=['STRIDE','CAST','SALVO','STRIDE','GALE','STRIDE','SALVO','CAST']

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
    frames={'lower':[],'upper':[],'head':[head((k if k<=12 else k-25)/12) for k in range(25)]}
    cfg=['// Birchhook','footsteps mech','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
                amp=12 if name=='GALE' else 7 if name=='CAST' else 4
                clip['wind']=[round(amp*sin(i*2*pi/num))%25 for i in range(num)]
            if part=='lower' and name in ('CAST',):
                clip[part]=clips['STRIDE'][part]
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
    the quantized mesh. Caps and the paper bark folds can be very small.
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
