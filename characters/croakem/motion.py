"""Croakem motion. Distances are in Quake III units, forward is +X."""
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

from face import SIDES, socket, eye_pivot, SCALE, LID_STEPS

# Skull origins relative to their local frame. The lower faces sit just outside the coat.
SIZES=[.633,.433,.484]
CENTER=np.array([5.1,0.,6.1])
TOP=np.array([2.2,.0,25.45])
SCOUT=np.array([8.72,-.61,11.1])
CARRIER=np.array([7.91,1.34,-8.55])
STRIDE=17.77777777777778
SUPPORT=.564
ARM_BASE=np.array([6.44,21.36,1.66])
ARM_R=ry(32.)
CIGAR=np.array([9.21,-4.41,-1.16])
COAL_R=facing([1.,-.96,-.16])
SHOTS=[16/48,23.5/48,31/48]
# Measured against 48 keys per cue. The three different larynx sizes
# answer in ascending order. These phases also drive the audio events.
CALLS={'stomp':[(2,.23,.31)],'draw':[(2,.17,.22),(1,.44,.30),(0,.72,.22)],
       'volley':[(2,.22,.19),(1,.49,.22),(0,.766,.175)],
       'charge':[(2,.26,.22),(1,.735,.22)]}
def call_amount(name,t,who):
    return sum(impulse(t,at,span*.5) for frog,at,span in CALLS.get(name.lower(),[]) if who==frog)
def smooth(x):
    f=min(1.,max(0.,x))
    return f*f*(3.-2.*f)

def impulse(t,center,width):
    d=abs(t-center)/width
    return 0. if d>=1. else cos(.5*pi*d)**2

def blink(t,center):
    return smooth((t-center+.058)/.058)*(1.-smooth((t-center-.014)/.079))

def lids(index,base,b,call=0.,look=0.,breath=0.):
    scale=SIZES[index]
    out={'crown':base}
    # The lip seal is weighted all the way around the jaw. The bulge
    # travels farther than the mandible so the throat fills from below.
    hinge=(np.array([1.,0.,3.85])-CENTER)*scale
    out['jaw']=base@around(hinge,np.zeros(3),ry((1.9 if index==0 else 6.6)*call+.43*breath))
    out['throat']=base@transform(scale*np.array([1.53*call+.26*breath,0.,-3.28*call-.68*breath]))
    for s,side in SIDES:
        _,r=socket(s)
        origin=(eye_pivot(s)/SCALE-CENTER)*scale
        out['gaze'+side]=base@around(origin,np.zeros(3),rz(5.8*look-s*1.8*call)@ry(-3*call))
        for key,travel in [('lid',52.),('veil',-82.5)]:
            out[key+side]=base@around(origin,np.zeros(3),r@rx(travel*b)@r.T)
    return out

def head(t):
    return {'tag_ember':transform(CIGAR+9.48*COAL_R[:,2],COAL_R), **lids(0,transform(),t,t)}

def planting(side,t):
    phase=(t+(0 if side==1 else .5))%1.
    u=max(0.,(phase-SUPPORT)/(1.-SUPPORT))
    return STRIDE*(SUPPORT*.5-phase+u-sin(2*pi*u)/(2*pi)),sin(pi*u)**2

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else smooth(t/.88)

def lower(name,t):
    dead=fall(name,t)
    jump=sin(pi*t*.5)**2 if 'JUMP' in name else cos(pi*t*.5)**2 if 'LAND' in name else 0.
    crouch=name.endswith('CR')
    if name=='CHARGE':t=(t*2)%1.
    q=2*pi*t if not name.startswith('BOTH') else 0.
    speed={'LEGS_RUN':1.15,'LEGS_IDLE':0.,'LEGS_IDLECR':0.,'LEGS_TURN':.6,
           'LEGS_WALKCR':.69,'LEGS_BACK':-.78}.get(name,1.)
    if name.startswith('BOTH') or 'JUMP' in name or 'LAND' in name:speed=0.
    m=abs(speed)
    # Settle before toe-off and follow the feet down on landing.
    wind=impulse(t,.22,.22) if 'JUMP' in name else 0.
    land=impulse(t,.67,.32) if 'LAND' in name else 0.
    drop=2.75*crouch+2.8*dead+1.75*jump+1.22*wind+2.32*land
    burst=call_amount(name,t,2)
    brace=sum(impulse(t,fire+.035,.066) for fire in SHOTS) if name=='VOLLEY' else 0.
    bounce=.89*m*(1-cos(q*2-.4))-.29*(1-m)*(1-cos(q*2))
    sway=m*sin(q-.27)
    if name.startswith('BOTH'):sway=0.
    forward=2.7*m*sin(q*.5)**2 if name in ('LEGS_RUN','CHARGE') else 0.
    body=transform([-.22*m*sin(2*q)-.33*brace,1.73*sway,bounce-drop-.50*brace],
        rz(-5.1*speed*cos(q))@ry(1.41*m*sin(q*2)-3*dead+forward-1.76*brace)@rx(2.52*sway))
    hem=body@around(np.array([0.,0.,-5]),np.zeros(3),
              rz(4.1*m*cos(q-.85))@rx(-3.52*m*sin(q-.63))@ry(2.3*m*sin(2*q)))
    scout=body@transform(CARRIER+[1.16*burst,.38*sin(q),.57*burst+.27*sin(q*2)],
                rz(11+6.2*sin(q)-burst*10)@ry(-2.3-10*burst+2.37*sin(q*2))@rx(-4.5-sin(q)*3))
    call=burst+.56*wind+.48*land
    out={'tag_torso':body,'tag_carrier':scout,'coat':body,'train':hem,
         **lids(2,scout,dead or blink(t,.83 if name=='VOLLEY' else .72),call,-sin(q),.52-.52*cos(q))}
    for side,label in SIDES:
        d,h=planting(side,t)
        d*=speed
        h*=m
        if 'SWIM' in name:h+=.57
        if name=='LEGS_TURN':
            # A turn lifts and splays one foot at a time in place.
            d=side*h*2.7
        heel=np.array([-.9,6.1*side,-22.4])
        curl=sin(q*2)*h
        r=ry(-7*h+4*curl+14*jump-7*dead)@rz(side*((32 if name=='LEGS_TURN' else 12)*h+13*jump+11*dead))
        delta=np.array([d-3*jump+side*dead,side*(1.26*h+.6*jump+dead),4.18*h+3.8*jump])
        step=around(heel,delta,r)
        # Two links keep the rear knee pitched out during transfer.
        hip=np.array([-2.,side*4.8,-12.])
        knee=np.array([-3.1,side*6.8,-17.])
        a,b=point(body,hip),point(step,heel)
        mid=.5*(a+b)+np.array([-.71,.92*side,.24+1.4*h])
        leg=rot(heel-knee,b-mid)
        out['ankle'+label]=transform(b-leg@heel,leg)
        out['foot'+label]=step
        out['tag_foot_'+label]=step@transform(heel)
    return out

def upper(name,t):
    dead=fall(name,t)
    charge=name=='CHARGE'
    q=(4 if charge else 2)*pi*t if not name.startswith('BOTH') else 0.
    call=name in ('VOLLEY','TORSO_GESTURE')
    scan=name in ('DRAW','TORSO_STAND','TORSO_STAND2')
    shot=name in ('TORSO_ATTACK','TORSO_ATTACK2')
    pulse=call_amount(name,t,1)+.89*impulse(t,.49,.17)*(name=='TORSO_GESTURE')
    top=call_amount(name,t,0)+impulse(t,.74,.164)*(name=='TORSO_GESTURE')
    wind=sin(pi*t)**2
    draw=1. if name in ('VOLLEY','DRAW','TORSO_GESTURE') else 0.
    extension=draw*smooth((t-.04)/.235)*smooth((.96-t)/.232)+shot*wind
    # A short stroke against spring pressure, then a slower shoulder
    # response. Keep the gun still on the target before the first shot.
    def kick(at):
        return impulse(t,at,.032 if t<at else .054)
    recoil=(name=='VOLLEY')*sum(kick(fire) for fire in SHOTS)+shot*impulse(t,.52,.34)
    flinch=.52*((name=='VOLLEY')*sum(impulse(t,fire+.022,.059) for fire in SHOTS)+shot*impulse(t,.57,.35))
    lag=sum(impulse(t,fire+.055,.076) for fire in SHOTS) if name=='VOLLEY' else 0.
    cock=draw*impulse(t,.102,.10)
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    lean=dead*(8 if name.endswith('1') else -9 if name.endswith('3') else 2)
    fold=dead*(11 if name.endswith('1') else 8 if name.endswith('3') else -5)
    chest=around(np.array([0.,0.,2.4]),np.zeros(3),
             rz(4.7*sin(q)+scan*5.3*sin(q)-10*extension+2.7*cock)@ry(-1.7*sin(2*q)-2.6*pulse-10*flinch+fold+3*cock)@rx(2.9*sin(q)+lean))
    turn=sin(q)*(21 if scan else 9.6)
    avert=(-38 if name.endswith('1') else 16 if name.endswith('3') else 0)*dead
    lead=chest@transform(TOP+[.37*top-.56*lag,-.22*sin(q),.29*sin(2*q)+.94*top],
                rz(turn+3+9*extension-6*lag+avert)@ry(-2.-10*top-3*sin(q*2)+4*flinch-7*lag+9*dead)@rx(-4.+4.61*sin(q)+top*7))
    scout=chest@transform(SCOUT+[1.04*pulse,-.42*sin(q),.56*pulse+.15*sin(q*2)],
                rz(-9-turn*.54)@ry(-2.-10*pulse-2*sin(q*2))@rx(7.+2.6*sin(q)))
    glance=-sin(q)*(.63 if scan else .41)+.66*extension
    out={'tag_head':lead,'tag_scout':scout,'coat':chest,
            **lids(1,scout,dead or blink(t,.65 if call else .32),pulse+.47*flinch,glance,.46-.46*cos(q))}
    # Only the soft inner edge of the shirt moves with the scout.
    # Its attachment to the coat, lapels and ammunition stays fixed.
    out['neckline']=chest@transform([.35*pulse,-.19*sin(q),.27*pulse+.09*sin(2*q)])
    out['bib']=chest@transform([.42*pulse,-.17*sin(q),-1.42*(pulse+.47*flinch)-.16*(1.-cos(q))])
    for s,label in SIDES:
        pivot=np.array([0.,s*12.,16.3])
        elbow=np.array([.25,s*16.,5.9])
        wave=extension if s==1 else 0.
        swing=s*sin(q)*(17 if charge else 9 if scan else 12)*(1-wave)+4*cock
        kick=recoil if s==1 else 0.
        spread=dead*(13 if name.endswith('1') else 18 if name.endswith('2') else 6)
        droop=dead*(14 if name.endswith('1') else 31 if name.endswith('2') else 23)
        # Roll over the right shoulder with the forearm forward.
        brace=dead if name.endswith('3') and s==-1 else 0.
        upper=chest@around(pivot,np.zeros(3),rz(26*brace)@rx(s*(2.5*sin(q)-lean*.5+17*wave+spread))@ry(swing+aim*20-19*wave-6*kick+droop-74*brace))
        cuff=upper@around(elbow,np.zeros(3),ry(4.*s*sin(q)*(1-wave)-14*wave-4*kick+3*lag+7*dead))
        out['sleeve'+label]=upper
        out['cuff'+label]=cuff
        squeeze=wave*(.74+.26*recoil)+.26*(1-cos(q))+.25*aim
        out['grip'+label]=cuff@around(np.array([12.02,s*16.,-1.0]),np.zeros(3),ry(18*squeeze+6*dead))
        if s==1:
            rack=cuff@transform(ARM_BASE,ARM_R)@transform([5.21+6.37*extension-1.22*kick,0.,0.])
            twist=120*sum(smooth((t-fire+.097)/.086) for fire in SHOTS)*int(name=='VOLLEY')
            out['rack']=rack
            out['rotor']=rack@transform([0.,0.,0.],rx(twist))
            out['tag_muzzle']=rack@transform([.5,0.,0.])
            out['tag_palm']=cuff@transform([10.4,s*16.,-.2])
        else:
            out['tag_weapon']=cuff@transform([10.7,s*16.,.4],ry(aim*18-swing))
    return out

CLASSIC=[
    ('BOTH_DEATH1',10,15,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',10,16,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',10,14,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',16,12,False),('TORSO_ATTACK',5,15,False),('TORSO_ATTACK2',6,14,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',20,8,True),('TORSO_STAND2',24,8,True),
    ('LEGS_WALKCR',20,8,True),('LEGS_WALK',20,14,True),('LEGS_RUN',22,27,True),
    ('LEGS_BACK',20,14,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',16,8,True),('LEGS_IDLECR',14,7,True),('LEGS_TURN',20,16,True)]

CLASSIC=[(k,max(4,round(n*.65)),max(6,round(f*.65)),loop) if n>=14 else (k,n,f,loop) for k,n,f,loop in CLASSIC]
EXTRA=[(name,48,24,True) for name in ('STOMP','DRAW','VOLLEY','CHARGE')]
ROAM=['STOMP','DRAW','VOLLEY','STOMP','CHARGE','STOMP','VOLLEY','STOMP']

# Reuse a whole action or its last pose. The cfg keeps each action's own
# frame count, loop flag and fps. Head tracks remain independently indexed.
SHARED={
    'LEGS_JUMPB': 'LEGS_JUMP',
    'LEGS_LANDB': 'LEGS_LAND',
    'BOTH_DEAD1': 'BOTH_DEATH1',
    'BOTH_DEAD2': 'BOTH_DEATH2',
    'BOTH_DEAD3': 'BOTH_DEATH3'
}

def collapse(lods,frames,clips):
    """Tip all three assemblies together. Fit each pose to its actual
    contact envelope over all LODs, including the tank pair and shades."""
    for k in range(1,4):
        c=clips['BOTH_DEATH'+str(k)]
        for i in range(c['count']):
            phase=i/(c['count']-1)
            fall=smooth((phase-.025)/.82)
            bounce=impulse(phase,.89,.109)
            angle=90*fall-2*impulse(phase,.12,.12)
            def tilt(a):return [ry(a),ry(-a),rx(a)][k-1]
            r=tilt(angle)
            # A short skid as the center of mass passes the support foot.
            offset=np.array([[7.,0.,0.],[-6.,0.,0.],[0.,-7.,0.]])[k-1]*fall
            base=frames['lower'][c['lower']+i]
            torso=frames['upper'][c['upper']+i]
            skull=frames['head'][c['lids'][i]]
            cloud=[]
            for part,key,parent in [('lower',base,np.eye(4)),('upper',torso,base['tag_torso']),
                                     ('head',skull,base['tag_torso']@torso['tag_head'])]:
                transforms=parent@np.array(list(key.values()))
                for v in lods[part]:
                    p=0.
                    for j in range(4):
                        if v[:,12+j].max()==0:continue
                        mat=transforms[v[:,8+j].astype(int),:3]
                        p+=v[:,12+j,None]*(np.einsum('ijk,ik->ij',mat[:,:,:3],v[:,:3])+mat[:,:,3])
                    cloud.append(p)
            cloud=np.vstack(cloud)
            if phase>.5:
                # Find the supporting edge beneath the stack's center of
                # mass. The feet or hem must share the load with the chest.
                near=cloud[cloud[:,2]<4.]
                far=cloud[cloud[:,2]>=4.]
                lo,hi=66.,113.
                for _ in range(16):
                    a=(lo+hi)/2
                    down=tilt(a)[2]
                    if (near@down).min()<(far@down).min():lo=a
                    else:hi=a
                squeeze=smooth((phase-.5)/.27)
                r=tilt(angle+(a-90.)*squeeze+2.45*bounce)
            m=transform(offset,r)
            bottom=(cloud@r[2]).min()
            m[2,3]=FLOOR+.059-bottom
            for key in base:base[key]=m@base[key]

def score(meshes=None):
    frames={'lower':[],'upper':[],'head':[head(i/LID_STEPS) for i in range(LID_STEPS+1)]}
    cfg=['// Croakem','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
                peak=.74 if name in ('VOLLEY','TORSO_GESTURE') else .655 if name in ('DRAW','CHARGE') else .23
                clip['lids']=[round(LID_STEPS*(call_amount(name,i/num,0) if name in ('VOLLEY','DRAW')
                              else blink(i/num,peak))) for i in range(num)]
            if part=='lower' and name=='DRAW':
                clip[part]=clips['STOMP'][part]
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
    if meshes is None:
        from sculpt import model
        meshes=[model(i) for i in range(3)]
    # An exact shared key is important for arbitrary live cue changes.
    for part in ('lower','upper'):
        ref=frames[part][clips['STOMP'][part]]
        for name in set(ROAM):
            first=frames[part][clips[name][part]]
            if any(not np.array_equal(ref[k],first[k]) for k in ref):
                raise ValueError('cue return mismatch '+name+' '+part)
    collapse({p:[np.vstack([v for _,v,_ in lod[p]]) for lod in meshes] for p in frames},frames,clips)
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
    the quantized mesh. Caps and the folds in the coat can be very small.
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
