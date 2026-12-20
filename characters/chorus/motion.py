"""Chorus motion. Distances are in Quake III units, forward is +X."""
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
SCOUT=np.array([7.72,-1.43,11.1])
CARRIER=np.array([7.91,1.34,-8.55])
STRIDE=17.77777777777778
SUPPORT=.637
def smooth(x):
    f=min(1.,max(0.,x))
    return f*f*(3.-2.*f)

def impulse(t,center,width):
    return cos(.5*pi*min(1,abs(t-center)/width))**2

def blink(t,center):
    return smooth((t-center+.058)/.058)*(1.-smooth((t-center-.014)/.079))

def song(t,center):
    # Inhale before the beat, cut the vowel off sharply, let the pouch settle.
    vowel=impulse(t,center,.116)**.56
    breath=.54*impulse(t,center-.054,.113)+.74*impulse(t,center+.024,.134)
    return vowel,breath

def lids(index,base,b,vowel=0.,breath=0.):
    scale=SIZES[index]
    hinge=(np.array([2.1,0.,3.7])-CENTER)*scale
    out={'crown':base,
         'jaw':base@around(hinge,np.zeros(3),ry([14.8,17.5,15.5][index]*vowel)),
         'sac':base@transform(scale*np.array([3.65*breath,0.,-3.82*breath-2.37*vowel]))}
    for s,side in SIDES:
        _,r=socket(s)
        origin=(eye_pivot(s)/SCALE-CENTER)*scale
        for key,travel in [('lid',52.),('veil',-82.5)]:
            out[key+side]=base@around(origin,np.zeros(3),r@rx(travel*b)@r.T)
    return out

def head(t,vowel=0.,breath=0.):
    return {'tag_brim':transform([6.,-.5,7.8]), **lids(0,transform(),t,vowel,breath)}

def planting(side,t):
    phase=(t+(0 if side==1 else .5))%1.
    u=max(0.,(phase-SUPPORT)/(1.-SUPPORT))
    return STRIDE*(SUPPORT*.5-phase+u-sin(2*pi*u)/(2*pi)),sin(pi*u)**2

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else smooth(t)

def root(h,s):
    return (np.array([6.6*h-2,8.5*s,-14.]),np.array([15.87 if h==1 else -15.5,(11.34 if h==1 else 15.7)*s,-8.3]),np.array([16.22*h-2.11,16.9*s,-21.37]))

def lower(name,t):
    dead=fall(name,t)
    jump=sin(pi*t*.5)**2 if 'JUMP' in name else cos(pi*t*.5)**2 if 'LAND' in name else 0.
    crouch=name.endswith('CR')
    if name=='JIG':t=(t*2)%1.
    q=2*pi*t if not name.startswith('BOTH') else 0.
    speed={'LEGS_RUN':1.15,'LEGS_IDLE':0.,'LEGS_IDLECR':0.,'LEGS_TURN':.6,
           'LEGS_WALKCR':.69,'LEGS_BACK':-.78}.get(name,1.)
    if name.startswith('BOTH') or 'JUMP' in name or 'LAND' in name:speed=0.
    m=abs(speed)
    # Preload the springs at takeoff and absorb the landing under the wind chest.
    squash=1.41*impulse(t,.22,.22) if 'JUMP' in name else 2.05*impulse(t,.67,.33) if 'LAND' in name else 0.
    drop=3.38*crouch+6.21*dead+1.85*jump+squash
    if 'DEATH' in name:
        drop+=.85*impulse(t,.68,.23)-.88*impulse(t,.23,.21)
    if 'SWIM' in name:drop-=1.37*sin(q)
    burst=impulse(t,.24,.15) if name=='CANON' else 0.
    bounce=.96*m*(1-cos(q*2-.4))-.22*(1-m)*(1-cos(q*2))
    # Shift the chest onto the planted diagonal before the other pair lift.
    sway=m*sin(q-.27)
    if name=='LEGS_TURN':sway*=.48
    bounce+=.41*impulse(t,.135,.09)*m
    if name=='JIG':bounce+=.88*sin(q)**2
    body=transform([-.32*m*sin(2*q),1.66*sway,7.21+bounce-drop],
        rz(-3.7*speed*cos(q))@ry(1.41*m*sin(q*2)-4*dead)@rx(2.32*sway))
    hem=body@around(np.array([0.,0.,-5]),np.zeros(3),rz(4.7*m*cos(q-.7))@rx(-3.3*sway)@ry(-2.3*m*sin(2*q)))
    scout=body@transform(CARRIER+[1.53*burst,.36*sin(q),.48*burst+.22*sin(q*2)],
                rz(11+5.5*sin(q)-burst*7)@ry(-2.3-11*burst+2.37*sin(q*2))@rx(-4.5-sin(q)*3))
    vowel,breath=song(t,.24) if name=='CANON' else (0.,.10*(1.-cos(q))*(1-dead))
    out={'tag_torso':body,'tag_carrier':scout,'coat':body,'train':hem,
         **lids(2,scout,dead or blink(t,.38 if name=='CANON' else .72),vowel,breath)}
    # Four iron-shod willow legs. In the overlap phase both diagonals
    # are planted. The rear roots support the mass of the pipe chest.
    for sign,label in SIDES:
        throat=.5+.5*cos(q*4)
        pulse=(.76+.48*burst)*throat**4*(1-dead)
        out['cone'+label]=body@transform(rz(11*sign)@X*pulse)
        out['tag_cone_'+label]=out['cone'+label]@transform([8.,23.3*sign,-9.43],rz(11*sign))
        for h,namepart in [(1,'foot'),(-1,'heel')]:
            suffix=namepart+'_'+label
            a,b,c=root(h,sign)
            d,lift=planting(h*sign,t)
            lift*=m
            if 'SWIM' in name:
                lift=.91-.42*h*cos(q*sign)
                d=h*2.9*sin(q+.34*h)+sign*1.4*cos(q)
            if name=='LEGS_TURN':d*=.18
            foot=c+np.array([d*speed-3.*jump+h*4.3*dead,sign*(lift+.6*jump+2.72*dead),4.7*lift+4.21*jump])
            tilt=ry(h*(-8*lift+7*jump))@rz(sign*(5*lift+11*jump))
            joint=point(body,a)
            turn=point(body,np.array([b[0],b[1],b[2]-7.21]))
            knee=.53*turn+.47*(b+foot-c)+np.array([h*lift,sign*lift*1.25,1.23*lift])
            old=a+Z*7.21
            knee=joint+unit(knee-joint)*np.linalg.norm(b-old)
            upper=rot(b-old,knee-joint)
            lower=rot(c-b,foot-knee)
            out['link_'+suffix]=transform(joint-upper@old,upper)
            out['shaft_'+suffix]=transform(knee-lower@b,lower)
            out['end_'+suffix]=transform(foot-lower@c,lower)
            out[suffix]=around(c,foot-c,tilt)
            out['tag_'+suffix]=out[suffix]@transform(c)
    return out

def upper(name,t):
    dead=fall(name,t)
    dash=name=='JIG'
    q=(4 if dash else 2)*pi*t if not name.startswith('BOTH') else 0.
    call=name in ('CANON','TORSO_GESTURE')
    scan=name in ('BATON','TORSO_STAND','TORSO_STAND2')
    shot=name in ('TORSO_ATTACK','TORSO_ATTACK2')
    pulse=impulse(t,.49,.158)*call
    top=impulse(t,.74,.164)*call
    wind=sin(pi*t)**2
    # A quick kick, elastic return and a second action for the heavy attack.
    flinch=(impulse(t,.285,.28)+.28*impulse(t,.53,.31)) if name=='TORSO_ATTACK' else (
        .92*impulse(t,.37,.37)+.45*impulse(t,.66,.31) if shot else 0.)
    accent=impulse(t,.19,.127)+impulse(t,.44,.13)+impulse(t,.69,.128)
    catch=impulse(t,.255,.077)+impulse(t,.505,.079)+impulse(t,.755,.082)
    show=name in ('BATON','TORSO_GESTURE','CANON')
    phrase=(.82*accent-.49*catch)*show
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    lean=dead*(7 if name.endswith('1') else -7 if name.endswith('3') else 2)
    fold=impulse(t,.71,.29) if 'DEATH' in name else 0.
    chest=around(np.array([0.,0.,2.4]),np.array([-1.17*flinch,0.,-.61*fold]),
             rz(4.7*sin(q)+scan*5.3*sin(q))@ry(-1.7*sin(2*q)-4.2*pulse-8.3*flinch+23*dead+4*fold-2.3*phrase)@rx(2.9*sin(q)+lean))
    turn=sin(q)*(21 if scan else 9.6)
    check_beat=3.61*catch*show-3.1*accent*show
    hat=chest@transform(TOP+[.52*top,-.22*sin(q),.29*sin(2*q)+1.32*top],
                rz(turn-5)@ry(-2.-11*top-3*sin(q*2)+5*flinch+10*dead+check_beat+4*fold)@rx(-4.+4.61*sin(q)+top*7))
    scout=chest@transform(SCOUT+[1.92*pulse,-.42*sin(q),.44*pulse+.15*sin(q*2)],
                rz(-9-turn*.61)@ry(-2.-11*pulse-2*sin(q*2))@rx(7.+2.6*sin(q)))
    vowel,breath=song(t,.49) if call else (.4*flinch,.17*flinch+.08*(1.-cos(q)))
    out={'tag_head':hat,'tag_scout':scout,'coat':chest,
            **lids(1,scout,dead or blink(t,.63 if call else .32),vowel,breath)}
    # Each responding rank lifts a row of brass pipes on its wind chest.
    # Vacuum pulls the wind chest down. Each key pivots about its top pin.
    out['reservoir']=chest@transform(-Z*(.34*(1.-cos(4*q))+.46*(top+pulse)+.71*dead))
    for j in range(7):
        travel=0.
        for i,degree in enumerate([1,3,5,2]):
            if j in (degree,(degree+2)%7):
                travel+=impulse(t,(i+.16)/4,.116)*smooth(t/.035) if not name.startswith('BOTH') else 0.
        out['key'+str(j)]=chest@around(np.array([-18.,0.,9.35]),np.zeros(3),ry(-8.1*travel*(1-dead)))
    for k,center in enumerate([.24,.49,.74]):
        stop=impulse(t,center,.162)*(call or name=='BATON')
        lift=2.84*stop+.43*(1-cos(4*q))
        out['stop'+str(k)]=chest@transform(Z*lift)
        for i in range(4):
            if [0,2,1,0][i]!=k:continue
            for s,label in SIDES:
                axis=rx(-s*(8.8+i*4.73))[:,2]
                out['pipe'+label+str(i)]=chest@transform(axis*lift)
    for s,label in SIDES:
        pivot=np.array([0.,s*12.,16.3])
        elbow=np.array([.25,s*16.,5.9])
        # Cuffs and baton trace a four-beat conducting pattern.
        cue=wind*show
        wave=(1-cos(4*q))*.5
        lift=(9.+13*cue)*wave+cue*19
        lift+=(13*phrase if s>0 else 6*show*catch+16*flinch)
        if dash:lift+=s*8.7*sin(q)+10.6*wind
        swing=s*sin(q)*(11 if dash else 8)
        reach=12. if s>0 else 5.
        opening=12.+4.*sin(q)+cue*(16-9*sin(2*q))+4.7*phrase
        arm=chest@around(pivot,np.zeros(3),rx(s*(opening-lean*.3))@ry(swing+aim*8-13.-lift*.56-4*flinch-13*dead))
        cuff=arm@around(elbow,np.zeros(3),ry(-reach+4*sin(q)-lift*.53-flinch*5))
        out['sleeve'+label]=arm
        out['cuff'+label]=cuff
        if s==1:
            out['tag_palm']=cuff@transform([10.4,s*16.,-.2])
            baton=cuff@transform([11.65,16.,-.86],rz(17+10*sin(2*q)+21*cue+cue*14*sin(q))@ry(53.-5*wave+21*cue+64*dead+show*(9*catch-6*accent)))
            out['baton']=baton
            out['tag_tip']=baton@transform([0.,0.,23.])
        else:
            for i in range(4):
                # A ripple from the outside digit inward mirrors the rear manual.
                curl=sin(pi*t)**2*(12*sin(2*q-1.1*i)+10*show)+17*flinch+11*dead
                out['finger'+str(i)]=cuff@around(np.array([11.,-16.,-.6]),np.zeros(3),ry(curl))
            out['tag_weapon']=cuff@transform([10.7,s*16.,.4],ry(aim*18-swing+23))
    return out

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
EXTRA=[(name,48,24,True) for name in ('PIPE','BATON','CANON','JIG')]
ROAM=['PIPE','BATON','CANON','PIPE','JIG','PIPE','CANON','PIPE']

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
    frames={'lower':[],'upper':[],'head':[head(i/LID_STEPS) for i in range(LID_STEPS+1)]}
    # The cast interpolates the *frame number* before reading the two head poses.
    # Put closed eyes, neutral face and open mouth along one continuous strip.
    neutral=len(frames['head'])+6
    frames['head'].extend(head(j/6.) for j in range(6,-1,-1))
    frames['head'].extend(head(j/120.,j/12.,(j/12.)**.71) for j in range(1,13))
    cfg=['// Chorus','footsteps mech','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
                peak=.877 if name in ('CANON','TORSO_GESTURE') else .655 if name in ('BATON','JIG') else .23
                clip['lids']=[round(LID_STEPS*(fall(name,i/max(1,num-1)) if name.startswith('BOTH') else blink(i/num,peak))) for i in range(num)]
                if name in ('CANON','TORSO_GESTURE'):
                    track=[]
                    for i in range(num):
                        t=i/(num if loop else num-1)
                        vowel,_=song(t,.74)
                        track.append(neutral+round(12*vowel)-round(6*blink(t,.889)))
                    clip['lids']=track
            if part=='lower' and name=='BATON':
                clip[part]=clips['PIPE'][part]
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
