"""Lilypad motion. Distances are in Quake III units, forward is +X."""
from math import sin,cos,pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit,facing

FLOOR=-24.
PALM=np.array([10.52,16.,-.21])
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
SIZES=[.634,.418,.467]
CENTER=np.array([5.1,0.,6.1])
TOP=np.array([2.2,.0,25.45])
# Keep the sword carrier on the centre seam in chest space. Its gaze
# turns independently and the thrust still advances towards the blade.
SCOUT=np.array([8.31,0.,10.45])
CARRIER=np.array([8.03,1.09,-8.86])
STRIDE=17.77777777777778
SUPPORT=.595
def smooth(x):
    f=min(1.,max(0.,x))
    return f*f*(3.-2.*f)

def impulse(t,center,width):
    return cos(.5*pi*min(1,abs(t-center)/width))**2

def blink(t,center):
    return smooth((t-center+.058)/.058)*(1.-smooth((t-center-.014)/.079))

def lids(index,base,b):
    scale=SIZES[index]
    out={'crown':base}
    for s,side in SIDES:
        _,r=socket(s)
        origin=(eye_pivot(s)/SCALE-CENTER)*scale
        for key,travel in [('lid',52.),('veil',-82.5)]:
            out[key+side]=base@around(origin,np.zeros(3),r@rx(travel*b)@r.T)
    return out

def head(t):
    return {'tag_beard':transform([12.9,3.08,-9.06]), **lids(0,transform(),t)}

def planting(side,t):
    phase=(t+(0 if side==1 else .5))%1.
    u=max(0.,(phase-SUPPORT)/(1.-SUPPORT))
    return STRIDE*(SUPPORT*.5-phase+u-sin(2*pi*u)/(2*pi)),sin(pi*u)**2

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else smooth(t)

def lower(name,t):
    dead=fall(name,t)
    jump=sin(pi*t*.5)**2 if 'JUMP' in name else cos(pi*t*.5)**2 if 'LAND' in name else 0.
    crouch=name.endswith('CR')
    if name=='RUSH':t=(t*2)%1.
    q=2*pi*t if not name.startswith('BOTH') else 0.
    speed={'LEGS_RUN':1.15,'LEGS_IDLE':0.,'LEGS_IDLECR':0.,'LEGS_TURN':.6,
           'LEGS_WALKCR':.69,'LEGS_BACK':-.78}.get(name,1.)
    if name.startswith('BOTH') or 'JUMP' in name or 'LAND' in name:speed=0.
    m=abs(speed)
    drop=2.55*crouch+2.8*dead+1.85*jump
    burst=impulse(t,.24,.15) if name=='CLEAVE' else 0.
    brace=impulse(t,.643,.19) if name=='CLEAVE' else impulse(t,.43,.24)*.63 if name=='PARRY' else 0.
    drop+=1.79*brace
    bounce=.67*m*(1-cos(q*2-.4))-.22*(1-m)*(1-cos(q*2))
    sway=m*sin(q-.27)
    body=transform([-.22*m*sin(2*q),1.32*sway+1.44*brace,bounce-drop],
        rz(-3.7*speed*cos(q))@ry(1.41*m*sin(q*2)-4*dead)@rx(2.32*sway))
    hem=body@around(np.array([0.,0.,-5]),np.zeros(3),rz(3.5*m*cos(q-.7))@rx(-2.8*sway))
    scout=body@transform(CARRIER+[1.53*burst,.36*sin(q),.48*burst+.22*sin(q*2)],
                rz(11+5.5*sin(q)-burst*7)@ry(-2.3-11*burst+2.37*sin(q*2))@rx(-4.5-sin(q)*3))
    out={'tag_torso':body,'tag_carrier':scout,'coat':body,'train':hem,
         **lids(2,scout,dead or blink(t,.24 if name=='CLEAVE' else .72))}
    for side,label in SIDES:
        d,h=planting(side,t)
        d*=speed
        h*=m
        if 'SWIM' in name:h+=.57
        heel=np.array([-.9,6.1*side,-22.4])
        r=ry(-9*h+14*jump)@rz(side*(5*h+13*jump))
        delta=np.array([d-3*jump,side*(h+.6*jump),4.31*h+3.8*jump])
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
    rush=name=='RUSH'
    q=(4 if rush else 2)*pi*t if not name.startswith('BOTH') else 0.
    call=name in ('CLEAVE','TORSO_GESTURE')
    scan=name in ('PARRY','TORSO_STAND','TORSO_STAND2')
    shot=name in ('TORSO_ATTACK','TORSO_ATTACK2')
    cut=impulse(t,.61,.155)*call
    guard=impulse(t,.33,.25)*call+impulse(t,.46,.39)*(name=='PARRY')
    pulse=impulse(t,.61,.158)*call
    top=impulse(t,.74,.164)*call
    wind=sin(pi*t)**2
    flinch=wind*shot
    cut+=flinch
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    lean=dead*(18 if name.endswith('1') else -22 if name.endswith('3') else 2)
    chest=around(np.array([0.,0.,2.4]),np.zeros(3),
             rz(4.7*sin(q)+scan*5.3*sin(q)+guard*13-cut*17)@ry(-1.7*sin(2*q)--2.4*pulse-1.6*flinch+44*dead)@rx(2.9*sin(q)+lean))
    turn=sin(q)*(21 if scan else 9.6)
    hat=chest@transform(TOP+[.52*top,-.22*sin(q),.29*sin(2*q)+1.32*top],
                rz(turn-9-10*guard+15*cut)@ry(-2.-11*top-3*sin(q*2)+3*flinch+8*dead)@rx(-2.+3.74*sin(q)+top*7))
    scout=chest@transform(SCOUT+[1.92*pulse,0.,.44*pulse+.15*sin(q*2)],
                rz(-turn*.54)@ry(-2.-11*pulse-2*sin(q*2))@rx(7.+2.6*sin(q)))
    out={'tag_head':hat,'tag_scout':scout,'coat':chest,
            **lids(1,scout,dead or blink(t,.49 if call else .32))}
    for s,label in SIDES:
        pivot=np.array([0.,s*12.,16.3])
        elbow=np.array([.25,s*16.,5.9])
        signal=s==1 and name in ('PARRY','TORSO_GESTURE','CLEAVE')
        wave=(guard+.41*cut) if s==1 else 0.
        swing=s*sin(q)*(15 if rush else 11)
        upper=chest@around(pivot,np.zeros(3),rx(s*(2.5*sin(q)-lean*.5+25*wave))@ry(swing*.58+aim*8-27*wave-7*cut))
        cuff=upper@around(elbow,np.zeros(3),ry(3.*s*sin(q)-14*wave-3*flinch))
        out['sleeve'+label]=upper
        out['cuff'+label]=cuff
        if s==1:
            palm=cuff@transform(np.array([11.73,s*16.,-.61])+1.32*ry(122)[:,2])
            out['tag_palm']=palm
            # Aim the blade independently of the elbow. Its grip remains
            # centered in the web between the two inner fingers.
            origin=point(palm,np.zeros(3))
            yaw=-51+3*sin(q)+63*guard-14*cut
            pitch=9.1+3.6*sin(q)-69*guard-6.6*cut
            if name.startswith('BOTH'):pitch-=7*dead
            grip=transform(origin,rz(yaw)@ry(pitch)@rx(14*cut-17*guard))
            out['tag_grip']=grip
            # Radial wrist alignment rotates about the katana. No shearing
            # as the blade crosses from low guard to high parry.
            pivot=point(cuff,np.array([6.37,16.,1.69])+1.56*ry(122)[:,2])
            v=point(np.linalg.inv(grip),pivot)
            roll=np.degrees(np.arctan2(v[2],v[1])-np.arctan2(2.47,-4.88))
            out['sword_hand']=grip@transform(r=rx(roll))
            out['tag_tip']=grip@transform([36.37,0.,1.627])
        else:
            out['tag_weapon']=cuff@transform([10.7,s*16.,.4],ry(aim*18-swing))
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
EXTRA=[(name,48,24,True) for name in ('PROWL','PARRY','CLEAVE','RUSH')]
ROAM=['PROWL','PARRY','CLEAVE','PROWL','RUSH','PROWL','CLEAVE','PROWL']

def score():
    frames={'lower':[],'upper':[],'head':[head(i/LID_STEPS) for i in range(LID_STEPS+1)]}
    cfg=['// Lilypad','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
            if part=='upper':
                peak=.74 if name in ('CLEAVE','TORSO_GESTURE') else .655 if name in ('PARRY','RUSH') else .23
                clip['lids']=[round(LID_STEPS*blink(i/num,peak)) for i in range(num)]
            if part=='lower' and name=='PARRY':
                clip[part]=clips['PROWL'][part]
                continue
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
