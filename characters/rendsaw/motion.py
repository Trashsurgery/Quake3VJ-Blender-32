"""Rendsaw motion. Distances are in Quake III units, forward is +X."""
from math import sin,cos,pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit,facing

FLOOR=-24.
METAL={0,4,6}
ANGLES=[23,68,111,156,199,242,292,335]
STRIDE=15.
PIVOT=np.array([10.,-4.,6.1])
TOP=np.array([-2.,.4,26.])
LINKS=36
RAIL=34.6
RAD=4.35
ORBIT=2*RAIL+2*pi*RAD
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

def rest(i):
    r=rz(ANGLES[i])
    s=(-1)**i
    if i in METAL:
        rows=[[6,0,-9],[17.,s*2.6,-3.5],[27.6,s*3.7,-19.8]]
    else:
        a=[0,2.7,1.2,4.,0,1.7,0,3.3][i]
        rows=[[5.2,0,-10],[12.,-s*1.,-7.9],[18.+a*.56,-s*2.4,-9.6+a*.62],
              [22.+a,-s*1.7,-16.3],[26.+a,s*1.2,-22.25],
              [31.+a,s*(4+a*.6),-23.24],[36.+a,s*3.2,-23.73]]
    return np.array(rows)@r.T

PHASE=(0.,.49,.23,.74,.1,.58,.32,.82)

def planting(i,t):
    # Keep the planted tip stationary with respect to the advancing ground.
    f=(t+PHASE[i])%1
    support=.65
    w=max(0.,(f-support)/(1.-support))
    return STRIDE*(support*.5-f+w-sin(2*pi*w)/(2*pi)),sin(pi*w)**2

def ease(t,a,b):
    u=min(1.,max(0.,(t-a)/(b-a)))
    return u*u*(3.-2.*u)

def pulse(t,a,b,c):
    return ease(t,a,b)-ease(t,b,c)

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    if 'DEAD' in name:return 1.
    return ease(t,.04,.83)+.035*pulse(t,.64,.84,1.)

def lower(name,t):
    if name=='RUSH':t=(2*t)%1.
    dead=fall(name,t)
    q=2*pi*t
    jump='JUMP' in name or 'LAND' in name
    swim=name=='LEGS_SWIM'
    speed={'LEGS_RUN':1.2,'LEGS_IDLE':.29,'LEGS_IDLECR':.21,'LEGS_TURN':.43,
           'LEGS_WALKCR':.82,'LEGS_BACK':-.91}.get(name,1.)
    idle='IDLE' in name
    turn=name=='LEGS_TURN'
    if jump or name.startswith('BOTH'):speed=0.
    drop=(3.05 if name.endswith('CR') else 0)+2.46*dead
    if 'JUMP' in name:drop+=1.35*pulse(t,0,.22,.52)-1.05*ease(t,.28,.84)
    if 'LAND' in name:drop+=3.1*pulse(t,0,.66,1)-1.05*(1-ease(t,0,.45))
    m=abs(speed)
    # Subtle compression over each load-bearing wrist. Resting feet stay
    # fixed as the trunk expands above them, even in crouched idle.
    weight=sum(pulse((t+PHASE[i])%1,0,.09,.26) for i in METAL)
    sway=.41*sin(4*q+.1)-.51*weight
    if idle:sway=1.13*sin(q-.32)
    body=transform([-.49*m*sin(2*q),1.04*m*sin(q-.7),sway*m-drop],
                   rz((9.2 if turn else 3.3*m)*sin(q))@ry(2.1*m*sin(2*q)-dead*7)@rx(2.63*m*cos(q)))
    out={'tag_torso':body,'stump':body}
    for i in range(8):
        p=rest(i)
        d,h=planting(i,t)
        theta=rz(ANGLES[i])
        hop=ease(t,.14,.91) if 'JUMP' in name else 1.-ease(t,0,.58) if 'LAND' in name else 0.
        if idle:h=d=0.
        lift=m*h
        travel=speed*d*X+theta@np.array([1.38*lift-3.42*hop,(-1)**i*1.68*lift,6.38*lift+5.42*hop])
        if turn:travel=theta@np.array([.79*h,-.79*d,4.13*h])
        if dead:travel=theta@np.array([dead*(2.+.8*sin(i+int(name[-1]))),0,0])
        if swim:travel+=Z*(3.7+1.26*sin(q+PHASE[i]*2*pi))
        anchor=point(body,p[0])
        if i in METAL:
            # Rigid stock and cylinder between two pivot pins. The polished
            # slide travels along the barrel as the ankle rakes forward.
            tip=p[2]+travel
            mid=point(body,p[1])+.48*travel+(1.86*lift+.64*sin(q+i)*m)*Z
            mid=anchor+unit(mid-anchor)*np.linalg.norm(p[1]-p[0])
            a=rot(p[1]-p[0],mid-anchor)
            b=rot(p[2]-p[1],tip-mid)
            for j,(r,o,k) in enumerate([(a,anchor,0),(b,mid,1),(b,tip,2),
                    (rz(lift*7*(-1)**i)@theta@ry(-24*lift-26*hop)@theta.T,tip,2)]):
                out[f'iron{i}_{j}']=transform(o-r@p[k],r)
            for s in (-1,1):
                jaw=r@theta@rz(s*(13.2*lift+9.7*hop))@ry(-6.2*lift)@theta.T
                out[f'talon{i}_{s}']=transform(tip-jaw@p[2],jaw)
        else:
            pts=p.copy()
            for j,(pull,bend) in enumerate(zip([0,.09,.24,.58,.97,1.,1.],[0,.52,1,.91,.32,0.,0])):
                pts[j]=point(body,p[j])*(1.-pull)+pull*(p[j]+travel)
                pts[j]+=bend*m*(theta@np.array([-.64*cos(q*2+i),1.41*sin(q+i*.72-j*.66),1.26*h+.66*sin(q*2+i-j*.32)]))
            # Distal wood curls after the wrist clears the floor.
            pts[6]+=Z*(2.13*lift+2.35*hop)+theta@Y*(1.04*lift*(-1)**i)
            normals=np.gradient(pts,axis=0)
            for j,(old,new) in enumerate(zip(np.gradient(p,axis=0),normals)):
                r=rot(old,new) if j<5 else I
                out[f'root{i}_{j}']=transform(pts[j]-r@p[j],r)
    return out

def path(u):
    # Tangent-aligned shoe on the exact stadium contour around the bar.
    d=(u%1)*ORBIT
    if d<RAIL:return np.array([d,0.,RAD]),I
    d-=RAIL
    if d<pi*RAD:
        r=ry(d/RAD*180/pi)
        return RAIL*X+RAD*r[:,2],r
    d-=pi*RAD
    if d<RAIL:return (RAIL-d)*X-RAD*Z,ry(180)
    r=ry(180+(d-RAIL)/RAD*180/pi)
    return RAD*r[:,2],r

def upper(name,t):
    q=2*pi*t
    die=fall(name,t)
    if name.startswith('BOTH'):q=0.
    wind=sin(pi*t)**2
    cut=name in ('FELL','TORSO_ATTACK','TORSO_ATTACK2')
    rev=name in ('REV','TORSO_GESTURE')
    hunt=name=='RUSH'
    turn=name in ('TORSO_STAND','TORSO_STAND2')
    load=wind*(1. if rev or cut else .43 if hunt else 0.)
    # Four beats. Draw back, hold, bite at beat three, spring away,
    # drag the return edge out, then settle into the common entry pose.
    fell=name=='FELL'
    arm=pulse(t,.025,.246,.463) if cut else 0.
    chop=(pulse(t,.301,.502,.896)+.104*pulse(t,.53,.645,.76)) if cut else 0.
    if name=='TORSO_ATTACK2':
        arm=.67*pulse(t,0,.20,.43)
        chop=pulse(t,.23,.59,1.)
    ret=pulse(t,.51,.61,.735) if fell else 0.
    buzz=load*(.65*sin(7*q)+.35*sin(11*q))
    bark=pulse(t,.08,.29,.49)+.81*pulse(t,.37,.61,.94) if rev else 0.
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    if name.startswith('BOTH'):
        j=int(name[-1])-1
        pitch=[-41.8,-13.5,-35.6][j]*die
        roll=[13.,-38.,-18.][j]*die
        yaw=[-11.,24.,7.][j]*die
    else:
        yaw=(5.4+(8.8 if turn else 0))*sin(q)+chop*10-arm*10
        pitch=1.32*sin(2*q)+chop*7.1-arm*5-3.5*load-2.3*ret
        roll=3.6*sin(q)+1.7*buzz-3.6*chop+3.2*ret
        if turn:
            yaw+=(-6.5 if name.endswith('2') else 5.)*sin(q)**2
            pitch+=1.56*sin(q)**2
    r=rz(yaw)@ry(pitch)@rx(roll)
    trunk=around(np.array([0.,0.,-6.]),Z*(.32*sin(q)-1.44*chop+.46*arm),r)
    delay=(pulse(t,.37,.566,.806)-.51*pulse(t,.617,.738,.975)) if cut else 0.
    crown=trunk@transform(TOP,rz(5.5*sin(q+.8)-4*delay)@ry(2.7*sin(q-.7)-5.3*chop+9.*delay+1.1*buzz+4.2*die))
    sweep=chop*(18. if name=='TORSO_ATTACK2' else 10.)-arm*11
    pitch=-9+3.7*sin(2*q)-15.7*bark-6.*load*rev+chop*(21.1 if name=='TORSO_ATTACK2' else 28.)-arm*22+2.1*buzz+aim*21-6.8*ret
    blade=trunk@transform(PIVOT+Z*(.21*buzz),rz(3+2.*sin(q)+sweep)@ry(pitch)@rx(-5.+5*sin(q)+15*chop+4*ret))
    out={'tag_head':crown,'tag_weapon':trunk@transform([11.,9.,11.],ry(aim*43)),
         'tag_tip':blade@transform([RAIL+9.5,0,0]),'tag_motor':blade,'wood':trunk,'drive':blade}
    bite=.127*sin(q)+.49*arm-.42*chop+.29*ret+.36*bark+.086*buzz+.4*die
    normal=rz(-38)@X
    out['brow']=trunk@transform((.67*Z+.19*normal)*bite)
    out['jaw']=trunk@transform((-Z+.24*normal)*bite)
    out['leads']=trunk@transform([-.39*sin(q),.41*sin(2*q),-.41*sin(q)+.67*delay-.69*chop+.39*buzz])
    # One full orbit, eased to load. Limit the distance per key to avoid
    # cut-through when MD3 linearly interpolates around the sprockets.
    if name.startswith('BOTH'):phase=.146*die
    elif name.startswith('TORSO_') and not turn:phase=(.48 if rev else .135)*t
    else:phase=t-(.53 if rev or cut else .36 if hunt else .115)*sin(q)/(2*pi)
    out['clutch']=blade@around(np.array([4.4,0,.08]),np.zeros(3),ry(1080*phase))
    for j in range(LINKS):
        p,R=path(j/LINKS+phase)
        out[f'chain{j}']=blade@transform(p+5.85*X,R)
    return out

CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',16,12,False),('TORSO_ATTACK',5,15,False),('TORSO_ATTACK2',6,14,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',20,8,True),('TORSO_STAND2',21,7,True),
    ('LEGS_WALKCR',15,6,True),('LEGS_WALK',18,13,True),('LEGS_RUN',20,25,True),
    ('LEGS_BACK',18,13,True),('LEGS_SWIM',14,8,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',12,6,True),('LEGS_IDLECR',12,6,True),('LEGS_TURN',15,12,True)]

EXTRA=[(name,48,24,True) for name in ('CREEP','REV','FELL','RUSH')]
ROAM=['CREEP','REV','FELL','CREEP','RUSH','REV','FELL','CREEP']

def score():
    frames={'lower':[],'upper':[],'head':[{'canopy':transform(),'tag_spire':transform([-7.,0.,52.])}]}
    cfg=['// Rendsaw','footsteps mech','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={'LEGS_JUMPB':'LEGS_JUMP',
           'LEGS_LANDB':'LEGS_LAND',
           'REV':'CREEP',
           'FELL':'CREEP'}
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
