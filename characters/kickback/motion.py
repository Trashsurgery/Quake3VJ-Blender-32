"""Kickback motion. Distances are in Quake III units, forward is +X."""
from math import sin,cos,pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit,facing

FLOOR=-24.
LEGS=range(8)
FEMUR=23.8
DECK=10.8
TURN=21.
BARREL=(16.15,15.0,17.65,18.46)
EXTENDER=(7.9,7.26,8.42,8.73)
ANKLE=5.54
SUPPORT=.62
STRIDE=28.
TOP=np.array([1.1,0.,41.8])
ARM_LENGTH=17.412
FEED=10
LINKS=36
RAIL=29.4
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
    """Eight steel sockets, swept rear outriggers and a clear saw channel."""
    side=1 if i<4 else -1
    j=i%4
    dock=np.array([[15.3,7.8,-10.2],[6.26,16.15,-10.35],
                   [-6.26,16.15,-10.35],[-15.3,7.8,-10.2]])[j]
    foot=np.array([[54.4,14.65,FLOOR],[20.8,51.7,FLOOR],
                   [-20.8,51.7,FLOOR],[-54.4,19.8,FLOOR]])[j]
    return dock*[1,side,1],foot*[1,side,1]

def planting(i,t):
    # Equal and opposite groups. Lead with the outer toe of each quartet
    # so the return strokes ripple through the carrier before reloading.
    f=(t+.016+.029*(i%4 in (1,2))+.5*((i+i//4)%2))%1.
    w=max(0.,(f-SUPPORT)/(1.-SUPPORT))
    return STRIDE*(SUPPORT*.5-f+w-sin(2*pi*w)/(2*pi)),sin(pi*w)**2

def stride(name):
    if 'JUMP' in name or 'LAND' in name or name.startswith('BOTH'):return 0.
    return {'LEGS_RUN':1.18,'LEGS_IDLE':0.,'LEGS_IDLECR':0.,'LEGS_TURN':.76,
            'LEGS_WALKCR':.76,'LEGS_BACK':-.90}.get(name,1.)

def bearing(axis,pin):
    # Local +Z follows the link. All journals share a transverse +Y axle.
    z=unit(axis)
    return np.column_stack((np.cross(pin,z),pin,z))

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else t*t*(3.-2.*t)

def lower(name,t):
    if name=='RUSH':t=(2*t)%1.
    dead=fall(name,t)
    q=2*pi*t
    swim=name=='LEGS_SWIM'
    turn=name=='LEGS_TURN'
    speed=stride(name)
    drop=(3.35 if name.endswith('CR') else 0.)
    if 'JUMP' in name:drop+=1.85*sin(pi*t)**2
    if 'LAND' in name:drop+=2.85*sin(pi*t)**2
    m=abs(speed)
    sway=max(m,.27) if not name.startswith('BOTH') else 0.
    # Low-frequency roll shifts the suspended load across the stance polygon.
    # Two short compression pulses follow the footfall within each half step.
    compress=(.5+.5*cos(2*q-.96))**4
    dz=sway*(-1.54*compress+.78*sin(2*q-1.74))
    body=transform([-.82*sway*sin(2*q),1.94*sway*sin(q-.67),DECK+dz-drop-17.57*dead],
                   rz(2.1*sway*sin(q))@ry(1.41*sway*sin(2*q))@rx(2.13*sway*cos(q)))
    out={'tag_torso':body,'chassis':body}
    hop=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    for i in LEGS:
        dock,home=rest(i)
        along,arc=planting(i,t)
        spoke=unit((home-dock)*[1,1,0])
        lift=m*arc
        yaw=rz(TURN*along/STRIDE) if turn else I
        sole=yaw@(home+spoke*(2.25*lift-2.3*hop)+Z*(6.7*lift+6.4*hop))
        if not turn:sole=sole+speed*along*X
        if swim:sole+=2.35*Z
        hip=point(body,dock)
        ankle=sole+ANKLE*Z
        # Work in the carrier frame, so a banking torso cannot drive a
        # forward knee up into the saw's cutting arc or the exposed feed.
        local=body[:3,:3].T@(ankle-hip)
        forward=body[:3,:3]@unit(local*[1.,1.,0.])
        pin=np.cross(body[:3,2],forward)
        rise=[9.6,7.85,13.9,15.2][i%4]+1.30*lift+1.34*hop+.29*drop
        rise-=dead*[2.3,1.6,4.6,6.8][i%4]
        knee=hip+np.sqrt(FEMUR**2-rise**2)*forward+rise*body[:3,2]
        piston=bearing(ankle-knee,pin)
        out[f'hip{i}']=transform(hip,bearing(knee-hip,pin))
        out[f'knee{i}']=transform(knee,piston)
        out[f'sleeve{i}']=transform((knee+ankle)*.5,piston)
        out[f'rod{i}']=transform(ankle,piston)
        out[f'pad{i}']=transform(sole,yaw@np.column_stack((spoke,np.cross(Z,spoke),Z)))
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
    variant=int(name[-1])-2 if name.startswith("BOTH") else 0
    wind=sin(pi*t)**2
    cut=name in ('BLAST','TORSO_ATTACK','TORSO_ATTACK2')
    rev=name in ('RACK','TORSO_GESTURE')
    hunt=name=='RUSH'
    turn=name in ('TORSO_STAND','TORSO_STAND2')
    load=wind*(1. if rev or cut else .43 if hunt else 0.)
    chop=sin(pi*min(1.,max(0.,(t-.235)/.63)))**2 if cut else 0.
    arm=sin(pi*min(1.,t/.433))**2 if cut else 0.
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    # The armored waist twists first. Each arm has its own shoulder journal,
    # cylinder pivot and independently rotating wrist. No scaled rigid links.
    roll=2.8*sin(q)+1.41*load*sin(q*6)
    r=rz(4.7*sin(q)+turn*6*sin(q)+chop*8-arm*9)@ry(1.4*sin(2*q)+chop*2.-arm*2-2*load+(35+variant*4)*die)@rx(roll+die*5*variant)
    trunk=around(np.array([0.,0.,-5.+5.*die]),Z*1.48,r)
    crown=trunk@transform(TOP,rz(6.5*sin(q+.8)-7*arm+4*chop)@ry(3.6*sin(q-.7)+22*die-4.*chop+2.7*load*sin(5*q)))
    out={'tag_head':crown,'torso':trunk}
    pivot=1.81*np.array([5.59,0,13.01])+[0.,0.,6.1]
    out['pendant']=transform(pivot,rx(-6.2*sin(q)-3.4*sin(2*q)+5.*arm)@ry(-7.-5*abs(sin(q))-13.*chop-8.*die))
    kick=.5+.5*cos(4*q)
    pulse=kick**4*(.42+.52*load)
    if name.startswith('BOTH'):pulse=0.
    out['bass']=trunk@transform(X*pulse)
    out['tag_cone']=out['bass']@transform([10.,0.,1.6])
    flash=chop**3
    rack=sin(pi*min(1.,max(0.,(t-.54)/.44)))**2 if cut else 0.
    fire=sin(pi*min(1.,max(0.,(t-.452)/.19)))**2 if cut else 0.
    for sign,key in [(-1,'saw'),(1,'shell')]:
        lift=12.+sign*8*sin(q)+12*rev*load
        if sign<0:lift+=9*arm+6*chop
        else:lift+=28*arm+24*load-17*fire
        lift+=die*(3 if sign<0 else 2)
        hinge=trunk@transform([-.21,16.58*sign,34.11],rz(3*sign)@ry(-lift)@rx(sign*28))
        out['link_'+key]=hinge
        wrist=point(hinge,-ARM_LENGTH*Z)
        if sign<0:
            ang=(-18-7*variant)*die+5.+2*sin(2*q)-16*load*rev+chop*21-arm*29+load*1.84*sin(9*q)+aim*14
            blade=transform(wrist,r@rz(-7+3.*sin(q)-chop*6+arm*4)@ry(ang)@rx(-3.+4*sin(q)+9*chop))
            out.update(tag_tip=blade@transform([RAIL+9.5,0,0]),tag_motor=blade,drive=blade)
        else:
            aim_r=rz(6-12*arm+6*chop)@ry((-32-3*variant)*die+12+4*sin(q)-15*load-14*fire+8*rack)
            gun=transform(wrist,r@aim_r)
            slide=gun@transform(X*(-3.4*fire))
            out.update(gun=gun,barrel=slide,tag_bore=slide@transform([33.,0.,1.8]),
                       pump=slide@transform(-5.37*rack*X),
                       tag_weapon=gun@transform([7.21,0.,6.12],ry(21*aim)))
            spin=t-sin(q)/(2*pi)
            # In four-to-six-key stock clips a full rotation crushes the
            # interpolated shell carrier. Ease against the ratchet by less
            # than one shell pitch and let it settle before the action ends.
            if name.startswith('TORSO_'):
                # Any stock frame can be interrupted. Keep even the idle
                # and gesture poses within one pitch of the stop.
                excursion=sin(q*2.)**2 if turn else sin(q*1.5)**2 if rev else wind
                spin=(.085 if cut or rev else .037 if turn else .041)*excursion
            if name.startswith('BOTH'):spin=0.
            out['feed']=gun@transform([6.41,5.84,-1.21],rx(360*spin))
            out['flash']=slide@transform([25.5+9.91*fire,0.,1.8])
    # One or two complete revolutions so every moving link returns to its
    # own start at the seam. Accelerate on the downstroke.
    loops=2 if rev or hunt or cut else 1
    if name.startswith('BOTH'):phase=0.
    elif name.startswith('TORSO_'):
        # A spring-loaded stroke keeps neighboring chain shoes close to
        # their tracks, including the hand-off back to the stock idle.
        excursion=sin(q*2.)**2 if turn else sin(q*1.5)**2 if rev else wind
        phase=(.026 if rev or cut else .018 if turn else .021)*excursion
    else:phase=loops*(t-(.63 if rev or cut else .16)*sin(q)/(2*pi))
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
    ('TORSO_STAND',20,8,True),('TORSO_STAND2',24,8,True),
    ('LEGS_WALKCR',20,8,True),('LEGS_WALK',20,14,True),('LEGS_RUN',22,27,True),
    ('LEGS_BACK',20,14,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',16,8,True),('LEGS_IDLECR',14,7,True),('LEGS_TURN',20,16,True)]

EXTRA=[(name,48,24,True) for name in ('STOMP','RACK','BLAST','RUSH')]
ROAM=['STOMP','RACK','BLAST','STOMP','RUSH','RACK','BLAST','STOMP']

def score():
    frames={'lower':[],'upper':[],'head':[{'skull':transform(),'tag_eyes':transform([6.93,0.,9.14])}]}
    cfg=['// Kickback','footsteps mech','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
            if part=='lower' and name in ROAM and name not in ('STOMP','RUSH'):
                clip[part]=clips['STOMP'][part]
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
    the quantized mesh. Caps and the ends of struts can be very small.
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
