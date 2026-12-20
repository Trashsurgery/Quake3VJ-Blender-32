"""Barrage motion. Distances are in Quake III units, forward is +X."""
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

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else t*t*(3.-2.*t)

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

def score():
    frames={'lower':[],'upper':[],'head':[{'rasp':transform(),'tag_eyes':transform([6.,0.,0.])}]}
    cfg=['// Barrage','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
            tracks[part]=[fn(name,i/(num if loop else max(1,num-1))) for i in range(num)]

        def store(parts):
            # Dict order is also the skin joint order. Include it in the key.
            key=tuple((p,tuple(tracks[p][0]),np.array([list(row.values()) for row in tracks[p]]).tobytes())
                      for p in parts)
            # A dead hold uses the last actual impact pose, including the tags.
            if name.startswith('BOTH_DEAD'):
                for p in parts:
                    assert all(np.allclose(m,frames[p][-1][b],atol=1e-10) for b,m in tracks[p][0].items())
                ranges[key]=len(frames[parts[0]])-1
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
# Positive x is forward. The foot has a moving contact wave along its length.
STRIDE=10.
CYCLES={'HEAVE':2,'SCOUR':0,'STUTTER':0,'HAUL':4}
EXTRA=[(name,48,24,True) for name in CYCLES]
ROAM=['HEAVE','SCOUR','STUTTER','HAUL','HEAVE','HAUL','STUTTER','SCOUR']
COUNT=25
LO=-59.
HI=33.
PITCH=(HI-LO)/(COUNT-1)
WHEEL=np.array([-13.,-1.9,13.8])
TILT=rx(10.)@rz(3.4)
SNOUT=np.array([33.8,0.,-5.4])
def pulse(t,p,w):return sin(pi*t)**2*np.exp(-((t-p)/w)**2)
def ripple(x,t):
    u=(t-(x-LO)/49.)%1.
    a=.534
    v=max(0.,(u-a)/(1.-a))
    return STRIDE*(a*.5-u+v-sin(2*pi*v)/(2*pi)),sin(pi*v)**2
# 12 volleys on sixteenth notes, six per barrel. Frame numbers also drive the Foley.
REPORTS=tuple(range(8,42,3))
def recoil(name,t,s):
    if name=='STUTTER':
        # Front-loaded impulse, delayed socket load, then a small return stroke.
        f=48*t
        ages=[f-j for j in REPORTS[int(s>0)::2]]
        def pulses(a,b,c,d,e):
            return sum(np.interp(x,[-1,0,1,2,3,4,5],[0,a,b,c,d,e,0]) for x in ages)
        return pulses(1.,.76,.39,.13,.025),pulses(.32,1.,.68,.28,.067)
    if name=='TORSO_ATTACK':
        return (np.interp(t,[0,.25,.5,.75,1],[0,1,.46,.08,0] if s<0 else [0,.1,1,.33,0]),
                np.interp(t,[0,.25,.5,.75,1],[0,.48,1,.36,0] if s<0 else [0,.01,.45,1,0]))
    if name=='TORSO_ATTACK2':
        return np.interp(t,[0,.2,.4,.6,.8,1],[0,.06,1,.61,.09,0]),np.interp(t,[0,.2,.4,.6,.8,1],[0,0,.49,1,.33,0])
    return 0.,0.

def lift(name,t):
    # Draw in, lunge, grind twice under load and slowly let go.
    if name not in ('SCOUR','TORSO_GESTURE'):return 0.
    def ease(a,b):
        x=np.clip((t-a)/(b-a),0.,1.)
        return x*x*(3.-2*x)
    return ease(.105,.415)*(1.-ease(.605,.98))-.18*ease(.0,.085)*(1.-ease(.085,.24))

def lower(name,t):
    dead=fall(name,t)
    variant=int(name[-1]) if name.startswith('BOTH') else 0
    roll=[0,16.,-26.,9.][variant]
    impact=sin(pi*t)**2 if variant and 'DEATH' in name else 0.
    if variant:t=0.
    q=2*pi*t
    idle=name.startswith('LEGS_IDLE') or variant or 'JUMP' in name or 'LAND' in name
    crouch=float(name.endswith('CR'))
    leap=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    squash=sin(pi*t)**2 if 'LAND' in name else pulse(t,.23,.15) if 'JUMP' in name else 0.
    cycles=CYCLES.get(name,1)
    speed=0. if idle else {'LEGS_BACK':-1.,'LEGS_TURN':0.,'LEGS_WALKCR':.8,'LEGS_RUN':1.13}.get(name,1.)
    heave=lift(name,t)
    fire=sum(recoil(name,t,s)[1] for s in [-1,1]) if name=='STUTTER' else 0.
    # The traveling wave starts in the same position on all four cues.
    drift=sin(q) if not variant else 0.
    push=.82*sin(2*q)
    reverse=name=='LEGS_BACK'
    swim=name=='LEGS_SWIM'
    turn=sin(q) if name=='LEGS_TURN' else 0.
    beat=(.94*sin(cycles*q)-.25*sin(2*cycles*q)) if cycles else 0.
    load=0. if idle else beat
    ride=np.array([.7*drift+1.28*load-.77*fire+heave-1.8*crouch-2.2*impact,
                   1.25*drift+1.95*turn+.09*roll*dead,
                   .63*sin(q*2)+.72*load-3.41*dead+3.17*heave-.6*fire+3*leap-2.2*squash-2.18*crouch+1.33*impact])
    tilt=rz(2.7*drift+9*turn)@rx(1.6*sin(q*2)+.44*roll*dead)@ry(-9.1*heave+1.65*push-5.*dead-4.4*crouch-4*impact-4*leap)
    seat=around(np.array([14.,0.,-10.]),ride,tilt)
    # Reel lags the advancing mantle. No lag discontinuity on a beat boundary.
    lag=.73*(sin(cycles*q-.72)+sin(.72)*cos(q)) if not idle and cycles else 0.
    sway=1.-cos(q)
    mantle=around(np.array([-9.,0.,-9.]),np.array([.81*push-.88*lag-.54*fire,.9*drift-1.47*turn+.13*roll*dead,
               .49*sin(2*q)+.45*lag-2.23*dead+3*leap-2.06*squash-2.39*crouch-.85*heave+.69*impact]),
                  rx(3.82*drift+roll*dead+4.9*turn)@ry(3.61*sin(2*q)+7.7*heave+.76*fire-7.*crouch+3.*lag+4.1*impact))
    out={'tag_torso':seat,'mantle':mantle}
    for i in range(COUNT):
        x=LO+PITCH*i
        dx,h=ripple(x,-t if reverse else t*cycles)
        if reverse:dx=-dx
        lateral=1.7*sin(q*2+(x-LO)*.087)*(.14+.86*(1.-i/(COUNT-1)))
        z=h*abs(speed)*3.32+leap*(3.6+2*cos(i*.264))
        if not cycles:z*=1.-.5*sway
        by=lateral*h*abs(speed)
        if swim:
            z+=2.69*(1.-cos(q-i*.48))
            by+=3.4*sin(q-i*.41)
        if name=='LEGS_TURN':
            z+=2.5*h
            by+=h*(x+14)*.121*turn
        out['sole'+str(i)]=transform([dx*speed,by,z])
        mass=min(1.,.12+.37*min(i,24-i))
        squash_rib=(.64*sin(2*q-i*.5)+1.36*heave*(i/24.)**3-1.43*dead-1.68*crouch-1.35*squash)
        out['rib'+str(i)]=transform([dx*speed,by+mass*(.36*sin(q+i*.45)+.07*roll*dead),z+mass*squash_rib])
    turns={'HEAVE':1,'SCOUR':1,'STUTTER':2,'HAUL':2}.get(name,-1 if reverse else 1)
    twist=t if name!='SCOUR' else t-.81*sin(q)/(2*pi)
    if 'JUMP' in name:twist=.12*t
    if 'LAND' in name:twist=.12*(1.-t)
    if variant:twist=.105*dead+.027*impact
    out['rim']=mantle@transform(WHEEL,TILT)
    out['reel']=out['rim']@transform(r=ry(-360*turns*twist))
    a=np.arctan2(7.75,-11.)
    out['fly']=out['rim']@transform(14.04*np.array([cos(a),0,sin(a)]),ry(720*turns*twist))
    # The exposed rows move a fraction of a pitch under spring tension.
    # A quick stroke and a slower recovery give each rim its own pulse.
    for s,k in [(-1,'port'),(1,'star')]:
        hit,pressure=recoil(name,t,s) if name=='STUTTER' else (0.,0.)
        pawl=4.4*hit+1.45*pressure
        shift=3.3*load+2.4*push+5.7*heave+pawl
        out[k+'rack']=out['rim']@transform(r=ry(shift+.92*s*drift))
    # The arm is on the lower model. Its shoulder is fixed in the shell
    # and the wrist meets the center of the independently swivelling guide.
    for s,k in [(-1,'port'),(1,'star')]:
        linkage(out,k,s)
    out['tag_axle']=out['reel']@transform([0.,-21.,0.])
    # The dial is viewed along -X with local +X pointing toward -Y.
    psi=-1.79+.19*sin(2*q)+.26*load+1.41*heave+.43*fire-1.66*dead
    out['needle']=out['rim']@transform([-30.69,-3.49,6.22],rz(180)@np.column_stack((Y,Z,X))@rz(-np.degrees(psi)))
    return out

def stalk(s):
    return np.array([[17.,5.*s,-6.],[18.5,8.3*s,3.],[22.,11.*s,11.4],[26.,14.*s,18.1+2.7*s]])
def feeler(s):
    return np.array([[26.,8.5*s,-9.],[33.,15.2*s,-8.4],[40.2,19.*s,-8.],[45.1,21.*s,-4.4],[47.5,20.*s,1.1]])
# The wrist is a fixed point in upper space. Solve the two links in
# lower space from the exact torso frame used to assemble the MD3s.
# This also works when the stock leg and upper clips run independently.
LIFT_LINK=18.1
FEED_LINK=21.0
EYE=.326
STANDOFF=3.27
def shoulder(s):
    return np.array([-19.0,s*22.65,-.1])
def linkage(out,k,s):
    rim=out['rim']
    a=point(rim,shoulder(s))
    b=point(out['tag_torso'],outlet(s))
    reach=np.linalg.norm(b-a)
    if not abs(LIFT_LINK-FEED_LINK)<reach<LIFT_LINK+FEED_LINK:
        raise ValueError('feed arm beyond mechanical travel')
    x=(b-a)/reach
    # Keep the elbow on the raised branch. A slight outward bias clears
    # the fleshy coil when the loaded shell rolls away from the mouth.
    up=rim[:3,:3]@(Z+.18*s*Y)
    h=unit(up-x*(x@up))
    axis=unit(np.cross(h,x))
    run=(reach**2+LIFT_LINK**2-FEED_LINK**2)/(2*reach)
    elbow=a+x*run+h*np.sqrt(LIFT_LINK**2-run**2)
    def link(p,q):
        f=unit(q-p)
        return transform(p,np.column_stack((f,axis,np.cross(f,axis))))
    out[k+'lift']=link(a,elbow)
    out[k+'chute']=link(elbow,b)
    # The return spring sits on two stand-offs at equal fractions of
    # the arms. Both use the chord direction and the same hinge axis.
    axis_frame=np.column_stack((x,axis,h))
    for name,p in [('heel',a),('toe',b)]:
        eye=elbow+EYE*(p-elbow)+STANDOFF*s*axis
        out[k+'spring_'+name]=transform(eye,axis_frame)

LINKS=12
CARRIERS=18
def advance(t,s):
    # Preload, then push the belt in time with the six reports on this side.
    # There is a dwell at each end of the phrase. The belt closes on its
    # own geometry without teleporting any vertices across the loop seam.
    f=48*t
    start=REPORTS[int(s>0)]
    if f<start:return (f/start)**2
    if f>=start+30:
        v=(f-start-30)/(48-start-30)
        return CARRIERS-2*(1.-v)**2
    u=(f-start)/6.
    return 1.+3.*u+.103*sin(2*pi*u)

def outlet(s):
    return np.array([-8.1,26.6*s-3.55,29.43+3.0*s])
def inlet(s):
    return np.array([-.75,8.1*s,4.36])

def convey(out,k,s,gun,travel,hit,load,fold,lean,breath):
    a=outlet(s)
    b=point(gun,inlet(s))
    d=b-a
    length=np.linalg.norm(d)
    f=d/length
    # A free span bows out of the way of the face. Take up slack as
    # the stalk extends. The link train tugs before the socket settles.
    down=np.array([0.,s*(.77+.095*lean),-.78])
    sag=unit(down-f*(f@down))
    side=unit(np.cross(sag,f))
    arc=np.clip(.79+.048*(31.-length)+.052*lean-.157*hit+.093*load,.33,1.21)
    rad=.5*length/sin(arc)
    def station(u):
        tap=sin(pi*u)
        pull=(.002 if travel else .029)*hit-.004*load+.007*breath
        h=u+tap*pull
        theta=(2*h-1)*arc
        x=f*cos(theta)-sag*sin(theta)
        y=side
        z=unit(np.cross(x,y))
        # Twist the band to present the exposed rounds along each flank.
        frame=np.column_stack((x,y,z))@rx(180.-s*(21.+16.*h+6.*tap*lean))
        p=a+f*(length*.5+rad*sin(theta))+sag*(rad*(cos(theta)-cos(arc)))
        p+=tap*(.32*breath+.49*load+.32*fold)*Z
        return transform(p,frame)
    for j in range(LINKS+2):
        out[k+'link'+str(j)]=station(j/(LINKS+1))
    for j in range(CARRIERS):
        phase=(travel+j)%CARRIERS
        if phase<=LINKS+1:
            u=phase/(LINKS+1)
            grow=np.clip(min(phase,LINKS+1-phase)/.47,0.,1.)
        else:
            # Keep the invisible return inside the opaque backing web.
            u=np.clip((CARRIERS-.68-phase)/(CARRIERS-1.36-LINKS-1),0.,1.)
            grow=0.
        m=station(u)
        m[:3,:3]*=.162+.838*grow
        out[k+'case'+str(j)]=m
    out['tag_feed' if s<0 else 'tag_feed2']=gun@transform(inlet(s))

def upper(name,t):
    d=fall(name,t)
    variant=int(name[-1]) if name.startswith('BOTH') else 0
    shock=sin(pi*t)**2 if variant and 'DEATH' in name else 0.
    if variant:t=0.
    q=2*pi*t
    fire=name in ('STUTTER','TORSO_ATTACK','TORSO_ATTACK2')
    rise=lift(name,t)
    wind=(1-(1.-sin(pi*t)**2)**4) if fire else 0.
    drop=t if name=='TORSO_DROP' else 1.-t if name=='TORSO_RAISE' else 0.
    # Let the two stock attacks read at 5/6 keys, without aliasing the long barrage.
    focus=.22 if name.startswith('TORSO_ATTACK') else .47 if name in ('TORSO_RAISE','TORSO_DROP') else 1.
    scour=rise*sin(5*q+.42)
    breath=focus*sin(2*q)
    lean=focus*sin(q)
    out={'neck':transform()}
    strain=around(np.array([23.,0.,-6.]),np.array([.93*lean+3.25*rise+.62*scour,1.54*lean,.92*breath+2.37*rise-.87*d]),
                  ry(-8.2*rise+4.88*breath+2.3*scour)@rz(8.7*lean+2.8*scour))
    out['cheeks']=strain
    # Telescoping throat folds carry the head in every pose. The rigid dental
    # assembly stays on tag_head for independent aim in the original client.
    roll=10.7*lean+rise*(24*sin(3*q)+10*sin(5*q+.3))+13.*d
    out['tag_head']=strain@transform(SNOUT+X*(1.27*rise+.81*scour+.43*breath),rx(roll))
    for s,k in [(-1,'port'),(1,'star')]:
        hit,load=recoil(name,t,s)
        fold=[0,1+.22*s,1-.34*s,.68+.15*s][variant]*d
        p=stalk(s)
        joint=p[0]
        for j in range(3):
            bend=(j+1)/3
            flex=sin(q-.65*j+s)
            sway=sin(q*2-1.3*j+s)
            if focus!=1:
                flex=focus*flex+(1.-focus)*sin(-.65*j+s)
                sway=focus*sway+(1.-focus)*sin(-1.3*j+s)
            r=rx(-s*(5.3*flex+11.5*rise-5.3*wind+21*fold+6*shock+1.4*load))@ry(
                bend*(6.1*sway-14*rise-10.6*load-6.5*wind+22*fold-13*shock+3.7*drop))
            out[k+str(j)]=transform(joint-r@p[j],r)
            joint=joint+r@(p[j+1]-p[j])
        yaw=8.8-8.5*wind+22*rise+4.*(focus*sin(q*2+s)+(1-focus)*sin(s))
        pitch=3.2+2.8*s+5*(focus*sin(q+s)+(1-focus)*sin(s))-6.6*hit-7.8*load-22.*rise+19*fold+21.*drop-9.*shock
        bearing=rz(s*yaw)@ry(pitch)@rx(s*(4+3*lean+7*load+18*fold))
        socket=transform(joint,bearing)
        gun=socket@transform([-2.48*hit,0.,0.])
        out[k+'socket']=socket
        out[k+'gun']=gun
        out[k+'bolt']=gun@transform([-3.24*hit,0.,0.])
        if s<0:
            out['tag_grip']=socket
            out['tag_tip']=gun@transform([28.2,0.,1.])
            out['tag_weapon']=socket@transform([5.,-5.,-4.2])
        else:out['tag_tip2']=gun@transform([28.2,0.,1.])
        travel=advance(t,s) if name=='STUTTER' else .52*hit+.64*load
        convey(out,k,s,gun,travel,hit,load,fold,lean,breath)
        path=feeler(s)
        tip=path[0]
        for j in range(4):
            arc=focus*sin(q-.7*j+s)+(1-focus)*sin(-.7*j+s)
            reach=focus*sin(2*q-.86*j+s)+(1-focus)*sin(-.86*j+s)
            r=rz(s*(12*arc+13*wind-8.6*rise+4*scour+19*fold))@ry(
                     (8+3*j)*reach-21*rise+8*fold+(.55*j+1.)*load-5*shock)
            out[k+'lip'+str(j)]=transform(tip-r@path[j],r)
            tip=tip+r@(path[j+1]-path[j])
        out[k+'bud']=out[k+'lip3']@around(path[-1],np.zeros(3),rx(s*(7*breath+16*rise-9*load+18*fold)))
    return out
