"""Evert motion. Distances are in Quake III units, forward is +X."""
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

# Reuse a whole action or its last pose. The cfg keeps each action's own
# frame count, loop flag and fps. Head tracks remain independently indexed.
SHARED={
    'LEGS_JUMPB': 'LEGS_JUMP',
    'LEGS_LANDB': 'LEGS_LAND',
    'BOTH_DEAD1': 'BOTH_DEATH1',
    'BOTH_DEAD2': 'BOTH_DEATH2',
    'BOTH_DEAD3': 'BOTH_DEATH3',
}

def score():
    frames={'lower':[],'upper':[],'head':[{'badge':transform(),'tag_badge':transform()}]}
    cfg=['// Evert','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
# Eight limbs share a four-beat ripple. Each terminal talon plants flat
# while a two-link solver keeps the long bare bones absolutely rigid.
STRIDE=10
CYCLES={'STALK':2,'LISTEN':0,'LASH':0,'RUSH':4}
EXTRA=[(name,48,24,True) for name in CYCLES]
ROAM=['STALK','LISTEN','LASH','RUSH','STALK','RUSH','LASH','STALK']
PHASES=[0.,.535,.092,.607,.50,.047,.582,.115]
SUPPORT=.63
# Left cluster first, then right. All components use the same orbit centre.
EYES=[(18.,-4.8,11.2,2.94,-23,3),(16.2,-9.36,10.48,2.17,-62,-5),
      (19.46,-.37,10.15,1.38,-3,18),(19.52,3.6,11.32,2.44,6,-7),
      (17.4,7.65,10.54,2.61,41,-1),(14.42,10.2,9.1,1.3,63,-3)]
def orbit(i):
    from geometry import FWD
    x,y,z,r,yaw,pitch=EYES[i]
    return np.array([x,y,z]),r,rz(yaw)@ry(pitch)@FWD
def rest(i):
    s=1 if i>=4 else -1
    j=i%4
    a=[[-14,8,-3],[-6,10,-2],[2,10,-1],[10,8,-3]][j]
    b=[[-27,18,9],[-12,24,13],[6,25,11],[24,19,6.5]][j]
    c=[[-35,22,-19],[-19,33,-19],[10,34,-19],[33,21,-19]][j]
    b[2]+=1.4*s*(-1)**j
    b[0]+=s*1.3
    return np.array([a,b,c],float)*[1,s,1]
def hook(i):
    c=rest(i)[2]
    return unit(unit(c*[.8,1,0])+.32*X)
def pad(i):
    return rest(i)[2]+hook(i)*1.18-5*Z
def plant(i,p):
    f=(p+PHASES[i])%1
    w=max(0.,(f-SUPPORT)/(1.-SUPPORT))
    return STRIDE*(SUPPORT*.5-f+w-sin(2*pi*w)/(2*pi)),sin(pi*w)**2
def pulse(t,at,width):
    return np.exp(-((t-at)/width)**2)*min(1.,max(0.,t*10),max(0.,(1.-t)*10))**2
def envelope(t,left,right):
    u=min(1.,max(0.,(t-left)/(right-left)))
    return u*u*(3.-2*u)
def listen_turn(t):
    # Short glances, long suspicious holds. The gaze leads this head turn.
    return (envelope(t,.18,.27)-envelope(t,.36,.49)
           -envelope(t,.55,.65)+envelope(t,.74,.9))
def strike_curve(t,slow=False):
    # The jaws lead the strike by two keys. Hit the third downbeat.
    return (pulse(t,.30,.135),pulse(t,.6 if slow else .5,.121 if slow else .095),
            pulse(t,.8 if slow else .69,.101))

def lower(name,t):
    vj=name in CYCLES
    p=CYCLES.get(name,1)*t
    q=2*pi*p
    w=2*pi*t
    death=fall(name,t)
    if name.startswith('BOTH'):w=0.
    sidefall=[0,1,-1,.26][int(name[-1])] if name.startswith('BOTH') else 0.
    jumping='JUMP' in name
    landing='LAND' in name
    floating=name=='LEGS_SWIM'
    turn=name=='LEGS_TURN'
    run=name in ('RUSH','LEGS_RUN')
    hop=envelope(t,.14,.88) if jumping else 1.-envelope(t,0.,.53) if landing else 0.
    compress=pulse(t,.21,.16)*1.86 if jumping else pulse(t,.64,.23)*3.45 if landing else 0.
    idle=name.startswith(('LEGS_IDLE','BOTH')) or jumping or landing or turn or floating
    speed=0. if idle else {'LEGS_BACK':-1.32,'LEGS_WALK':1.32,'LEGS_WALKCR':.88,'LEGS_RUN':1.82}.get(name,1.)
    sp=abs(speed) if not vj or CYCLES[name] else 0.
    tense,strike,recover=strike_curve(t) if name=='LASH' else (0.,0.,0.)
    flick=listen_turn(t) if name=='LISTEN' else 0.
    sway=sin(w) if name.startswith('LEGS_IDLE') else 0.
    dip=(1.-cos(2*q))*.5*sp
    pitch=1.35*sp*sin(2*q)+1.1*death-4.3*strike+3.6*tense+2.3*recover+1.8*sway
    roll=2.64*min(sp,1.22)*sin(q)+5.3*sidefall*death+1.5*sway+3*flick
    travel=np.array([.31*sp*sin(2*q)+3.82*strike-2.44*tense-1.16*recover-1.4*death,
            .91*sp*sin(q)+1.32*flick+.59*sway+1.83*death*sidefall,
            .38*sin(w)-dip*(1.48 if run else .79)-9.32*death-(4.36 if name.endswith('CR') else 0)
            -1.45*abs(flick)-3.19*tense+2.43*strike-1.62*recover-compress+.47*hop])
    if floating:travel+=Z*1.76*sin(w)
    R=rz(2.35*sp*sin(q)+3.3*flick+6*sidefall*death+turn*6*sin(w))@ry(pitch)@rx(roll)
    body=transform(travel,R)
    out={'tag_torso':body,'keel':body}
    for i in range(8):
        a,b,c=rest(i)
        dx,h=plant(i,p)
        s=1 if i>=4 else -1
        outward=unit(c*np.array([.55,1.,0.]))
        lift=h*(1.13 if run else 1.) if sp else 0.
        trace=c+X*(dx*speed)+outward*(lift*1.98-hop*5.6)+Z*(lift*7.22+hop*7.2)
        if turn:
            trace=rz(dx*1.71)@c+Z*h*4.57
            lift=h
        if floating:
            a0=w+(i%4)*.72+.5*s
            trace=c+X*7*sin(a0)+outward*(3.5*cos(a0)-1.75)+Z*(6.7+3.7*cos(a0))
            lift=.72+.23*sin(a0)
        if name=='LISTEN' and i in (3,7):
            lift=pulse(t,.25 if s<0 else .625,.074)
            trace+=lift*(Z*5.38+X*2.81-Y*s*2.5)
        hip=point(body,a)
        L=np.linalg.norm(b-a)
        M=np.linalg.norm(c-b)
        if death:
            # Splay unevenly to near full extension. Keep the claw pads
            # planted while the rib cage drops between the legs.
            extent=(L+M)*( .957+.021*sidefall*s+.013*sin(1.47*i+sidefall))
            reach=np.sqrt(extent**2-(c[2]-hip[2])**2)
            bearing=unit((c-hip)*[1.,1.,0.])
            trace+=death*(hip+bearing*reach-c)*[1,1,0]
        chord=trace-hip
        axis=unit(chord)
        d=np.linalg.norm(chord)
        radius=(L*L-M*M+d*d)/(2*d)
        reach=L*L-radius*radius
        if reach<0: raise ValueError((i,name,t,d,L+M))
        tend=point(body,b)+X*(sin(q+i)*(1. if vj else sp)*1.65+(-1)**i*death*4)+outward*(flick+strike*2+death*3.)-hip
        knee=hip+axis*radius+unit(tend-axis*(tend@axis))*reach**.5
        toe=rot(Z,unit(Z-hook(i)*(.41*lift+.52*hop)))
        for key,bone,origin,dest in [('femur',rot(b-a,knee-hip),a,hip),
                                      ('shin',rot(c-b,trace-knee),b,knee),
                                      ('claw',toe,c,trace),
                                      ('spur',rot(Z,unit(Z+hook(i)*(.34*lift+.48*hop))),c,trace)]:
            out[key+str(i)]=transform(dest-bone@origin,bone)
        if i in (3,7):out['tag_foot'+str(i)]=transform(point(out['claw'+str(i)],pad(i)),toe)
    return out


TONGUE=np.array([[10.,0.,1.],[17.,.15,1.7],[22.,-.24,1.],[26.,-.5,-1.4],
                 [29.,-.85,-5.3],[33.,-1.6,-6.6],[36.,-1.,-5.2],[37.,1.,-2.7]])
def spline(path):
    # Explicit quarter-span joints keep the bent rest curve from rippling
    # when straightened. Use the same Catmull-Rom as the tube generator.
    q=np.vstack([2*path[0]-path[1],path,2*path[-1]-path[-2]])
    p0,p1,p2,p3=[q[i:i+len(path)-1,None,:] for i in range(4)]
    t=np.arange(4)[None,:,None]/4.
    a=p1+.5*t*((p2-p0)+t*((2*p0-5*p1+4*p2-p3)+t*(-p0+3*p1-3*p2+p3)))
    return np.vstack([a.reshape(-1,3),path[-1]])
REST_SPLINE=spline(TONGUE)
# The game applies look pitch to head.md3 after the authored transforms.
# Let the skull pin swivel in its socket. The hat shares the facial rig.
CROWN=np.array([11.85,0.,15.69])
SEAT=transform(CROWN,rz(-1.75)@ry(-2.8)@rx(2.8))
PIN=np.array([9.85,0.,4.56])
def upper(name,t):
    death=fall(name,t)
    fallside=[0,1,-1,.26][int(name[-1])] if name.startswith('BOTH') else 0.
    if name.startswith('BOTH'):t=0.
    q=2*pi*t
    strike=name in ('LASH','TORSO_ATTACK','TORSO_ATTACK2')
    listen=name in ('LISTEN','TORSO_GESTURE','TORSO_STAND2')
    wind,snap,recoil=strike_curve(t,name=='TORSO_ATTACK2') if strike else (0.,0.,0.)
    turn=listen_turn(t) if listen else 0.
    breathe=.59*sin(q*2)+.21*sin(q*3)+wind*.73-recoil*.47
    run=1. if name=='RUSH' else 0.
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    emphasis=1. if name=='LASH' else .64
    nod=1.7*sin(q)+2.36*turn+3.2*wind-3.2*snap+recoil*2.72
    core=transform([.31*sin(q)+1.28*snap,0,.42*breathe],
                   rz(2.7*sin(q)+3.9*turn)@ry(nod+.68*death)@rx(3.1*sin(q)+1.3*fallside*death))
    skull=core@around(np.array([7.,0.,5.]),np.array([emphasis*(1.93*snap-1.39*wind-recoil),0,.45*breathe]),
            rz(9*turn+fallside*8*death)@rx(4.7*sin(q)+8*turn+fallside*death*5))
    gape=1.3+.36*sin(q)+.46*sin(2*q)+3.04*snap+1.38*wind-.43*recoil+.62*abs(turn)+.28*death
    crown=skull@SEAT
    out={'tag_head':crown@transform(PIN),'tag_crown':crown,'tag_weapon':core@transform([16.,-12.,.5],ry(aim*42-9.3*snap)),
         'tag_throat':skull@transform([19.,0.,.5]),'core':core,'skull':skull}
    for s in (-1,1):
        half=gape+s*(.28*turn+.2*sin(q)+.24*fallside*death)
        # Hinge each mandible below its own eye cluster. A shared midline
        # pivot used to drive both upper gum ridges up through the lids.
        out['jaw'+str(s)]=skull@around(np.array([14.,6.35*s,6.]),np.array([0.,s*.535*half,0.]),rx(s*1.86*half)@rz(s*1.62*half))
        out['lung'+str(s)]=core@transform([.5*sin(q),.56*s*breathe,.93*breathe],ry(2*breathe))
        out['rib'+str(s)]=core@around(np.array([-6.,0.,12.]),np.zeros(3),rx(s*(3*breathe+5.4*wind-2.2*recoil-4*death)))
    # Eyeball and lids are separate concentric shells. A wave travels
    # from one cluster to the other. The smaller sentries shut last.
    for i in range(len(EYES)):
        p,r,R=orbit(i)
        stagger=[-.014,-.043,.006,.024,.051,.073][i]
        glance=listen_turn(min(1.,max(0.,t+.066-stagger*.5))) if listen else 0.
        if listen:
            blink=min(1.,1.23*pulse(t,.457+stagger,.054))
        elif strike:
            blink=pulse(t,.73+stagger*.44,.067)
        elif name in ('STALK','RUSH','TORSO_STAND'):
            blink=pulse(t,.73+stagger,.048 if run else .063)
        else:blink=0.
        shut=max(death,blink)
        focus=rx(-5*sin(q*2)+turn*6-9*wind+17*death)@ry(
                19*glance+sin(q)*(6+3*sin(i))+sin(2*q)*4-6*snap*np.sign(p[1])-fallside*death*9)
        out['eye'+str(i)]=skull@around(p,0.,R@focus@R.T)
        for s in (1,-1):
            angle=(49.7 if s==1 else 45.7)*shut+(1-shut)*(10*wind+4*abs(turn)-4*snap)
            out[('lid' if s>0 else 'lowerlid')+str(i)]=skull@around(p,0.,R@rx(s*angle)@R.T)
    # Transport the tongue along arc length. The root releases first,
    # then the tip uncurls into the beat and doubles back on recovery.
    target=TONGUE.copy()
    for j in range(1,len(target)):
        d=TONGUE[j]-TONGUE[j-1]
        flex=max(0.,(j-2)/5.)
        lash=pulse(t,(.6 if name=='TORSO_ATTACK2' else .5)-.073*(1-flex),.122) if strike else 0.
        sway=(21*sin(2*q-j*.63)+16*sin(q*3)-21*wind+23*recoil-11*turn)
        r=rz(flex*(sway*(1-lash)+[0,0,0,4,5,9,-10,-47][j]*lash))@ry(
                ((sin(q*2-j*.56)*15+6*run*sin(q*4))*flex*(1-lash))+18*wind*flex+13*recoil*flex
                -lash*[0,0,0,36,53,17,-27,-64][j]+death*19*flex)
        target[j]=target[j-1]+r@d
    curve=spline(target)
    for j,(old,new) in enumerate(zip(np.gradient(REST_SPLINE,axis=0),np.gradient(curve,axis=0))):
        R=rot(old,new)
        key='tongue'+str(j//4) if j%4==0 else 'flex'+str(j)
        out[key]=skull@transform(curve[j]-R@REST_SPLINE[j],R)
    out['tag_tongue']=skull@transform(target[-1],R@facing(TONGUE[-1]-TONGUE[-2],Z))
    return out
