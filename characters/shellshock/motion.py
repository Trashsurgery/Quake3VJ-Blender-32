"""Shellshock motion. Distances are in Quake III units, forward is +X."""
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
    frames={'lower':[],'upper':[],'head':[{'skull':transform(),'tag_eyes':transform([7.2,0.,9.28])}]}
    cfg=['// Shellshock','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={'BOTH_DEATH2':'BOTH_DEATH1',
           'BOTH_DEATH3':'BOTH_DEATH1',
           'LEGS_JUMPB':'LEGS_JUMP',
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
# Six limbs share a four-beat ripple. Each terminal talon plants flat
# while a two-link solver keeps the long bare bones absolutely rigid.
STRIDE=20
CYCLES={'HUNT':2,'PRIME':0,'BARRAGE':0,'STAMP':4}
EXTRA=[(name,48,24,True) for name in CYCLES]
ROAM=['HUNT','PRIME','BARRAGE','STAMP','HUNT','STAMP','BARRAGE','HUNT']
PHASES=[.0,.54,.06,.52,.06,.51]
def gait(kind,t):
    return CYCLES.get(kind,1)*t
def rest(i):
    s=1 if i>=3 else -1
    j=i%3
    a=[[-20,10,-4],[-4,13,-4],[11,10,-4]][j]
    b=[[-33,24,11],[-8,35.2,9],[26,37,2.3]][j]
    c=[[-42,32,-19],[-5,46,-19],[38,39,-19]][j]
    b[2]+=(.21 if j==2 else 1.4)*s*(-1)**j
    b[0]+=s*1.3
    return np.array([a,b,c],float)*[1,s,1]
def plant(i,p):
    f=(p+PHASES[i])%1
    support=.61
    w=max(0.,(f-support)/(1.-support))
    return STRIDE*(support*.5-f+w-sin(2*pi*w)/(2*pi)),sin(pi*w)**2
def pulse(t,at,width):
    return np.exp(-((t-at)/width)**2)*sin(pi*t)**.5
def lower(name,t):
    p=gait(name,t)
    q=2*pi*p
    w=2*pi*t
    death=fall(name,t)
    hop=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    idle=name.startswith('LEGS_IDLE') or name.startswith('BOTH') or 'JUMP' in name or 'LAND' in name
    speed=0. if idle else {'LEGS_BACK':-1.,'LEGS_TURN':.27,'LEGS_WALKCR':.7,'LEGS_RUN':1.14}.get(name,1.)
    sp=abs(speed)
    if name.startswith('BOTH'):w=0.
    strike=pulse(t,.54,.115) if name=='BARRAGE' else 0.
    tense=pulse(t,.28,.17) if name=='BARRAGE' else 0.
    flick=(pulse(t,.35,.045)-pulse(t,.67,.037)) if name=='PRIME' else 0.
    travel=np.array([.25*sp*sin(2*q)+2.35*strike-1.4*tense,.85*sp*sin(q)+flick,
            .41*sp*sin(2*q)+.38*sin(w)-3.25*death-(2 if name.endswith('CR') else 0)-1.3*abs(flick)-2.1*tense+1.8*strike])
    R=rz(2.35*sp*sin(q)+4*flick)@ry(1.15*sp*sin(2*q)+3.*death-3.2*strike)@rx(2*sp*sin(q))
    body=transform(travel,R)
    out={'tag_torso':body,'keel':body}
    # The back expands independently of the throat. A travelling contraction
    # runs from the trachea to the rear hip as the tripods change support.
    flutter=.54*sin(w)+.38*sin(2*q)+.94*strike-.72*tense
    out['sac']=body@transform([-.45*flutter,.26*sin(q),.56*flutter-.74*death],
                              ry(1.2*flutter-3*death))
    for i in range(6):
        a,b,c=rest(i)
        dx,h=plant(i,p)
        outward=unit(c*np.array([.55,1.,0.]))
        trace=c+X*(dx*speed)+outward*(h*sp*2.5-hop*4.-death*4.)+Z*(h*sp*7.6+hop*5.3)
        hip=point(body,a)
        L=np.linalg.norm(b-a)
        M=np.linalg.norm(c-b)
        chord=trace-hip
        axis=unit(chord)
        d=np.linalg.norm(chord)
        radius=(L*L-M*M+d*d)/(2*d)
        reach=L*L-radius*radius
        if reach<0: raise ValueError((i,name,t,d,L+M))
        tend=point(body,b)+X*(sin(q+i)*sp*1.45+(-1)**i*death*6)+outward*(flick+strike*2+death*4.5)-hip
        knee=hip+axis*radius+unit(tend-axis*(tend@axis))*reach**.5
        for key,bone,origin,dest in [('femur',rot(b-a,knee-hip),a,hip),
                                      ('shin',rot(c-b,trace-knee),b,knee),
                                      ('claw',ry(-h*sp*14-hop*20),c,trace)]:
            out[key+str(i)]=transform(dest-bone@origin,bone)
        if i in (2,5):out['tag_foot'+str(i)]=transform(trace-5*Z)
    # Independent opening pressure in the smaller mouth below the vest.
    for s in [-1,1]:
        f=.61+.41*sin(w*2)+.34*sin(w*3)+strike*1.77
        out['jaw'+str(s)]=body@around(np.array([14.,0.,7.]),np.array([0.,s*.71*f,0.]),rx(s*3.2*f))
    return out

SIZE=1.81
def kick(t,s):
    centers=(.26,.41,.56,.71) if s<0 else (.335,.485,.635,.785)
    return sum(pulse(t,x,.035) for x in centers)
def upper(name,t):
    d=fall(name,t)
    if name.startswith('BOTH'):t=0.
    q=2*pi*t
    attack=name in ('BARRAGE','TORSO_ATTACK','TORSO_ATTACK2')
    check=name in ('PRIME','TORSO_GESTURE')
    drive=name=='STAMP'
    w=sin(pi*t)**2
    aim=min(1.,w*1.71) if attack else .34 if drive else .1
    # Every VJ take passes through one shared aiming pose. Fade only the
    # offset so that recoil timing, drum phase and classic animations stay intact.
    if name in ('BARRAGE','STAMP'):
        f=min(1.,w*6.)
        aim=.1+(aim-.1)*f*f*(3.-2.*f)
    show=w if check else 0.
    drop=t if name=='TORSO_DROP' else 1.-t if name=='TORSO_RAISE' else 0.
    yaw=5.5*sin(q)+show*18*sin(q)
    r=rz(yaw)@ry(4.+3*aim+2.2*sin(q*2)+16*d)@rx(2.*sin(q)+9*d)
    root=transform([3.51-.64*sin(2*q),0.,10.45+.88*sin(q*2)-4*d],r)
    head=root@transform(SIZE*np.array([.76,0,19.55]),rz(-yaw*1.2+9*sin(q)+14*show)@ry(2.-5*sin(2*q)-13*show-18*d))
    out={'tag_head':head,'spine':root}
    # All tissue is modelled in driver space. At the base the anterior and
    # dorsal walls become part of the keel. The torso tag already supplies
    # that transform even when the player requests an unrelated leg clip.
    out['sacrum']=transform([3.51,0.,10.45],ry(4.3))
    inhale=.72*sin(q)+.34*sin(2*q)+.64*show-1.12*d
    left=kick(t,1) if attack else 0.
    right=kick(t,-1) if attack else 0.
    out['sternum']=root@around(np.array([0.,0.,23.]),
                         np.array([.63*inhale-.89*(left+right),.31*(right-left),.43*inhale]),
                         ry(-2.05*inhale+2.4*(left+right)))
    for side,hit in [(-1,right),(1,left)]:
        off=.4*sin(2*q)*side+inhale-1.32*hit-.2*drop
        out['rib'+str(side)]=root@around(np.array([-6.,side*5.,18.]),
            np.array([-.44*hit,side*.84*off,off*.43]),rx(side*2.38*off)@rz(-side*(1.2*inhale+3.4*hit)))
    for s in (-1,1):
        k='r' if s<0 else 'l'
        shock=kick(t,s) if attack else 0.
        # Throw the heavier arm forward as the crawler collapses.
        # The elbow loop clears the folding right thigh on all deaths.
        rot=ry(-19.-21*aim+7.7*shock-4.2*s*sin(q)-16*show-(49. if s<0 else 5.)*d)@rx(s*(19+6.*show))
        shoulder=np.array([0,s*9.25,15.4])*SIZE
        elbow=shoulder-9.56*SIZE*rot[:,2]
        arm=root@transform(shoulder,rot)
        angle=rz(s*(9.-16*aim+3.*sin(q)+7*show))@ry(3.-11*aim-8.*shock-35*show-(31. if s<0 else 5.)*d+25*drop+4.*s*sin(q))
        gun=root@transform(elbow,angle)
        # A stock request can restart at any input sample. The short
        # actions cam out and back so the rotor meets the first standing
        # key in phase. Longer clips run in full turns on the beat.
        if name.startswith('TORSO_'):
            stroke=56. if attack else 42. if check else 37. if drop else 12.
            sweep=stroke*sin(pi*t)**2
        else:
            turns=3 if attack else 2 if drive else 1
            sweep=turns*360*(t-.42*sin(q)/(2*pi))
        drum=gun@transform([-2.11*shock,0.,0.],rx(-s*sweep))
        out[k+'arm']=arm
        out[k+'mount']=gun
        # The myotendinous sleeve shares bind space with the rib cage.
        # Map the arm and cannon pins to that space for weighted inserts.
        bind=ry(-21.1)@rx(s*19.)
        elbow0=shoulder-9.56*SIZE*bind[:,2]
        out[k+'deltoid']=arm@transform(-bind.T@shoulder,bind.T)
        b0=rz(s*7.4)@ry(1.9)
        out[k+'graft']=gun@transform(-b0.T@elbow0,b0.T)
        out[k+'drum']=drum
        if s<0:
            out.update(tag_grip=gun,tag_tip=drum@transform([25.61,0.,0.]))
            out['tag_weapon']=gun@transform([7.,-4.,3.1])
    return out
