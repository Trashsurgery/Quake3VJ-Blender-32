"""Four travelling root claws, two opposing jaws and a segmented wind-bent stem."""
from math import sin, cos, pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit
from identity import NAME
import sight
from sight import COILS
FLOOR=-24.
STRIDE=16.
MARK='SNAP'
POSE='GAZE'
WALK='CREEP'
DASH='SCURRY'
ROAM=[WALK,POSE,MARK,WALK,DASH,WALK,MARK,POSE]
ROOTS=[('fr',1,-1),('bl',-1,1),('fl',1,1),('br',-1,-1)]
NODES=np.array([[-.82,0,5.8],[.1,-1.52,13.56],[-.29,1.42,20.27],
                [.22,.45,26.36],[.25,0,35.88]])
LEAVES=[(-1,11.13,16.42,-.66),(1,11.37,14.31,.62),(-1,13.76,19.85,3.72),
        (1,17.15,14.71,3.9),(-1,18.64,14.25,5.35),(1,20.31,13.6,6.2)]

def petiole(j):
    # The spiral places successive roots on different faces of the stalk.
    p=stem_at(LEAVES[j][1])
    return p+[[.75,-.82,0],[.21,.77,0],[0,0,0],
              [-.17,.65,0],[-.37,-.68,0],[.60,.25,0]][j]
PALATE=np.array([[6.27,0,-7.05],[7.74,.45,-4.66],[7.91,-.29,-1.96],
                 [7.76,-.38,.85],[7.84,.31,3.56]])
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




def drive(name):
    return {WALK:1,DASH:2,'LEGS_WALK':1,'LEGS_RUN':1.18,'LEGS_WALKCR':.63,
        'LEGS_BACK':-1,'LEGS_TURN':.24,'LEGS_SWIM':.43}.get(name,0)
def ramp(x):
    u=min(1.,max(0.,x))
    return u*u*(3.-2*u)
def beat(t,a,b):
    return sin(pi*min(1.,max(0,(t-a)/(b-a))))**2
def impulse(t,start,peak,end):
    return ramp((t-start)/(peak-start))*ramp((end-t)/(end-peak))
def common(name,t):
    dead=name.startswith('BOTH')
    d=0. if not dead else 1. if 'DEAD' in name else ramp(t)
    q=0. if dead else 2*pi*t*(2 if name==DASH else 1)
    attack=name in (MARK,'TORSO_ATTACK','TORSO_ATTACK2')
    gaze=name in (POSE,'TORSO_GESTURE')
    snap=attack*impulse(t,.522,.618,.741)
    spread=attack*(impulse(t,.029,.445,.62)+.29*impulse(t,.62,.704,.771))
    # In the game the upper clip can run on top of any leg action.
    # Keep the lips nearer the centre when there is no paired crouch.
    if attack and name!=MARK:spread*=.47
    return d,q,snap,spread,beat(t,.02,.967)*gaze
def placement(phase):
    f=phase%1.
    s=max(0.,(f-.774)/.226)
    return .387-f+s-sin(2*pi*s)/(2*pi),sin(pi*s)**2
def lower(name,t):
    if 'DEAD' in name:t=1.
    d,q,snap,spread,look=common(name,t)
    speed=drive(name)
    step=q/(2*pi) if speed else 0.
    crouch=name.endswith('CR')
    up=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    # Keep every paired downbeat identical. Anticipate the strike with a
    # loaded stance, then spring back in two diminishing impulses.
    coil=(name==MARK)*impulse(t,.028,.173,.328)
    settle=(name==MARK)*impulse(t,.633,.749,.936)
    surge=.85*spread-2.12*snap+1.53*coil+.74*settle
    tilt=24*d*(1 if name.endswith('2') else -1 if name.endswith('3') else 0)
    sway=(.89 if name in ('LEGS_RUN',DASH) else 1.17)*sin(2*pi*step)
    sway+=.53*look-.45*settle
    spring=beat(t,.04,.44)*('JUMP' in name)
    if name=='LEGS_TURN':sway*=.46
    sink=1.06*spread+4.4*crouch+1.83*beat(t,0,1)*('LAND' in name)
    z=-5.66+(.74 if speed else .40)*sin(2*q)**2+1.32*look-sink-7.24*d
    z+=.42*snap-.76*coil-.49*settle-1.21*spring
    if speed:z-=.26*sin(4*q)
    if d:z+=.61*beat(t,0,.46)-.36*beat(t,.58,.95)
    base=transform([-.71*surge+.49*sin(4*pi*step),sway,z],rz(tilt+(7.4 if name=='LEGS_TURN' else 3.45)*sin(2*pi*step))@rx(-1.6*sway))
    out={'tag_torso':base,'bulb':base}
    for i,(key,u,s) in enumerate(ROOTS):
        phase=step+.008+i/4
        advance,lift=placement(phase)
        stride=1 if name==DASH or not speed else speed
        x=STRIDE*stride*advance
        high=5.94 if name in ('LEGS_RUN',DASH) else 3.22 if crouch or name=='LEGS_TURN' else 4.65
        height=lift*high+up*(3.35+.47*s-.56*u)
        pin=point(base,[3.82*u-1.64,6.71*s,-4.32])
        foot=np.array([9.47*u-1.82+x+1.1*u*d,s*(13.78+3.74*d),-21.93+height])
        foot[1]+=s*(lift*(1.15 if u==1 else .73)+.52*up)
        if name=='LEGS_TURN':
            foot[0]+=.87*s*advance
            foot[1]+=.88*u*advance
        if d:foot=rz(tilt)@foot
        axis=unit(foot-pin)
        # Drop the front elbows outward and behind the everted jaw.
        brace=spread if u>0 else 0.
        pole=np.array([.66*u+.057*s-1.68*brace,s*(1.09+.63*brace),1.09+.38*d-1.28*brace])
        away=unit(pole-axis*np.dot(axis,pole))
        knee=(pin+foot)*.5+away*np.sqrt(max(.04,11.64**2-.25*np.dot(foot-pin,foot-pin)))
        for a,b,suffix in [(pin,knee,'stock'),(knee,foot,'shank')]:
            # Aim each section toward its child, with the bark grain facing outward.
            z0=unit(a-b)
            # A nearly horizontal femur can align with the outward vector
            # and roll by half a revolution. Transport a medial tangent
            # around the flexion instead. The shank faces the same sector.
            if suffix=='stock':
                ref=rz(tilt)@np.array([-s,.78*u,0.])
                x0=unit(np.cross(ref,z0))
            else:
                ref=rz(tilt)@np.array([.78*u,s,0.])
                x0=unit(ref-ref.dot(z0)*z0)
            y0=unit(np.cross(z0,x0))
            out[key+suffix]=transform(a,np.stack([x0,y0,z0],axis=1))
        swing=max(0.,((phase%1.)-.774)/.226)
        pitch=lift*(11.4*cos(pi*swing)-5.8)-9.5*up
        sole=transform(foot,rz((44 if u>0 else 138)*s+tilt+s*lift*6.4)@ry(pitch))
        out[key+'root']=sole
        for j in (-1,0,1):
            # The pad stays flat in stance, claws gather after toe-off.
            flex=lift*(8.4-4.2*cos(pi*swing))+11.7*up
            out[key+'toe'+str(j+1)]=sole@around(np.array([.56,0,.69]),np.zeros(3),
                rz(-j*(.66*flex))@ry(flex*(1.-.23*abs(j))))
        out['tag_'+key]=sole@transform([1.,0,-2.07])
    return out

def stem_at(z):
    return np.array([np.interp(z,NODES[:,2],NODES[:,j]) for j in range(3)])

def upper(name,t):
    if 'DEAD' in name:t=1.
    d,q,snap,spread,look=common(name,t)
    drop=t if name=='TORSO_DROP' else 1.-t if name=='TORSO_RAISE' else 0.
    twist=4.3*sin(q)+1.29*sin(2*q)+7.6*look*sin(q)
    load=2.35*spread
    attack=name in (MARK,'TORSO_ATTACK','TORSO_ATTACK2')
    wind=attack*impulse(t,.018,.169,.33)
    search=name in (POSE,'TORSO_GESTURE')
    if search:
        # The heavier stem follows each fixation by three keys.
        follow=sight.target(sight.SEARCH if name==POSE else sight.GESTURE,t-3/48)
        twist=1.8*sin(q)+.105*follow[0]
    lash=attack*impulse(t,.271,.438,.575)
    echo=attack*impulse(t,.635,.731,.956)
    recoil=attack*impulse(t,.553,.666,.822)
    drift=look*(impulse(t,.11,.278,.43)-.91*impulse(t,.483,.659,.852))
    if d:
        twist+=(10. if name.endswith('2') else -12. if name.endswith('3') else 4.)*beat(t,.05,1.)
    base=transform([1.55*snap-.47*spread+1.26*lash-.89*wind,0,.24*sin(q*2)-.28*wind],rz(twist)@ry(-1.86*spread+4.8*snap))
    out={'cup':base}
    for s,key in [(-1,'r'),(1,'l')]:
        angle=2.4+2.4*sin(q)**2+look*4.6+30*spread-3.75*snap+d*8.1
        jaw=base@around(np.array([-3.6,s*4.2,.26]),np.array([6.91*spread,0.,.36*spread]),ry(-9.*spread)@rz(s*angle))
        out['jaw'+key]=jaw
        out['tag_tooth'+key]=jaw@transform([11.8,s*1.26,0])
    # The tongue slides horizontally out of a pocket deep in the throat.
    # Translation drives every section. The hidden base stretches a little
    # less than the tip, with no hinge rotating it out of the mouth.
    lick=(name in (MARK,'TORSO_ATTACK','TORSO_ATTACK2'))*impulse(t,.211,.411,.566)
    if name!=MARK:lick*=.70
    for j,p in enumerate(PALATE):
        u=j/4.
        pos=np.array([-4.61+9.53*u+(10.25+6.12*u)*lick,
                      .18*sin(j*1.61)+lick*(.62*sin(j*2.12)+.94*u),
                      -1.71+lick*(.51*sin(u*pi)-.13*u)])
        # The tongue remains a horizontal shot. A travelling contraction
        # rolls down its underside as the tip uncoils, then reverses.
        wave=lick*u*sin(2*pi*(3.8*t-.72*u))
        pos[2]+=.72*wave+.38*u*lick
        pos[1]+=.21*wave
        orient=ry(90.)@rz(180.+6.8*lick*sin(j*2.3)+12*wave)
        mat=base@transform(pos-orient@p,orient)
        out['tongue'+str(j)]=mat
    out['tag_tongue']=mat@transform(PALATE[-1],rz(180.)@ry(-90.))
    lean=3.6*sin(q)+look*9.3*sin(q*1.5)-10.35*spread+12.05*snap
    bank=3.6*sin(q)+3.05*sin(2*q)+look*(5.93+6.75*sin(q))+.14*load
    lean+=4.65*lash-4.1*wind-5.6*echo+3.45*drift
    bank+=2.9*drift-1.9*lash
    if search:
        lean=2.6*sin(q)-.21*follow[1]+2.4*look
        bank=3.1*look-.165*follow[0]
    collapse=-101.96*d
    if d:
        collapse+=(-7. if name.endswith('2') else 6. if name.endswith('3') else 0)*beat(t,.03,.94)
    mat=base
    for i in range(4):
        pivot=NODES[i]
        bend=(lean*[.34,.41,.35,-.1][i]+1.35*sin((i+1)*q))
        swing=(bank*[.29,.33,.44,-.13][i]+1.04*sin(2*q)*i)
        if search:
            bend-=1.04*sin((i+1)*q)
            swing-=.83*sin(2*q)*i
        # Distal sections of the stalk lag the reflex at the root.
        bend+=(i-1.5)*(2.35*recoil-1.88*snap-.73*wind)
        mat=mat@around(pivot,np.zeros(3),ry(bend+(collapse if i==0 else 0))@rx(swing))
        out['node'+str(i)]=mat
    out['tag_stem']=out['node1']@transform(NODES[1])
    for j,(s,z,l,h) in enumerate(LEAVES):
        seg=np.searchsorted(NODES[:,2],z)-1
        p=petiole(j)
        delay=.012*j
        tremor=attack*(impulse(t,.55+delay,.603+delay,.704+delay)-.69*impulse(t,.654+delay,.736+delay,.89+delay))
        wave=4.6*sin(q)*(j%3-1)+4.2*sin(2*q)+look*(12+4*s)-17*spread+16*tremor
        wave+=3.86*(sin(2*q-.66*j)-sin(-.66*j))*sin(q)**2+5.2*wind
        if d:wave+=(j-2.5)*3.2*beat(t,.24,.98)
        parent=out['node'+str(seg)]
        if j<3:
            pitch=wave*(.78+.062*j)
            if j<2:pitch=6.*np.tanh(pitch/8.)
            if j==0:
                # The forward blade lifts as the near jaw opens under it.
                if pitch<0:pitch=2.5*np.tanh(pitch/3.)
                pitch+=10.5*spread+2.2*wind
            turn=rx(s*pitch)@ry(-5*look+6*sin(q))
        else:
            # Pivot on the petiole. Follow the bending stem up to the socket
            # while leaving the eye and its six tendrils free to aim.
            socket=parent[:3,:3].T@(point(mat,NODES[-1])-point(parent,p))
            follow=rot(NODES[-1]-p,socket)
            pitch=3.6*np.tanh(wave/12.)-5.4*look-5*spread
            sway=4.8*sin(q)*cos(q-.54*j)+s*(4.1*look-3.8*tremor)
            turn=follow@rz(sway)@rx(s*pitch)@ry(-5*look+6*sin(q))
        out['leaf'+str(j)]=parent@around(p,np.zeros(3),turn)
    flower=mat@transform(NODES[-1],rz(.52*twist))
    out['tag_bloom']=flower
    sight.drive(out,flower,name,t,q,look,spread,snap,drift,attack,d)
    out['tag_weapon']=out['leaf2']@transform([2.26,-8.13,17.81],ry(drop*24))
    return out

def pupil(name,t):
    d,q,snap,spread,look=common(name,t)
    lock=look*(1.24-.27*impulse(t,.508,.567,.661))
    return min(1.,max(0.,lock+.12*sin(q)**2+.78*spread+.21*d-.12*snap))
def head(w=0.):
    # A second curved black surface emerges through the turquoise iris.
    # The growing intersection circle creates a round dilating pupil.
    m=transform([4.25+w*.99,0,0])
    return dict(globe=transform(),tag_pupil=m,tag_eyes=m@transform([6.04,0,0]))

CLASSIC=[
    ('BOTH_DEATH1',7,11,False),('BOTH_DEAD1',1,11,False),
    ('BOTH_DEATH2',7,12,False),('BOTH_DEAD2',1,12,False),
    ('BOTH_DEATH3',7,10,False),('BOTH_DEAD3',1,10,False),
    ('TORSO_GESTURE',24,14,False),('TORSO_ATTACK',14,25,False),('TORSO_ATTACK2',14,25,False),
    ('TORSO_DROP',4,14,False),('TORSO_RAISE',4,14,False),
    ('TORSO_STAND',16,8,True),('TORSO_STAND2',16,8,True),
    ('LEGS_WALKCR',20,8,True),('LEGS_WALK',16,14,True),('LEGS_RUN',18,27,True),
    ('LEGS_BACK',16,14,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',16,8,True),('LEGS_IDLECR',14,7,True),('LEGS_TURN',20,16,True)]


EXTRA=[(name,48,24,True) for name in dict.fromkeys(ROAM)]
def score():
    frames={'lower':[],'upper':[],'head':[head(j/32.) for j in range(33)]}
    cfg=['// '+NAME,'footsteps flesh','fixedlegs','fixedtorso','sex n','headoffset 0 0 0','']
    clips={}
    # Reuse a range only when *all* authored transforms match. A tag can
    # move independently of the skin, particularly during weapon changes.
    aliases={'LEGS_JUMPB':'LEGS_JUMP','LEGS_LANDB':'LEGS_LAND',
             'TORSO_ATTACK2':'TORSO_ATTACK','TORSO_STAND2':'TORSO_STAND'}
    for name,num,fps,loop in CLASSIC+EXTRA:
        clip=clips[name]={'count':num,'fps':fps,'loop':loop}
        stock=(name,num,fps,loop) in CLASSIC
        target='BOTH_DEATH'+name[-1] if name.startswith('BOTH_DEAD') else aliases.get(name)
        # Both parts of a death have a common config index. A held pose
        # references the last sample in that same death's frame range.
        for part,fn,skip in [('lower',lower,'TORSO_'),('upper',upper,'LEGS_')]:
            if name.startswith(skip):continue
            if part=='upper':
                clip['aperture']=[round(32*pupil(name,i/(num if loop else max(1,num-1)))) for i in range(num)]
            samples=[fn(name,i/(num if loop else max(1,num-1))) for i in range(num)]
            stream=frames[part]
            if target:
                base=clips[target]
                index=base[part]+base['count']-num
                if index<base[part] or not all(a.keys()==b.keys() and
                        all(np.array_equal(a[k],b[k]) for k in a)
                        for a,b in zip(stream[index:index+num],samples,strict=True)):
                    raise ValueError(f'{name} no longer matches {target}. Give it a separate range.')
                clip[part]=index
            else:
                clip[part]=len(stream)
                stream.extend(samples)
        if stock:
            if name=='LEGS_WALKCR':
                correction=len(frames['upper'])-clips['TORSO_GESTURE']['upper']
            start=clip['lower']+correction if name.startswith('LEGS_') else clip['upper']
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
    the quantized mesh. Edge details can be very small.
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
