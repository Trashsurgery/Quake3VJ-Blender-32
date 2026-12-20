"""Gutcoat motion. Distances are in Quake III units, forward is +X."""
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
SIZES=[.646,.403,.428]
CENTER=np.array([5.1,0.,6.1])
TOP=np.array([2.2,.0,25.45])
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
    from fedora import brim_tag
    pos,rot=brim_tag()
    return {'tag_brim':transform(pos*SIZES[0]/.633,rot), **lids(0,transform(),t)}

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else t*t*(3.-2.*t)

# Eight limbs share a four-beat ripple. Each terminal talon plants flat
# while a two-link solver keeps the long bare bones absolutely rigid.
STRIDE=10
CYCLES={'SCUTTLE':2,'SNIFF':0,'GAPE':0,'FRENZY':4}
PHASES=[.0,.55,.12,.65,.49,.06,.61,.17]
def gait(kind,t):
    return CYCLES.get(kind,1)*t
def rest(i):
    s=1 if i>=4 else -1
    j=i%4
    a=[[-14,8,-3],[-6,10,-2],[2,10,-1],[10,8,-3]][j]
    b=[[-27,18,9],[-12,24,13],[6,25,11],[24,19,6.5]][j]
    c=[[-35,22,-19],[-19,33,-19],[10,34,-19],[33,21,-19]][j]
    b[2]+=1.4*s*(-1)**j-3.11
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
    strike=pulse(t,.54,.115) if name=='GAPE' else 0.
    tense=pulse(t,.28,.17) if name=='GAPE' else 0.
    flick=(pulse(t,.35,.045)-pulse(t,.67,.037)) if name=='SNIFF' else 0.
    travel=np.array([.25*sp*sin(2*q)+2.35*strike-1.4*tense,.85*sp*sin(q)+flick,
            .41*sp*sin(2*q)+.38*sin(w)-3.25*death-(2 if name.endswith('CR') else 0)-1.3*abs(flick)-2.1*tense+1.8*strike])
    R=rz(2.35*sp*sin(q)+4*flick)@ry(1.15*sp*sin(2*q)+3.*death-3.2*strike)@rx(2*sp*sin(q))
    body=transform(travel,R)
    out={'tag_torso':body,'keel':body}
    for i in range(8):
        a,b,c=rest(i)
        dx,h=plant(i,p)
        outward=unit(c*np.array([.55,1.,0.]))
        trace=c+X*(dx*speed)+outward*(h*sp*1.9-hop*4.-death*4.)+Z*(h*sp*6.7+hop*5.3)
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
        if i in (3,7):out['tag_foot'+str(i)]=transform(trace-5*Z)
    return out


def upper(name,t):
    dead=fall(name,t)
    if name.startswith('BOTH'):t=0.
    q=2*pi*t
    attack=name in ('GAPE','TORSO_ATTACK','TORSO_ATTACK2')
    sniff=name in ('SNIFF','TORSO_GESTURE','TORSO_STAND')
    lift=pulse(t,.28,.14)*attack
    lunge=pulse(t,.55,.115)*attack
    blink0=pulse(t,.39,.041)-pulse(t,.68,.059)
    jerk=sniff*blink0
    nod=sin(q)+.64*sin(2*q)
    panic=sin(q*6)*int(name=='FRENZY')
    prep=1.4*lift+lunge*2
    chest=transform([.65*sin(q)-lift+1.6*lunge,0.,.27*nod+.23*panic],
                    rz(4.71*sin(q)+7*jerk)@ry(2.8*nod+8*lunge-9*lift+19*dead)@rx(3.2*sin(q)+6*jerk+7*dead))
    detective=chest@transform(TOP+[-.3*nod,0,.31*nod+lift],rz(-4+13*sin(q)+12*jerk)@ry(-3-4*nod-10*lunge)@rx(-6+3*panic+6*jerk))
    # Hold the same pitch at both ends of the drop-to-raise handoff.
    drop=t if name=='TORSO_DROP' else 1.-t if name=='TORSO_RAISE' else 0.
    out={'tag_head':detective,'coat':chest,'tag_weapon':chest@transform([10.,-12.,2.],ry(35*drop))}
    gape=1.1+.59*sin(q)+.36*sin(2*q)+1.63*lift+3.21*lunge+.54*abs(jerk)
    for s,idx in [(-1,1),(1,2)]:
        raw=chest@transform([3.1+.41*s*sin(q)+1.03*lunge,17.5*s+s*.37*panic,14.85+.68*s*nod+.45*panic+1.14*jerk*s],
           rz(s*22+9*s*sin(q)+11*jerk)@ry(-5-7*s*nod-8*lunge)@rx(-s*12+4*nod))
        out.update({f'f{idx}'+key:value for key,value in lids(idx,raw,blink(t,.32 if s<0 else .74) or dead).items()})
        out['tag_scout' if s<0 else 'tag_sentry']=raw
        out['jaw'+str(s)]=chest@around(np.array([8.,0.,9.]),np.array([0.,s*.67*gape,0.]),rx(s*2.7*gape)@rz(s*2.3*gape))
    base=chest@transform([12.,0.,3.],ry(14.-13.*lunge+4.*nod))
    # The two lures flex in opposite directions as the ribs roll open.
    for s in [-1,1]:
        p=base
        for j in range(5):
            p=p@transform([3.18 if j else 0.,0.,0.],rz((.08,.65,1.15,1.20,1.12)[j]*(6*s+8*sin(q*2-j*.64)))@ry(16.-j*8+17*sin(2*q-j*.69)-lunge*12))
            out[f'filament{s}_{j}']=p
        if s<0:out['tag_palm']=p@transform([3.08,0.,0.])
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
EXTRA=[(name,48,24,True) for name in ('SCUTTLE','SNIFF','GAPE','FRENZY')]
ROAM=['SCUTTLE','SNIFF','GAPE','SCUTTLE','FRENZY','SCUTTLE','GAPE','SCUTTLE']

def score():
    frames={'lower':[],'upper':[],'head':[head(i/LID_STEPS) for i in range(LID_STEPS+1)]}
    cfg=['// Gutcoat','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
                peak=.74 if name in ('GAPE','TORSO_GESTURE') else .655 if name in ('SNIFF','FRENZY') else .23
                clip['lids']=[round(LID_STEPS*blink(i/num,peak)) for i in range(num)]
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
