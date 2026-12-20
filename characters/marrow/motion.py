"""Marrow motion. Distances are in Quake III units, forward is +X."""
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
    ('LEGS_WALKCR',20,8,True),('LEGS_WALK',20,16,True),('LEGS_RUN',22,33,True),
    ('LEGS_BACK',20,16,True),('LEGS_SWIM',18,10,True),('LEGS_JUMP',10,14,False),
    ('LEGS_LAND',4,14,False),('LEGS_JUMPB',10,14,False),('LEGS_LANDB',4,14,False),
    ('LEGS_IDLE',16,8,True),('LEGS_IDLECR',14,7,True),('LEGS_TURN',20,16,True)]

def score():
    frames={'lower':[],'upper':[],'head':[{'visor':transform(),'tag_lamp':transform([6.,-5.,.6])}]}
    cfg=['// Marrow','footsteps mech','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
# Six limbs share a four-beat ripple. Each terminal talon plants flat
# while a two-link solver keeps the long bare bones absolutely rigid.
STRIDE=20
CYCLES={'PROWL':2,'ALARM':0,'RIP':0,'CHARGE':4}
EXTRA=[(name,48,24,True) for name in CYCLES]
ROAM=['PROWL','ALARM','RIP','CHARGE','PROWL','CHARGE','RIP','PROWL']
PHASES=[.0,.51,.02,.50,.01,.52]
def gait(kind,t):
    return CYCLES.get(kind,1)*t
def rest(i):
    s=1 if i>=3 else -1
    j=i%3
    a=[[-14,7,-4],[-2,9,-4],[8,7,-3]][j]
    b=[[-27,18,7],[-4,25,9],[15,22,8]][j]
    c=[[-30,24,-19],[-1,31,-19],[24,28,-19]][j]
    b[2]+=1.2*s*(-1)**j
    b[0]+=s*.54
    return np.array([a,b,c],float)*[1,s,1]
def plant(i,p):
    f=(p+PHASES[i])%1
    support=.64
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
    strike=pulse(t,.54,.115) if name=='RIP' else 0.
    tense=pulse(t,.28,.17) if name=='RIP' else 0.
    flick=(pulse(t,.35,.045)-pulse(t,.67,.037)) if name=='ALARM' else 0.
    travel=np.array([.25*sp*sin(2*q)+3.75*strike-1.4*tense,.85*sp*sin(q)+flick,
            .41*sp*sin(2*q)+.38*sin(w)-3.25*death-(2 if name.endswith('CR') else 0)-1.3*abs(flick)-2.1*tense+1.8*strike])
    R=rz(2.35*sp*sin(q)+6*flick)@ry(1.15*sp*sin(2*q)-3.*death-5.8*strike)@rx(2*sp*sin(q))
    body=transform(travel,R)
    out={'tag_torso':body,'keel':body}
    for i in range(6):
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
        if i in (2,5):out['tag_foot'+str(i)]=transform(trace-5*Z)
    out.update(tail_matrices(body,name,t))
    return out

# The scorpion boom follows an arch of overlapping rigid links. Each
# transform aligns its lower face with the previous knuckle.
TAIL=np.array([[-17.,0,5],[-25.,0,9],[-31.,0,16],[-33.,0,25],[-31.,0,34],
               [-24.,0,41],[-15.,0,44],[-6.,0,43],[2.,0,39],[7.,0.,33]])
def tail_matrices(body,name,t):
    q=2*pi*t
    swat=pulse(t,.68,.153) if name=='RIP' else 0.
    call=pulse(t,.57,.26) if name=='ALARM' else 0.
    out={}
    p=TAIL[0]
    for j,(a,b) in enumerate(zip(TAIL,TAIL[1:])):
        f=(j+1)/9.
        R=rx(4*sin(q*2-j*.36)+6*swat)@rz(f*(11*sin(q*2-j*.27)+36*swat+21*call))@ry(
           f*(5*sin(q-j*.53)+2*sin(3*q)-11*call+8*swat))
        out[f'tail{j}']=body@transform(p-R@a,R)
        p=p+R@(b-a)
    out['tag_sting']=body@transform(p,R)
    return out

def upper(name,t):
    death=fall(name,t)
    if name.startswith('BOTH'):t=0.
    q=2*pi*t
    strike=name in ('RIP','TORSO_ATTACK','TORSO_ATTACK2')
    call=name in ('ALARM','TORSO_GESTURE','TORSO_STAND2')
    wind=pulse(t,.255,.145) if strike else 0.
    rip=pulse(t,.54,.145) if strike else 0.
    bark=(pulse(t,.32,.073)+pulse(t,.66,.096)) if call else 0.
    buzz=.53*sin(2*q)+.29*sin(4*q)
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    core=transform([1.71*rip-.76*wind,0.,.52*buzz+.46*bark],
             rz(2.8*sin(q)+4.8*wind-7.1*rip)@ry(1.62*buzz+3.45*rip+2*death-6*bark)@rx(2.*sin(q)))
    head=core@transform([11.,.36,15.7],rz(-3+7.7*sin(q)+9*bark)@ry(2.2*sin(q*2)-6*rip+8*wind)@rx(3.*sin(q)))
    out={'tag_head':head,'tag_weapon':core@transform([16.,-13.,7.2],ry(aim*38)),'core':core}
    gape=1.83+2.22*sin(2*q)+14.9*rip+10.7*bark-2.*wind
    for s in (-1,1):
        out['jaw'+str(s)]=core@around(np.array([11.,10.*s,0.]),np.zeros(3),rz(s*gape)@ry(1.5*buzz-4*rip))
        out['lung'+str(s)]=core@transform([.5*sin(q),.53*s*buzz,.88*buzz],ry(2*buzz))
    # A twin-rod carriage shoots the disc through the fangs. The cutter's
    # twist is independent of the sliding axle and completes whole turns.
    extension=8.3+2.4*sin(q)+16.45*rip+2.9*bark-1.2*wind
    carriage=core@transform([22.+extension,0,.47])
    turns=3 if strike else 2 if name in ('CHARGE','ALARM') else 1
    # Short stock actions have only 3-5 interpolation intervals. Advance
    # six teeth, keeping the blade radius within 5 percent at mid-frame.
    if name.startswith('TORSO_') and name not in ('TORSO_STAND','TORSO_STAND2','TORSO_GESTURE'):turns=.25
    if name=='TORSO_GESTURE':turns=.49
    spin=360*turns*(t-(.56 if strike else .12)*sin(q)/(2*pi))
    out.update(tag_disc=carriage,tag_rail=core@transform([15.,0.,.47]),
               carriage=carriage,rotor=carriage@transform(r=ry(spin)))
    return out
