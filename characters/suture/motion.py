"""Suture motion. Distances are in Quake III units, forward is +X."""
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
    frames={'lower':[],'upper':[],'head':[{'skull':transform(),'tag_eyes':transform([6.08,0.,7.87])}]}
    cfg=['// Suture','footsteps flesh','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
    clips={}
    # Share a frame range only when every transform, including all tags,
    # agrees. The independent action rows retain their own timing.
    reuse={'BOTH_DEATH2':'BOTH_DEATH1',
           'BOTH_DEATH3':'BOTH_DEATH1',
           'LEGS_JUMPB':'LEGS_JUMP',
           'LEGS_LANDB':'LEGS_LAND',
           'TORSO_RAISE':'TORSO_DROP',
           'SURGE':'CRAWL'}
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
# Nine rocking abdominal segments carry eighteen independently planted legs.
COUNT=9
SIZE=1.51
STRIDE=10.
CYCLES={'COIL':0,'CRAWL':2,'SHEAR':0,'SURGE':4}
EXTRA=[(name,48,24,True) for name in CYCLES]
ROAM=['COIL','CRAWL','SHEAR','SURGE','CRAWL','SURGE','SHEAR','COIL']
PHASES=[((i//2)*.193+(i%2)*.5)%1. for i in range(COUNT*2)]
def center(j):
    return np.array([8.-7.9*j,3.9*(sin(j*.94)-.05*j),-1.5-min(7.4,j*1.47)])
def rest(i):
    j=i//2
    s=1 if i%2 else -1
    c=center(j)
    v=j/8
    reach=22.3-5.4*v+1.34*sin(j)
    forward=4.8*(1-2*v)
    return c+np.array([[0.,s*(5.45-v),-1.],[.66*forward,s*reach*.81,8.-2.*v],
                      [forward,s*reach,-20.25-c[2]]])
def plant(i,p):
    f=(p+PHASES[i])%1
    support=.653
    w=max(0.,(f-support)/(1.-support))
    return STRIDE*(support*.5-f+w-sin(2*pi*w)/(2*pi)),sin(pi*w)**2
def pulse(t,at,width):
    return np.exp(-((t-at)/width)**2)*sin(pi*t)**.5
def lower(name,t):
    q=2*pi*t
    p=CYCLES.get(name,1)*t
    dead=fall(name,t)
    if name.startswith('BOTH'):q=0.
    hop=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
    restpose=name.startswith('LEGS_IDLE') or name.startswith('BOTH') or 'JUMP' in name or 'LAND' in name
    speed=0. if restpose else {'LEGS_BACK':-1.,'LEGS_TURN':.25,'LEGS_WALKCR':.7,'LEGS_RUN':1.21}.get(name,1.)
    attack=name=='SHEAR'
    coil=name=='COIL'
    pull=pulse(t,.24,.15) if attack else 0.
    drive=(pulse(t,.42,.098)+pulse(t,.69,.09)) if attack else 0.
    rear=sin(q*.5)**2 if coil else 0.
    out={}
    at=[]
    for j in range(COUNT):
        f=j/8
        lean=.94*np.exp(-.42*j)
        w=q-1.08*j
        offset=[lean*(3.22*drive-1.53*pull)+.62*sin(w),
                (1.15+2.74*f)*sin(w+q)+2.22*f*sin(w)+1.6*rear*f,
                .57*sin(w+q)+lean*(3.41*rear-1.75*drive+1.8*pull)-(1.91 if name.endswith('CR') else 0)-4*dead]
        at.append(center(j)+offset)
    for j,a in enumerate(at):
        u=at[max(0,j-1)]-at[min(COUNT-1,j+1)]
        r=rz(np.arctan2(u[1],u[0])*180/pi*.74)@rx(5.7*sin(q-j*.73))
        out['pod'+str(j)]=transform(a-r@center(j),r)
    out['tag_torso']=out['pod0']
    out['tag_tail']=out['pod8']@transform(center(8)+np.array([-14.,0.,4.]))
    for i in range(COUNT*2):
        a,b,c=rest(i)
        dx,h=plant(i,p)
        side=(-1,1)[i%2]
        d=abs(speed)
        tip=c+X*speed*dx+Z*(h*4.2*d+4.*hop)+Y*side*(h*1.44*d-1.67*hop)
        pod=out['pod'+str(i//2)]
        hip=point(pod,a)
        radius=np.linalg.norm(b-a)
        shin=np.linalg.norm(c-b)
        chord=tip-hip
        L=np.linalg.norm(chord)
        axis=unit(chord)
        along=(radius**2-shin**2+L**2)/(2*L)
        drift=point(pod,b)+.21*(tip-c)-hip
        if abs(along)>radius:raise ValueError((name,t,i,radius,along))
        knee=hip+along*axis+unit(drift-axis*(drift@axis))*np.sqrt(radius**2-along**2)
        for key,r,o,w in [('femur',rot(b-a,knee-hip),a,hip),('shin',rot(c-b,tip-knee),b,knee),
                          ('claw',I,c,tip)]:
            out[key+str(i)]=transform(w-r@o,r)
    for s in (-1,1):
        gape=.81+.55*sin(q*2)+1.56*drive+.63*rear
        out['jaw'+str(s)]=out['pod0']@around(np.array([12.,0.,6.]),np.zeros(3),rx(6*s*gape))
    return out

def upper(name,t):
    death=fall(name,t)
    if name.startswith('BOTH'):t=0.
    q=2*pi*t
    attack=name in ('SHEAR','TORSO_ATTACK','TORSO_ATTACK2')
    coil=name in ('COIL','TORSO_GESTURE')
    prep=pulse(t,.25,.145) if attack else 0.
    a=pulse(t,.415,.083) if attack else 0.
    b=pulse(t,.693,.085) if attack else 0.
    show=sin(pi*t)**2 if coil else 0.
    thrust=a+b
    spin=3.*sin(q)+19*a-19*b-12.*prep-11.*show
    lean=11.6+2.*sin(q*2)+17.*thrust-8.1*prep-8.*show
    root=transform([7.42+.81*thrust,0.,4.81-.56*sin(2*q)-3*death],rz(spin)@ry(lean+25*death)@rx(4.1*sin(q)))
    head=root@transform([.76*SIZE,0.,19.55*SIZE],rz(5*sin(q)-.75*spin)@ry(-7+4*sin(2*q)-12*show-8*thrust))
    out={'tag_head':head,'spine':root}
    for s in (-1,1):
        k='r' if s<0 else 'l'
        blow=a if s<0 else b
        wind=prep if s<0 else a
        elevate=13+7*sin(q)*s+27*show+53*blow+18*wind
        spread=21+8.*show+6.*sin(q*2)-7.*blow+13*wind
        r=ry(-elevate)@rx(s*spread)
        joint=np.array([0.,s*8.62,15.4])*SIZE
        elbow=joint-9.6*SIZE*r[:,2]
        f=rz(8*s-18*s*blow)@ry(-49.-elevate*.62-34.*wind-16.*show)@rx(s*14.)

        # The two blades approach along different elevations, with the
        # second edge held back until the first has cleared the strike.
        yaw=s*(13.+4.*sin(q)-55.*blow+26.*wind)
        pitch=(-22 if s<0 else -41)+12.*sin(q+1.44*s)+33.*blow-43.*wind-19.*show
        B=rz(yaw)@ry(pitch)@rx(21*s+33*s*blow)
        # Constrain wrist flexion. The hand turns with the hilt and the
        # forearm yields to the acute angles at the end of each cut.
        axis=B[:,0]
        z=f[:,2]
        dot=axis@z
        if abs(dot)>.53:
            target=unit(z-axis*dot)*np.sqrt(1.-.53**2)+axis*np.sign(dot)*.53
            f=rot(z,target)@f
        grip=elbow-8.15*SIZE*f[:,2]
        v=unit(np.cross(f[:,2],axis))
        H=np.stack([axis,v,np.cross(axis,v)],axis=1)
        out[k+'arm']=root@transform(joint,r)
        out[k+'fore']=root@transform(elbow,f)
        out[k+'hand']=root@transform(grip,H)
        hilt=root@transform(grip-1.72*SIZE*H[:,2]+.48*X,B)
        out[k+'sword']=hilt
        u,_,vt=np.linalg.svd(r+f)
        mid=u@vt
        out[k+'elbow']=root@transform(elbow+9.6*SIZE*mid[:,2],mid)
        out[k+'ext']=root@transform(elbow+9.6*SIZE*f[:,2],f)
        out[k+'palm']=root@transform(grip-1.72*SIZE*H[:,2]+.48*X,H)
        if s<0:
            out.update(tag_grip=hilt,tag_tip=hilt@transform(SIZE*np.array([24.8,0.,1.12])))
            out['tag_weapon']=root@transform(grip-3.*Y,ry(7.))
    # A separate three-joint tassel follows the chin with a phase lag.
    tip=np.array([3.85,0.,-.91])*SIZE
    for j in range(3):
        rotation=rx(11*sin(2*q-.43*j)+15*(a-b))@ry(-21.-7.*j+9*sin(q-.52*j)-16.*thrust)
        out['beard'+str(j)]=head@transform(tip,rotation)
        tip=tip-2.11*SIZE*rotation[:,2]
    return out
