"""Kerf motion. Distances are in Quake III units, forward is +X."""
from math import sin,cos,pi
import numpy as np
from geometry import I,X,Y,Z,rx,ry,rz,unit,facing

FLOOR=-24.
METAL={0,5}
ANGLES=[34,115,152,206,245,326]
STRIDE=20.
TOP=np.array([0.,0.,21.6])
ARM_LENGTH=15.02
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
        # Front outriggers run from the log chassis to two forestry boots.
        return np.array([[2.8,s*6.,-7.6],[7.7,s*11.75,-8.54],[11.5,s*11.85,-19.8]])
    a=[0,1.6,4.6,3.6,1.7,0][i]
    rows=[[5.2,0.,-8.],[11.,-s*1.,-7.3],[15.+a*.55,-s*2.2,-8.+a*.45],
          [18.+a,-s*1.7,-14.2],[22.+a,s*1.2,-21.95],
          [27.+a,s*(4+a*.6),-23.21],[31.+a,s*3.2,-23.73]]
    return np.array(rows)@r.T

def planting(i,t):
    # Alternating tripods with a small lag from the compliance of the roots.
    f=(t+[0,.56,.13,.63,.06,.5][i])%1
    support=.68
    w=max(0.,(f-support)/(1.-support))
    return STRIDE*(support*.5-f+w-sin(2*pi*w)/(2*pi)),sin(pi*w)**2

def fall(name,t):
    if not name.startswith('BOTH'):return 0.
    return 1. if 'DEAD' in name else t*t*(3.-2.*t)

def lower(name,t):
    if name=='RUSH':t=(2*t)%1.
    dead=fall(name,t)
    q=2*pi*t
    jump='JUMP' in name or 'LAND' in name
    swim=name=='LEGS_SWIM'
    speed={'LEGS_RUN':1.2,'LEGS_IDLE':0,'LEGS_IDLECR':0,'LEGS_TURN':.43,
           'LEGS_WALKCR':.82,'LEGS_BACK':-.91}.get(name,1.)
    if jump or name.startswith('BOTH'):speed=0.
    drop=(2.4 if name.endswith('CR') else 0)+2.71*dead
    if 'JUMP' in name:drop+=1.6*sin(pi*t)**2
    if 'LAND' in name:drop+=2.*sin(pi*t)**2
    m=abs(speed)
    sway=max(m,.23) if not name.startswith('BOTH') else 0.
    body=transform([-.51*sway*sin(2*q),1.06*sway*sin(q-.7),.64*sway*sin(2*q+.1)-drop],
                   rz(2.6*sway*sin(q))@ry(1.5*sway*sin(2*q)-dead*5)@rx(2.7*sway*cos(q)))
    out={'tag_torso':body,'stump':body}
    for i in range(6):
        p=rest(i)
        d,h=planting(i,t)
        theta=rz(ANGLES[i])
        hop=sin(t*pi*.5)**2 if 'JUMP' in name else cos(t*pi*.5)**2 if 'LAND' in name else 0.
        travel=speed*d*X+(theta@np.array([1.7*m*h-4*hop,(-1)**i*2.45*h*m,5.8*m*h+5*hop]))
        if swim:travel+=Z*2.
        anchor=point(body,p[0])
        if i in METAL:
            # Rigid stock and cylinder between two pivot pins. The polished
            # slide travels along the barrel as the ankle rakes forward.
            tip=p[2]+travel
            mid=point(body,p[1])+.48*travel+(1.4*h*m+.6*sin(q+i)*m)*Z
            mid=anchor+unit(mid-anchor)*np.linalg.norm(p[1]-p[0])
            a=rot(p[1]-p[0],mid-anchor)
            b=rot(p[2]-p[1],tip-mid)
            for j,(r,o,k) in enumerate([(a,anchor,0),(b,mid,1),(b,tip,2),
                    (rz(h*m*5*(-1)**i)@ry(-12*h*m-12*hop),tip,2)]):
                out[f'iron{i}_{j}']=transform(o-r@p[k],r)
        else:
            pts=p.copy()
            for j,(pull,bend) in enumerate(zip([0,.09,.24,.58,.97,1.,1.],[0,.52,1,.91,.32,.03,0])):
                pts[j]=point(body,p[j])*(1.-pull)+pull*(p[j]+travel)
                pts[j]+=bend*m*(theta@np.array([-.64*cos(q*2+i),1.41*sin(q+i*.72-j*.66),1.26*h+.66*sin(q*2+i-j*.32)]))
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
    chop=sin(pi*min(1.,max(0.,(t-.235)/.63)))**2 if cut else 0.
    arm=sin(pi*min(1.,t/.433))**2 if cut else 0.
    aim=t if name=='TORSO_DROP' else 1-t if name=='TORSO_RAISE' else 0.
    # The PA box twists first. Each arm has its own shoulder journal,
    # cylinder pivot and independently rotating wrist. No scaled rigid links.
    roll=2.8*sin(q)+1.41*load*sin(q*6)
    r=rz(4.7*sin(q)+turn*6*sin(q)+chop*6-arm*7)@ry(1.4*sin(2*q)+chop*2.-arm*2-2*load-40*die)@rx(roll+die*10)
    trunk=around(np.array([0.,0.,-5.]),Z*1.48,r)
    crown=trunk@transform(TOP,rz(6.5*sin(q+.8)-7*arm+4*chop)@ry(3.6*sin(q-.7)-4.*chop+2.7*load*sin(5*q)))
    out={'tag_head':crown,'wood':trunk}
    kick=.5+.5*cos(4*q)
    pulse=kick**4*(.42+.52*load)
    if name.startswith('BOTH'):pulse=0.
    out['bass']=trunk@transform(X*pulse)
    out['tag_cone']=out['bass']@transform([12.1,0.,10.])
    for sign,key in [(-1,'saw'),(1,'scope')]:
        pod=trunk@transform([-.55,18.74*sign,16.28],rz(sign*(14+3.5*sin(q)+5.*load))@ry(-2.+3.*sign*sin(q+.4)))
        out['pod_'+key]=pod
        out['cone_'+key]=pod@transform(X*pulse*.76)
        # Bicep and shoulder pin remain joined even at the top of the swing.
        lift=(11+7.*sign*sin(q))+(16*arm+9.*load+4*chop if sign<0 else 13.*rev*wind-7*chop)
        hinge=pod@transform([0.,0.,-3.2],ry(-lift)@rx(sign*22))
        out['link_'+key]=hinge
        wrist=point(hinge,-ARM_LENGTH*Z)
        if sign<0:
            ang=-7+3.6*sin(2*q)-16.*load*rev+chop*21-arm*24+load*1.85*sin(9*q)+aim*16
            blade=transform(wrist,r@rz(-8+3.*sin(q)-chop*6+arm*4)@ry(ang)@rx(-3.+4*sin(q)+9*chop))
            out.update(tag_tip=blade@transform([RAIL+9.5,0,0]),tag_motor=blade,drive=blade)
        else:
            palm=transform(wrist,r@rz(9+6*sin(q)-6*load)@ry(-16+8*sin(q)-19*wind*rev))
            out['palm']=palm
            out['tag_scope']=palm@transform([11.,0.,0.])
            out['tag_weapon']=palm@transform([12.,0.,-4.2],ry(19+aim*31))
    # One or two complete revolutions so every moving link returns to its
    # own start at the seam. Accelerate on the downstroke.
    loops=2 if rev or hunt or cut else 1
    if name.startswith('BOTH'):phase=0.
    elif name.startswith('TORSO_') and not turn:phase=t*.21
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

EXTRA=[(name,48,24,True) for name in ('CREEP','REV','FELL','RUSH')]
ROAM=['CREEP','REV','FELL','CREEP','RUSH','REV','FELL','CREEP']

def score():
    frames={'lower':[],'upper':[],'head':[{'canopy':transform(),'tag_spire':transform([-16.28,.35,43.09])}]}
    cfg=['// Kerf','footsteps mech','sex n','headoffset 0 0 0','fixedlegs','fixedtorso','']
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
            if part=='lower' and name in ROAM and name not in ('CREEP','RUSH'):
                clip[part]=clips['CREEP'][part]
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
