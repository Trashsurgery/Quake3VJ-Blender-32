"""Analytical two-link leg solves and a continuous four-beat crawl."""
from math import pi,cos,sin
import numpy as np
from geometry import I,X,Y,Z,unit,rx,ry,rz
from face import SIDES

# One weighted displacement in each local direction lets the skin follow
# the jaw, including lateral expansion. A vertex uses only one side guide.
SAC_GUIDES={'gular':X,'floor_sac':-Z,'sac_left':Y,'sac_right':-Y}
MANTLE_BONES=['tag_torso','neck',*SAC_GUIDES]
SAC_SPAN=36.
TIP=np.array([24.78,0.,4.02])
CALL_TIP=np.array([36.94,0.,-.42])
def sac_weights(rest,full):
    delta=(full-rest)/SAC_SPAN
    weights=np.maximum(0.,delta@np.stack(list(SAC_GUIDES.values())).T)
    return np.c_[np.zeros(len(rest)),1.-weights.sum(axis=1),weights]

STRIDE=26.
LEGS=[(front,s,('arm' if front else 'leg')+side) for front in (True,False) for s,side in SIDES]
PARENTS={b:a for _,_,key in LEGS for a,b in [('back',key),(key,key+'bend'),(key+'bend',key+'foot')]}
FRONT=(16.7,19.6)
REAR=(22.1,22.6)
FLOOR=-24.

# The two guides follow the long and short sides of one curved joint.
# Rotations at each station are identical, so blending them translates
# a section of skin without shrinking the cross section on a tight bend.
SECTIONS=8
def flex_bones(key):
    return [key,key+'shaft']+[key+f'arc{i}{edge}' for i in range(SECTIONS+1) for edge in ('o','i')]

JOINTS=['back']
for _,_,key in LEGS:
    guides=flex_bones(key)
    JOINTS.extend([key,key+'bend',key+'foot']+guides[1:])
    PARENTS[key+'shaft']=key+'bend'
    PARENTS.update({name:key for name in guides[2:]})

def hinge(front,s):
    return (-s if front else s), (93. if front else 105.), ((.87,3.87) if front else (.97,5.15))

def arc_offset(angle,fraction,sign):
    a=angle*pi/180
    return np.array([sin(a*fraction)-np.tan(.5*a),sign*(1.-cos(a*fraction)),0.])

def flex_pose(out,front,s,key):
    sign,rest,radii=hinge(front,s)
    a=(FRONT if front else REAR)[0]
    prox=out[key][:3,:3]
    dist=out[key+'bend']
    pivot=dist[:3,3]
    rel=prox.T@dist[:3,0]
    theta=np.degrees(np.arctan2(sign*rel[1],rel[0]))
    anchor=a*X
    def guide(t):
        rotation=prox@rz(sign*(theta-rest)*t)
        delta=prox@arc_offset(theta,t,sign)-rotation@arc_offset(rest,t,sign)
        return rotation,pivot-rotation@anchor,delta
    rotation,origin,_=guide(1.)
    out[key+'shaft']=transform(origin,rotation)
    for j in range(SECTIONS+1):
        rotation,origin,delta=guide(j/SECTIONS)
        for edge,radius in zip(('o','i'),radii):
            out[key+f'arc{j}{edge}']=transform(origin+radius*delta,rotation)

def transform(p=(0.,0.,0.),r=I):
    a=np.eye(4)
    a[:3,:3]=r
    a[:3,3]=p
    return a

def around(p,delta,r):
    return transform(np.asarray(p)+delta-r@p,r)

def smooth(a,b,x):
    r=min(1.,max(0.,(x-a)/(b-a)))
    return r*r*(3-2*r)

def toe(front,s,p):
    p=(p+(.5 if s<0 else 0)+(0 if front else .59))%1
    contact=.625
    u=max(0.,(p-contact)/(1-contact))
    distance=STRIDE*(contact*.5-p+u-sin(2*pi*u)/(2*pi))
    lift=sin(pi*u)**2
    return distance,lift,9.5*sin(2*pi*u)*lift

def basis(x,up):
    x=unit(x)
    y=unit(np.cross(up,x))
    return np.column_stack((x,y,np.cross(x,y)))

def solve(root,tip,pole,lengths):
    a,b=lengths
    d=tip-root
    axis=unit(d)
    L=np.linalg.norm(d)
    if not abs(a-b)<L<a+b:
        raise ValueError(('leg reach',root,tip,L))
    along=(a*a-b*b+L*L)*.5/L
    radius=(a*a-along*along)**.5
    mid=root+axis*along+unit(pole-axis*np.dot(axis,pole))*radius
    return mid

def launch(t):
    # The exposed trajectory is ballistic. Flexion absorbs takeoff and touchdown.
    u=max(0.,min(1.,(t-.18)/.61))
    return 4*u*(1-u),u

def posture(name,t):
    hop=name=='HOP'
    up=name in ('LEGS_JUMP','LEGS_JUMPB')
    down=name in ('LEGS_LAND','LEGS_LANDB')
    reverse=-1 if name in ('LEGS_BACK','LEGS_JUMPB','LEGS_LANDB') else 1
    swim=name=='LEGS_SWIM'
    dead=name.startswith('BOTH')
    collapse=(1 if 'DEAD' in name else smooth(0,1,t)) if dead else 0.
    low=name in ('LEGS_IDLECR','LEGS_WALKCR')
    speed={'LEGS_RUN':1.16,'LEGS_TURN':.52,'LEGS_IDLE':.36,'LEGS_IDLECR':.32,
           'LEGS_WALKCR':.82,'LEGS_SWIM':.91}.get(name,1.)
    phase=0. if hop or up or down or dead else t
    q=phase*2*pi
    arc,u=launch(t if hop else .18+.61*t if up else .79+.21*t if down else 0.)
    lift=arc*22.6 if hop else 0.
    gather=(sin(pi*t/.18)**2 if t<.18 else sin(pi*(t-.79)/.21)**2 if t>.79 else 0.) if hop else 0.
    if down:gather=sin(pi*t)**2
    shift=speed*(1.-collapse)*(1.-arc)
    rocking=sin(2*q+.26)*shift
    dip=gather*2.42+1.03*low+1.63*collapse
    nose=-13.2*arc*cos(pi*u)+gather*3.84
    pose=transform([.5*rocking,1.24*shift*sin(q+.22),lift+.76*rocking-dip+.83],
                  rz(3.41*sin(q-.33)*shift)@ry(1.23*rocking+nose+4*collapse)@rx(2.53*shift*sin(q-.6)))
    out={'back':pose,'tag_torso':pose}
    for front,s,key in LEGS:
        dist,height,twist=toe(front,s,phase)
        dist*=shift*reverse*(-s if name=='LEGS_TURN' else 1)
        if front:
            origin=np.array([8.,s*14.8,-3.61])
            lengths=FRONT
            tip=np.array([19.43+dist,s*(25.53+3.7*height),-21.55+5.6*height])
            pole=np.array([-1.07,s*1.14,.29])
            angle=s*(7+8.44*height)
            if swim:
                tip+=np.array([-6+8*cos(q),s*3,5+1.61*sin(q)])
        else:
            origin=np.array([-22.,s*11.,-5.92])
            lengths=REAR
            tip=np.array([-32.74+dist,s*(25.66+3.12*height),-18.11+6.04*height])
            pole=np.array([1.,s*.65,.49])
            angle=s*(12+9.23*height)
            if swim:
                tip=np.array([-38+12*cos(q),s*(22+5.6*cos(q)),-13+2.1*sin(q)])
        # Arms extend for landing. Hind feet sweep backward in flight, then fold.
        if hop or up or down:
            f=smooth(0.,.41,u)*(1-smooth(.64,1.,u))
            if front:
                reach=np.array([31.+4.5*sin(pi*u),s*20.,-11.5-3.33*u])
                mix=smooth(.0,.39,u)*(1-smooth(.57,.98,u))
                tip=tip*(1-mix)+reach*mix
                twist=twist*(1-mix)+(-25.+52*u)*mix
                angle*=1-mix
            else:
                mix=smooth(0.,.31,u)*(1-smooth(.55,1.,u))
                reach=np.array([-61.1,s*16.,-14.+6*sin(pi*u)])
                tip=tip*(1-mix)+reach*mix
                angle=(1-mix)*angle+s*155*mix
                twist=-18*mix
                pole=np.array([1.,s*.65,.49+f*.66])
            tip+=Z*lift
        root=pose[:3,:3]@origin+pose[:3,3]
        mid=solve(root,tip,pole,lengths)
        # Keep the local transverse axis steady when the knee folds.
        for a,b,suffix in [(root,mid,''),(mid,tip,'bend')]:
            rot=basis(b-a,unit(np.cross(tip-root,pole))*s*(1 if front else -1))
            out[key+suffix]=transform(a,rot)
        out[key+'foot']=transform(tip,rz(angle)@ry(twist))
        flex_pose(out,front,s,key)
        if front:out['tag_pad_'+('left' if s>0 else 'right')]=out[key+'foot']@transform([9.,0,-1.27])
    return out
