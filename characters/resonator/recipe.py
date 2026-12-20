import numpy as np
from PIL import Image
import motion, editable, materials, sculpt
from geometry import rz,ry
from math import pi,sin,cos
def stagearm(name,t,s,pose):
    q=t*2*pi
    pod=pose['pod'+('left' if s==1 else 'right')][:3,3]
    if name=='TORSO_STAND2':
        goal=np.array([10.84,-10.55,3.28]) if s<0 else np.array([3.7,s*12.98,-4.12])
    if name=='PULSE':
        goal=np.array([7+4.8*cos(2*q),s*(14.25+3.7*cos(q)),2.5+8.62*s*sin(q)+4*cos(2*q)])
    if name=='SWEEP':
        goal=np.array([9.5+5.6*s*cos(q),s*(14.42+4.36*cos(q)),10.4+12.63*s*sin(q)])
    shoulder=pod+np.array([2.63,1.62*s,-7.60])
    f=motion.smooth((goal[2]-1)/9)
    goal[0]+=f*np.logaddexp(0,14-goal[0])
    goal[1]=s*(abs(goal[1])+f*1.3)
    goal[2]-=4.5*np.maximum(0,s*sin(q))**2 if name=='SWEEP' else 0
    d=goal-shoulder
    pole=np.array([d[2],s*2,-d[0]])
    upper,arm,hand=motion.ik(shoulder,goal,pole,9.4,9.56)
    return [upper,arm,motion.transform(hand,ry(0 if name=='TORSO_STAND2' else -16))]

def getpose(name,t):
    p=motion.torso(name,t)
    inv=np.linalg.inv(p['enclosure'])
    return {k:inv@m for k,m in p.items()}

# Evaluate procedural stage tracks at the actual exposure times, retaining original duration.
def stageTorso(action,t):
    pose=motion.torso(action,t)
    local=getpose(action,t)
    for s,label in motion.SIDES:
        transforms=stagearm(action,t,s,local)
        for b,m in zip(('bicep','bracer','hand'),transforms):
            pose[b+label]=pose['enclosure']@m
        pose['tag_hand_'+label]=motion.transform(pose['hand'+label][:3,3],pose['bracer'+label][:3,:3])
        if s<0:
            pose['tag_weapon'][:3,3]+=pose['handright'][:3,3]-(pose['enclosure']@local['handright'])[:3,3]
    return pose

def generate():
    model = sculpt.model(0)
    frames, clips, cfg = motion.score(model)
    for lower,upper,n in [('PULSE','PULSE',60),('SWEEP','SWEEP',120),('LEGS_IDLE','TORSO_STAND2',120)]:
        for part,fn,action in [('lower',motion.legs,lower),('upper',stageTorso,upper)]:
            key=action if action in ('PULSE','SWEEP') else action+'_STUDIO'
            clips[key]=dict(clips.get(key,clips[action]),count=n,fps=60)
            clips[key][part]=len(frames[part])
            frames[part].extend(fn(action,i/n) for i in range(n))
    return editable.glb(model,frames,clips,materials.atlas('default')), []
