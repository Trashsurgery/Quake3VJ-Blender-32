"""Authored lines of sight. Positive yaw is +Y and positive elevation is up."""
import numpy as np
from geometry import rx,ry,rz,xf,unit

PIVOT=np.array([6.1,-.35,13.2])
EYES=['head_eye_low','head_eye_high']
# Index zero is reserved for the native player. The VJ 'lids' channel
# interpolates one scalar index into a continuous left-to-right eye sweep.
STEP=3
CENTER=11
SWEEP=[0]+list(range(-30,31,STEP))

# Time in authored keys, yaw, elevation. Hold the target between darts.
# Keep the attacking view on the target, with a smaller look during travel.
TRACKS={
    'LOOK':(48,[(0,0,0),(2,0,0),(5,-38,-9),(10,-37,-9),(13,-32,10),
                (16,-32,10),(21,36,5),(27,35,4),(30,29,-8),(33,27,-9),
                (36,5,-34),(40,4,-34),(44,0,0),(48,0,0)]),
    'TORSO_STAND':(12,[(0,0,0),(1,0,0),(3,-24,-9),(5,-24,-8),(8,19,4),(9,18,4),(11,0,0),(12,0,0)]),
    'TORSO_STAND2':(14,[(0,0,0),(1,0,0),(3,29,3),(5,29,3),(8,-24,-16),(10,-23,-17),(13,0,0),(14,0,0)]),
    'TORSO_GESTURE':(15,[(0,0,0),(3,29,-5),(6,29,-4),(10,-27,7),(12,-27,7),(15,0,0)]),
    'STRIDE':(24,[(0,0,0),(1,0,0),(4,24,-10),(7,24,-9),(11,-17,-18),
                  (14,-18,-18),(18,-14,-3),(20,-14,-3),(23,0,0),(24,0,0)]),
    'SIGNATURE':(24,[(0,0,0),(1,0,0),(4,-23,-12),(7,-23,-11),(11,2,3),
                     (14,2,3),(17,22,-7),(19,21,-7),(23,0,0),(24,0,0)])}


def target(name,t):
    n,poses=TRACKS[name]
    time=np.clip(t,0.,1.)*n
    for (a,y,p),(b,u,v) in zip(poses,poses[1:]):
        if time<=b:
            f=(time-a)/(b-a)
            f=f*f*(3-2*f)
            return np.array([y+f*(u-y),p+f*(v-p)])
    return np.zeros(2)


def aim(name,t):
    if name not in TRACKS:return xf(),0.,CENTER
    n=TRACKS[name][0]
    yaw,elev=target(name,t)
    # Eyes arrive first. A weighted delay lets the heavy cheek catch up
    # while the pupils counter-rotate to stay on the point of interest.
    lag=1.65 if n>=24 else .86
    past=target(name,t-lag/n)
    older=target(name,t-2*lag/n)
    follow=.18*np.array([yaw,elev])+.59*past+.23*older
    # Return to neutral at joins, even on short game clips.
    end=min(1.,(1-t)*n/lag)
    turn,tilt=follow*(end*end*(3-2*end))*[.48,.21]
    turn=float(np.clip(turn,-18.,18.))
    tilt=float(np.clip(tilt,-6.2,5.))
    skull=xf(PIVOT,rz(turn)@ry(-tilt)@rx(-.095*turn))
    horizontal=int(np.clip(round((yaw-turn)/STEP),-10,10))
    return skull,elev-tilt,CENTER+horizontal


def eye_basis(centres):
    # Make the native pitch axis pass through BOTH off-centre globes.
    # Looking up or down rotates the eyeballs without lifting them out.
    y=unit(centres[1]-centres[0])
    x=unit(np.cross(y,[0.,0.,1.]))
    # A forward tilt lets both eyes follow the curve of the brow in
    # native yaw. The isolated head mesh carries the inverse transform.
    return np.column_stack((x,y,np.cross(x,y)))@ry(12.)


def swivel(i,angle):
    # Reduce the sculpture's outward squint slightly when focusing.
    focus=min(1.,abs(angle)/21.)
    return rz(angle+(3.9 if i==0 else -4.8)*focus)@ry((-1.15 if i==0 else 1.3)*focus)
