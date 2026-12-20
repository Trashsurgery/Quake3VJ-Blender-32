"""The six living straps that turn Eyebright's eye. X is forward, Z is up."""
from math import asin, atan2, cos, degrees, sin
import numpy as np
from geometry import rx,ry,rz,X,Y

COILS=(-154.,-104.,-41.,11.,67.,145.)
RING=[rx(a) for a in COILS]
SPOKES=np.array([(r@Y)[1:] for r in RING])
# The six insertion points are asymmetric. Compensate for their different
# moment arms when combining the pulls into an angular displacement.
LEVER=np.linalg.pinv(SPOKES)

# Time in 48ths of the action, then degrees right and up in torso space.
# A slight overreach and a held, corrected aim give each dart an ending.
SEARCH=((0,0,0),(2,0,0),(8,40,19),(10,37,17),(14,36,16),
        (19,-1,6),(21,0,7),(23,0,7),(28,-39,-15),(30,-36,-13),
        (34,-35,-12),(39,-22,20),(41,-21,18),(46,0,0),(48,0,0))
# The non-looping game gesture has 23 intervals. Let the longer traverse
# breathe over four of them to avoid a single sharp jump at 14 fps.
GESTURE=((0,0,0),(1,0,0),(8,39,19),(11,37,17),(12,36,16),
         (18,0,6),(21,0,7),(29,-38,-15),(31,-36,-13),
         (33,-35,-12),(39,-22,20),(41,-21,18),(47,0,0),(48,0,0))
IDLE=((0,0,0),(3,0,0),(9,-26,11),(12,-24,9),(16,-23,9),
      (22,1,0),(25,0,0),(32,28,-10),(35,26,-9),(38,25,-8),
      (45,0,0),(48,0,0))
HUNT=((0,0,0),(4,0,0),(10,25,-11),(13,23,-10),(18,22,-9),
      (23,3,-6),(26,2,-5),(32,-28,12),(35,-26,11),(40,-25,10),(47,0,0),(48,0,0))
RUSH=((0,0,0),(3,0,0),(8,-21,7),(12,-20,5),(17,3,-8),(22,2,-7),
      (28,23,8),(32,21,6),(38,0,-9),(41,0,-8),(47,0,0),(48,0,0))
BITE=((0,0,0),(2,0,0),(7,-15,6),(9,-14,5),(17,1,-17),
      (20,0,-16),(26,0,-14),(30,0,-23),(34,1,-12),(37,0,-15),
      (40,0,-13),(46,0,0),(48,0,0))

def target(path,t):
    k=48.*t
    for (a,y,z),(b,u,v) in zip(path,path[1:]):
        if k<b:
            w=max(0.,(k-a)/(b-a))
            w=w*w*(3.-2*w)
            return np.array([y+w*(u-y),z+w*(v-z)])
    return np.zeros(2)

def drive(out,flower,name,t,q,look,spread,snap,drift,attack,death):
    path={'GAZE':SEARCH,'TORSO_GESTURE':GESTURE,'TORSO_STAND':IDLE,
          'TORSO_STAND2':IDLE,'CREEP':HUNT,'SCURRY':RUSH}.get(name,BITE if attack else None)
    def tension(at):
        if path is None:return np.zeros(6)
        yaw,up=target(path,at)
        # Compensate for neck flexion during a hold. The attachments are in
        # flower space. The target is stationary as the flower catches up.
        ray=flower[:3,:3].T@(rz(yaw)@ry(1.6-up)@X)
        return SPOKES@np.array([degrees(atan2(ray[1],ray[0])),degrees(asin(ray[2]))+1.6])
    pull=tension(t)
    # The belly bunches first. Drag is transmitted along the ridge to the
    # hook before the globe settles. Ease out anticipation at clip joins.
    preload=tension(min(1.,t+1.45/48.))-pull
    edge=min(1.,t*48.,(1.-t)*48.)
    preload*=edge
    # Different lengths of tissue unload at slightly different rates.
    release=(pull-tension(max(0.,t-1.25/48.)))*edge
    pull=pull-release*np.array([.043,.075,.032,.048,.082,.037])
    yaw,up=LEVER@pull
    eye=rz(yaw)@ry(-up)
    def joint(offset,r,delta=None):
        mat=flower.copy()
        mat[:3,:3]=flower[:3,:3]@r
        if delta is not None:mat[:3,3]+=flower[:3,:3]@delta
        out[offset]=mat
    for j,r in enumerate(RING):
        key=str(j)
        load=pull[j]+preload[j]*(.94+.06*cos(1.7*j))
        across=-SPOKES[j,1]*yaw+SPOKES[j,0]*up
        # Along a pulling spoke the muscle lifts off the equator and
        # retreats. Across from it the strap lies flat and pays out.
        effort=max(0.,load/34.)
        # The stock client layers view angles onto tag_head alone.
        # Ease the four lateral hooks out along the rim to give that
        # independent turn space. The full VJ actions can grip closer.
        fan=4.45*look+2.35*spread-1.3*snap+sin(q)*cos(2.36*j+q)
        grip=fan-.104*pull[j]+.13*preload[j]
        room=0.
        turn=0.
        if name.startswith('TORSO_'):
            # Stock never needs space for a dilated pupil. Keep the
            # hooks at the iris rim, even on the lengthening side.
            room=max(0.,(12.,1.7,7.7,11.6,1.7,9.9)[j]-.84*grip)
            turn=(10.5,0.,-6.6,8.6,0.,-6.3)[j]
        swell=1.12*effort+.48*abs(preload[j])/16.+.22*max(0.,-release[j])/16.
        flutter=1.82*sin(2*q)*cos(j)+1.26*sin(q)
        shoulder=rz(.285*load+flutter+.25*room)@ry(-.09*across)
        joint('curl'+key,r@shoulder@r.T,r@[0.,swell,.24*effort*(-1.)**j])
        elbow=rz(.55*pull[j]+.29*preload[j]+.5*flutter+.61*room)@ry(-.41*across)
        joint('bend'+key,r@elbow@r.T,r@[.04*swell,.45*swell,0.])
        # Corneal hooks travel around the globe, opening just enough for
        # the iris. The small torsion at the end trails the loaded side.
        roll=(-1.)**j*(3.7*effort+.15*preload[j]-.13*release[j])
        grip+=room
        roll+=turn
        tip=eye@r@rx(roll)@rz(grip)@r.T
        joint('whorl'+key,tip)
    # Keep the established, slack death pose and drop the gaze with it.
    if name.startswith('BOTH'):
        eye=rz(6.*death)@ry(8.*death)
    joint('tag_head',eye@ry(1.6)@rx(3.7*drift))
