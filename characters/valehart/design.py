"""Valehart. A salvaged tape transport on a four-beat walking chassis."""
from geometry import *
from deck import body, board, COGS, TILT, READOUT, NUMBERS
from crown import head, fitted, FACE_SCALE
from gait import legs, limb, step
from loom import ports,connections,bend_cords

TITLE='Feedback bow'
BIO=("Valehart sees through a single salvaged camera wired into his right eye socket. "
     "His left eye is clouded over. The brass hubs turn with his stride, and twin valves "
     "burn above a pair of counterrotating gears.")
COLOR=(195,193,182)
ANGLE=-84
ELEVATION=3
HERO=0.
NECK=(11.8,0,.1)
# Stock Quake adds view pitch and yaw to the skull after interpolating
# tag_head. Keep this separate from the bow hinge at the base of the neck.
# Keep the same origin within the 1/64-unit MD3 grid when relocating the
# tag. Otherwise rounding the fine socket wiring can merge adjacent rings.
AIM=tuple(np.asarray(NECK)+np.array([308,0,649])/64.)
FOCUS=tuple(fitted((20.1,0,10.35))-AIM)
ICON_SPAN=41
DETAIL_SPAN=16
WEAPON=(11,-8.,3.9)
TRAVEL=20

def sculpt(g):
    body(g)
    head(g)
    ports(g)
    connections(g)
    for row in legs():
        limb(g,*row)

def root(t,gait):
    q=2*pi*t
    return xf(R=ry((.28+.67*gait)*sin(2*q))@rx(-1.31*gait*sin(q)),
              shift=Z*(.12+.27*gait)*sin(2*q)+Y*.39*gait*sin(q))

def pose(t,gait,act,local=False):
    q=t*2*pi
    carry=root(t,gait)
    st=xf() if local else carry
    thrust=act*(.78+.42*sin(q))
    turn=xf(NECK,rz(3.1*sin(q)-6*act)@ry(-2.1*sin(2*q)+26*thrust))
    out={'upper':st,'head':mul(st,turn),
         'upper_cord':mul(st,xf(board(-14.62,0,-2.7),ry(4.1*sin(2*q)+4*act)))}
    out['lower_chest']=carry
    out['upper_nape']=out['head']
    out.update(bend_cords(turn,st))
    # Both wheels share one pitch circle and turn in opposition.
    for k in range(4):
        rise=.05+.093*cos(2*q-k*pi/2)
        out['upper_heater'+str(k)]=mul(st,xf(shift=TILT@rz(90*k)@Y*rise))
    digit=int(READOUT[int((t%1)*len(READOUT))][-1])
    for seg in 'abcdefg':
        out['upper_digit_'+seg]=mul(st,xf(shift=Y*(0 if seg in NUMBERS[digit] else .203)))
    for j,(x,z) in enumerate(COGS):
        out['upper_pinion'+str(j)]=mul(st,xf(board(x,0,z),TILT@ry((-1)**j*(t*360+act*62))@TILT.T))
    for row in legs():
        out.update(step(*row,t,gait,carry,TRAVEL))
    return out
