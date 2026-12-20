from form import *
from identity import DUKE
from equipment import harness
SCALE=1 if DUKE else .87
def chest(g):
    g.bone='spine'
    # Neck meets both the jaw and the trapezius at the rotating head tag.
    # Carry the sternomastoid ridges within the neck surface so that the
    # ends disappear naturally into the clavicle as the head turns.
    def tendons(b,z,a):
        h=np.clip((z-16.65)/5.3,0,1)
        k=np.exp(-((abs(a)-(.20+1.14*h))/.30)**2)*sin(pi*h)
        b[:,:2]+=.237*k[:,None]*np.c_[np.cos(a),np.sin(a)]
        return b
    # The nape stays tucked behind Shellshock's raised collar.
    section(g,[(15.24,3.92,6.84,.19),(16.65,3.87,6.5,.27),(17.59,3.66,5.2),(18.84,2.78,3.42),
               (20.24,2.6,2.86,.46),(21.94,2.47,2.6,.66),(22.58,2.09,2.4,.69)],SKIN,24,.88,detail=tendons)
    # Only the left pectoral still wears fabric. The other is laid
    # bare from clavicle to sternum at its original depth.
    for s in (-1,1):
        ball(g,(3.38,3.74*s,13.54),(1.98,4.64,3.19),
             CLOTH if s>0 else STRIATION,rx(6*s),18,10)
        cord(g,[(4.76,0,14.66),(4.88,1.58*s,14.98),(4.99,2.98*s,15.71),
                (4.23,3.96*s,16.73),(2.77,4.86*s,17.72)],
             [.284,.291,.319,.404,.432],SEAM if s>0 else FASCIA,9)
    section(g,[(14.63,.23,.35,4.61),(14.89,.58,1.65,4.29),(15.59,1.14,2.92,3.84),
                  (16.12,1.34,3.65,3.38),(16.97,1.91,4.53,2.29),(17.69,1.71,4.06,1.88),
                  (18.34,1.36,3.27,1.45),(18.68,1.22,2.74,1.19)],SKIN,24,.56)
    cord(g,[(-1.7,-4.41,17.6),(-3.3,-2.37,17.32),(-3.78,0.,17.17),(-3.3,2.37,17.32),(-1.7,4.41,17.6)],
         [.47,.58,.58,.58,.47],SEAM,10,3)
    harness(g)

def limbs(g,s,side):
    w=SCALE
    g.bone=side+'arm'
    tile=MUSCLE if s<0 else SKIN
    def muscles(b,z,a):
        flex=np.exp(-((z+5.7)/2.16)**2)
        b[:,0]+=(.44*np.maximum(0,np.cos(a))**3-.33*np.maximum(0,-np.cos(a))**2)*flex
        return b*[w,w,1]
    section(g,[(-10.88,1.39,1.54),(-9.67,2.09,2.16),(-8.54,2.27,2.23),(-7.62,2.76,2.61),
               (-6.07,3.09,2.81),(-4.74,3.16,2.93),(-3.12,2.96,2.95),(-1.24,3.54,3.44),
               (.12,3.58,3.49),(1.73,3.21,3.03),(2.88,2.29,2.36),(3.51,1.09,1.36)],tile,24,.92,
               detail=muscles)
    if s>0 and not DUKE:
        section(g,[(-3.66,2.73,2.67),(-2.83,2.78,2.79)],SEAM,20)
