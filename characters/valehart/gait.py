"""Four-bar walk with sliding pistons and independent cloven toes."""
from parts import *
from pelage import leg

def legs():
    # Separate cut-offs, bearing sizes and stops on all four salvaged legs.
    for i,(u,v,w,h,x) in enumerate([(6.41,-1.82,4.59,-9.19,3.61),
             (6.33,-2.65,6.19,-10.54,7.71),(-8.64,-5.06,-11.27,-14.08,-10.08),
             (-10.03,-5.16,-10.09,-14.17,-8.68)]):
        s=(-1,1)[i%2]
        y=4.67*s
        yield i,1 if i<2 else -1,s,np.array([u,y,v]),np.array([w,y,h]),np.array([x,y,-21.95])

def turbine(g,a,f,s):
    # Keep the bearing on the shaft joint, concentric with the moving thigh.
    R=rx(-90*s)
    r=3.48 if f>0 else 2.88
    p=a+s*Y*(3.65 if f>0 else 3.92)
    def polar(t,d,h):
        return p+R@[d*cos(t),-s*d*sin(t),h]
    g.drum(p-R@Z*1.53,r*.81,2.57,IRON,R,22)
    g.spin(p,[(-1.04,r*.92),(-.81,r),(-.04,r),(.11,r*.94)],COAL,R,34)
    g.spin(p,[(-.59,r),(-.29,r*1.005),(.21,r),(.32,r*.966),(.32,r*.897),
              (.26,r*.875),(.08,r*.875)],STEEL,R,38,False)
    g.trim(p+R@Z*.207,r*.891,.115,.143,BEARING,R,35)
    # Deep, closely spaced cooling vanes. The leading edges catch narrow highlights.
    if g.level<2:
        count=(34,26)[g.level]
        for j in range(count):
            angle=2*pi*j/count
            ribs=[]
            for d,shift in [(.457,.039),(.87,0)]:
                for t,h in [(-.049,.105),(-.023,.259),(.028,.266),(.047,.105)]:
                    b=angle+t+shift
                    ribs.append(p+R@[r*d*cos(b),r*d*sin(b),h])
            g.emit(ribs,[(k,k+4,k+5) for k in range(3)]+[(k,k+5,k+1) for k in range(3)],
                   texture(BEARING,[(i*.22+.13,.14+.71*z) for z in range(2) for i in range(4)]))
    else:
        g.drum(p+R@Z*.14,r*.876,.152,ENCODER,R,36)
    g.spin(p,[(.12,r*.514),(.31,r*.493),(.41,r*.442)],IRON,R,25)
    g.trim(p+R@Z*.421,r*.459,.102,.09,BEARING,R,22)
    g.spin(p,[(.355,r*.32),(.52,r*.314),(.61,r*.273)],BRASS,R,14)
    g.drum(p+R@Z*.614,r*.165,.128,DARK,R,14)
    bolt(g,p+R@Z*.706,R@rz(17*f),r*.141,DETAIL,False)
    # Three mismatched locking screws, with one shoe folded over the rim.
    # They ride the shaft, including when the thigh swings above the knee.
    for j,t in enumerate((.37,2.42,4.8)):
        ang=t+.114*s+.177*f
        q=polar(ang,r*.945,.344)
        stud_screw(g,q,R,.164 if f>0 else .148,57*j+19*s,IRON if j!=1 else BRASS,False)
        if j==1:
            g.box(polar(ang,r*.944,.271),(.673,.59,.216),BEARING,R@rz(-ang*s*180/pi),.16)
    # Strain-relieved blue wire loops around the bottom flange.
    pts=[polar(ang,r+delta,h) for ang,delta,h in
         [(.58,-.12,-.39),(.34,.18,-.26),(-.24,.32,-.23),(-.83,.39,-.26),
          (-1.39,.46,-.31),(-2,.33,-.39),(-2.53,.24,-.48),(-2.89,-.21,-.59)]]
    wire(g,pts,.183,BLUE,3,8)
    for a,b in [(pts[0],pts[1]),(pts[-1],pts[-2])]:
        g.strut(a,a+.39*(b-a),.277,RUBBER,8)
        g.strut(a+.28*(b-a),a+.42*(b-a),.236,BRASS,8)
    if g.level<2:
        T=R@rz(47*s)
        g.box(p+T@[r+.17,0,-.28],(.82,.273,.55),BEARING,T,.28)

def splint(g,a,k,s):
    axis=facing(a-k)
    h=np.linalg.norm(a-k)
    c=k+Y*s*1.52
    g.hull(c,[(-.19,.67,.29),(.78,.9,.31),(h*.44,1.09,.34,-.15,s*.31),
              (h*.76,1.26,.31,-.23,s*.87),(h,.99,.24,0,s*1.32)],PAINT,.35,axis)
    g.strut(c+axis@[-.6,s*.33,.45],c+axis@[-.87,s*1.41,h*.75],.17,BRASS)
    for j,h0 in enumerate((h*.29,h*.623)):
        seat=c+axis@[.39,s*(.34+h0/h),h0]
        stud_screw(g,seat,axis@rx(-90*s),.226,19+39*j,BEARING,j==0)
    bolt(g,c+axis@[0,s*.36,.58],axis@rx(-s*90)@rz(37),.311,DETAIL,False)

def fore(g,s,a,k):
    side=rx(-90*s)
    axis=facing(a-k)
    if s>0:return
    # Salvaged connector. The tongue is narrower than the drilled shoulders.
    axis=axis@ry(-10)
    R=axis@side
    p=k-1.91*Y
    g.hull(p,[(-.86,1.43,.47),(.52,1.62,.47),(.64,1.85,.47,-.18),
              (4.95,1.64,.47,-.24),(5.84,1.43,.47,-.09)],BONE,.29,axis)
    g.plate(p+R@[0,2.1,.49],2.97,5.41,TRACE,R)
    for x,y,r in [(-1.45,1.71,.245),(-.06,1.89,.247),(1.09,1.12,.327)]:
        hole(g,p+R@[x,y,.59],R,r)
    for j,x in enumerate((1.13,-.96)):
        stud_screw(g,p+R@[x,3.86+j*.56,.555],R,.228,47*j,DETAIL,j==1)
    # Gold spring comb and the bottom lip of the socket.
    g.box(p+R@[0,-.13,.61],(3.02,1.21,.48),BEARING,axis)
    g.box(p+R@[0,-.58,1.26],(3.07,.29,.19),DETAIL,axis)
    for j in range(11):
        x=(j-5)*.251
        g.strut(p+R@[x,-.31,1.36],p+R@[x,.25,1.15],.079,CRIMP,6)


def hind(g,s,a,k):
    if s>0:return
    axis=facing(a-k)
    R=axis@rx(90)
    h=np.linalg.norm(a-k)
    def p(x,z,d):return k+R@[x,z,d]
    # This plate is bent over the right thigh. Its lower end carries
    # the controller, with both leads tied down clear of the hinge.
    g.hull(k,[(.08,.79,.21,.1,-1.26),(.56,1.27,.21,.21,-1.32),
           (2.46,1.42,.23,.4,-1.50),(4.38,1.28,.26,.52,-1.89),
           (7.03,1.47,.31,.46,-2.39),(h-.71,1.44,.29,.1,-2.64),
           (h+.21,1.13,.27,.08,-2.62)],IRON,.39,axis)
    g.hull(k,[(1.49,.67,.15,.47,-1.64),(1.92,.94,.15,.45,-1.7),
           (4.61,1.02,.17,.63,-2.25),(h-1.,1.05,.17,.31,-3.01),
           (h-.23,.88,.18,.14,-3.07)],PAINT,.44,axis)
    g.drum(p(.17,h-.47,2.94),1.13,.71,STEEL,R,22)
    g.trim(p(.17,h-.47,3.42),.86,.19,.23,BEARING,R,17)
    bolt(g,p(.17,h-.47,3.43),R@rz(33),.52)
    # A single PCB parallel to the bolted saddle. Four stand-offs hold it
    # off the knee and a row of tinned legs connects the chip to the traces.
    c=p(.01,.79,1.85)
    g.box(c-R@Z*.32,(2.93,2.35,.49),RUBBER,R,.51)
    g.box(c,(2.72,2.18,.29),BOARD,R,.54)
    g.plate(c+R@Z*.162,2.46,1.94,JADE,R)
    g.box(c+R@[0,-.12,.31],(1.16,.94,.32),COAL,R,.39)
    g.plate(c+R@[0,-.12,.489],1.01,.78,IRON,R)
    g.drum(c+R@[-.36,.103,.513],.091,.071,CRIMP,R,7)
    for x in (-1,1):
        for z in (-1,1):
            pos=c+R@[x*1.02,z*.71,.165]
            g.drum(pos,.205,.135,BRASS,R,11)
            bolt(g,pos+R@Z*.1,R@rz(17*x),.145,DETAIL,False)
        for j in range(4):
            if g.level<2:g.box(c+R@[.652*x,-.46+j*.229,.26],(.28,.121,.135),DETAIL,R)
    # Crimped plug and strain relief. The service loop returns into
    # the socket at the hip, so both ends travel with the upper leg.
    g.box(p(.0,1.71,2.14),(1.22,.57,.52),BONE,R,.45)
    g.box(p(-.86,h-2.18,3.01),(1.24,1.2,.81),BOARD,R,.42)
    for j,tone in enumerate((BLUE,RED)):
        off=(j-.5)*.349
        start=p(off,1.95,2.15)
        end=p(-.87+off,h-2.18,3.58)
        g.drum(start,.158,.63,BRASS,axis,9)
        g.drum(end,.187,.51,CRIMP,R,10)
        wire(g,[start,p(off,2.49,2.28),p(-.54+off,3.25,2.43),
                p(-.66+off,4.47,2.71),p(-.61+off,5.79,2.96),
                p(-.53+off,h-3.06,3.32),p(-.68+off,h-2.56,3.84),end],.122,tone,4,8)
    g.box(p(-.61,4.47,2.33),(1.11,.36,.76),DARK,R,.33)
    g.box(p(-.61,4.47,2.87),(1.17,.28,.24),STEEL,R,.27)
    for x in (-1.1,-.12):
        g.box(p(x,4.47,2.68),(.18,.28,.52),STEEL,R)

def limb(g,i,f,s,a,k,b):
    g.bone=f'lower_shaft{i}'
    leg(g,f,s,a,k,i)
    turbine(g,a,f,s)
    if s>0:splint(g,a,k,s)
    collar=facing(a-k)
    g.spin(k,[(-.86,1.09),(-.62,1.33),(-.12,1.46),(.33,1.48)],RUBBER,collar,19)
    g.drum(k+collar@Z*.25,1.49,.22,BEARING,collar,18)
    (fore if f>0 else hind)(g,s,a,k)
    side=rx(-90*s)
    g.drum(k,.97,2.69,IRON,side,15)
    if s>0:
        g.drum(k+Y*1.4,.78,.32,BEARING,side,15)
        bolt(g,k+Y*1.58,side@rz(27),.43)
    g.drum(k-Y*s*1.38,.79,.37,BEARING,side,11)
    bolt(g,k-Y*s*1.63,side@rx(180),.41)
    # A piston inside a corrugated rubber sleeve allows each foot to
    # stay planted while the uneven mounting points rock on the chassis.
    axis=facing(k-b)
    length=(7.79,6.72,6.31,6.3)[i]
    g.bone=f'lower_slide{i}'
    g.drum(k-axis@Z*3.41,.84 if s>0 else .99,7.06,DARK,axis,12)
    g.bone=f'lower_strut{i}'
    g.drum(b+axis@Z*(length/2),1.13,length,COAL,axis,12)
    rings=[(.185,1.05),(.423,1.23)]
    count=[10,9,6][g.level]
    for j in range(count):
        pitch=(length-.95)/count
        h=.59+j*pitch
        r=1.39+.056*cos(j*1.06)
        rings.extend([(h,r-.031),(h+.41*pitch,r),(h+.72*pitch,r-.29)])
    rings.extend([(length-.27,1.32),(length,1.22)])
    g.spin(b,rings,RUBBER,axis,16)
    g.trim(b+axis@Z*(length-.22),1.36,.38,.32,COAL,axis,15)
    if i==3:
        # The fine loop hanging down under the far hock.
        wire(g,[b+axis@p for p in [(-.46,-1.01,4.1),(-1.66,-.84,4.19),
                     (-2.14,-.98,5.36),(-1.67,-1.03,6.31),(-.71,-.76,6.3)]],.087,COPPER,4,6)
    # Crushed stainless hose clamps keep the sleeve from walking up the piston.
    g.trim(b+axis@Z*(length-.27),1.438,.18,.38,BEARING,axis,15)
    g.box(b+axis@[.42,1.239*s,length-.47],(.78,.46,.483),IRON,axis,.11)
    bolt(g,b+axis@[.43,1.48*s,length-.48],axis@rx(-s*90)@rz(23*i),.188,DETAIL,False)
    g.bone=f'lower_hoof{i}'
    g.drum(b,1.03,2.21,COAL,side,17)
    g.drum(b+s*1.11*Y,.56,.19,DARK,side,12)
    for j in (-1,1):
        toe=b+Y*j*.61
        g.hull(toe,[(-2.05,1.61,.53,.8),(-1.78,1.91,.57,.96),(-1.52,2.01,.57,1.)],RUBBER,.61)
        g.hull(toe,[(-1.53,1.99,.58,1.),(-1.11,1.84,.57,1.),(-.82,1.57,.54,.75),
                    (-.44,1.01,.47,.33),(.12,.79,.42,.11)],DARK,.66)
        if not g.level:
            g.lump(toe+[2.29,0,-1.05],(.44,.37,.24),IRON,8,5,.167,ry(23))

# Align the stance boundaries with the 24 keys in the performance.
FOOT_PHASE=(7/24,19/24,13/24,1/24)
STANCE=14/24

def step(i,f,s,a,k,b,t,gait,carry,travel):
    v=(t+FOOT_PHASE[i])%1
    stance=STANCE
    u=max(0,(v-stance)/(1-stance))
    sweep=u*u*(3-2*u)
    arc=sin(pi*u)**2
    stride=travel*(stance*.5-v+sweep)
    # Lift the leading corner before rolling the split toe. The heel and
    # both toe tips are level again at touchdown, with zero vertical speed.
    rise=arc*(5.36 if f==1 else 3.62)+.49*sin(2*pi*u)**2
    hip=carry[0]@a+carry[1]
    hoof=b+gait*(X*stride+Z*rise)
    pitch=-(3.03*stride+(35.7 if f==1 else -14.8)*arc)*gait
    R=ry(pitch)
    knee=hip+R@(k-a)
    axis=facing(knee-hoof)@facing(k-b).T
    length=np.linalg.norm(knee-hoof)
    if length>(7.79,6.72,6.73,6.3)[i]+6.94:raise ValueError(('open piston',i,t,length))
    tilt=gait*((84 if f==1 else 51)*arc-8*sin(2*pi*u)*arc)
    return {f'lower_shaft{i}':xf(a,R,hip-a),
            f'lower_slide{i}':xf(k,axis,knee-k),
            f'lower_strut{i}':xf(b,axis,hoof-b),
            f'lower_hoof{i}':xf(b,ry(tilt),hoof-b)}
