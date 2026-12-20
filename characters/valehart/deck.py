"""Offset gear train, stamped transport, tube sockets and salvaged circuitry."""
from parts import *

FRAME=np.array([-2.,0.,4.8])
TILT=ry(-14.)
COGS=[(-5.98,1.06),(-2.08,1.06)]
PLATE=(1.18,.82,28.48,6.38)

def board(x,y,z):
    return FRAME+TILT@[x,y,z]

def wheel(g,c,R,r,teeth,tone):
    # Flat molded web with a bevelled toothed rim and a brass spindle.
    # Matched pitch and depth. Tooth zero faces the opposing valley at rest.
    a=(np.arange(teeth)[:,None]+[-.276,-.144,.144,.276]).flatten()*2*pi/teeth
    rad=np.tile([r-.292,r,r,r-.292],teeth)
    section=np.c_[np.cos(a),np.sin(a),np.zeros_like(a)]
    rim=np.asarray([(section*f+Z*z)@R.T+c for f,z in
                   [(rad[:,None],-.19),(rad[:,None],.17),(r-.37,.23),(.8,.23)]])
    g.rings(rim,tone,caps=False)
    g.drum(c-R@Z*.18,1.8,.38,IRON,R,22)
    g.drum(c,.844,.55,BEARING,R,16)
    g.drum(c+R@Z*.31,.34,.24,CRIMP,R,13)
    if not g.level:
        g.trim(c+R@Z*.28,r*.68,.11,.16,tone,R,31)
        bolt(g,c+R@Z*.47,R@rz(36),.189,BRASS,False)
    for k in range(3):
        g.drum(c+R@rz(120*k)@[1.,0,.228],.158,.056,BRASS,R,8)

def valve(g,x,j):
    c=board(x-.29,0,3.11)
    def at(a,b,h):return c+TILT@[a,b,h]
    g.spin(c,[(-.21,2.81),(.33,2.81),(.54,2.68),(1.,2.6)],IRON,TILT,24)
    g.drum(at(0,0,.38),2.82,.23,BRASS,TILT,24)
    g.drum(at(0,0,1.12),2.42,.6,COAL,TILT,26)
    g.drum(at(0,0,3.42),1.16,4.74,DARK,TILT,16)
    g.drum(at(0,0,3.38),1.46,3.72,LENS,TILT,22)
    # Mica spacers trap four U-shaped heaters inside the glass envelope.
    for z in (1.46,5.28,5.69):
        g.drum(at(0,0,z),2.07 if z<5.5 else 1.83,.17,BEARING,TILT,17)
    for k in range(4):
        S=TILT@rz(90*k)
        p=lambda a,b,z:c+S@[a,b,z]
        g.drum(p(1.52,1.46,3.42),.099,4.1,BEARING,TILT,7)
        wire(g,[p(a,b,z) for a,b,z in [
            (-.64,1.64,1.38),(-.62,1.72,3.69),(-.55,1.75,4.71),
            (0,1.86,5.),(.55,1.75,4.71),(.62,1.72,3.69),(.64,1.64,1.38)]],.127,FIRE,2,7)
        g.box(p(0,1.53,3.31),(.47,.22,3.76),IRON,S)
        # Each pulse exposes a brighter core in the slot between the plates.
        g.bone='upper_heater'+str(k)
        g.box(p(0,1.64,3.26),(.157,.084,3.12),FIRE,S)
        g.bone='upper'
    # Hollow glass. Clear windows in the shell reveal real components.
    # The getter is a dark silver cap with a narrow hand-sealed tip.
    shape=[(.82,2.34),(1.13,2.53),(1.48,2.61),(3.02,2.63),(4.45,2.63),
           (5.1,2.63),(5.67,2.62),(5.93,2.61)]
    count=[30,24,14][g.level]
    a=np.arange(count)*2*pi/count-.17*j
    radial=np.c_[np.cos(a),np.sin(a),np.zeros(len(a))]
    g.rings([(radial*r+Z*z)@TILT.T+c for z,r in shape],VALVE,caps=False)
    g.spin(c,[(5.89,2.612),(6.21,2.59),(6.66,2.46),(7.09,2.19),(7.43,1.72),
              (7.61,1.09),(7.72,.48),(7.81,.31)],DIAL,TILT,26)
    g.spin(at(0,0,7.66),[(-.1,.36),(.28,.31),(.64,.18),(.73,.13)],BEARING,TILT,12)
    if not g.level:
        for k in range(8):
            g.drum(c+TILT@rz(45*k)@[2.76,0,.43],.115,.57,CRIMP,TILT,6)

# Seven segments in clockwise order from the top, followed by the centre.
NUMBERS=('abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')
# Alternate adjacent states with exactly one changed segment. A half-frame
# MD3 interpolation cannot briefly reveal an unrelated number at the seam.
READOUT=('1236','1238','1239','1238')

def meter(g,p,R):
    for i,x in enumerate((-3.58,-1.44,1.44,3.58)):
        for key,(u,v,turn) in zip('abcdefg',[(0,1.,0),(.747,.5,90),(.747,-.5,90),
                                (0,-1.,0),(-.747,-.5,90),(-.747,.5,90),(0,0,0)]):
            on=[key in NUMBERS[int(word[i])] for word in READOUT]
            if all(on):g.bone='upper'
            elif any(on):g.bone='upper_digit_'+key
            else:continue
            r=.47 if turn else .739
            shape=[(-r,0),(-r+.115,-.119),(r-.115,-.119),(r,0),(r-.115,.119),(-r+.115,.119)]
            g.polygon([p+R@[x+u+b+.085*(v+a),v+a,1.045] if turn else
                       p+R@[x+a+.085*(v+b),v+b,1.045] for a,b in
                       (shape[::-1] if turn else shape)],FIRE)
    g.bone='upper'
    for z in (-.47,.47):g.drum(p+R@[0,z,1.031],.163,.076,FIRE,R,12)

def cheek(g):
    R=TILT@rx(90)
    def at(x,z,y=6.53):return board(x,-y,z)
    # The flange turns down at both ends, exposing the long selector rod.
    x,z,w,h=PLATE
    g.box(at(x,z,5.57),(w,.68,h),COAL,TILT,.15)
    g.plate(at(x,z),w,h,FACEPLATE,R)
    g.box(at(.95,3.97,6.25),(27.94,.54,.13),PAINT,TILT)
    for x,z,w,h in [(-11.78,-4.27,2.61,4.32),(13.42,-3.3,3.91,2.49),
                    (-13.03,.72,.24,6.41),(15.39,-.13,.23,7.62)]:
        g.box(at(x,z,6.35),(w,.37,h),PAINT,TILT,.11)
    # Stamped, tapering tab below the front. A second sheet folds around
    # the mounting ear above the leading end of the case.
    g.hull(at(13.38,-5.9,5.93),[(-3.16,1.02,.35,-.39),(-2.69,1.56,.35,-.17),
            (1.72,1.65,.35,.18),(2.06,1.27,.35,.34)],STEEL,.23,TILT@ry(12))
    bolt(g,at(13.08,-7.46,6.37),R@rz(29),.34)
    hole(g,at(14.11,-5.71,6.41),R,.24)
    for xx in (-12.1,-11.3):
        bolt(g,at(xx,-3.52),R@rz(39),.25,BEARING)
    g.drum(at(13.47,4.06,6.08),1.59,.56,PAINT,R,22)
    hole(g,at(13.46,4.3,6.39),R,.36)
    # A brake pin, the three stakes on the corner and a folded shield.
    for x,z,d in [(10.56,-2.94,.69),(12.41,-3.3,.55),(14.18,-4.31,.36)]:
        g.drum(at(x,z,6.27),d*1.36,.67,IRON,R,14)
        bolt(g,at(x,z,6.74),R@rz(-26),d,BEARING,False)
    for a,b in [((8.48,3.61),(10.24,3.42)),((10.24,3.42),(13.84,.46))]:
        g.strut(at(*a),at(*b),.103,DETAIL,8)
    for x0,z0 in [(8.48,3.61),(13.84,.46)]:
        bolt(g,at(x0,z0,6.64),R@rz(34*x0),.231,IRON,False)
    g.drum(at(2.29,1.36,6.59),.771,.34,IRON,R,12)
    bolt(g,at(2.29,1.36,6.84),R@rz(26),.59)
    g.drum(at(.07,-1.23,6.59),.207,.15,CRIMP,R,9)
    # Recessed dark tape window with a turned-in lip down one side.
    g.box(at(3.78,.13,6.18),(.14,.69,2.06),IRON,TILT)
    g.box(at(5.7,-.88,6.18),(3.79,.64,.18),IRON,TILT)
    g.box(at(5.7,1.12,6.18),(3.8,.64,.18),BEARING,TILT)
    g.drum(at(7.31,.11,6.03),1.05,.31,RUBBER,R,19)
    for j,(x,z) in enumerate(COGS):
        g.bone='upper_pinion'+str(j)
        teeth=22 if g.level<2 else 16
        wheel(g,at(x,z,6.84),R@rz(180*j/teeth),2.09,teeth,NYLON if j==0 else BONE)
    g.bone='upper'
    p=at(6.67,5.22,5.71)
    g.box(p,(10.31,1.71,2.92),COAL,TILT,b=.18)
    g.box(p+R@Z*.85,(10.26,.19,2.84),BEARING,TILT)
    g.plate(p+R@Z*.98,10.19,2.74,DISPLAY,R)
    meter(g,p,R)
    # The dismantled timer sits on two crooked ears of folded tin.
    # The ears bite into the top flange under the face of the clock.
    for j,x in enumerate((1.22,12.15)):
        center=at(x,4.99,6.25)
        g.box(center,(.78,.61,2.57-.29*j),IRON if j else STEEL,TILT@ry(5*j-3),.19)
        g.box(at(x,3.87,6.5),(.69,.35,1.07),BEARING,TILT@ry(-9+j*12))
        stud_screw(g,at(x,5.28-.22*j,6.62),R,.205,39-53*j,DETAIL,j==1)
        bolt(g,at(x,3.68,6.69),R@rz(12+28*j),.188,BRASS,False)
    wire(g,[at(.96,5.72,6.04),at(.18,5.41,6.18),at(-.26,4.5,6.24),
            at(-1.27,3.79,6.57),at(-1.88,3.49,6.38)],.146,RED,3,7)
    g.drum(at(-1.88,3.49,6.48),.264,.32,RUBBER,R,10)
    for j,(x,h,r) in enumerate([(-12.04,2.95,.34),(-9.39,-1.61,.273),(-3.94,-1.75,.341),
                         (.18,2.68,.315),(3.11,-1.67,.23),(9.54,1.32,.312),(14.38,2.78,.381)]):
        stud_screw(g,at(x,h,6.56),R,r,j*47+14,(IRON,DETAIL,BRASS,STEEL)[j%4],j in (2,5))
    # Patch over the split mounting corner. One existing hole stays empty.
    g.box(at(13.18,-.84,6.59),(3.45,.25,1.19),IRON,TILT@ry(-8),.23)
    for a,b,angle in [(12.09,-.96,17),(14.36,-.72,-35)]:
        bolt(g,at(a,b,6.73),R@rz(angle),.265,BEARING,False)
    g.drum(at(13.17,-.75,6.714),.212,.094,COAL,R,8)
    # Splice straps anchor the seam to the case beneath the gear window.
    for xx in (-6.56,5.94):
        g.box(at(xx,-2.55,6.22),(.76,.68,1.58),BEARING,TILT@ry(5),.18)
        bolt(g,at(xx,-2.03,6.62),R@rz(35),.211,IRON,True)
    # One loop of violet cord doubles back through the rear grommets.
    for x,z in [(-14.89,-1.33),(-15.01,-5.27)]:
        g.box(at(x,z,5.67),(3.4,1.16,2.58),PAINT,TILT)
        g.drum(at(x,z),1.6,.63,RUBBER,R,18)
        g.trim(at(x,z,6.97),1.23,.21,.38,COAL,R,16)
    g.bone='upper_cord'
    flex(g,[at(-8.3,.74,6.2),at(-9.27,.49,7.18),at(-12.42,-.35,7.62),
            at(-14.91,-1.24,7.02),at(-15.37,-2.49,5.19),at(-15.1,-4.69,5.23),
            at(-14.96,-5.37,7.39),at(-16.67,-5.76,8.11),at(-18.22,-5.91,7.32),
            at(-18.44,-5.54,5.42)],.79,PURPLE,'upper_cord',[0,.22,.56,0,.11,.09,0,.44,.73,.84],3,12)
    g.bone='upper'

def underside(g):
    front=TILT@rx(90)
    # Short pairs routed above the input plug and around the shoulder pulley.
    for path,tone,r in [
        ([(593,530,-6.61),(580,511,-7.12),(549,509,-7.04),(506,522,-6.15),
          (421,546,-6.19),(394,565,-6.37),(402,621,-6.11)],RED,.147),
        ([(581,526,-6.72),(566,513,-7.02),(503,526,-6.25),(451,542,-6.34),
          (381,555,-6.28),(347,579,-6.26),(329,626,-6.57),(308,657,-6.53)],BLUE,.123),
        ([(422,618,-6.26),(406,590,-6.89),(409,557,-6.43),(483,567,-6.61),
          (523,557,-6.17),(543,530,-5.74)],RED,.124),
        ([(588,602,-6.17),(575,631,-6.81),(556,672,-7.18),(525,697,-7.64),
          (476,705,-7.33),(442,687,-5.78),(420,627,-5.73)],BLUE,.13),
        ([(208,623,-5.63),(244,615,-6.39),(304,630,-6.89),(325,658,-6.85),
          (361,672,-6.56),(416,651,-6.46),(420,627,-5.96)],RUBBER,.177),
        ([(227,629,-6.),(306,662,-6.84),(344,656,-6.91),(366,635,-6.94),
          (390,623,-6.98)],COPPER,.111),
        ([(285,662,-6.7),(286,712,-6.68),(283,772,-5.87),(306,796,-5.49),
          (368,770,-5.73),(395,712,-6.29),(399,627,-6.72)],PURPLE,.249)]:
        wire(g,[place(*p) for p in path],r,tone,3)
    for u,v in [(285,677),(398,641)]:
        q=place(u,v,-6.71)
        g.drum(q,.443,.83,RUBBER,I,11)
        g.drum(q-Z*.248,.46,.179,CRIMP,I,11)
        g.box(q+Y*.32+Z*.6,(.89,1.36,.71),IRON,I,.25)
    wire(g,[place(*p) for p in [(163,675,-4.23),(201,648,-6.21),(245,642,-7.04),
          (292,656,-7.19),(321,663,-7.12),(358,642,-7.08),(379,619,-7.04)]],.138,BLUE)
    for u,v in [(245,642),(379,619),(390,623)]:
        q=place(u,v,-7.07)
        g.drum(q,.219,.411,BRASS,front,9)
        g.drum(q-Y*.21,.131,.058,DETAIL,front,9)
    wire(g,[place(*p) for p in [(241,656,-5.03),(290,653,-6.76),(332,624,-6.45),
          (391,631,-6.98),(420,607,-6.44),(432,571,-5.62)]],.124,RUBBER)
    wire(g,[place(*p) for p in [(524,671,-6.4),(514,639,-7.29),(518,578,-6.87),
          (517,536,-6.32),(548,529,-5.69)]],.23,BRASS)
    # Glands on the exposed landings, insulated from the stamped flange.
    for u,v,y,r in [(588,602,-6.32,.31),(593,530,-6.43,.32),(581,526,-6.48,.27),
                    (402,621,-6.01,.25),(308,657,-6.34,.26),(329,626,-6.46,.22)]:
        q=place(u,v,y)
        g.drum(q,r,.38,RUBBER,front,10)
        g.trim(q-Y*.18,r*1.04,.082,.098,BRASS,front,10)
    g.box(board(-.8,-5.32,-5.18),(21.12,1.97,.71),PAINT,TILT)
    g.strut(board(-10.,-6.03,-3.98),board(11.31,-6.03,-3.98),.39,STEEL,13)
    for x in (-8.41,-3.,-.38,2.34,7.77):
        g.box(board(x,-5.96,-3.76),(.41,.72,2.41),DETAIL,TILT)
        if g.level<2:bolt(g,board(x,-6.356,-2.91),front@rz(27*x),.167,IRON,False)
    for u,v,a,w,h in [(266,646,31.,4.5,2.05),(379,618,-9.,3.25,1.26)]:
        p=place(u,v,-6.67)
        R=ry(a)@rx(90)
        ribbon(g,p,R,w,h,.57,PCB)
        if a<0:hole(g,p-R@X*.34+R@Z*.33,R,.33)
        else:
            g.drum(p+R@X*2.42,.93,1.4,STEEL,R@FWD,16)

def body(g):
    g.bone='lower_chest'
    from pelage import torso
    torso(g,TILT)
    g.bone='upper'
    g.box(FRAME,(28.92,10.46,6.86),IRON,TILT,.29)
    g.box(board(.35,0,3.46),(27.48,10.92,.52),BOARD,TILT)
    g.plate(board(.32,0,3.77),26.94,10.41,BOARD,TILT)
    g.box(board(-14.88,0,.1),(2.41,9.77,5.86),IRON,TILT,b=.24)
    g.box(board(13.91,0,.16),(2.02,11.15,7.16),PAINT,TILT,b=.32)
    g.plate(board(14.99,0,0),9.76,6.21,PCB,TILT@FWD)
    cheek(g)
    underside(g)
    from electronics import circuit_side,rear,top
    circuit_side(g)
    top(g)
    rear(g)
    for s in (-1,1):
        g.box(board(14.94,5.24*s,2.77),(1.09,1.34,1.62),RUBBER,TILT,.42)
        for j,t in enumerate((RED,BLUE)):
            wire(g,[board(9.64,3.33*s,3.3),board(11.52,4.41*s,5.67-.41*j),
                    board(14.28,(5.46-.37*j)*s,5.58-.34*j),board(15.36,(5.72-.48*j)*s,4.06),
                    board(15.11,(5.61-.54*j)*s,2.69)],.176,t)
    valve(g,1.68,0)
    valve(g,7.46,1)
    # The heaters and seven-segment display share one atlas tile but have
    # separately exposed halves. Keep the entire geometry of each on one half.
    for name,items in g.parts.items():
        if not name.startswith('upper'):continue
        for p,n,st,t in items:
            if int(st[0,0]*6)+6*int(st[0,1]*6)!=FIRE:continue
            u=st[:,0]*6-FIRE%6
            st[:,0]=(FIRE%6+.39*u+(.565 if p[:,1].mean()<-6.0 else .045))/6.
