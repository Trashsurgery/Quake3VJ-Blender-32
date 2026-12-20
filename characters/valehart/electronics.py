"""Details seen from the service side, the rear and above the transport."""
from parts import *
from deck import TILT, board

def circuit_side(g):
    # Recover the four daughterboards and sagging harness of the second build.
    R=TILT@rz(180)@rx(90)
    def p(x,z,d=6.48):return board(x,d,z)
    g.box(p(.19,-.37,5.51),(29.09,1.65,8.24),PAINT,TILT,.29)
    g.box(p(.49,-4.84,5.72),(27.59,1.31,.83),STEEL,TILT,.28)
    g.box(p(-.17,-.11,6.39),(25.23,.62,6.78),BOARD,TILT,.22)
    for a in (-8.47,.0,8.09):
        g.plate(p(a,-.12,6.715),8.19,6.42,TRACE if a else BOARD,R)
    for x,z in [(-9.56,.26),(-2.27,.64),(4.67,.41),(10.47,.76)]:
        g.box(p(x,z,6.93),(2.98,.7,2.11),COAL,TILT)
        g.plate(p(x,z,7.299),2.86,2.08,PCB,R)
        if g.level==0:
            for k in range(6):
                g.box(p(x-1.17+k*.46,z-1.31,6.96),(.17,.41,.68),STEEL,TILT,0)
        for y in (-3.05,2.79):
            bolt(g,p(x,y,6.74),R@rz(21),.275,DETAIL,False)
        g.box(p(x-2.19,z+.57,6.89),(.91,.44,1.37),BEARING,TILT,.12)
        g.plate(p(x-2.19,z+.57,7.14),.78,1.26,JADE,R)
    for x in (-11.74,11.96):
        g.box(p(x,-1.59,7.02),(1.08,.86,2.37),RUBBER,TILT,.34)
        for i in range(4):
            g.drum(p(x,-2.26+i*.446,7.44),.197,.29,BRASS,R,8)
    for i,tone in enumerate((BLUE,RED,COPPER,RUBBER)):
        wire(g,[p(x,z+i*d,y+.051*i) for x,z,d,y in [
                  (-11.74,-2.26,.446,7.49),(-10.34,-2.96,.426,7.76),(-7.18,-3.71,.382,7.45),
                  (-4.1,-4.02,.363,7.31),(.29,-3.82,.374,7.34),(4.76,-3.94,.382,7.39),
                  (9.59,-3.48,.45,7.66),(11.96,-2.26,.446,7.51)]],
                  (.171,.141,.092,.156)[i],tone,3,7)
    for x,z in [(-4.1,-3.43),(4.76,-3.34)]:
        g.box(p(x,z,7.63),(.48,.21,1.84),BEARING,TILT,.25)
        for d in (-.91,.91):g.box(p(x,z+d,7.03),(.48,1.34,.18),STEEL,TILT)
        if g.level<2:
            for dz in (-.691,.694):bolt(g,p(x,z+dz,7.77),R@rz(13*x+dz*47),.165,IRON,False)
    for j,(x,h) in enumerate([(13.56,-3.49),(13.26,2.7),(-13.58,2.82),(-13.39,-3.5)]):
        stud_screw(g,p(x,h,6.39),R,.334 if j%2 else .375,21*j+7,BRASS if j==1 else STEEL,j==2)
    # Reinforced plugs and two individual insulated jumpers on the top rail.
    for x in (-6.04,1.74,8.09):
        g.box(p(x,1.83,7.02),(1.52,.54,.85),DARK,TILT,.2)
        for i in range(2):
            g.box(p(x-.29+.58*i,1.81,7.29),(.42,.31,.57),CRIMP,TILT,.2)
    for i,tone in enumerate((BLUE,PURPLE)):
        dx=-.29+.58*i
        wire(g,[p(x+dx,z+i*.33*raised,d) for x,z,d,raised in [
            (-6.04,1.83,7.36,0),(-5.59,2.81,7.57,1),(-3.21,3.39,7.32,1),
            (.21,3.02,7.19,1),(1.74,1.83,7.38,0)]],.119,tone,3)
        wire(g,[p(8.09+dx,1.83,7.36),p(7.63+dx,3.46,7.57),p(6.69+dx,4.98,6.64),
                p(5.4+dx,4.53,4.78),p(4.54+dx,3.64,4.94)],.128,tone,3)
    g.box(p(4.57,3.86,4.93),(1.68,1.16,.61),RUBBER,TILT)
    # Socket on the front return flange.
    g.drum(p(13.58,.78,6.33),.92,.92,BEARING,R,14)
    hole(g,p(13.58,.78,6.81),R,.531)

def rear(g):
    # The ribbed strain relief sits above a round two-pin connector.
    R=TILT@rz(180)@FWD
    S=TILT@rx(-90)
    def p(y,z,d=16.49):return board(-d,y,z)
    g.box(p(.0,.26,16.05),(1.46,8.37,6.58),PAINT,TILT,.47)
    g.drum(p(0,2.67,17.02),.98,7.48,COAL,S,14)
    for j in range(11 if not g.level else 7):
        y=(j-(5 if not g.level else 3))*(.669 if not g.level else 1.04)
        g.spin(p(y,2.67,17.02),[(-.17,1.04),(-.119,1.23),(.16,1.23),(.21,1.04)],RUBBER,S,9,False)
    g.drum(p(0,-1.79,16.96),2.99,1.93,STEEL,R,24)
    g.trim(p(0,-1.79,18.08),2.94,.31,.33,BEARING,R,23)
    g.drum(p(0,-1.79,17.92),2.58,.22,BOARD,R,22)
    for s in (-1,1):
        g.drum(p(s*1.23,-1.97,18.25),.37,.74,DETAIL,R,11)
        g.drum(p(s*1.23,-1.97,18.62),.21,.08,CRIMP,R,8)
    bolt(g,p(0,-3.54,18.12),R,.271,BRASS)
    for j,tone in enumerate((RED,RUBBER)):
        wire(g,[p(-3.29,2.71+j*.13,16.96),p(-4.43,2.89+j*.3,17.1),
                p(-4.79,4.43+j*.31,15.61),p(-4.28,4.88+j*.32,12.39)],.19,tone,3)
    g.box(p(-4.22,4.31,10.91),(4.75,2.,1.77),RUBBER,TILT,.46)
    # Continue the visible violet sleeve around the back and under the jack.
    g.bone='upper_cord'
    flex(g,[p(-5.42,-5.54,18.44),p(-4.27,-5.66,18.51),p(-1.51,-5.82,18.69),
            p(1.26,-5.79,18.33),p(3.61,-5.24,17.5),p(4.19,-3.33,16.12),
            p(3.64,-1.7,14.77)],.72,PURPLE,'upper_cord',[.84,.91,1.,.84,.51,.32,0.],3,10)
    g.bone='upper'

def top(g):
    # Viewed from behind, white/green, red/blue, yellow/orange.
    g.box(board(-9.36,0,4.08),(9.79,7.14,.78),COAL,TILT)
    for j,pair in enumerate(((BONE,JADE),(RED,BLUE),(CRIMP,COPPER))):
        for s,tone in zip((1,-1),pair):
            c=board(-6.09-3.31*j,1.81*s,4.37)
            g.spin(c,[(0.,1.39),(.25,1.39),(.31,1.19),(1.68,1.19),
                      (1.83,1.08),(1.83,.795)],STEEL,TILT,14,False)
            g.trim(c+TILT@Z*1.87,.852,.369,.284,tone,TILT,14)
            g.drum(c+TILT@Z*1.56,.54,.182,DARK,TILT,10)
    def resistor(a,b,bands):
        s=board(*a)
        e=board(*b)
        mid=(s+e)*.5
        R=facing(e-s,Z)
        g.strut(s,e,.111,DETAIL,7)
        g.spin(mid,[(-.96,.241),(-.79,.368),(.79,.368),(.96,.241)],MANE,R,10)
        for i,tone in enumerate(bands):
            if g.level==2 and i%2:continue
            g.spin(mid+R@Z*((i-1.5)*.342),[(-.112,.378),(.112,.378)],tone,R,10,False)
    for j,(s,colors) in enumerate([(1,(DETAIL,CRIMP,BLUE,IRON)),(1,(RED,BONE,COAL,CRIMP)),
                                      (-1,(CRIMP,PURPLE,BONE,COPPER))]):
        x=(-6.09,-9.4,-9.4)[j]
        y=s*1.81
        h=7.04 if j==0 else 6.7
        for u in (x,x-3.31):g.strut(board(u,y,5.87),board(u,y,h),.106,DETAIL,7)
        resistor((x,y,h),(x-3.31,y,h),colors)
    resistor((-12.71,1.81,6.6),(-12.71,-1.81,6.6),(COPPER,BLUE,CRIMP,BEARING))
    # The two forward inputs are different sizes. Wound leads run to
    # the far side, passing the left valve base.
    g.box(board(12.53,1.18,4.25),(3.59,6.59,1.28),STEEL,TILT)
    for s,r,tone in [(3.01,1.36,RUBBER),(-.43,1.07,CRIMP)]:
        c=board(12.49,s,4.91)
        g.trim(c+TILT@Z*.41,r,.22,.51,BEARING,TILT,18)
        g.trim(c+TILT@Z*.42,r-.19,.38,.36,tone,TILT,17)
        g.drum(c+TILT@Z*.22,r-.49,.21,COAL,TILT,14)
    for i,tone in enumerate((BRASS,PURPLE)):
        wire(g,[board(12.53,-.39+i*.23,5.21),board(12.03,.76,5.72+i*.23),
                board(10.69,3.42,5.87-i*.2),board(7.16,4.34,4.86+i*.34),
                board(4.54,5.16,3.69)],.13,tone,3,6)
    for j in range(3):
        wire(g,[board(14.33+.57*j*spread,y,z) for y,z,spread in [
                (-4.91,2.57,.18),(-4.54,4.04,.78),(-3.49,4.94,1.),
                (-.84,5.41,1.),(2.74,5.22,1.),(4.47,4.04,.78),
                (4.91,2.49,.18)]],.166,(BLUE,RUBBER,RED)[j],3,6)
