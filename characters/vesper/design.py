"""Vesper. A field surgeon folded into the shape of a praying mantis."""
from geometry import *

BIO=("The Nazi field hospital listed Vesper as surgical equipment. The surgeon's hands still lock together "
     "over the sternum while two much larger limbs unfold a pair of toothed scalpels. "
     "A single eyeless mouth stretches from the brim of a black M42-style helmet to the collar. "
     "Two rows of crooked teeth pull apart as the blades swing forward. "
     "The plates stay black in both team skins. Armbands and greave stripes carry the team colors.")
COLOR=(18,19,21)
TITLE="First incision"
ANGLE=-19
NECK=(3,0,19)
FOCUS=(8,0,5)
WEAPON=(10,-10,11)
HERO=.215
TRAVEL=20
P=np.array
SIDES=(-1,1)

def axis(a,b):
    a,b=unit(a),unit(b)
    x,y,z=np.cross(a,b)
    k=P([[0,-z,y],[z,0,-x],[-y,x,0]])
    return I+k+k@k/(1+a@b)

def leg(s,j):
    return (P([j*3-4,s*4,-5]),P([j*13-5,s*16,0]),P([j*16-4,s*14,-21]))

def legs(g):
    g.bone='lower'
    g.lump((-4,0,-5),(7,7,5),WOUND,20,10,.046)
    for s in SIDES:
        for j in SIDES:
            a,b,c=leg(s,j)
            k=f'{s}_{j}'
            g.bone='lower_coxa'+k
            g.tube([(*a,2.62),(*(.7*a+.3*b+Z),3.25),(*(.33*a+.67*b+Z),1.88),(*b,1.6)],MEAT,15,3,.06)
            g.tube([(*(a+1.5*Z),1.82),(*((a+b)*.5+Z*3.1),1.32),(*(b+Z),.68)],BONE,12,4,.04)
            for i in range(2):
                g.drum(a+(b-a)*(.31+.097*i)+.79*Z,3.4-.25*i,1.11,LEATHER if i else BRASS,facing(b-a))
            g.lump(b,(2.54,2.37,2.57),IRON,14,7,.035)
            g.drum(b+Y*s*2,1.62,1.4,STEEL,rx(90))
            g.drum(b+Y*s*2.76,.95,.46,BRASS,rx(90),6)
            g.bone='lower_pin'+k
            R=facing(b-c)
            g.tube([(*b,1.72),(*(.83*b+.17*c),2.08),(*(.62*b+.38*c),2.32),(*(.4*b+.6*c),1.45),(*c,.85)],BONE,14,3,.038)
            g.spin(.69*b+.31*c,[(-4,2.24),(-3.4,2.51),(1.61,2.62),(3.78,2.21)],PAINT,R)
            g.drum(.52*b+.48*c,2.44,.83,IRON,R)
            g.drum(.59*b+.41*c,2.69,1.23,TRIM,R)
            g.drum(.84*b+.16*c,2.56,1.,LEATHER,R)
            g.strut(b+X*1.66,c+X*1.0,.43,STEEL)
            g.bone='lower_foot'+k
            g.lump(c,(1.52,1.68,1.52),OXIDE,11,6,.05)
            g.spin(c,[(-3,1.85),(-2.3,2.15),(-.8,1.14)],RUBBER,n=12)
            for i in SIDES:
                g.tube([(*c,1.12),(*(c+[2,i,-.6]),.71),(*(c+[3.6,i*1.7,-2.86]),.09)],DARK,8,3)
    # Overlapping abdominal plates hang below the rear brace.
    for i in range(6):
        g.bone=f'lower_sac{i}'
        mid=(-8-3.32*i,0,-6.34-.92*i+.11*i*i)
        r=7.5-.21*i*i
        g.lump(mid,(5,r,r*.84),FLESH,17,9,.065)
        g.lump(P(mid)+[0,0,r*.39],(4.61,r*1.04,r*.62),CLOTH,16,8,.037)
        for s in SIDES:
            h=P(mid)+[0,r*s*.963,.31]
            g.lump(h,(1.52,.69,1.17),SOCKET,10,6,.04)
            g.lump(h+.47*s*Y,(.96,.38,.43),FIRE,9,5,.011)
        g.box(P(mid)+[0,0,r*.94],(1.47,2.71,1.24),IRON,ry(-7))
    g.tube([(-25,0,-8,2),(-29,0,-9,1.36),(-32,0,-7,.94),(-33.4,0,-4,.12)],BONE,11,4,.02)

def blade(g,s):
    a=P([0,8*s,14])
    b=P([-5,17*s,23])
    c=P([10,20*s,14])
    g.bone=f'upper_arm{s}'
    g.tube([(*a,3.01),(-1,13*s,17,3.3),(*b,1.95)],MEAT,15,4,.064)
    g.tube([(*(a+2*X),1.17),(.2,13*s,17,1.04),(*b,1.37)],BONE,10,3)
    g.drum((-1.9,12.36*s,18.3),3.78,3.74,RED,facing(b-a))
    g.drum((1.91,13*s,18.93),1.52,.89,BADGE,ry(71),18)
    g.lump(b,(2.67,2.46,2.86),BONE,14,7,.05)
    g.bone=f'upper_radius{s}'
    g.tube([(*b,2.32),(-1,19*s,23,3.14),(5,20*s,19,2.7),(*c,1.89)],WOUND,16,4,.063)
    g.tube([(*(b+1.3*Z),1.51),(-.5,19*s,25.21,1.91),(6,20*s,20.6,1.27),(*c,1.15)],PAINT,14,4,.028)
    for i in range(4):
        x=1.92*i-1
        h=21.6-1.03*i
        g.tube([(x,19*s,h,1.17),(x-.36,19*s,h-2.85,.81),(x+1,19*s,h-4.87,.11)],BONE,9,3)
    # The hinge and blade sit on opposite faces of the radius.
    g.drum(c,2.67,5.11,IRON,rx(90),18)
    g.bone=f'upper_blade{s}'
    g.drum(c+2.62*s*Y,2.14,.74,BRASS,rx(90),19)
    g.drum(c+3.16*s*Y,1.38,.53,STEEL,rx(90),6)
    g.tube([(*c,1.62),(13,20*s,10,2.57),(14,20*s,4,2.81),(12,20*s,-3,1.89),
            (6.4,20*s,-9,.95),(1,20*s,-10,.31)],STEEL,11,4,.0,ref=X,flat=.34)
    g.tube([(*c,1.),(11.6,20*s,10,.86),(12,20*s,4,.86),(11,20*s,-3,.61),
            (6.2,20*s,-9,.27)],OXIDE,9,4,.024)
    for i in range(7):
        z=10-i*2.31
        x=12-(4-z)**2*.026
        g.tube([(x+.4,20*s,z,.96),(x-1.2,20*s,z-.19,.67),(x-2.7,20*s,z+.33,.09)],BONE,8,2)
    for i in range(4):
        g.drum((13.44+.72*sin(i),20.71*s,9.76-i*3.3),.51,.37,BRASS,rx(90),9)

def body(g):
    g.bone='upper'
    g.tube([(-4,0,-6,4.8),(-3,0,0,4.22),(-2,0,6,6.29),(0,0,13,8.),(0,0,17,4.2),(3,0,21,3.8)],MEAT,21,4,.054)
    for i in range(3):
        g.drum((-3+.3*i,0,-3+1.82*i),5.,1.32,LEATHER if i!=1 else STEEL,ry(10))
    for s in SIDES:
        for i in range(5):
            z=4+i*2.38
            r=6.48+.58*i
            g.tube([(-6,1.2*s,z+.33,1.4),(-3,s*r,z+1.34,1.32),
                    (1.9+i*.68,s*(r-.85),z,.94),(4.14+i*.76,.91*s,z-1.33,.5)],BONE,11,3,.051)
        # A pair of ordinary human hands remain folded inside the larger arms.

        # One sweep across each elbow, with a soft point to its extensor side.
        g.tube([(0,s*6,12,1.8),(2,s*8,9,1.77),(3.78,s*8.1,5.87,1.56),
                (5.1,s*7.74,3.51,1.53),(6.79,s*6.26,3.16,1.54),
                (8,s*5,4,1.32),(9.17,s*2.68,5.76,1.11),
                (9.88,s*1.39,7.49,1.04)],FLESH,17,5,.024)
        # Broader heel, narrower metacarpal, four individually tapered fingers.
        g.lump((10,s*1.18,8.16),(2.04,1.17,2.28),FLESH,20,11,.023)
        for j in range(4):
            x=8.69+j*.88
            h=12.82-[.62,.05,0,.36][j]
            w=[.37,.417,.414,.429][j]
            g.tube([(x,s*1.3,8.34,w*1.49),(x,s*1.01,9.49,w*1.15),
                    (x+.013,s*.735,10.37,w),(x+.053,s*.55,10.37+.36*(h-10.37),w*.90),
                    (x+.092,s*.446,10.37+.65*(h-10.37),w*.87),
                    (x+.132,s*.415,h-.29,w*.808),(x+.151,s*.424,h-.126,w*.686),
                    (x+.16,s*.438,h,.09)],FLESH,13,3,.008,ref=X,flat=1.16)
        g.tube([(10.75,1.32*s,7.45,.81),(11.58,s*1.26,8.13,.647),
                (12.04,.789*s,8.96,.5),(12.245,.635*s,9.58,.462),
                (12.296,.575*s,10.014,.374),(12.298,.570*s,10.33,.12)],FLESH,14,4,.017)
        g.drum((9,2.74*s,5.85),1.81,1.68,IRON,facing(P([2,-3*s,3.])))
        g.lump((0,s*7,14),(4.71,4.43,4.39),PAINT,15,8,.029)
        g.drum((4.27,s*7,14),2.36,.52,BRASS,FWD,18)
        g.drum((4.66,s*7,14),1.96,.48,BADGE if s==1 else STENCIL,FWD,18)
        # A rigid hanging rail supports an independently swinging bottle.
        g.strut((-5,2*s,4),(-9,7*s,28),.78,STEEL)
        g.strut((-9,7*s,28),(-9,13*s,28),.67,BRASS)
        g.tube([(-5,3*s,6,1),(-10,9*s,7,1),(-12,10*s,10.4,.77),(-9.55,10*s,13.41,.66),
                (-9,10*s,15.64,.62)],RUBBER,14,6,bind=lambda u:
                [2,3 if s<0 else 4,0,0,1-(3*u*u-2*u**3),3*u*u-2*u**3,0,0])
        g.bone=f'upper_vial{s}'
        v=P([-9,10*s,20])
        g.trim(v+Z*8,1.47,.43,.51,BRASS,FWD,14)
        g.spin(v,[(-5,.88),(-4,1.01),(-3,2.17),(3,2.17),(4,1.93),(4.5,1.14),(6.75,.61)],WOUND,n=18)
        for z in (-3,3):g.drum(v+Z*z,2.37,.83,BRASS)
        for j in range(5):
            g.box(v+[-2.22,0,-2.1+1.05*j],(.21,1.53 if j%2==0 else .86,.24),BONE)
        g.strut(v+[.31,2.13*s,-2.8],v+[.31,2.13*s,2.8],.22,FIRE)
        g.bone='upper'
    g.box((-7.4,0,11),(3.18,8.47,15.7),PAINT)
    for i in range(6):
        g.box((-9.23,0,6+2*i),(1.19,6.74,.88),IRON)
    for s in SIDES:blade(g,s)

HINGE=P([4.,0.,22.5])
# Vesper uses these atlas positions for dentin, a team stripe and raw gum.
DENTIN,TRIM,GUM=IRIS,JADE,SAP

def crown(g):
    """A low steel rim sinks into the tissue. There is no visor or face plate."""
    g.bone='head'
    g.lump((2.7,0,25.4),(6.9,8.46,7.4),WOUND,24,12,.049)
    # Oval pressed shell. The visor cuts upward at each temple, then
    # the unrolled edge drops past the ears into the flared neck skirt.
    n=[64,48,36][g.level]
    # Keep the painted shell's UV seam at the nape.
    angles=pi+np.arange(n)*2*pi/n
    u,v=np.cos(angles),np.sin(angles)
    front=np.clip((u-.30)/.31,0,1)
    front=front*front*(3-2*front)
    visor=np.maximum(u,0)**3
    low=25.63+.32*u+front*(5.69-.86*visor)
    x=4.18+u*(12.59+.8*visor+.49*np.minimum(u,0)**2)
    y=11.42*v*(1-.028*u)
    edge=np.stack([x,y,low],axis=1)
    line=np.stack([4.38+10.83*u,9.63*v,32.57+.06*u],axis=1)
    shells=[edge]
    for t in [.13,.39,.73]:
        row=(1-t)*edge+t*line
        row[:,0]-=.64*u*sin(pi*t)*(1-.65*front)
        row[:,1]-=.61*v*sin(pi*t)
        row[:,2]+=.34*sin(pi*t)*front
        shells.append(row)
    shells.append(line)
    # The steep wall softens at the shoulder of the dome.
    for z,xx,yy,cx in [(34.18,10.61,9.42,4.22),(35.91,10.03,8.92,4.08),
                       (37.45,8.99,8.02,3.92),(38.76,7.25,6.51,3.84),
                       (39.64,5.01,4.51,3.79),(40.16,2.58,2.26,3.72),(40.31,.76,.67,3.7)]:
        shells.append(np.stack([cx+xx*u,yy*v,np.full(n,z)],axis=1))
    g.rings(shells,PAINT,caps=False)
    # Separate inner skin gives the stamped lip real thickness at low angles.
    lining=np.array(shells)*[.978,.978,1]+[.087,0,-.15]
    g.rings(lining[::-1],RUBBER,caps=False)
    g.rings([lining[0],edge],IRON,caps=False)
    g.lump((3.7,0,40.13),(1.78,1.73,.22),PAINT,18,6,0)
    for s in SIDES:
        # Recessed vents and small low-profile liner rivets.
        center=P([3.42,9.13*s,35.01])
        R=rx(-s*73)
        g.spin(center,[(-.35,.72),(.07,.56),(.22,.39),(.23,.285),(-.1,.27)],PAINT,R,18,False)
        g.drum(center+.145*R[:,2],.29,.088,COAL,R,14)
        g.lump((10.92,7.58*s,33.01),(.56,.55,.54),IRON,12,7,0)
    g.lump((-6.42,0,32.92),(.46,.56,.58),IRON,12,7,0)
    for s in SIDES:
        # Long staples pin the torn back of the scalp to the neck.
        for i in range(4):
            a=rz(180+s*(24+19*i))
            p=P([2.7,0,25.4])+a@X*(7.14+.24*i)
            g.tube([(*(p-a@X*1.88-Z),.19),(*(p-.74*Z),.22),
                    (*(p+.75*Z),.19),(*(p-a@X*1.88+Z),.19)],STEEL,7,2)
    # Connect the back of the skull to the neck below the rim.
    for s in SIDES:
        g.tube([(-2.8,4*s,27,1.57),(-3.7,4.8*s,23,1.68),(-2.42,4.6*s,18.51,1.84),
                (0,3.35*s,15.33,2.02)],MEAT,12,4,.081)
        g.tube([(-2.8,4*s,27,.68),(-4.69,4.8*s,23,.67),(-3.7,4.6*s,18.5,.83),
                (-1,3.35*s,15.33,1.08)],FLESH,10,3,.06)

def maw(g):
    """A continuous rolled lip narrowing into a deep funnel. The jaw hinge
    stretches the corners while the tooth roots follow their own rigid arch."""
    g.bone='upper_palate'
    # Put the two mouth bones first in the palette for per-vertex weights.
    g.names={k:[b for b in g.parts if b.startswith(k)] for k in ('lower','upper','head')}
    g.names['upper']=['upper_palate','upper_jaw']+g.names['upper']
    n=[56,40,28][g.level]
    a=pi/2+2*pi*np.arange(n)/n
    u,v=np.cos(a),np.sin(a)
    w=np.clip(.5-v*1.23,0,1)
    w=w*w*(3-2*w)
    # Each section gives depth, half width, half height and the setback
    # at the two corners. The last sections turn back into the throat.
    rows=[(2.8,7.06,5.27,0.),(6.4,8.67,7.11,.42),(9.7,9.06,7.73,1.02),
          (12.17,9.45,7.36,2.17),(13.96,9.27,7.02,2.86),
          (14.95,8.67,6.46,3.02),(15.11,7.95,5.67,3.23),
          (14.28,7.62,5.08,3.08),(12.76,7.41,4.76,2.91),
          (10.61,6.04,4.28,2.12),(8.14,4.23,3.58,1.28),(6.68,2.61,2.47,.32),
          (6.13,.96,.84,.08)]
    rings=[]
    for j,(x,wide,tall,drop) in enumerate(rows):
        ridge=.14*np.sin(11*a+.42*j)+.12*np.cos(6*a+.12*j)+.17*np.sin(3*a)
        yy=(wide+ridge)*np.sign(u)*np.abs(u)**.86
        zz=(tall+ridge)*np.sign(v)*np.abs(v)**.85
        rings.append(np.stack([x-drop*u*u+ridge,yy,24.52+zz+.32*u],axis=1))
    # Keep the same normals on the border shared by two materials.
    rings=np.array(rings)
    smooth=unit(np.cross(np.roll(rings,-1,axis=1)-np.roll(rings,1,axis=1),np.gradient(rings,axis=0)))
    weight=np.zeros((len(rows),n,8))
    weight[:,:,1]=1
    weight[:,:,4],weight[:,:,5]=1-w,w
    for start,end,tile in [(0,2,MEAT),(2,4,WOUND),(4,7,GUM),(7,9,SOCKET),(9,12,COAL)]:
        k=slice(start,end+1)
        g.rings(rings[k],tile,normals=smooth[k],caps=False,weights=weight[k])
    # A shadowed throat occludes the back of the cranium.
    g.lump((7.21,0,24.52),(3.02,5.8,5.8),COAL,22,12,.026)
    for s in SIDES:
        for i in range(4):
            z=26.13+1.07*i
            g.tube([(2.2,7*s,z-.67,1.04),(6,8.37*s,z-.39,.88),
                    (9.6,8.42*s,z-.21*i,.66),(11.64,6.44*s,z-.23*i,.31)],MEAT if i%2 else WOUND,10,3,.1)
        # Torn strands at the edge of the opening stretch with the bite.
        def stretch(t):return [0,1,0,0,1-t,t,0,0]
        for j in range(2):
            x=11.21+.77*j
            y=s*(6.51+.34*j)
            g.tube([(x,y,28.25,.6),(x-.22,y-s*.34,25.71,.24),
                    (x+.31,y-s*.39,23.43,.18),(x,y,21.01,.51)],GUM,8,3,.05,bind=stretch)

    # Large crooked canines alternate with stumps and split incisors.
    for sign,lengths in [(1,[2.53,3.71,5.78,2.65,3.04,3.72,1.81,3.98,2.8,5.12,3.92,2.25]),
                         (-1,[2.11,4.63,2.49,3.22,1.55,2.46,3.37,2.05,3.27,4.22,1.83])]:
        g.bone='upper_palate' if sign==1 else 'upper_jaw'
        for i,L in enumerate(lengths):
            h=-.946+1.892*i/(len(lengths)-1)
            skew=i*3.94+sign*1.75
            x=14.49-3.09*h*h+.27*sin(skew)
            y=7.56*h
            z=24.52+sign*(5.41*(1-abs(h)**2.74)**.57+.15*cos(skew))+.29*h
            r=.75+.09*sin(skew+.22)+.06*(L>4)
            root=P([x,y,z])
            g.lump(root+sign*Z*.35,(1.12*r,1.31*r,1.22*r),GUM,10,6,.09,phase=skew)
            # Teeth lean out of their sockets, then hook back toward the tongue.
            bend=.67*sin(skew)-.48*h
            offset=.84+.39*cos(1.1*skew)
            g.tube([(*root,r*.92),(x+.42*offset,y+.16*bend,z-sign*.24*L,r),
                    (x+.74*offset,y+.66*bend,z-sign*.59*L,r*.69),
                    (x+offset-.22*L,y+bend,z-sign*L,.13 if L>2.3 else r*.52)],
                   DENTIN,10,3,.085,ref=Y,flat=.88,phase=skew)
        # The inside row grows backwards out of the palate.
        for i in range(10):
            h=(i-4.5)/5.5
            z=24.55+sign*(4.54-1.68*h*h)+.29*h
            x=12.08-2.74*h*h
            y=7.71*h
            L=2.03+.86*sin(2.63*i-sign)
            g.tube([(x,y,z,.52),(x+.46,y-.15*h,z-sign*.49*L,.44),
                    (x+.07,y+.28*cos(i),z-sign*L,.11)],WHITE,8,2,.068)
    # Keep the end of the tongue behind the inner teeth during the bite.
    g.bone='upper_jaw'
    g.lump((9.46,-.3,21.44),(2.32,2.93,1.18),MEAT,17,10,.042)
    for s in SIDES:
        g.lump((10.31,.78*s-.28,22.18),(1.28,.87,.61),GUM,13,8,.054,ry(9))
        g.tube([(3,5.11*s,22,1.39),(6.3,7.1*s,19.47,1.61),(10,6.7*s,18,1.19),
                (13.66,3.52*s,17.34,.76)],WOUND,13,3,.072)
        for i in range(3):
            x=6.93+1.68*i
            y=(8.55-.2*i)*s
            z=20.61-.35*i
            g.tube([(x,y-1.82*s,z+.98,.2),(x,y,z+.84,.22),
                    (x+.5,y,z-.82,.2),(x+.5,y-2.1*s,z-.93,.18)],STEEL,7,2)
    for x,y,z,d in [(13.69,-4.6,18.1,2.55),(14.33,3.2,17.76,1.3),(13.73,4.26,18.22,3.22)]:
        g.tube([(x,y,z,.49),(x+.11,y,z-.75,.27),(x+.16,y,z-d,.15)],WOUND,8,2)
        g.lump((x+.16,y,z-d),(.22,.24,.4),WOUND,8,5,.03)

def sculpt(g):
    legs(g)
    body(g)
    crown(g)
    maw(g)

def pose(t,gait,act):
    q=t*2*pi
    head=xf(NECK,rz(6*sin(q)-8*act)@rx(3*cos(q)+10*act)@ry(2*sin(2*q)-8*act))
    # The mandible swings free of the skull as the sickles leave their guards.
    gape=2.8+2.4*sin(2*q)+17*act**1.45
    out={'head':head,'upper_palate':head,'upper_jaw':mul(head,xf(HINGE,ry(gape)))}
    for s in SIDES:
        for j in SIDES:
            a,b,c=leg(s,j)
            # The opposing diagonal bears weight while a foot comes forward.
            u=(t+.5*(s*j<0))%1
            v=max(0,(u-.59)/.41)
            d=P([TRAVEL*(.295-u+v-sin(v*2*pi)/(2*pi)),s*1.8*sin(pi*v)**2,5*sin(pi*v)**2])*gait
            foot=c+d
            l=np.linalg.norm(foot-a)
            n=unit(foot-a)
            dot=(l*l+(b-a)@(b-a)-(c-b)@(c-b))/(2*l)
            knee=a+n*dot+unit(b-a-((b-a)@n)*n)*np.sqrt((b-a)@(b-a)-dot*dot)
            k=f'{s}_{j}'
            out['lower_coxa'+k]=xf(a,axis(b-a,knee-a))
            out['lower_pin'+k]=xf(b,axis(c-b,foot-knee),knee-b)
            out['lower_foot'+k]=xf(shift=d)
        out[f'upper_vial{s}']=xf((-9,10*s,28),ry(3.5*sin(q+s)+5*act))
        shoulder=xf((0,8*s,14),ry(4*sin(q)*s+25*act)@rx(-s*(8+3*act)))
        arm=mul(shoulder,xf((-5,17*s,23),ry(-39*act+5*sin(q+s))))
        # Delay one blade so the scalpels do not strike together.
        out[f'upper_arm{s}']=shoulder
        out[f'upper_radius{s}']=arm
        out[f'upper_blade{s}']=mul(arm,xf((10,20*s,14),ry(-78*act+11*act*s*sin(q)+5*sin(q+s))))
    m=xf()
    for i in range(6):
        m=mul(m,xf((-5-i*3.32,0,-6),rz(3*sin(q-.49*i))@ry(1.8*sin(q*2-i*.51)+3.2*act)))
        out[f'lower_sac{i}']=m
    return out
