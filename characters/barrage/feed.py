"""The two cartridge carousels, outlets and flexible feed spans on Barrage."""
from geometry import *
from motion import shoulder,LIFT_LINK,FEED_LINK,EYE,STANDOFF,inlet,LINKS,CARRIERS

def primer(g,c,r,R,sides):
    # A stamped head, with a nickel center and a brass rim.
    a=np.arange(sides)*2*pi/sides
    d=np.c_[np.cos(a),np.sin(a)]
    g.polygon(c+r*d@R[:,:2].T,PRIMER,.5+d*.45,normal=R[:,2])

def cartridge(g,c,R,r=1.,length=7.9,exposed=True,marked=False):
    # Case axis along local Z. The crown only needs the outer half of
    # each round. The feed belts are visible from both sides.
    tile=BAND if marked else CASE
    n=([8,6,5] if exposed else [5,4,3])[g.level]
    a=np.linspace(0.,2*pi,n+1) if exposed else np.linspace(-.53*pi,.53*pi,n+1)
    radial=np.c_[np.cos(a),np.sin(a),np.zeros_like(a)]@R.T
    z=R[:,2]
    rows=[(0.,1.),(.6,.94),(.68,.635),(.765,.61),(1.,.074)]
    if exposed and g.level==0:
        rows=[(0.,1.02),(.102,1.02),(.149,.925)]+rows[1:-1]+[(.865,.443),(1.,.074)]
    if g.level==2:rows=[(0.,1.),(.59,.94),(.72,.62),(1.,.082)]
    if exposed:rows=rows[:-1]
    v=[];ns=[];uv=[]
    for h,t in rows:
        v.extend(c+z*((h-.42)*length)+radial*t*r)
        ns.extend(radial+z*(.46 if h>.76 else .14 if h>.58 else 0))
        uv.extend([(u,h) for u in np.linspace(0,1,n+1)])
    q=(np.arange(len(rows)-1)[:,None]*(n+1)+np.arange(n)[None,:]).reshape(-1,1)
    g.emit(v,np.vstack((q+[0,1,n+2],q+[0,n+2,n+1])),texture(tile,uv),ns)
    if exposed:
        primer(g,c-z*(.42*length),r*rows[0][1],R@rx(180),n)
        # Use a single tip. A tiny cap polygon can collapse on the MD3 grid.
        last=np.array(v[-n-1:])
        tip=c+.58*length*z
        g.emit(np.vstack((last,tip)),[(i,i+1,n+1) for i in range(n)],
               texture(tile,uv[-n-1:]+[(.5,1.)]),np.vstack((radial+.55*z,z)))

def crown(g):
    # Rounds face inward, with the narrow tips at the central divider.
    g.bone='rim'
    ax=rx(90)
    g.spin([0.,0.,0.],[(-8.5,24.3),(8.5,24.3)],BLACK,ax,64,False)
    g.spin([0.,0.,0.],[(-.51,24.14),(-.32,25.88),(.32,25.88),(.51,24.14)],BLUED,ax,52,False)
    for s,k in [(-1,'port'),(1,'star')]:
        g.bone=k+'rack'
        for j in range(48):
            a=(j+.25*s)*2*pi/48.
            u=cos(a)*X+sin(a)*Z
            R=np.column_stack((u,np.cross(-Y*s,u),-Y*s))
            cartridge(g,24.32*u+4.79*s*Y,R,1.335,7.34,False,j%6==0)
    g.bone='rim'

def indexing_plate(g,s,R):
    # Primer heads sit just below the outer retaining ring.
    g.drum(s*18.05*Y,7.87,1.38,BLUED,R,34,cap='end')
    g.trim(s*18.93*Y,7.51,.38,.34,TARNISH,R,32)
    count=12
    for j in range(count):
        a=(j+.5)*2*pi/count
        p=5.55*(X*cos(a)+Z*sin(a))+18.94*s*Y
        if not g.level:g.drum(p,1.39,.59,BLACK,R,9,cap=False)
        if g.level<2:g.drum(p,1.142,.82,BRASS,R,8,cap=False)
        primer(g,p+(.41 if g.level<2 else .03)*s*Y,1.14,R,[8,6,6][g.level])
    g.trim(s*19.04*Y,4.12,.34,.41,IRON,R,28)
    g.box([5.39,19.32*s,0.],[4.45,.92,.89],TEAM)
    g.drum([6.34,19.83*s,0.],.49,.36,STEEL,R,6,cap='end')

def tray(g,s,k):
    # Cut down the old pan into a feed cover. A side shoe seats the
    # swivel at the end of the exposed span and moves with the action.
    center=np.array([.51,0.,4.3])
    g.spin(center,[(-.69,3.58),(.01,5.94),(.27,6.3),(1.44,6.27),(1.85,5.73)],PAINT,I,28)
    g.trim(center+1.42*Z,6.45,.56,.47,STEEL,I,28)
    g.drum(center+2.09*Z,1.99,.87,IRON,I,18,cap='end')
    g.drum(center+2.63*Z,.96,.69,BRASS,I,6,cap='end')
    for j in range(10):
        if j in ([7,8] if s<0 else [2,3]):continue
        r=rz(j*36.)
        g.strut(center+r@np.array([1.83,0.,1.85]),center+r@np.array([5.25,0.,1.85]),.26,IRON,6,cap='end')
    p=inlet(s)
    g.box(p-3.42*s*Y,[4.32,7.36,3.58],BLUED)
    g.box(p-3.42*s*Y+2.01*Z,[4.73,7.82,.73],TEAM)
    g.box(p-3.42*s*Y+2.43*Z,[1.36,5.86,.21],BLACK)
    g.drum(p-1.16*s*Y,1.91,2.68,IRON,rx(-s*90),12,cap='end')
    for i in [-1.,1.]:
        g.drum(p-4.76*s*Y+2.4*Z+1.61*i*X,.39,.42,STEEL,I,6,cap='end')

def bearing(g,c,s,r,depth):
    """Shouldered pin with a bright washer and a dark hex socket."""
    R=rx(-90*s)
    Yout=Y*s
    g.drum(c,r,depth*2.,BLUED,R,15)
    face=c+Yout*depth
    if g.level<2:
        g.drum(face+.12*Yout,r*.86,.42,TARNISH,R,12,cap='end')
    g.drum(face+.27*Yout,r*.63,.77,STEEL,R,9,cap='end')
    g.drum(face+.69*Yout,r*.45,.42,BRASS,R,6,cap='end')
    if not g.level:g.drum(face+.89*Yout,r*.235,.14,BLACK,R,6,cap='end')

def returns(g,names,k,s):
    """A continuous helical spring. Only the spacing of the turns changes."""
    for bone,at in [('lift',LIFT_LINK*(1.-EYE)),('chute',FEED_LINK*EYE)]:
        g.bone=k+bone
        p=at*X
        d=s*Y
        R=rx(-90*s)
        g.drum(p+2.91*d,.75,2.99,IRON,R,9,cap=False)
        g.drum(p+4.36*d,.98,.45,STEEL,R,10,cap='end')
        if not g.level:g.drum(p+4.63*d,.54,.43,BRASS,R,6,cap='end')
    # Both spring bones have the same local axes and are attached to
    # the pins above. Bind one ring of wire at a time along their chord.
    a,b=[names.index(k+'spring_'+i) for i in ('heel','toe')]
    turns,n,m=[(6,9,5),(6,7,4),(5,6,4)][g.level]
    t=np.linspace(0.,1.,turns*n+1)
    phi=t*turns*2*pi*s
    radial=np.c_[t*0,s*np.cos(phi),np.sin(phi)*s]
    r2=unit(np.cross(unit(.3*X+s*np.cross(X,radial)),radial))
    q=np.arange(m)*2*pi/m
    ns=radial[:,None,:]*np.cos(q[:,None])+r2[:,None,:]*np.sin(q[:,None])
    v=.82*radial[:,None,:]+[.235,.275,.308][g.level]*ns
    u=.038+t*.924
    w=np.array([[a,b,0,0,1.-h,h,0.,0.] for h in u])
    g.rings(v,BRASS,ns,caps=False,weights=np.repeat(w[:,None,:],m,axis=1))

def suspension(g,names):
    # The fixed inlet is set through the shell. Its retaining ring stays
    # still relative to the coil even when the magazine is turning.
    for s,k in [(-1,'port'),(1,'star')]:
        R=rx(-90*s)
        d=Y*s
        g.bone='rim'
        c=shoulder(s)
        g.spin(c,[(-11.65,3.36),(-4.82,4.93),(-3.54,4.4)],IRON,R,16,cap='end')
        if g.level<2:g.trim(c-3.4*d,4.41,.46,.83,COPPER,R,16)
        g.spin(c,[(-3.66,3.46),(-2.48,3.16),(-.18,1.61)],GREASE,R,13,cap=False)
        if g.level<2:
            for j in range(6 if not g.level else 4):
                u=ry((60 if not g.level else 90)*j+18)@X
                g.drum(c+3.96*u-3.42*d,.41,.59,BRASS,R,6,cap='end')

        # The first lever forks over the narrower moving chute. Keep a
        # dark gap at the ends, so the inner tongue can be seen swinging.
        g.bone=k+'lift'
        a=LIFT_LINK
        g.drum(.5*a*X,1.34,a-2.23,BLUED,FWD,8,cap=False)
        for f in (-1,1):
            g.hull(f*1.67*Y,[(.12, .48,2.28),(2.64,.48,1.8),
                              (a-2.,.48,1.62),(a,.48,1.89)],TEAM,.27,FWD)
        if g.level<2:
            g.box(.5*a*X+2.17*d,[a-4.8,.22,1.4],IRON,b=.42)
            g.box(.5*a*X+2.33*d,[a-6.28,.22,.48],STEEL)
        bearing(g,np.zeros(3),s,2.81,2.29)
        bearing(g,a*X,s,2.34,2.26)

        # One continuous arm reaches the ball at the center of the guide.
        # Steel rails and a recessed inspection strip break up the casting.
        g.bone=k+'chute'
        b=FEED_LINK
        g.hull([0.,0.,0.],[(.45,1.,1.75),(3.22,1.,1.54),(4.1,1.42,1.99),
                           (b-3.6,1.42,1.94),(b-.24,1.13,1.64)],PAINT,.29,FWD)
        if g.level<2:
            g.box(.5*b*X+1.43*d,[b-7.23,.35,2.13],BLACK,b=.38)
            g.box(.5*b*X+1.61*d,[b-8.02,.24,1.54],BLUED)
            for j in [-1.,1.]:
                g.strut(3.38*X+1.87*j*Z,(b-2.93)*X+1.85*j*Z,.39,STEEL,8)
                g.drum((.5*b+4.61*j)*X+1.81*d,.43,.32,BRASS,R,6,cap='end')
        # The bearing surface of the wrist is spherical. The guide on the
        # upper mesh is free to bank independently of the elbow plane.
        g.spin(b*X,[(-2.64,1.35),(-1.65,2.57),(0.,3.04),
                    (1.65,2.57),(2.64,1.35)],IRON,R,14,cap=False)
        returns(g,names,k,s)

def belts(g,names):
    for s,k in [(-1,'port'),(1,'star')]:
        R=rx(-90*s)
        g.bone=k+'link0'
        # Pivot around the pin itself. Two bright shoes cradle the
        # reversed cartridges, with a shorter lip above the case heads.
        g.hull([.87,0.,-.44],[(-3.55,1.07,1.79),(-2.86,1.35,2.08),
                (2.81,1.32,2.06),(3.15,1.11,1.86)],TEAM,.31)
        g.box([2.1,0.,-.41],[.36,3.25,6.83],BLACK)
        for j in [-1,1]:
            g.box([1.1,0.,j*3.6-.5],[3.54,4.62,.54],STEEL)
            # Replace the flat glare of the upper skid with the inspection
            # recess, leaving its polished rim visible at grazing angles.
            if j==1 and g.level<2:
                g.box([1.08,0.,3.38],[2.77,3.94,.27],BLUED,b=.35)
                g.box([1.1,0.,3.54],[.46,2.73,.10],BLACK)
                if g.level==0:
                    for a in [-1.,1.]:
                        g.drum([.29,1.37*a,3.55],.284,.21,BRASS,I,6,cap='end')
        bearing(g,np.zeros(3),s,2.63,2.56)
        g.bone=k+'link'+str(LINKS+1)
        g.box([.43,0.,.21],[4.14,3.37,7.43],IRON)
        g.box([.47,0.,3.9],[4.42,3.9,.81],TEAM)
        g.box([.82,0.,-3.27],[4.06,3.9,.61],STEEL)
        g.drum([.25,1.90*s,0.],1.54,.63,BLUED,R,12,cap='end')
        g.drum([.25,2.42*s,0.],1.08,.62,BRASS,R,6,cap='end')
        g.drum([.25,2.81*s,0.],.57,.25,BLACK,R,6,cap='end')
        # Continuous backing web bound to the same stations as the brass.
        # Each ring is authored in the frame of its own link.
        a=np.arange(4)*pi/2+pi*.25
        d=np.c_[np.zeros(4),np.cos(a),np.sin(a)]
        labels=[k+'link'+str(j) for j in range(LINKS+2)]
        rings=np.tile(d*[1.,1.24,1.35],(len(labels),1,1))
        weights=np.repeat(np.array([[names.index(label),0,0,0,1.,0.,0.,0.] for label in labels])[:,None,:],4,axis=1)
        g.rings(rings,BLUED,normals=np.tile(d,(len(labels),1,1)),caps=False,weights=weights)
        for j in range(CARRIERS):
            g.bone=k+'case'+str(j)
            cartridge(g,np.zeros(3),rx(180),.974,7.42,marked=j%3==0)
            if g.level==0:
                g.drum([0.,0.,.065],1.09,1.72,BLUED,I,8,cap=False)
                # Worn hinge pin on the outside of a dark link.
                g.drum([0.,1.07*s,.06],.36,.28,STEEL,R,5,cap='end')
