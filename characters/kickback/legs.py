"""Kickback. A welded cradle, four walking beams per side and nested rams."""
from geometry import *
from motion import ANKLE,FEMUR,LEGS,lower,BARREL,EXTENDER

# Swatches on the workshop atlas unused by the head and upper assemblies.
RAM_PLATE,VENT,PISTON=LIGHT,MOUTH,SOLE

def axis(d):
    return facing(d,Y if abs(unit(d)[1])<.94 else X)

def strand(g,points,rad,tile,n=7,steps=2,bind=None,rough=.09):
    g.tube([(*p,r) for p,r in zip(points,np.broadcast_to(rad,len(points)))],tile,n,steps,rough,bind=bind)

def casing(g,rows,tile,edge=.35,R=I,front=None,caps=(False,False)):
    """Eight hard shoulders. Leave hidden ends open inside their bearings.

    UVs on each wall follow the length of the extrusion. Only authored
    face plates split the perimeter on the small meshes.
    """
    rings=[]
    for z,x,y,*rest in rows:
        a,b=(rest+[0.,0.])[:2]
        d=min(x,y)*edge
        xy=[(x,d-y),(x,y-d),(x-d,y),(d-x,y),(-x,y-d),(-x,d-y),(d-x,-y),(x-d,-y)]
        rings.append(np.array([(u+a,v+b,z) for u,v in xy])@R.T)
    rings=np.array(rings)
    m,n=rings.shape[:2]
    # For the lower budgets, wrap the inconspicuous sides in one strip.
    if g.level>0:
        strip=np.concatenate((rings[:,1:],rings[:,:1]),axis=1) if front is not None else np.concatenate((rings,rings[:,:1]),axis=1)
        w=strip.shape[1]
        uv=np.array([(j/(w-1),1-k/(m-1)) for k in range(m) for j in range(w)])
        faces=[]
        for k in range(m-1):
            for j in range(w-1):
                i=k*w+j
                faces.extend(((i,i+1,i+1+w),(i,i+1+w,i+w)))
        ns=unit(np.cross(np.roll(rings,-1,axis=1)-np.roll(rings,1,axis=1),np.gradient(rings,axis=0)))
        ns=np.concatenate((ns[:,1:],ns[:,:1]),axis=1) if front is not None else np.concatenate((ns,ns[:,:1]),axis=1)
        g.emit(strip.reshape(-1,3),faces,texture(tile,uv),ns.reshape(-1,3))
    for j in range(n if not g.level else int(front is not None)):
        p=rings[:,[j,(j+1)%n]].reshape(-1,3)
        t=front if front is not None and j==0 else tile
        uv=[(u,1-k/(m-1)) for k in range(m) for u in (0,1)]
        faces=[f for i in range(0,len(p)-2,2) for f in ((i,i+1,i+3),(i,i+3,i+2))]
        g.emit(p,faces,texture(t,uv))
    for flag,ring in zip(caps,[rings[0][::-1],rings[-1]]):
        if flag:
            q=(ring@R)[:,:2]
            g.polygon(ring,tile,(q-q.min(0))/np.ptp(q,axis=0))

def beam(g,i):
    # Flanged root pin. The slate-steel box section widens around the
    # shoulders and narrows toward the end of the forged boom.
    g.bone=f'hip{i}'
    g.spin([0.,0.,0.],[(-4.65,3.76),(-3.77,4.95),(3.77,4.95),(4.65,3.76)],IRON,rx(90),12)
    for side in (-1,1):
        g.drum([0.,side*4.59,0.],2.97,.65,BRASS,rx(90),9)
        if g.level<2:g.drum([0.,side*4.96,0.],1.84,.76,STEEL,rx(90),6)
    rows=[(1.67,3.48,3.55),(5.45,4.37,4.65,.14),(10.91,4.23,4.55,.28),
          (19.22,3.12,3.65,.14),(FEMUR,2.96,3.41)]
    casing(g,rows,GRIP,.37,rz(180),RAM_PLATE)
    # Tension flange and two curved supply lines clipped to the upper rail.
    if g.level<2:
        casing(g,[(3.16,.42,2.72,3.32),(7.42,.68,3.11,4.04),(19.79,.49,2.74,3.03),
                    (22.4,.33,2.34,2.82)],STEEL,.43)
    for s in (-1.,1.):
        strand(g,[[-2.35,1.72*s,1.81],[-5.13,1.92*s,4.64],[-5.61,1.88*s,10.52],
                      [-4.99,2.18*s,16.7],[-3.08,1.93*s,22.6]],.58,CABLE if s<0 else BRASS,6,2,rough=0.)
    if not g.level:
        # A saddle around the hydraulic lines and straps down each flank.
        casing(g,[(9.15,.93,3.03,-5.44),(10.39,.92,3.,-5.44)],ALLOY,.38,caps=(True,True))
        for s in (-1.,1.):
            casing(g,[(5.24,2.23,.31,-.23,4.51*s),(10.7,2.32,.39,-.08,4.55*s),
                      (18.93,1.78,.27,-.03,3.61*s)],IRON,.37,caps=(True,True))
            g.drum([-.18,s*5.02,8.3],.71,.44,STEEL,rx(90),6)

def joint(g,i):
    g.bone=f'knee{i}'
    # Thick axle on transverse journals. Each bearing has a recessed
    # locking plate and a six-sided cap with a central socket.
    quality=g.level
    g.level=min(1,quality)
    g.spin([0.,0.,0.],[(-4.99,4.77),(-3.98,5.56),(3.98,5.56),(4.99,4.77)],IRON,rx(90),16,False)
    for s in (-1.,1.):
        r=rx(-90*s)
        g.spin([0.,0.,0.],[(4.84,4.97),(5.58,4.91),(5.94,4.37)],ENAMEL,r,14,True)
        g.drum([0.,s*5.94,0.],3.13,.34,RUBBER,r,12)
        g.drum([0.,s*6.28,0.],2.41,.88,STEEL,r,6)
        # Flush black socket at distance, extruded lip in close shots.
        if quality==0:g.drum([0.,s*6.76,0.],1.16,.16,BLACK,r,6)
        else:
            corners=np.arange(6)*2*pi/6
            g.polygon(np.c_[1.16*np.cos(corners),1.16*np.sin(corners),np.full(6,6.79)]@r.T,BLACK)
    g.level=quality
    # An outward-facing knuckle guard shields the first cylinder. The
    # short hazard panel is inset between the cheek plates.
    end=BARREL[i%4]
    casing(g,[(2.24,3.75,3.88),(5.32,4.71,4.84,.33),(end-4.4,4.21,4.05,.16),
              (end-2.5,3.08,3.67)],ALLOY,.32,rz(180),RAM_PLATE)
    casing(g,[(5.48,4.88,4.96,.35),(9.09,4.62,4.64,.28)],GRIP,.34,rz(180),HAZARD,
           caps=(True,True))
    g.spin([0.,0.,0.],[(end-4.17,3.31),(end-1.97,3.38),(end-1.53,3.98),
                        (end-.44,3.97),(end,3.43)],GUN,I,12,True)
    if g.level<2:
        g.drum([0.,0.,end-1.32],4.03,.51,BRASS,I,12)
        for side in (-1,1):
            # Sloping rail, driven into the face of the knee guard and
            # bolted against the taper of the cylinder.
            casing(g,[(3.02,1.,.55,-2.06,4.08*side),(6.06,1.45,.65,-2.79,4.15*side),
                      (end-2.86,.96,.49,-2.06,3.16*side)],IRON,.32,caps=(True,True))
            if not g.level:g.drum([-2.65,side*4.86,7.08],.66,.48,STEEL,rx(90),6)
    # The two nested stages translate on the same line. The first seal
    # moves at half speed. Its chromed shaft disappears inside the armor.
    g.bone=f'sleeve{i}'
    half=EXTENDER[i%4]
    g.spin([0.,0.,0.],[(-half,2.71),(half-1.68,2.71),(half-1.34,3.06),
                         (half-.28,3.06),(half,2.61)],PISTON,I,12,True)
    g.drum([0.,0.,half-.95],3.11,.84,BRASS,I,12)
    g.bone=f'rod{i}'
    g.spin([0.,0.,0.],[(-end,1.96),(0.,1.96)],STEEL,I,10,False)
    g.drum([0.,0.,-3.41],2.65,1.48,GUN,I,10)
    g.drum([0.,0.,0.],3.28,7.24,IRON,rx(90),12)
    for s in (-1.,1.):
        g.drum([0.,s*3.68,0.],2.21,.67,BRASS,rx(90),8)
        if g.level<2:g.drum([0.,s*4.15,0.],1.12,.51,STEEL,rx(90),6)

def foot(g,i):
    g.bone=f'pad{i}'
    # An armored yoke rocks on the ankle pin. The flat rubber rim is shared
    # by all detail levels and extends under two carbide ripping teeth.
    casing(g,[(0.,5.27,3.59,1.53),(1.14,5.39,3.94,1.55),(1.91,5.22,3.87,.80)],
           RUBBER,.48,caps=(True,True))
    casing(g,[(1.49,5.55,3.66,1.48),(2.87,5.43,3.63,1.42),
              (4.12,3.65,3.21,.48),(ANKLE,2.13,2.81)],GRIP,.38,caps=(False,True))
    for s in (-1,1):
        casing(g,[(.11,1.51,1.43,7.25,1.65*s),(1.65,1.97,1.56,6.28,1.73*s),
                  (3.7,1.72,1.39,4.04,1.63*s),(4.67,.82,1.19,2.33,1.39*s)],
               STEEL,.29,caps=(True,True))
        if not g.level:g.drum([3.37,1.61*s,4.21],.62,.48,IRON,ry(24),6)

def chassis(g):
    names=list(lower('STOMP',0))
    g.bone='chassis'
    # Recess the rotating waist bearing into a two-tiered load spreader.
    casing(g,[(-17.23,10.68,10.86),(-14.94,15.4,15.7),(-10.18,17.74,17.54),
              (-6.69,16.71,16.19),(-4.47,11.84,12.21)],PANTS,.63,caps=(True,True))
    g.drum([0.,0.,-15.26],13.98,2.29,IRON,I,18)
    g.spin([0.,0.,0.],[(-6.34,14.88),(-4.14,14.07),(-3.54,13.13),(-2.85,10.56),
                        (-1.36,10.61),(-.96,9.73)],IRON,I,22)
    g.drum([0.,0.,-3.66],13.63,.72,BRASS,I,20)
    g.drum([0.,0.,-1.88],10.86,.59,STEEL,I,20)
    for s in (-1,1):
        # Two sloping cheek plates funnel the suspension mounts toward
        # the waist. These sit on either side of the tooth-ring speaker.
        casing(g,[(-8.56,6.42,4.88,2.24,s*11.12),(-4.11,6.6,4.12,1.55,s*10.88),
                  (.83,5.22,2.47,.44,s*10.81),(4.58,3.91,1.66,-.06,s*10.37)],
               GRIP,.43,front=VENT,caps=(True,True))
        if g.level<2:
            strand(g,[[-12.43,s*8.76,-8.11],[-10.21,s*11.94,-2.53],[-6.86,s*12.23,1.17],
                      [-3.13,s*10.92,1.21]],1.19,CABLE,8,2,rough=.0)
            g.box([.12,s*12.84,-.43],[6.97,1.11,2.39],ALLOY,rx(s*15),b=.27)
            for x in (-2.,2.):g.drum([x,s*13.4,-.32],.69,.76,STEEL,rx(90),6)
        # Front bumper and rear cooling intake, protected between hip pins.
        r=rz(90-90*s)
        g.box([s*17.11,0.,-10.33],[2.61,9.93,6.23],STEEL,r,b=.37)
        g.box([s*18.42,0.,-10.33],[1.04,8.87,5.04],IRON,r,b=.26,front=VENT)
        if g.level<2:
            for y in (-2.62,0.,2.62):g.box([s*18.97,y,-10.44],[.33,1.41,1.94],HOT,r,b=.28)
        else:
            for y in (-2.62,0.,2.62):g.plate([s*19.08,y,-10.44],1.38,1.94,HOT,r@FWD)
    for i in LEGS:
        beam(g,i)
        joint(g,i)
        foot(g,i)
    return list(g.batches('strider',names))
