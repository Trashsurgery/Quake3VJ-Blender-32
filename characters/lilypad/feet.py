"""Five-toed feet with a rounded heel, webbed forefoot and flat contact pads."""
from math import pi, sin, cos, sqrt
import numpy as np
from geometry import TOE, unit
from webbing import Surface, boundary

# Trace both sides of the ankle bend. The short inside arc follows the
# instep while the longer outside arc comes round the heel to the sole.
# Dorsal X/Z, plantar X/Z, lateral centre and radius, coat and foot weights.
SECTIONS=[
    ( 1.23,-12.05, -5.22,-12.05, 4.84,3.32,.40,0.),
    ( .22,-14.38, -5.52,-14.23, 6.36,2.83,.23,0.),
    (-.66,-17.04, -5.51,-16.97, 6.79,2.46,.05,.05),
    (-.18,-18.84, -4.96,-19.13, 6.56,2.44,0.,.26),
    ( .54,-20.12, -3.98,-21.13, 6.32,2.18,0.,.54),
    (1.22,-20.91, -3.36,-23.01, 6.17,2.10,0.,.83),
    (2.04,-21.38, -2.15,-23.91, 6.13,2.29,0.,1.),
    (2.92,-21.68,  -.27,-23.98, 6.25,2.79,0.,1.),
    (3.63,-21.98,  2.36,-23.86, 6.53,3.05,0.,1.),
    (4.26,-22.33,  4.06,-23.56, 6.88,3.38,0.,1.)]

# Pad centre in plan view, width scale, and drift through the middle joint.
TOES=[(6.90,2.64,.91,-.17),(9.20,5.07,1.,-.13),(10.91,7.50,1.045,.13),
      (10.00,9.93,1.,.23),(7.65,12.36,.955,.34)]

def foot(g,side,label):
    g.bone='ankle'+label
    bones=[g.names.index(key) for key in ('coat',g.bone,'foot'+label)]
    def bind(coat,plant):
        return [*bones,0,coat,1.-coat-plant,plant,0.]
    planted=bind(0.,1.)
    surf=Surface()
    across,depth=[(3,3),(2,2),(1,2)][g.level]
    rim=boundary(across*5,depth)
    prev=None
    for k in range(len(SECTIONS)):
        if g.level==2 and k==1:continue
        dx,dz,px,pz,y,r,coat,plant=SECTIONS[k]
        blend=max(0.,(k-6)/3.)
        ring=[]
        for i,j in rim:
            u=i/(2.5*across)-1.
            v=2.*j/depth-1.
            l=u*sqrt(1.-(.36-.328*blend)*v*v)
            h=v*sqrt(1.-(.70-.46*blend)*u*u)
            # Carry five low ridges up the back of the foot. Recess the
            # web margins and sweep the short outer toes toward the ankle.
            ridge=cos(5*pi*u)*blend
            x=(px+dx+(dx-px)*h)*.5-blend*(1.34*l*l-.12*ridge)
            z=(pz+dz+(dz-pz)*h)*.5+.087*ridge*max(h,0.)
            ring.append(surf.add(np.array([x,y+r*l,z]),l,h,.053+.038*k,.22+.15*blend,bind(coat,plant)))
        if prev is None:
            centre=np.array([.5*(dx+px),y,.5*(dz+pz)])
            surf.close(ring[::-1],surf.add(centre,0.,0.,.004,0.,bind(coat,plant)))
        else:surf.join(prev,ring)
        prev=ring

    # Each shared column becomes the side wall of two adjacent toes.
    bases=dict(zip(rim,prev))
    for i in range(across,5*across,across):
        lo,hi=(surf.points[bases[i,j]] for j in [0,depth])
        for j in range(1,depth):
            v=j/depth
            point=lo+v*(hi-lo)+[.35,0.,.04]
            bases[i,j]=surf.add(point,i/(2.5*across)-1.,2*v-1.,.417,.44,planted)

    contour=boundary(across,depth)
    angles=(2*np.arange(len(contour))-across)*pi/len(contour)-pi*.5
    for toe,(x,y,scale,drift) in enumerate(TOES):
        ring=[bases[i+across*toe,j] for i,j in contour]
        root=np.mean([surf.points[i] for i in ring],axis=0)[:2]
        end=np.array([x,y])
        axis=unit(end-root)
        lateral=np.array([-axis[1],axis[0]])
        width=.87*scale
        neck=end-1.40*width*axis
        def section(center,cross,r,z,thick,phase,relax):
            row=[]
            for a in angles:
                u,v=cos(a),sin(a)
                xy=center+r*cross*u
                # The ventral surface spreads on the floor. Rounding and
                # flattened contact are built into the same skin as the toe.
                sole=max(0.,-v)**3*np.exp(-((phase-.846)/.092)**2)
                height=max(-23.987,z+thick*v-.255*sole)
                row.append(surf.add(np.array([*xy,height]),.62*u+.17*(toe-2),v,phase,relax,planted))
            surf.join(ring,row)
            return row
        # Splay the shafts progressively. Leave a slight rise over the joint.
        shaft=[(.24,.628,-23.005,.50,.462),(.51,.496,-23.09,.444,.522),
               (.75,.475,-23.055,.46,.586),(1.,.426,-23.255,.388,.659)]
        for idx in ((0,2,3) if g.level==2 else range(4)):
            t,r,z,h,phase=shaft[idx]
            pos=(1.-t)*root+t*neck+drift*sin(pi*t)*lateral
            cross=unit((1.-t)*np.array([0.,1.])+t*lateral)
            ring=section(pos,cross,r*scale,z,h*scale,phase,.30 if idx==0 else .11)
        # Continue each shaft into a broad disc with a shallow trailing lip.
        pad=[(-.79,.745,-23.32,.45,.73),(-.29,.983,-23.385,.54,.802),
             (.25,1.01,-23.39,.54,.866),(.73,.79,-23.39,.465,.924),(.99,.416,-23.36,.27,.965)]
        for idx in range(5 if g.level==0 else 4):
            d,r,z,h,phase=pad[idx]
            ring=section(end+width*d*axis,lateral,r*width,z,h,phase,.135)
        tip=np.array([*(end+1.108*width*axis),-23.36])
        surf.close(ring,surf.add(tip,.17*(toe-2),0.,.993,.04,planted))
    surf.emit(g,32+TOE,np.zeros(3),side)
