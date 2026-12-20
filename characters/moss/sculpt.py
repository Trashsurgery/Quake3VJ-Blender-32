"""An oversized, unarmoured male White's tree frog. X points towards the snout."""
from math import pi,sin,cos
import numpy as np
from geometry import (X,Y,Z,I,rx,ry,rz,unit,Geometry,texture,JADE,BELLY,WEB,TOE,
                      PADS,THROAT,MOSS,SPOT,FLANK,SPECKLE)
from face import skull,SCALE,SIDES,EDGE,BRIDGE,PIVOT,edge_normals,RADII
from rig import TIP,CALL_TIP,sac_weights,LEGS,FRONT,REAR,SECTIONS,hinge,arc_offset

REAR_JOIN=-24.4
REAR_RADIUS=.47
REAR_V=.57*(REAR_JOIN+39.)/(PIVOT[0]+BRIDGE*SCALE+39.)

def haunch(g,rows,ns,weights,phi):
    """One disk from the hindmost point to the full-width flank.

    Space the bands by distance along the skin. The center and each
    circular band share their vertices all the way round, including the
    old seam under the belly.
    """
    m,n=rows.shape[:2]
    pole=np.array([-39.23,0.,-9.09])
    travel=np.linalg.norm(np.diff(rows,axis=0,prepend=np.broadcast_to(pole,(1,n,3))),axis=2)
    reach=np.cumsum(travel.mean(axis=1))
    radial=np.stack([np.sin(phi),np.cos(phi)],axis=1)
    st=.5+REAR_RADIUS*(reach/reach[-1])[:,None,None]*radial
    pts=np.vstack([rows.reshape(-1,3),pole])
    normal=np.vstack([ns.reshape(-1,3),-X])
    skin=np.vstack([weights.reshape(m*n,-1),weights[0,0]])
    uv=texture(SPOT,np.vstack([st.reshape(-1,2),[.5,.5]]))
    a=np.arange((m-1)*n)
    b=a-a%n+(a+1)%n
    j=np.arange(n)
    tri=np.vstack([np.c_[a,b,b+n],np.c_[a,b+n,a+n],
                   np.c_[np.full(n,m*n),(j+1)%n,j]])
    g.emit(pts,tri,np.c_[uv,skin],normal)

def mantle(g):
    """Unbroken back, shoulders, flanks and cream belly, ending just behind the eyes."""
    g.bone='mantle'
    k=[11,8,6][g.level]
    # Follow one side from the belly midline to the crown, then mirror.
    j=np.linspace(0.,1.,k+1)[:-1]
    edge=EDGE*SCALE+PIVOT[1:]
    low=np.array([(0,-17.25),(7.85,-16.53),(14.28,-13.7),(17.61,-9.6),
                  (18.74,-4.4),(18.58,1.81),(17.94,6.41),edge[0]])
    lower=np.stack([np.interp(j,[0,.19,.39,.55,.71,.85,.944,1.],q) for q in low.T],axis=1)
    end=np.vstack([lower,edge])
    # Ease the side of the ribcage into the narrower head.
    theta=np.r_[np.linspace(-pi/2,.31,k+1)[:-1],
                [.31,.36,.41,.503,.606,.703,.813,.943,1.087,1.24,1.405,pi/2]]
    n=2*(k+len(EDGE)-1)
    def both(p):
        return np.vstack([p,p[-2:0:-1]*[1,-1,1]])
    # x, width, top and bottom. The back slopes gradually into the crown.
    sections=[(-39.,2.22,-6.66,-11.51),(-38.,6.31,-3.43,-14.35),
              (-36.,10.84,.94,-16.81),(-33.,13.92,4.32,-18.55),
              (-29.,16.96,7.57,-19.96),(REAR_JOIN,19.69,11.06,-21.05),
              (-19.,21.54,13.94,-21.87),(-14.,22.74,15.83,-22.14),
              (-9.,23.13,16.94,-21.62),(-5.,23.18,17.78,-20.76),
              (-1.,22.93,18.98,-19.6),(2.,22.81,19.91,-18.65),
              (4.6,22.74,20.53,-17.84),(PIVOT[0]+BRIDGE*SCALE,22.84,edge[-1,1],low[0,1])]
    rings,weights,uv=[],[],[]
    def add(x,p,weight,v,full=None):
        row=both(np.c_[np.full(len(theta),x),p])
        rings.append(row)
        if full is None:
            attrs=np.tile([1.-weight,weight,0.,0.,0.,0.],(n,1))
        else:
            attrs=sac_weights(row,both(full))
        weights.append(attrs)
        half=np.r_[np.linspace(0,.28,k+1)[:-1],.5-.22*RADII]
        uv.append(np.c_[np.r_[half,1.-half[-2::-1]],np.full(n+1,v*.57)])
    def smooth(x):
        t=np.clip(x,0.,1.)
        return t*t*(3.-2.*t)
    for x,w,top,bot in sections:
        v=(x-sections[0][0])/(sections[-1][0]-sections[0][0])
        blend=smooth((x+17.)/23.69)
        p=np.c_[w*np.cos(theta),(bot+top)*.5+(top-bot)*.5*np.sin(theta)]
        target=end.copy()
        target[:,0]*=w/22.84
        target[:,1]=bot+(top-bot)*(end[:,1]-low[0,1])/(edge[-1,1]-low[0,1])
        p+=blend*(target-p)
        p[:,0]*=1.+.009*(1-blend)*np.sin(4*theta+.25*x)
        if x==sections[-1][0]:p=end.copy()
        add(x,p,smooth((x+20.)/26.69),v)
    # Tuck the sternum between the arms. Each cross-section rises up to
    # the jaw, while the skin can still stretch forward during a call.
    # Ease out the cheek profile so it does not leave a raised line
    # across the throat. Only the underside drops as the sac fills.
    origin=(low[0,1]+edge[-1,1])*.5
    outline=(end-[0,origin])/[18.74,edge[-1,1]-origin]
    oval=unit(outline)
    # Each rib is paired with its inflated shape. Under the jaw the sac
    # stays broad up to the mouth corners and turns up into the chin.
    # x, width, bottom, top, rise / inflated x, width, bottom, middle, top
    for x,w,bot,top,rise,xf,wf,lowf,midf,topf in [
        (9.28,18.16,-16.03,17.42,0., 10.02,18.31,-16.47,-.17,17.4),
        (11.9,17.06,-14.39,14.82,.2, 13.91,17.75,-16.14,-.64,14.45),
        (14.2,15.68,-12.46,12.68,.69,18.29,17.07,-16.63,-.93,12.7),
        (16.43,13.97,-10.18,10.94,1.85,22.38,16.54,-17.25,-1.14,11.82),
        (18.42,12.05,-7.77,9.44,3.86,26.09,15.98,-17.1,-1.22,10.66),
        (20.2,10.03,-5.21,8.42,5.14,29.42,14.19,-15.78,-2.32,9.82),
        (21.71,8.04,-2.85,7.48,5.51,32.18,11.59,-13.53,-2.79,8.57),
        (23.03,6.03,-.63,6.55,4.97,34.39,8.74,-10.47,-2.51,7.48),
        (24.02,3.99,1.43,5.76,3.42,36.01,5.66,-6.67,-1.44,5.95),
        (24.63,1.79,3.08,4.92,1.58,36.77,2.61,-3.1,-.75,3.48)]:
        contour=outline+(oval-outline)*smooth((x-6.69)/7.01)
        u,v=contour.T
        section=contour*[w,(top-bot)*.5]+[0,(top+bot)*.5]
        section[:,1]+=rise*np.maximum(0.,v)**1.09
        full_z=midf+.5*v*(topf-lowf+v*(topf+lowf-2*midf))
        full=np.c_[np.full(len(u),xf),wf*u,full_z]
        add(x,section,1.,1.-.017*(x-6.69),full)
    p=np.array(rings)
    ns=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
    cut=len(sections)-1
    normals=edge_normals()
    ns[cut,k:k+len(EDGE)]=normals
    ns[cut,k+len(EDGE):n-k+1]=normals[-2::-1]*[1,-1,1]
    # Wrap the throat with a radial UV chart, avoiding a pinched pole at the front.
    weights=np.array(weights)
    uv=np.array(uv)
    phi=uv[cut,:,0]*2*pi
    radii=np.array([.47,.433,.389,.34,.29,.242,.197,.153,.11,.069,.029])
    disc=.5+radii[:,None,None]*np.stack([np.sin(phi),np.cos(phi)],axis=1)
    join=next(i for i,q in enumerate(sections) if q[0]==REAR_JOIN)
    haunch(g,p[:join+1],ns[:join+1],weights[:join+1],phi[:-1])
    g.rings(p[join:cut+1],FLANK,ns[join:cut+1],uv=uv[join:cut+1],weights=weights[join:cut+1],caps=False)
    g.rings(p[cut:],THROAT,ns[cut:],uv=disc,weights=weights[cut:],caps=False)
    # The throat cap copies all weights at the perimeter, including the UV seam.
    st=disc[-1,:-1]
    uv_tip=texture(THROAT,np.vstack([st,st.mean(axis=0)]))
    wat_tip=sac_weights(TIP[None,:],CALL_TIP[None,:])
    attrs=np.c_[uv_tip,np.vstack([weights[-1],wat_tip])]
    g.emit(np.vstack([p[-1],TIP]),[(n,i,(i+1)%n) for i in range(n)],attrs,
           np.vstack([ns[-1],X]))

def limb(g,key,front,s):
    """One patch of skin from the body to the wrist or ankle, including the bend."""
    a,b=FRONT if front else REAR
    g.bone=key
    sign,rest,(outer,inner)=hinge(front,s)
    n=([20,14,10] if front else [24,16,12])[g.level]
    angle=np.arange(n)*2*pi/n
    q=sign*np.cos(angle)
    w=(1.+q)*.5
    radius=outer*(1.-w)+inner*w
    across=np.sin(angle)
    anchor=a*X
    rows,weights,uv=[],[],[]
    steps=[10,7,5][g.level]
    # Profiles from the joint to each end. The flexor side is leaner.
    # The longer hind thigh is substantially deeper than the shank.
    if front:
        upper=[(4.02,2.92,4.1,0),(4.42,3.47,4.47,.04),(5.38,4.77,5.4,.28),
               (5.99,5.53,5.94,.39),(5.66,5.42,5.68,.23),(4.67,4.66,4.78,0)]
        lower=[upper[0],(4.4,3.58,4.52,.14),(4.62,4.42,4.8,.29),
               (3.91,3.63,3.92,.2),(2.72,2.81,2.91,.12),(2.19,2.06,2.22,.09)]
    else:
        upper=[(6.29,3.93,6.34,0),(7.25,4.94,7.51,.15),(8.59,6.55,8.65,.55),
               (8.91,7.89,8.84,.86),(8.15,7.89,8.15,.44),(6.59,6.67,6.74,0)]
        lower=[upper[0],(6.12,4.44,6.3,.14),(5.78,5.09,5.82,.2),
               (5.04,4.67,4.98,.19),(3.86,3.78,3.98,.11),(3.15,3.04,3.09,0)]
    def profile(shape,u):
        i=min(4,int(5*u))
        t=5*u-i
        p=np.array(shape)
        left,p0,p1,right=p[max(0,i-1)],p[i],p[i+1],p[min(5,i+2)]
        return p0+.5*t*(p1-left+t*((2*left-5*p0+4*p1-right)+t*(-left+3*p0-3*p1+right)))
    def ring(j,u):
        t=j/SECTIONS
        distal=(j==SECTIONS)
        outside,inside,height,offset=profile(lower if distal else upper,u)
        # Soft fullness at the tip, and a narrow crease only on the inside.
        bow=sin(pi*t)**2
        outside+=bow*(.16 if front else .22)
        inside-=bow*(.21 if front else .31)
        height-=bow*(.13 if front else .18)
        x=(b if distal else -a-1.34)*u
        y=sign*(inside*w-outside*(1-w))
        along=.36+t*.26+u*(.38 if distal else -.36)
        z=offset+across*height*(1+.023*np.cos(3*angle+along*8))
        p=np.c_[np.full(n,x),y,z]@rz(sign*rest*t).T
        p+=anchor+(1.-u)*radius[:,None]*arc_offset(rest,t,sign)
        rows.append(p)
        skin=np.zeros((n,2+2*(SECTIONS+1)))
        skin[:,int(distal)]=u
        skin[:,2+2*j]=(1.-w)*(1.-u)
        skin[:,3+2*j]=w*(1.-u)
        weights.append(skin)
        uv.append(np.c_[np.linspace(0,1,n+1),np.full(n+1,along)])
    for u in np.linspace(1.,0.,steps+1)[:-1]:ring(0,u)
    for j in range(0,SECTIONS+1,2 if g.level==2 else 1):ring(j,0.)
    for u in np.linspace(0.,1.,steps+1)[1:]:ring(SECTIONS,u)
    # Rounded muscle insertions keep the flat end of a shaft out of sight even
    # at full extension. The original rings retain their bend weights.
    for distal in [False,True]:
        i=-1 if distal else 0
        edge=rows[i]
        center=edge.mean(axis=0)
        axial=rz(sign*rest)@X if distal else -X
        depth=(2.11 if front else 2.98) if distal else (4.21 if front else 6.32)
        for angle in [.49,1.02,1.39]:
            index=len(rows) if distal else 0
            rows.insert(index,center+cos(angle)*(edge-center)+sin(angle)*depth*axial)
            weights.insert(index,weights[i].copy())
            along=1.+angle*.057 if distal else -angle*.057
            uv.insert(index,np.c_[np.linspace(0.,1.,n+1),np.full(n+1,along)])
    uv=np.array(uv)
    uv[:,:,1]=.079+.842*uv[:,:,1]
    g.rings(rows,JADE,uv=uv,weights=np.array(weights))

def foot(g,key,front,s):
    g.bone=key+'foot'
    h=0. if front else -3.44
    x0=0 if front else 10.64
    if not front:
        g.tube([(-.33,0.,.18,2.8),(3.4,0,-1.01,2.99),(7.6,0,-2.72,2.32),
                (11.,0,h+.12,2.2)],JADE,12,3,.037,Y,flat=.81)
    g.lump((x0+1.89,0,h-.08),(4.63,4.37,2.21),JADE,15,8,.03)
    defs=[(7.83,-7.33),(12.79,-2.63),(13.81,2.16),(10.12,7.16)] if front else [
          (6.84,-7.51),(10.51,-4.32),(13.36,-.38),(14.79,4.02),(10.68,8.13)]
    trails=[]
    for j,(reach,w) in enumerate(defs):
        y=w*s
        x=x0+reach
        p=np.array([[x0+2.09,.35*y,h-.33],[x0+4.,.49*y,h-.71],
                    [x0+reach*.68,.77*y,h-.82],[x-1.67,.92*y,h-.68],[x,y,h-1.39]])
        v=[1.46,1.32,1.03,.91,.98] if front else [1.09,1.16,.87,.86,.89]
        g.tube([(*a,r) for a,r in zip(p,v)],JADE,9,2,.029,Y,flat=.8)
        # Each disc has a gentler coloured rim and a flat contact patch.
        base=1.0 if front else .89
        g.lump(p[-1],(base*1.99,base*1.78,1.02),SPECKLE,12,6,.022,rz(y*3.28))
        g.lump(p[-1]-Z*.48,(base*1.89,base*1.73,.60),PADS,11,5,.023,rz(y*3.28))
        trails.append(p)
    # Webbing spans more of the hind toes. The leading edge bows inwards.
    for u,v in zip(trails,trails[1:]):
        a,b=(u[1],v[1]) if front else (u[2],v[2])
        edge=(a+b)*.5+X*(-.33 if front else -.64)-Z*.1
        left=u[1]+(u[2]-u[1])*(.39 if front else 1.31)
        right=v[1]+(v[2]-v[1])*(.39 if front else 1.31)
        base=np.array([x0+1.83,.5*(u[0,1]+v[0,1]),h-.75])
        for k in [1,-1]:
            strip=[left,edge,right][::s*k]
            for j in [0,1]:
                g.polygon([base,strip[j],strip[j+1]],WEB if k==1 else BELLY)

def model(level):
    lower,upper,head=[Geometry(level) for _ in range(3)]
    for front,s,key in LEGS:
        limb(lower,key,front,s)
        foot(lower,key,front,s)
    # The same level ground for each pad after tessellation.
    for bone,parts in lower.parts.items():
        if bone.endswith('foot'):
            offset=(-2.45 if bone.startswith('arm') else -5.89)-min(p[:,2].min() for p,*_ in parts)
            for p,*_ in parts:p[:,2]+=offset
    mantle(upper)
    skull(head)
    for group in head.parts.values():
        for p,*_ in group:p*=SCALE
    return {key:list(g.chunks()) for key,g in zip(('lower','upper','head'),(lower,upper,head))}
