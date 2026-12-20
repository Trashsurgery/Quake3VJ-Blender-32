"""A tree frog host, with the wiring threaded back into the spinal column."""
from math import pi,sin,cos
import numpy as np
from geometry import (X,Y,Z,I,rx,ry,rz,unit,Geometry,texture,JADE,THROAT,FLANK,SPECKLE,LESION)
from geometry import CROWN_ANGLES,RUMP_CENTER,RUMP_AXES,RUMP_START,RUMP_JOIN
from face import skull,SCALE,SIDES,EDGE,BRIDGE,PIVOT,edge_normals,RADII
from rig import fingers,TIP,CALL_TIP,sac_weights,LEGS,FRONT,REAR,SECTIONS,hinge,arc_offset

def rump(g,p,ns,weights,theta):
    """Unroll the last five sections onto one disc, including the pole.

    Share the rim of the centre fan with the first band. Only the outer
    boundary needs a UV split, and its normals and skin weights stay paired.
    """
    m,n=p.shape[:2]
    angle=np.r_[theta,pi-theta[-2:0:-1]]
    direction=np.c_[np.cos(angle),-np.sin(angle)]
    radius=np.array([.129,.36,.602,.805,1.])
    disk=(radius[:,None,None]*direction).reshape(-1,2)
    uv=(np.array([512.5,256.5])+RUMP_CENTER+RUMP_AXES*np.vstack([disk,[0.,0.]]))/1024
    w=np.vstack([weights.reshape(m*n,-1),weights[0,0]])
    i=np.arange(n)
    j=(i+1)%n
    fan=np.c_[np.full(n,m*n),j,i]
    row=n*np.arange(m-1)[:,None]
    a,b=(row+i).ravel(),(row+j).ravel()
    faces=np.vstack([np.c_[a,b,b+n],np.c_[a,b+n,a+n],fan])
    g.emit(np.vstack([p.reshape(-1,3),[-39.23,0.,-9.09]]),faces,np.c_[uv,w],
           np.vstack([ns.reshape(-1,3),-X]))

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
    theta=np.r_[np.linspace(-pi/2,CROWN_ANGLES[0],k+1)[:-1],CROWN_ANGLES]
    n=2*(k+len(EDGE)-1)
    def both(p):
        return np.vstack([p,p[-2:0:-1]*[1,-1,1]])
    # x, width, top and bottom. The back slopes gradually into the crown.
    sections=[(RUMP_START,2.22,-6.66,-11.51),(-38.,6.31,-3.43,-14.35),
              (-36.,10.84,.94,-16.81),(-33.,13.92,4.32,-18.55),
              (RUMP_JOIN,16.96,7.57,-19.96),(-24.4,19.69,11.06,-21.05),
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
    join=next(i for i,s in enumerate(sections) if s[0]==RUMP_JOIN)
    body=slice(join,cut+1)
    g.rings(p[body],FLANK,ns[body],uv=uv[body],weights=weights[body],caps=False)
    g.rings(p[cut:],THROAT,ns[cut:],uv=disc,weights=weights[cut:],caps=False)
    pole=sac_weights(TIP[None,:],CALL_TIP[None,:])
    attrs=np.c_[texture(THROAT,np.vstack([disc[-1,:-1],[.5,.5]])),np.vstack([weights[-1],pole])]
    g.emit(np.vstack([p[-1],TIP]),[(n,i,(i+1)%n) for i in range(n)],attrs,np.vstack([ns[-1],X]))
    rump(g,p[:join+1],ns[:join+1],weights[:join+1],theta)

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
        # Separate a tapering extensor from the flexor. Ease the raised
        # ridge into the hinge rather than adding another intersecting mesh.
        tendon=np.sin(pi*u)**1.33
        ridge=np.exp(-((q+.38+.17*u)/.29)**2)
        channel=np.exp(-((q+.07+.17*u)/.17)**2)
        z+=across*tendon*(.43*ridge-.24*channel)*(.82 if front else 1.16)
        y+=np.cos(angle)*.29*tendon*np.sin(angle*3+1.17*u)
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
        for angle in ([.49,1.02,1.39] if distal else [.69,1.34]):
            index=len(rows) if distal else 0
            rows.insert(index,center+cos(angle)*(edge-center)+sin(angle)*depth*axial)
            weights.insert(index,weights[i].copy())
            along=1.+angle*.057 if distal else -angle*.057
            uv.insert(index,np.c_[np.linspace(0.,1.,n+1),np.full(n+1,along)])
    uv=np.array(uv)
    uv[:,:,1]=.079+.842*uv[:,:,1]
    g.rings(rows,LESION if key in ("armright","legleft") else JADE,uv=uv,weights=np.array(weights))

def foot(g,key,front,s):
    """Dorsal tendons, a valley between the knuckles and a rolled adhesive pad.
    Each finger is a single skin. Webs and palms follow the spread at its base."""
    g.bone=key+'foot'
    h=0. if front else -3.44
    x0=0 if front else 10.64
    if not front:
        g.tube([(-.33,0.,.18,2.8),(2.5,.36*s,-.62,3.05),(5.7,.51*s,-2.16,2.59),
                (8.7,.11*s,-3.12,2.26),(11.,0,h+.12,2.14)],JADE,12,2,.034,Y,flat=.81)
    # Wedge of metacarpals. Draw the last contour down between the tendons.
    n=[16,12,8][g.level]
    u=np.arange(n)*2*pi/n
    palm=[]
    for x,w,z,thick in [(-2.05,1.52,.01,1.19),(-.52,2.91,.09,2.02),
                          (1.6,4.31,-.06,2.1),(3.04,4.57,-.26,1.81),
                          (4.68,3.98,-.56,1.17),(5.66,2.97,-.72,.61)]:
        y=w*np.cos(u)
        tendon=(.14+.13*np.cos(2.65*y))*np.clip(x/4,0,1)
        palm.append(np.c_[x+x0-.044*y*y,y+.14*s,h+z+thick*np.sin(u)+tendon*np.maximum(0,np.sin(u))])
    g.rings(palm,JADE)
    defs=fingers(front)
    trails=[]
    n=[11,8,6][g.level]
    theta=np.arange(n)*2*pi/n-pi/2
    # Topography in longitudinal sections. The rim turns back in under the pad.
    for j,(reach,w) in enumerate(defs):
        tip=np.array([x0+reach,w*s,h])
        origin=np.array([x0+1.3,w*s*.244,h])
        d=unit(tip-origin)
        v=np.cross(Z,d)
        length=np.linalg.norm(tip-origin)
        r=(1. if front else .91)*(1.+.049*cos(j*2.53+s*.26))
        bend=(.59*sin(4.01*j+1.17)+.21*np.sign(w))*s
        def center(t):
            return origin+t*(tip-origin)+v*bend*sin(pi*t)
        stations=[(0.,1.39,-.18,1.24,.0),(.214,1.33,-.25,1.13,.12),(.36,1.05,-.54,.92,.23),
                  (.48,1.23,-.426,1.114,.31),(.58,.99,-.6,.83,.385),(.73,.8,-.89,.67,.455),
                  (.847,.85,-1.09,.68,.51)]
        # Shorter outside toes need a proportionally shorter shaft.
        stations=[(t*(1.-1.62/length),w0,z,th,st) for t,w0,z,th,st in stations]
        stations+=[(1+off*r/length,wd,z,th,st) for off,wd,z,th,st in
                   [(-1.6,.92,-1.28,.73,.566),(-1.1,1.37,-1.38,.92,.624),
                    (-.45,1.73,-1.39,1.06,.721),(.46,1.81,-1.42,1.03,.80),
                    (1.28,1.49,-1.57,.88,.879),(1.78,.96,-1.64,.62,.93),(2.009,.47,-1.71,.30,.983)]]
        rows=[];uv=[];skin=[]
        for i,(t,width,z,thick,st) in enumerate(stations):
            if i in [(),(1,5,8),(1,4,6,8,12)][g.level]:continue
            a=np.cos(theta)
            b=np.sin(theta)
            # Flatten the lower arc of the disc to a genuine contact patch.
            rise=thick*b
            if i>=8:rise=np.maximum(-2.45-z,rise*1.17)
            ring=center(t)+r*width*a[:,None]*v+(z+rise[:,None])*Z
            rows.append(ring)
            uv.append(np.c_[np.linspace(0.,1.,n+1),np.full(n+1,st)])
            weights=np.zeros((n,1+len(defs)))
            weights[:,j+1]=np.clip((t-.23)/.49,0.,1.)
            weights[:,0]=1-weights[:,j+1]
            skin.append(weights)
        # Share the terminal ring with a single pole. Its circumferential
        # colour and normal now roll continuously around the tip.
        p=np.asarray(rows)
        normal=unit(np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),np.gradient(p,axis=0)))
        normal[-1]=unit(.68*normal[-1]+.38*d)
        g.rings(rows,SPECKLE,normal,caps=False,uv=np.array(uv),weights=np.array(skin))
        end=rows[-1];mid=end.mean(axis=0)+.128*d
        pts,ns,attrs,tris=g.parts[g.bone][-1]
        start=len(pts)-n-1
        idx=np.array([(len(pts),start+i,start+i+1) for i in range(n)])
        pole=np.r_[texture(SPECKLE,np.array([.5,.999])),skin[-1][0]]
        g.parts[g.bone][-1]=(np.vstack((pts,mid)),np.vstack((ns,d)),np.vstack((attrs,pole)),np.vstack((tris,idx)))
        trails.append([center(t)-Z*z for t,z in ((.18,.51),(.39,.79),(.65 if front else .718,.96))])
    # Convex webs with a raised, recurved leading lip and a shaded underside.
    for j,(l,r) in enumerate(zip(trails,trails[1:])):
        strip=[];weights=[]
        for t in np.linspace(0,1,[5,4,3][g.level]):
            a,b,c=(1-t)*np.array(l)+t*np.array(r)
            c-=X*(.74 if front else 1.26)*sin(pi*t)
            b=.5*(a+c)-Z*(.24*sin(pi*t))
            strip.append([a,b+.36*Z,c+.25*Z,c+.12*X-.08*Z,b-.16*Z,a-.24*Z][::s])
            w=np.zeros((6,len(defs)+1))
            w[:,1+j]=(1-t)*np.array([0,.12,.46,.46,.12,0])
            w[:,2+j]=t*np.array([0,.12,.46,.46,.12,0])
            w[:,0]=1-w.sum(1)
            weights.append(w[::s])
        g.rings(strip,JADE,caps=False,weights=np.array(weights))
    for i,(p,norm,st,faces) in enumerate(g.parts[g.bone]):
        if st.shape[1]==2:
            w=np.zeros((len(p),len(defs)+1))
            w[:,0]=1.
            g.parts[g.bone][i]=(p,norm,np.c_[st,w],faces)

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
    from graft import spinal
    spinal(lower)
    skull(head)
    for group in head.parts.values():
        for p,*_ in group:p*=SCALE
    return {key:list(g.chunks()) for key,g in zip(('lower','upper','head'),(lower,upper,head))}
