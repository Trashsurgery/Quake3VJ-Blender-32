"""Glurp. The flowing belly, the two sides of the bite and each soft arm bend in place."""
from geometry import *
import vial
import gaze

TITLE = 'Bubble and squeak'
BIO = ("Glurp slides on a continuous skirt of slime. Ripples travel from the front edge "
       "to the tail as the belly stretches and flows after them. His eyes follow the next meal. "
       "Slime drips off each arm. The soft arms flare and the tongue curls up as he gulps. "
       "A glass vial in his back pumps deep red liquid with each squeeze.")
ANGLE = 30
ELEVATION = 6
HERO = 0.
DETAIL_SPAN = 36
ICON_SPAN = 37
TRAVEL = 13.8
NECK = (17.8,-1.9,25.71)    # the paired eyes turn on the head socket
WEAPON = (12,-11,-4)
CARRIER = 'mount'
FOCUS = (1,0,-8.8)
HINGE = (6.25,0,9.2)
FLOW = np.arange(-24.,21.,5.)
LOWER = ['lower','lower_belly']+[f'lower_flow{j}' for j in range(len(FLOW))]
UPPER = ['upper','upper_jaw','upper_tongue','upper_neck']
GIRTH=(168,126,84)
SHOULDERS = [(2.54,-7.45,.24),(2.18,7.43,1.97)]

def smooth(f):
    v=np.clip(f,0,1)
    return v*v*(3-2*v)

def curve(rows,steps,loop=False):
    """Uniform cubic interpolation through hand placed section controls."""
    a=np.asarray(rows,float)
    if loop:
        b,c=np.roll(a,1,0),np.roll(a,-1,0)
        d=np.roll(c,-1,0)
    else:
        a=np.vstack([2*a[0]-a[1],a,2*a[-1]-a[-2]])
        b,a,c,d=a[:-3],a[1:-2],a[2:-1],a[3:]
    v=np.stack([a,.5*(c-b),b-2.5*a+2*c-.5*d,.5*(d-b)+1.5*(a-c)])
    u=np.arange(steps)/steps
    result=np.einsum('ijk,il->jlk',v,u[None,:]**np.arange(4)[:,None]).reshape(-1,a.shape[1])
    return result if loop else np.vstack([result,c[-1]])

def grid(g,pts,tile,weights=None,normals=None,**kwargs):
    # Place the cut of the UV cylinder on the far side of a closed surface.
    if normals is None:
        normals=unit(np.cross(np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1),np.gradient(pts,axis=0)))
    g.rings(pts,tile,weights=weights,normals=normals,**kwargs)

# The studio study spans 740 by 1040. Each landmark supplies the missing
# fore/aft depth, the other two axes follow from the reference camera.
def landmark(u,v,x):
    a,b=np.radians([ANGLE,ELEVATION])
    y=((u-375)/17.6+np.sin(a)*x)/np.cos(a)
    z=((546-v)/17.6+np.sin(b)*(x*np.cos(a)+y*np.sin(a)))/np.cos(b)
    return np.array([x,y,z])

def body(g):
    rows=[(-24,11.3,-18.2,9.91,.25),(-23.8,12.29,-20.14,11.34,.23),
          (-23.2,13.16,-21.3,12.34,.11),(-22.12,13.81,-22.05,13.55,.05),
          (-21.19,13.86,-21.65,13.15,.03),(-19.65,12.86,-20.31,13.19,.28),
          (-17.4,10.98,-19.02,12.32,.34),(-14.6,8.92,-17.11,11.61,.55),
          (-12.1,7.65,-16.26,11.19,.81),(-10.34,7.51,-15.72,11.1,1.03),
          (-8.15,7.68,-15.11,10.74,1.06),(-5.02,7.85,-14.35,10.22,.79),
          (-1.7,8.08,-13.41,9.83,.61),(1.6,7.96,-12.5,9.52,.37),
          (6.2,6.78,-10.71,8.93,.18),(10.1,5.71,-8.97,8.22,.14),
          (13.6,5.9,-7.8,7.13,.09),(16.8,6.01,-5.54,5.96,-.22),
          (19.3,6.84,-2.06,4.16,-.37),(20.05,5.53,2.3,2.18,-.46)]
    n=GIRTH[g.level]
    step=(4,2,1)[g.level]
    # The shared perimeter rises behind the vial and dips below the
    # jaw. Keep every original section of the sliding skirt below it.
    t=(np.arange(n)*2*pi/n+pi/2)[None,:]
    u,v=np.cos(t),np.sin(t)
    profile=curve(rows,step)
    top=2.7-6.4*u
    base=9*step
    bands=np.arange(1,5*step+1)[:,None]/(5*step)
    z=np.vstack([np.broadcast_to(profile[:base+1,0,None],(base+1,n)),
                 profile[base,0]+bands*(top-profile[base,0])])
    front,back,r,offset=[np.interp(z,profile[base:,0],s[base:]) for s in profile.T[1:]]
    for dst,src in zip((front,back,r,offset),profile.T[1:]):
        dst[:base+1]=src[:base+1,None]
    z=np.maximum(z,-24.)
    foot=np.exp(-((z+21.9)/4.51)**2)
    def hill(angle,w):return np.exp((np.cos(t-angle)-1)*w)
    # A low, uninterrupted leading lip. The sides flow out into an
    # asymmetrical trailing puddle with a few broad, shallow lobes.
    lobes=(1.78*hill(-.12,3.4)+1.18*hill(1.42,21)
           +3.71*hill(2.81,14)+2.64*hill(-2.59,13)+1.82*hill(-1.61,19))
    ruffle=foot*(lobes-.62+.22*np.cos(7*t)+.17*np.sin(11*t))
    dent=(.22*np.cos(5*t+z*.13)+.127*np.sin(7*t-z*.41)+.074*np.sin(3*t+z*.94))
    # Creased belly and diagonal marks left by a modelling tool.
    for h,s in [(-13.95,.22),(-12.73,.14),(-11.48,.17),(-10.26,.1),(-8.97,.1)]:
        fold=z-h+1.87*v+.9*np.sin(3*t+.32*h)
        dent-=(s*np.exp(-(fold/.26)**2)-.058*np.exp(-((fold-.36)/.31)**2))*np.maximum(u,0)**2
    dent-=.56*hill(1.25,26)*np.exp(-((z+15.-2*v)/5.)**2)
    x=.5*(front+back)+(.5*(front-back)+dent+ruffle)*u
    y=offset+(r*(1-.113*u)+dent+ruffle)*v
    z=z+foot*smooth((z+24)/1.85)*(.37*np.sin(5*t)+.24*np.cos(9*t))
    pts=np.stack([x,y,z],axis=2)
    # A continuous contact patch transfers its weight along X. No lateral
    # split, hinges or individual vertical lifts anywhere on the rim.
    fringe=1-smooth((z+21.7)/11.4)
    spine=smooth((z+15.5)/13.4)
    a=np.clip((x-FLOW[0])/(FLOW[1]-FLOW[0]),0,len(FLOW)-1.00001)
    lo=a.astype(int)
    f=a-lo
    W=np.zeros((*x.shape,8))
    W[...,0]=lo+2
    W[...,1]=lo+3
    W[...,2]=1
    W[...,4]=fringe*(1-f)
    W[...,5]=fringe*f
    W[...,6]=(1-fringe)*(1-spine)
    W[...,7]=(1-fringe)*spine
    # Share the torso socket's exact transform, including crouch and
    # landing pitch. The bottle sits below the back of this blend.
    # Start above the last belly flow band. Only then is slot zero
    # free for the collar on the short underside of the throat.
    depth=np.minimum(7.1+1.7*u,top+10.29)
    anchor=smooth(1-(top-z)/depth)
    anchor[-1]=1.  # Pin the entire edge even after floating-point interpolation.
    active=anchor>0
    assert not np.any(W[active,4]), 'collar overlaps the belly flow weights'
    W[active,4:]*=1-anchor[active,None]
    W[active,0]=LOWER.index('lower_collar')
    W[active,4]=anchor[active]
    return pts,W

# Ground contact is in leg space. The stock game can mix an arbitrary
# torso action with each leg animation, including a crouch or a backwards
# crawl. A posed upper arm would carry a landed drop along with the jaw.
TIPS=[landmark(125,765,13.68),landmark(296,865,17.94)]
RELEASE=(9.,22.)
# Rings from the lower pole to the thinning neck. The right pair describe
# the shape of the same fluid after impact on a flat surface.
SECTION=np.array([
    (-1.,.28,0., 0.,.51),(-.86,.57,0., 0.,.78),
    (-.64,.813,0., .032,.94),(-.34,.955,0., .127,.999),
    (-.04,1.,0., .35,.963),(.33,.916,0., .576,.841),
    (.67,.721,.07, .733,.66),(.981,.465,.213, .873,.492),
    (1.23,.291,.54, .962,.332),(1.456,.183,1., 1.,.17)])
LOWER.extend([f'lower_{bone}{i}' for i in range(2) for bone in ('shoulder','tip')])
LOWER.extend([f'lower_bead{i}_{k}' for i in range(2) for k in range(len(SECTION))])
LOWER.extend(vial.JOINTS)
LOWER.append('lower_collar')

def drop(g,i):
    g.bone=f'lower_bead{i}_0'
    n=[12,10,8][g.level]
    a=np.arange(n)*2*pi/n
    W=np.zeros((len(SECTION),n,8))
    W[...,0]=LOWER.index(g.bone)+np.arange(len(SECTION))[:,None]
    W[...,4]=1.
    # A slight perimeter undulation breaks the circular outline of the pool.
    z,r=SECTION[:,:2].T[:,:,None]
    radius=r*(1+.044*np.sin(3*a+i)+.019*np.sin(5*a+1.16))
    pts=np.stack([radius*np.cos(a),radius*np.sin(a),z+0*a],axis=2)
    grid(g,pts,DROP,W)

def wrist(i,t,gait,act):
    s=2*i-1
    q=t*2*pi
    # Settle the wrist briefly before the neck breaks.
    beat=((t*24-RELEASE[i]+12)%24)-12
    act=act*smooth(abs(beat)/4.5)
    drag=(1-gait)*3.61*s*sin(q)+gait*(2.38*sin(2*q+.7+i*.33)+1.43*sin(q-.33*i))
    trail=(1-gait)*(-8*s*sin(q)+3*sin(2*q))+gait*(2.1*sin(q-.43*i)-1.9*sin(2*q-.55))
    shoulder=xf(SHOULDERS[i],rx(s*(21*act+(2.18-1.38*gait)*sin(2*q)))@ry(drag-11*act))
    return shoulder,mul(shoulder,xf((8,10*s,-6),ry(trail+11*act)@rx(-8*s*act)))

def cradle(t,gait):
    # The chest is drawn after the advancing skirt. The head and arms
    # drift together with drag rather than swinging in counterphase.
    q=t*2*pi
    return xf((0,0,1.4),rx(-gait*.63*sin(q))@ry((1.36-.63*gait)*sin(2*q-.34*gait)),
              (.52*gait*sin(2*q+1.13),.38*gait*sin(q-.87),
               .25*sin(2*q)+gait*(.28*cos(q-.63)-.18*sin(2*q))))

def flow(t,gait,reverse,act):
    q=2*pi*t
    sign=-1 if reverse else 1
    R,d=cradle(t,gait)
    out={'lower':(R,d+.71*act*Z),
         'lower_belly':xf(shift=(.43*sin(2*q-.82)+.39*gait*sin(2*q+.54),
                         .59*gait*sin(q-.89),.15*sin(2*q+.42)+.33*act))}
    for j,x in enumerate(FLOW):
        # A travelling compression moves from the lip to the trailing
        # tail. Extension narrows the slime, compression thickens it.
        phase=2*q-3.08+.166*(sign*x-14.)
        lag=q+.085*(sign*x-14.)
        shift=sign*gait*(.78*sin(phase)+.39*sin(lag))
        swell=gait*(.78*.166*cos(phase)+.39*.085*cos(lag))
        width=(1+swell)**(-.63)
        height=(1+swell)**(-.37)
        # Scaling about the ground plane leaves the whole underside flush.
        out[LOWER[2+j]]=xf((0,0,-24),np.diag([1,width,height]),
                          (shift,.62*gait*sin(lag-1.51),0))
    return out

def point(transform,p):
    R,d=transform
    return R@p+d

def dripping(out,i,t,gait,reverse):
    # The elapsed time is measured in twelfths of a second, with a longer
    # playback duration for the idle animation. The cast-off speed depends
    # on the direction of travel. Only gravity acts after release.
    age=(24*t-RELEASE[i])%24.
    start=RELEASE[i]/24
    radius=1.22 if i else .97
    draw=1.19 if i else 1.51
    duration=4. if i else 5.
    tip=TIPS[i]
    end=point(out[f'lower_tip{i}'],tip)
    origin=point(mul(cradle(start,gait),wrist(i,start,gait,0)[1]),tip)
    travel=(1-2*reverse)*gait*TRAVEL/24
    # Centre of the splat in the moving character's coordinates at impact.
    landing=origin.copy()
    if gait and not reverse:
        landing[:2]=(18.07,5.1) if i else (15.16,-8.03)
    landing[2]=-24
    z,r,thread,floor_z,floor_r=SECTION.T
    width=1.
    stretch=0.
    blend=0.
    narrow=.299
    if age<duration:
        # During free fall the neck rounds off. Distance along Z follows a
        # parabola to contact. The ground is exactly Z = -24 in every LOD.
        p=age/duration
        c=(1-p)*origin+p*landing
        h=radius*(1.08-.19*smooth(p*1.57))
        size=radius*(1+.053*smooth(p*1.57))
        stretch=draw*(1-smooth(p*1.63))
        bottom=origin[2]-2.456*1.08*radius-draw+.38
        c[2]=bottom+(-24-bottom)*(.17*p+.83*p*p)
    elif age<=14:
        elapsed=age-duration
        c=landing-travel*elapsed*X
        impact=smooth(elapsed/1.26)
        blend=impact
        # A broad low meniscus spreads out. In a crawl the advancing
        # edge of the belly envelops it. At rest the footprint stays put.
        spread=smooth((elapsed-.43)/(4.8 if gait and not reverse else 6.9))
        size=radius*(1.053+.43*impact+.75*spread)
        h=radius*(.89-.49*impact-.205*spread)
        width=1+.19*impact
        if gait and not reverse:
            absorb=smooth((age-10.9)/3.1)
            c[2]+=absorb*1.08
            c[0]-=.95*absorb
        else:
            absorb=smooth((age-9.1)/4.9)
        size=size*(1-absorb)+narrow*absorb
        h=h*(1-absorb)+.084*absorb
    elif age<19:
        # A fixed-topology mesh needs an enclosed route back. Enter at
        # sole level, then follow the shoulder and forearm inside the skin.
        size=narrow
        h=.153
        root=point(out[f'lower_shoulder{i}'],SHOULDERS[i])
        joint=point(out[f'lower_shoulder{i}'],landmark(460,607,5.56) if i else landmark(188,598,6.41))
        mid=point(out[f'lower_tip{i}'],landmark(327,791,15.56) if i else landmark(130,694,10.91))
        tail=landing-travel*(14-duration)*X
        if gait and not reverse:tail+=Z*1.08-X*.95
        path=[tail,np.array([3.,tip[1]*.51,-23.73]),root-.15*Z,joint-.15*Z,mid-.15*Z,end+.51*Z]
        j=int(age)-14
        c=path[j]*(1-age%1)+path[j+1]*(age%1)
        blend=smooth(15-age)
    else:
        grow=smooth((age-19)/4.68)
        size=narrow+(radius-narrow)*grow**.68
        h=size*(.8+.28*grow)
        stretch=draw*smooth((age-21.1)/2.9)
        c=end-Z*(2.456*h+stretch-.38-(1-grow)*.61)
    heights=(z+1)*h+thread*stretch
    heights=heights*(1-blend)+floor_z*2.456*h*blend
    radii=r*size*(1-blend)+floor_r*size*blend
    # Positive joint scales are shared by the MD3 baker and GLB rig.
    for j in range(len(z)):
        rr=radii[j]/r[j]
        scale=np.diag([rr,width*rr,h])
        out[f'lower_bead{i}_{j}']=scale,c+Z*(heights[j]-z[j]*h)

def arm(g,i):
    # The upstage arm hooks short. The near one trails across the stomach.
    g.bone=f'lower_shoulder{i}'
    def bind(u):
        f=smooth((u-.33)/.44)
        return [LOWER.index(g.bone),LOWER.index(f'lower_tip{i}'),0,0,1-f,f,0,0]
    centers=[
        [(278,540,.7,1.91),(242,552,2.84,2.73),(188,598,6.41,3.53),
         (150,637,8.24,3.26),(137,664,9.52,2.43),(130,694,10.91,1.78),
         (128,721,12.21,1.24),(127,746,13.12,.88),(126,760,13.53,.57),
         (125,765,13.68,.23)],
        [(430,519,.95,2.24),(460,560,3.81,3.29),(460,607,5.56,3.6),
         (443,659,8.1,3.39),(411,707,10.48,2.79),(366,754,12.92,2.25),
         (328,789,15.54,1.83),(307,820,16.89,1.43),(299,847,17.51,1.03),
         (298,857,17.75,.78),(297,862,17.89,.58),(296,865,17.94,.243)]][i]
    g.tube([(*landmark(u,v,x),r) for u,v,x,r in centers],NEAR_ARM if i else LOBE,
           36,5,.024,ref=Y,flat=.91,phase=2*i,bind=bind)

def neck(g,trunk,hull,t):
    """Loft from horizontal body sections to the upright face sections."""
    k=len(t)
    rings=[trunk[-1]]
    # Front and rear landmarks describe two different curves. The
    # nape rises over the shoulders as the throat tucks under the jaw.
    # Front x/z, rear x/z, side x/z, width, drift, roll, fullness.
    for j,(fx,fz,bx,bz,sx,sz,r,drift,roll,box) in enumerate([
            (7.97,-1.43,-8.26,12.25,-1.48, 5.43,9.01,.25,.022,.045),
            (7.71, .57,-6.82,15.49, -.68, 7.86,8.52,.10,.047,.083),
            (7.94,1.78,-4.36,18.28,  .55, 9.93,8.04,-.16,.090,.118),
            (8.96,2.12, -.54,20.04, 2.61,11.53,7.73,-.33,.131,.173),
            (10.34,1.68,5.16,21.12,5.38,12.13,7.69,-.34,.166,.224),
            (11.41,1.29,9.29,21.87,8.38,11.96,8.12,-.17,.189,.238)]):
        f=smooth((j+1)/6)
        theta=(1-f)*np.arange(k)*2*pi/k+f*t
        c,s=np.cos(theta),np.sin(theta)
        def section(front,back,side):
            return side+.5*((back-front)*s+(back+front-2*side)*s*s)
        x=section(fx,bx,sx)
        y=r*c*(1+box*s*s)+drift-roll*(bz-fz)*.5*s
        z=section(fz,bz,sz)+roll*r*c
        y+=.10*np.sin(3*theta+.14*x)+.072*np.sin(6*theta-.21*x)
        z+=.14*np.sin(4*theta+.26*x)
        rings.append(np.stack((x,y,z),axis=1))
    rings.extend(hull[5:])
    step=(3,2,1)[g.level]
    # Borrow the previous section as a tangent through the join.
    guide=np.vstack([trunk[-2:],np.stack(rings[1:])])
    guide[0]=guide[1]+step*(guide[0]-guide[1])
    skin=curve(guide.reshape(len(guide),-1),step)[step:].reshape(-1,k,3)
    # Ease out the slight brush marks between cage rows. Keep the
    # matching perimeter and the original front of the face pinned.
    for _ in range(step+1):
        skin[1:-2]+=.18*(skin[:-3]+skin[2:-1]-2*skin[1:-2])
    follow=smooth((np.arange(len(skin))/step-.65)/5.95)
    return skin,follow

def join_body(g,trunk,weights,face,ns):
    """Match the two player parts at the same perimeter and normal."""
    g.bone='lower'
    n=trunk.shape[1]
    surface=np.concatenate([trunk,face[1:2]])
    tangent=np.roll(surface,-1,1)-np.roll(surface,1,1)
    normals=unit(np.cross(tangent,np.gradient(surface,axis=0)))[:-1]
    ns[0]=normals[-1]
    grid(g,trunk,FLANK,weights,normals,caps=False)
    # A tag stores full precision, but each separate MD3 rounds its
    # positions to 1/64 unit. Turn the edges a short way into the slime
    # so subpixel differences can't expose the background. The deeper
    # return also covers the brief roll the game adds when taking damage.
    rim=trunk[-1]
    along=unit(face[1]-trunk[-2])
    for part,index,tile,sign in [('lower',LOWER.index('lower_collar'),LIME,1),
                                 ('upper',UPPER.index('upper_neck'),FLANK,-1)]:
        g.bone=part
        axis=sign*along
        turn=rim+.34*axis-.09*ns[0]
        core=np.array([-.35,.13,2.63+sign*3.74])
        inside=.77*rim+.23*core+sign*Z*2.76
        rows=np.stack([rim,turn,inside])
        normal=np.stack([ns[0],ns[0],unit(ns[0]+.39*axis)])
        w=np.zeros((3,n,8))
        w[:,:,0]=index
        w[:,:,4]=1.
        uv=np.stack(np.meshgrid(np.linspace(0,1,n+1),
                                 [0,.003,.022] if sign>0 else [1,.997,.978]),axis=-1)
        g.rings(rows[::sign],tile,normal[::sign],caps=False,weights=w,uv=uv[::sign],chart=False)
        cap=inside[::sign]
        attrs=texture(GUM,np.vstack([np.c_[.5+.041*cap[:,0],.5+.041*cap[:,1]],[.5,.5]]))
        g.emit(np.vstack([cap,core]),[(n,j,(j+1)%n) for j in range(n)],
               np.c_[attrs,np.vstack([w[0],w[0,0]])])
    g.bone='lower'
    # Seal just the sole. The final body loop continues onto the neck.
    rim=trunk[0,::-1]
    a=(rim[:,0].mean()-FLOW[0])/(FLOW[1]-FLOW[0])
    lo=int(a)
    pole=[lo+2,lo+3,1,0,1-a+lo,a-lo,0,0]
    angle=np.arange(n)*(2*pi/n)
    uv=texture(FLANK,np.vstack([np.c_[.5+.45*np.cos(angle),.5-.45*np.sin(angle)],[.5,.5]]))
    g.emit(np.vstack([rim,rim.mean(0)]),[(n,j,(j+1)%n) for j in range(n)],
           np.c_[uv,np.vstack([weights[0,::-1],pole])])

def face(g,torso):
    # Front photo 11. Each row traces the visible mouth opening in the
    # face's tilted frame. Angle around the skull, depth, side, height.
    # The cooler recesses at each hinge run behind the two outer drips.
    lip=[
        (0,15.5,7.64,9.34),(.14,15.89,7.58,11.74),(.30,16.32,7.36,13.67),
        (.43,16.91,7.04,14.45),(.51,17.71,6.73,14.23),
        # High side. A small pear rolled forward over the cheek.
        (.58,18.42,6.56,13.46),(.64,18.92,6.54,12.77),(.70,19.13,6.78,11.81),
        (.77,19.21,6.61,11.05),(.83,19.24,6.10,10.50),(.89,19.27,5.41,10.35),
        (.95,19.30,4.63,10.61),(1.01,19.29,4.05,11.28),(1.07,19.24,3.99,11.93),
        (1.13,19.10,4.27,12.75),(1.19,18.98,4.23,13.78),(1.25,18.97,3.64,14.25),
        (1.32,19.03,2.42,14.33),(1.39,19.35,1.66,13.99),
        # Middle. The stem pinches, then swells into a broad, slightly
        # flattened end with one side hanging lower than the other.
        (1.45,19.70,1.47,13.14),(1.51,19.96,1.58,12.37),(1.57,20.14,2.10,11.65),
        (1.63,20.22,2.21,10.82),(1.70,20.24,1.76,10.03),(1.77,20.22,.93,9.60),
        (1.84,20.17,-.05,9.61),(1.91,20.07,-.79,9.96),(1.98,19.97,-1.13,10.79),
        (2.05,19.91,-1.04,11.52),(2.12,19.86,-.66,12.24),(2.19,19.81,-.78,13.19),
        (2.27,19.65,-1.53,13.59),(2.37,19.39,-3.13,13.36),(2.47,19.21,-4.46,13.15),
        # Long thin drip on the low side, well below its neighbours.
        (2.55,19.08,-5.16,12.47),(2.61,19.08,-5.33,11.22),(2.66,19.23,-5.22,9.42),
        (2.71,19.28,-5.27,8.09),(2.76,19.32,-5.73,7.42),(2.81,19.30,-6.44,7.41),
        (2.86,19.16,-6.88,8.00),(2.91,18.89,-6.85,9.27),(2.96,18.42,-7.03,10.43),
        (3.01,17.50,-7.33,11.29),(3.08,16.43,-7.51,10.92),
        (3.18,15.64,-7.45,9.10),(3.33,15.67,-7.20,6.07),(3.45,16.20,-6.80,4.62),
        # Left lower bud and the small saddle it shares with the curl.
        (3.55,17.00,-6.57,4.74),(3.64,18.10,-6.58,5.55),(3.73,18.81,-6.28,6.18),
        (3.82,19.15,-5.62,6.35),(3.91,19.35,-4.83,5.93),(3.99,19.34,-4.18,4.94),
        (4.08,19.18,-3.89,3.64),(4.19,19.04,-3.13,3.38),(4.28,19.16,-2.11,3.48),
        # Thick central curl. Lean towards the low eye before rolling back.
        (4.36,19.62,-1.76,4.21),(4.43,20.10,-2.14,5.75),(4.50,20.53,-2.06,6.68),
        (4.57,20.83,-1.55,7.53),(4.64,20.99,-.63,8.29),(4.71,21.02,.29,8.69),
        (4.78,21.00,1.18,8.53),(4.85,20.86,1.83,7.90),(4.92,20.52,1.92,7.08),
        (4.99,20.12,1.63,5.88),(5.06,19.73,1.58,4.82),(5.13,19.28,1.98,4.18),
        (5.20,18.98,3.13,4.07),(5.27,18.87,3.99,4.41),
        # Full lower right lobe rises back into the cheek.
        (5.34,19.01,4.00,5.61),(5.41,19.27,3.93,6.79),(5.48,19.43,4.44,7.98),
        (5.55,19.43,5.26,8.65),(5.62,19.28,6.09,8.72),(5.69,18.94,6.93,8.14),
        (5.76,18.27,7.36,7.02),(5.83,17.48,7.41,6.24),(5.94,16.60,7.45,6.25),
        (6.11,15.82,7.64,7.37)]
    k=GIRTH[g.level]
    param=np.arange(k)*len(lip)/k
    keys=np.asarray(lip)
    t=np.interp(param,np.arange(len(lip)+1),np.r_[keys[:,0],2*pi])
    # Pick the common sampling interval exactly for all three meshes.
    samples=k//int(np.gcd(k,len(lip)))
    fine=curve(keys[:,1:],samples,True)
    rim=fine[np.rint(samples*param).astype(int)]
    c,s=np.cos(t),np.sin(t)
    def oval(r,h,z,box=.23,drift=0.,roll=.19):
        y=r*c*(1+box*s*s)
        vertical=h*s*(1+box*c*c)
        return np.c_[drift+y-vertical*roll,z+vertical+y*roll]
    def ring(x,yz):
        return np.c_[np.broadcast_to(x,len(yz)),yz]
    # Slanted cheek planes narrow the lower jaw. A few uneven depressions
    # wrap the outside of the cheek and mark the corner of the mouth.
    hull=[]
    for x,r,h,z,drift in [(-5.84,2.45,2.38,12.24,0),(-3.11,5.76,5.63,12.63,0),
                          (.57,6.94,7.56,12.8,-.52),(5.31,7.44,8.81,12.3,-.35),
                          (9.32,8.09,10.04,11.8,-.18),(12.25,8.58,10.78,11.57,.16),
                          (15.28,9.16,10.75,11.53,.39),(17.62,8.95,10.32,11.56,.55)]:
        full=oval(r,h,z,.25,drift)
        full[:,0]+=.19*np.sin(t*3+.18*x)+.13*np.sin(t*7-.25*x)
        full[:,1]+=.24*np.sin(4*t+.26*x)
        hull.append(ring(x-(2.27*c*c+.92*c)*smooth((x-7)/10),full))
    trunk,weights=torso
    p,follow=neck(g,trunk,hull,t)
    o=hull[-1]
    # Construct the bulge over the gums before pulling out the lobes.
    regular=oval(7.75,5.61,9.11,.21,.13,.12)
    regular[:,0]+=3.42*np.exp(-((t-1.87)/.76)**2)
    regular[:,1]-=1.29*np.exp(-((t-3.57)/.31)**2)
    inner=oval(6.3,4.92,9.12,.2,1.65,.13)
    throat=inner.copy()
    throat[:,0]+=1.56*np.exp(-((t-1.88)/.54)**2)-1.86*np.exp(-((t-5.21)/.61)**2)
    qx=19.18-2.8*c*c-.25*c+.41*s
    tips=[(.871,.176,1.19),(1.8,.196,1.39),(2.78,.138,1.09),
          (3.8,.183,.94),(4.696,.216,1.32),(5.568,.178,1.21)]
    raised=sum(amp*np.exp(-((t-center)/width)**2) for center,width,amp in tips)
    # Turn a rounded edge in depth along the undulating silhouette.
    diff=np.roll(rim,-1,0)-np.roll(rim,1,0)
    roll=unit(np.c_[diff[:,2],-diff[:,1]])*.35
    roll*=np.minimum(1.,raised+.26)[:,None]
    mid=[]
    for u in (.13,.27,.42,.56,.68,.79,.88,.95,1.):
        w=1-(1-u)**1.58
        f=1-(1-u**2.04)**1.81
        q=(1-w)*o+w*ring(qx,regular)+f*(rim-ring(qx,regular))
        q[:,0]+=(.65+.44*np.abs(s))*sin(pi*u)+raised*sin(pi*u**1.86)
        q[:,1:]+=roll*sin(pi*u**2)**1.65
        q[:,0]+=.19*sin(pi*u)*np.cos(t*8+u)
        mid.append(q)
    inside=[ring((rim[:,0]-d)*(1-relax)+14.87*relax,rim[:,1:]*(1-u)+throat*u+roll*rounding)
            for d,u,rounding,relax in ((.46,.009,.17,0),(.91,.084,.73,.04),
                                       (1.53,.47,.64,.29),(2.29,.91,.0,.75))]
    inside+=[ring(13.14-.15*c*c,inner),ring(11.38,oval(5.62,4.61,9.54,.18,1.2)),
             ring(9.63,oval(4.31,3.56,9.59,.23,.91)),ring(8.51,oval(3.13,2.8,9.71,.2,.83)),
             ring(7.92,oval(2.01,1.98,9.74,.21,.68)),ring(7.48,oval(.87,1.03,9.77,.18,.66))]
    # Sculpt two soft side walls, with shallow folds running around the
    # corners toward the throat. The folds never bridge the open bite.
    deep=curve(np.asarray(inside[3:]).reshape(-1,k*3),[4,3,2][g.level]).reshape(-1,k,3)
    depth=np.linspace(0,1,len(deep))[:,None]
    cheek=np.abs(c)**2.8*np.sin(pi*depth)**1.11
    arc=deep[...,2]+.31*(deep[...,0]-12)+.21*c
    pressure=.67+.18*np.exp(-((arc-9.5)/2.21)**2)*np.sin(6*arc)
    deep[...,1]-=c*cheek*pressure
    deep[...,2]-=s*np.sin(pi*depth)*(.35+.12*np.sin(depth*26+c*2.))
    inside=inside[:3]+list(deep)
    pts=np.concatenate([p,mid,inside])
    edge=len(p)+len(mid)
    x,y,z=pts.transpose(2,0,1)
    # The fold fades into the cheek behind the hinge.
    bend=z-9.37-.132*y
    y[:edge]-=.32*np.exp(-((bend[:edge]+1.66)/.8)**2)*smooth((y[:edge]-6)/3.)*smooth((x[:edge]-12.)/5.)
    # Fair the lip between the two pinned edges of the mouth. Match the
    # physical width of the smoothing stencil at every resolution.
    for j in range(3):
        span=pts[len(p)-1:edge+5]
        neigh=(np.roll(span,1,1)+np.roll(span,-1,1))*.5
        span[1:-1]+=.078*(span[2:]+span[:-2]-2*span[1:-1])+.13*(neigh[1:-1]-span[1:-1])
    # Fair the surfaces where an overhang rejoins a cheek. Diffuse
    # the correction over neighbouring rings to avoid pinching a quad.
    span=pts[len(p)-2:edge+8]
    for _ in range(75):
        a=span[:-1]
        b=np.roll(a,-1,1)
        d=span[1:]
        e=np.roll(d,-1,1)
        n1=unit(np.cross(b-a,e-a))
        n2=unit(np.cross(e-a,d-a))
        n=unit(n1+n2)
        loss=np.sum(n1*n2,axis=2)
        loss=np.minimum(loss,np.sum(n*np.roll(n,1,1),axis=2))
        loss[1:]=np.minimum(loss[1:],np.sum(n[1:]*n[:-1],axis=2))
        loss=smooth((.72-loss)/.55)
        if loss.max()<.005:break
        loss=np.maximum(loss,np.roll(loss,1,1))
        w=np.maximum(loss[1:],loss[:-1])[...,None]
        for j in range(4):
            w=np.maximum(w,.74*np.maximum(np.roll(w,1,1),np.roll(w,-1,1)))
            w[1:]=np.maximum(w[1:],.68*w[:-1])
            w[:-1]=np.maximum(w[:-1],.68*w[1:])
        lap=span[2:]+span[:-2]+np.roll(span[1:-1],-1,1)+np.roll(span[1:-1],1,1)
        span[1:-1]+=.211*w*(lap-4*span[1:-1])
    # Subdivide the band of lacquer that runs over the front of the
    # bulbs. Shape the pinches on this finer surface for smooth profiles.
    if g.level<2:
        first,last=edge-6,edge-1
        patch=curve(pts[first-1:last+2].reshape(last-first+3,-1),2)[2:-2]
        pts=np.concatenate([pts[:first],patch.reshape(-1,k,3),pts[last+1:]])
        edge+=last-first
        x,y,z=pts.transpose(2,0,1)
    # Pinch the stems in three dimensions. Keep the heavier round ends
    # and let the lower centre bulge curl back over the jaw as in 11.
    front=smooth((x-16.1)/3.26)
    def mound(side,height,width,rise):
        return front*np.exp(-((y-side)/width)**2-((z-height)/rise)**2)
    for side,height,width,rise,strength in [(.45,12.84,2.46,1.14,.65),
                                            (5.39,13.19,2.26,1.13,.55),
                                            (-6.18,9.63,1.66,1.02,.27),
                                            (.05,4.84,2.87,1.33,.4),
                                            (5.74,5.14,2.43,.93,.23)]:
        pinch=mound(side,height,width,rise)
        y-=strength*(y-side)*pinch
        x-=.47*strength*pinch
    y+=.14*mound(.38,11.07,2.32,1.14)+.28*mound(.05,8.1,1.74,.97)
    y-=.35*mound(-.26,6.01,2.14,1.16)+.23*mound(.52,9.86,2.53,1.09)
    z-=.2*mound(-6.15,7.52,1.65,1.31)
    x+=.45*mound(.62,10.9,1.63,1.31)+.42*mound(5.41,11.55,1.51,1.27)
    x+=.44*mound(-6.16,8.32,1.23,.91)+.43*mound(.31,7.37,2.3,1.33)
    x-=.39*mound(-.19+.14*(z-4.),3.9,.47,2.71)
    x+=.39*mound(-1.11,3.43,.86,2.07)+.37*mound(.89,3.66,.68,2.19)
    for _ in range(2 if g.level<2 else 1):
        span=pts[len(p)-1:edge+5]
        delta=span[2:]+span[:-2]-2*span[1:-1]
        cross=np.roll(span[1:-1],-1,1)+np.roll(span[1:-1],1,1)-2*span[1:-1]
        span[1:-1]+=.12*delta+.079*cross
    bend=z-9.37-.132*y
    # Assign the overhanging tips to their roots even when a long drip
    # reaches below the jaw hinge. Feather into the original cheek weights.
    w=1-smooth((bend+2.9)/5.67)
    lipbind=smooth((np.arange(len(pts))[:,None]-len(p)+1)/(edge-len(p)-4))
    lipbind*=1-smooth((np.arange(len(pts))[:,None]-edge-1)/4)
    # Carry the long left drip with the top lip all the way back to
    # its root. A little jaw influence here can turn the hidden side
    # inside out at full gape, especially between detail levels.
    support=smooth((x-12.6)/4.8)*smooth((-y-3.65)/2.24)*smooth((s+.03)/.29)
    lipbind=np.maximum(lipbind,support)
    w=(w*(1-lipbind)+lipbind*smooth((.205-s)/.401))*smooth((x-1.4)/6.45)
    W=np.zeros((*z.shape,8))
    W[:,:,1]=1
    W[:,:,4]=1-w
    W[:,:,5]=w
    W[:len(p),:,2]=UPPER.index('upper_neck')
    W[:len(p),:,4:6]*=follow[:,None,None]
    W[:len(p),:,6]=1-follow[:,None]
    ns=unit(np.cross(np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1),np.gradient(pts,axis=0)))
    join_body(g,trunk,weights,pts,ns)
    g.bone='upper'
    for a,b,tile in [(0,edge+3,LIME),(edge+2,len(pts)-2,PALATE),(len(pts)-3,len(pts),THROAT)]:
        uv=None
        if not a:
            # Share the same UV landmarks across detail levels.
            row=np.r_[np.linspace(0,.49,len(p)),np.linspace(.535,1.,b-len(p))]
            uv=np.stack(np.meshgrid(np.linspace(0,1,k+1),row),-1)
        grid(g,pts[a:b],tile,W[a:b],ns[a:b],caps=False,uv=uv)
    circle=pts[-1]
    weights=W[-1]
    uv=texture(THROAT,np.vstack([np.c_[.5+.42*c,.5+.42*s],[.5,.5]]))
    g.emit(np.vstack([circle,circle.mean(0)]),[(k,j,(j+1)%k) for j in range(k)],
           np.c_[uv,np.vstack([weights,weights.mean(0)])])
    # A broad, rounded tongue grows out of the floor of the mouth.
    # Its underside is buried along the jaw, while only the tip can curl.
    # Lay out the palate, cheek pockets and tongue as two smooth surfaces.
    g.bone='upper_tongue'
    # x, lateral offset, width, underside, crown. Slightly higher at the
    # back where the tongue transitions to the throat.
    sections=[(7.66, .79,1.46,6.78,8.31),(8.63,.89,2.97,5.34,8.64),
              (10.06,1.07,3.91,4.37,8.49),(12.12,1.19,4.41,3.92,8.24),
              (14.06,1.27,4.33,3.76,8.26),(15.72,1.33,4.03,4.44,8.47),
              (16.83,1.52,3.57,5.35,8.54),(17.53,1.66,2.93,5.91,8.46),
              (17.91,1.73,2.08,6.55,8.19),(18.11,1.81,1.29,6.97,7.91),
              (18.18,1.89,.74,7.2,7.73)]
    x,mid,width,base,top=curve(sections,[4,3,2][g.level]).T[:,:,None]
    angle=(np.arange([60,44,26][g.level])*2*pi/[60,44,26][g.level]-pi/2)[None,:]
    co,si=np.cos(angle),np.sin(angle)
    y=mid+width*co
    crease=np.exp(-((y-mid-.14*np.sin(x*1.1))/(.35+.038*(18-x)))**2)
    fat=.5*(top-base)
    z=base+fat*(1+si*(1+.21*co**2))
    anterior=smooth((x-10)/6.4)
    z+=smooth(si)*(.073*np.cos(co*6.8)+.088*co-.263*crease)*smooth((18.34-x)/1.44)
    z+=.086*np.sin(x*1.5+co)*(.34+np.abs(co))
    x=x+anterior*((.039*np.sin(angle*3)-.07*crease*smooth(si))*smooth((18.18-x)/1.43)-.46)
    W=np.zeros((*x.shape,8))
    W[...,0]=1
    W[...,1]=2
    curl=anterior*smooth((z-4.71)/3.46)
    W[...,4]=1.-curl
    W[...,5]=curl
    pts=np.stack([x,y,z],2)
    # Fan around a rounded pole, carrying the tip normals over the end.
    ns=unit(np.cross(np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1),np.gradient(pts,axis=0)))
    grid(g,pts,TONGUE,W,ns,caps=False)
    for i,sign in [(0,-1),(-1,1)]:
        row=pts[i,::sign]
        hands=W[i,::sign]
        n=len(row)
        pole=row.mean(axis=0)+sign*X*(.084 if sign>0 else .19)
        uv=np.c_[np.linspace(0,1,n,endpoint=False),np.full(n,float(sign==1))]
        st=texture(TONGUE,np.vstack([uv,[.5,float(sign==1)]]))
        g.emit(np.vstack([row,pole]),[(n,j,(j+1)%n) for j in range(n)],
               np.c_[st,np.vstack([hands,hands.mean(0)])],np.vstack([ns[i,::sign],sign*X]))

# Seat the pair slightly deeper so the player can turn without the
# leading globe lifting off the brow. Keep their relative offset intact.
CENTRES=np.array([landmark(108,148,19.01),landmark(272,111,16.45)])-np.array([1.05,0,.82])
MID=CENTRES.mean(axis=0)
EYE_BASIS=gaze.eye_basis(CENTRES)

def eye(g,side):
    g.bone=gaze.EYES[int(side==1)]
    r=5.24 if side==1 else 5.06
    # Local vertices keep each joint exactly at its own globe centre.
    center=np.zeros(3)
    aim=rz(8.5 if side==1 else -10.)@ry(-17.8 if side==1 else -11.)@FWD
    def cap(start,end,radius,tile,count,steps,axis=aim):
        a,b=np.meshgrid(np.arange(count)*2*pi/count,np.linspace(start,end,steps))
        n=np.stack([np.cos(a)*np.sin(b),np.sin(a)*np.sin(b),np.cos(b)],axis=2)@axis.T
        grid(g,center+radius*n,tile,normals=n,caps=False)
        if end<.12:
            g.emit(np.vstack([center+radius*n[-1],center+radius*axis[:,2]]),
                   [(count,i,(i+1)%count) for i in range(count)],
                   texture(tile,np.vstack([np.c_[.5+.04*np.cos(a[0]),.5+.04*np.sin(a[0])],[.5,.5]])),
                   np.vstack([n[-1],axis[:,2]]))
    count=[52,36,24][g.level]
    cap(pi-.09,.075,r,WHITE,count,[32,23,16][g.level])
    # Leave enough space at the rear pole for MD3's 1/64 unit grid
    # after rotating the eye at each gaze key.
    cap(.09,.056,r,WHITE,count,3,aim@rx(180))
    cap(.349 if side==1 else .403,.083,r+.074,PUPIL,[44,31,22][g.level],[11,7,5][g.level])
    cap(.033,.015,r+.117,PEARL,12,2,aim@rx(2)@ry(8))

def sculpt(g):
    g.names={'lower':LOWER,'upper':UPPER,'head':['head',*gaze.EYES]}
    face(g,body(g))
    for i in range(2):
        arm(g,i)
        drop(g,i)
        eye(g,2*i-1)
    vial.sculpt(g,LOWER)

def pose(t,gait,act,reverse=False):
    q=t*2*pi
    out=flow(t,gait,reverse,act)
    vial.animate(out,t,gait,reverse,act)
    pitch=1.7*sin(2*q)-10.2*act
    jaw=ry(3.54*sin(2*q)+16.61*act+act*2.12*sin(4*q))
    out['upper']=xf(HINGE,ry(pitch)@rx(.91*sin(q)))
    out['upper_jaw']=xf(HINGE,jaw)
    out['upper_tongue']=mul(out['upper_jaw'],xf((10,0,6),ry(-9.8*act),(.48*act,0,.37*act)))
    out['head']=mul(out['upper'],xf(NECK,rz(5.31*sin(q)+4.31*sin(2*q))@ry(2.17*sin(q)-4.71*act)))
    for i in range(2):
        shoulder,tip=wrist(i,t,gait,act)
        if i==0:out['mount']=shoulder
        out[f'lower_shoulder{i}']=mul(cradle(t,gait),shoulder)
        out[f'lower_tip{i}']=mul(cradle(t,gait),tip)
        dripping(out,i,t,gait,reverse)
    return out
