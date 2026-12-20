"""The slanting glass reservoir on Glurp's back, in the lower rig's rest space."""
from math import cos, sin, pi
import numpy as np
from geometry import GUM, RUBY, GLASS, Z, ry, xf, mul, texture, unit

BASE = np.array([-11.55, 1.44, 3.7])
AXES = ry(-46.)
AXIS = AXES[:,2]
RADIUS = 3.55
FILL = 9.96
SHOULDER = 3.69
END = 14.57
SLOPE = AXES[2,0]/AXIS[2]
SPOKES = 12
JOINTS = ['lower_socket','lower_glass','lower_level']+[f'lower_wave{i}' for i in range(SPOKES)]


def animate(out,t,gait,reverse,act,fall=0.,side=0):
    # The muscle closes sharply, then refills over the rest of the stroke.
    # The liquid responds later. Use the same frequencies as the cradle's
    # fore/aft and lateral shifts so both ends of a stride meet exactly.
    q=t*2*pi
    direction=-1 if reverse else 1
    beat=2*q+.44
    squeeze=.76*sin(beat)-.22*cos(2*beat)+.14*sin(q-.52)
    stroke=.80*sin(beat-.66)-.19*cos(2*(beat-.66))+.13*sin(q-1.14)
    volume=(.81+.19*gait)*stroke-.29*act+.22*fall
    # A rigid vessel with a little delayed pitch in its soft seat. The
    # root of the socket is bound to the skin, only its raised lip gives.
    body=out['lower']
    pitch=(.94+1.57*gait)*sin(2*q-.68)-2.1*act
    recoil=xf(BASE,ry(pitch),AXIS*(.17*squeeze))
    glass=mul(body,recoil)
    out['lower_glass']=glass
    out['lower_socket']=mul(body,xf(BASE,np.eye(3)*(1-.066*squeeze),AXIS*(.28*squeeze)))
    # Intersect a near-horizontal free surface with the inclined barrel.
    # Project gravity into its current frame before adding the delayed wave.
    up=glass[0]@AXES
    still=up[2,0]/up[2,2]
    surge=(.042+.174*gait)*direction*sin(2*q+1.13-.86)+.064*sin(q-.49)
    roll=(.062+.239*gait)*sin(q-1.58)+.077*sin(2*q-.41)+.15*act
    surge+=.135*act*sin(3*q-.7)-.20*fall
    roll+=.29*fall*side
    # The free surface bows in the middle and a raised wave travels around
    # its edge. The sealed end limits the crest, with a soft approach.
    angle=np.arange(SPOKES)*2*pi/SPOKES
    x,y=RADIUS*np.cos(angle),RADIUS*np.sin(angle)
    wave=(.56+.44*gait)*(.24*np.sin(2*angle-3*q)+.11*np.cos(3*angle+2*q+.73))
    height=FILL+volume+(-still+surge)*x+(-up[2,1]/up[2,2]+roll)*y+wave
    ceiling=END-.40
    height=ceiling-.31*np.logaddexp(0.,(ceiling-height)/.31)
    height=np.maximum(height,SHOULDER+.66)
    center=volume+.22*cos(2*beat-1.1)
    for name,delta in zip(JOINTS[2:],np.r_[center,height-FILL+SLOPE*x]):
        out[name]=mul(glass,xf(shift=AXIS*delta))


def sculpt(g,names):
    n=(40,26,16)[g.level]
    a=np.arange(n)*2*pi/n
    c,s=np.cos(a),np.sin(a)
    indices=[names.index(j) for j in JOINTS]
    # Each cross-section has its own radius and axial distance. The local
    # +X spoke points toward the high wall. Share the cut on the underside.
    def ring(r,z):
        return np.stack((r*c,r*s,z+0*c),axis=-1)
    def fixed(j=1):
        w=np.zeros((n,8))
        w[:,0]=indices[j]
        w[:,4]=1.
        return w
    def surface(radius,f=1.,angle=a):
        # Edge vertices interpolate two adjacent spokes. Blend to the
        # pumping centre on the inside and the rigid bottle at the base.
        j=angle*SPOKES/(2*pi)
        k=np.floor(j).astype(int)
        r=radius/RADIUS
        w=np.zeros((np.size(j),8))
        w[:,0]=indices[1]
        w[:,1]=indices[2]
        w[:,2]=indices[3]+k%SPOKES
        w[:,3]=indices[3]+(k+1)%SPOKES
        w[:,4:6]=[1-f,f*(1-r)]
        w[:,6]=f*r*(1-(j-k))
        w[:,7]=f*r*(j-k)
        return w
    def lathe(rows,tile,normals=None):
        points,weights,v=zip(*rows)
        uv=np.stack(np.meshgrid(np.linspace(0,1,n+1),v),axis=-1)
        g.rings(np.array(points)@AXES.T+BASE,tile,weights=np.array(weights),
                uv=uv,caps=False,normals=None if normals is None else normals@AXES.T)

    # A compressed fold of lime slime, wider at the base and pulled up
    # along the uphill side. Its embedded edge follows the sloping back.
    g.bone='lower_socket'
    rows=[]
    for r,z,bend,flex in [(4.25,-.85,1.,0.),(4.04,-.06,1.,.08),(3.64,.44,.86,.24),
                           (3.23,1.03,.52,.42),(3.12,1.37,.32,.78),(3.29,1.65,.22,1.),
                           (3.21,1.94,.17,1.),(2.93,2.10,.14,1.),(2.42,2.12,.10,.75),
                           (1.85,1.83,0.,.40)]:
        profile=.45*r*c-.046*(r*s)**2-.091*r*s+.135*np.cos(3*a+.4)
        pts=ring(r*(1+.036*np.cos(3*a+.4)+.017*np.sin(5*a)),z+bend*profile)
        w=fixed(0)
        w[:,1]=names.index('lower')
        w[:,4]=flex
        w[:,5]=1-flex
        rows.append((pts,w,(z+1.)/3.4))
    lathe(rows,GUM)

    # The ruby wall and the clear headspace meet on a shared moving edge.
    # This keeps the fill visible even in the VJ player with blending off.
    g.bone='lower_level'
    wall=FILL-SLOPE*RADIUS*c
    rows=[(ring(r,z),fixed(),v) for r,z,v in
          [(1.81,1.20,.0),(2.15,1.63,.035),(2.22,2.18,.10),
           (2.53,2.42,.13),(3.13,2.65,.19),(3.42,2.96,.22),
           (3.53,3.31,.27),(RADIUS,SHOULDER,.32)]]
    for f,v in ((.33,.42),(.61,.54),(.82,.60)):
        rows.append((ring(RADIUS,SHOULDER+f*(wall-.19-SHOULDER)),surface(RADIUS,f),v))
    rows.extend([(ring(RADIUS,wall-.19),surface(RADIUS),.65),
                 (ring(RADIUS,wall),surface(RADIUS),.69)])
    # Liquid rises at the edge, then curves down to a free surface. The
    # top has actual triangles so looking down through the glass shows red.
    for r,d,v in [(3.47,.032,.73),(3.34,-.056,.78),(3.12,-.15,.82),
                  (2.56,-.21,.86),(1.65,-.23,.91),(.69,-.23,.96)]:
        rows.append((ring(r,FILL-SLOPE*r*c+d),surface(r),v))
    lathe(rows,RUBY)
    def disk(row,tile,z,v,normal,weight):
        pts,w,_=row
        uv=np.c_[np.linspace(0,1,n,endpoint=False),np.full(n,v)]
        attr=np.c_[texture(tile,np.vstack((uv,[.5,v]))),np.vstack((w,weight))]
        g.emit(np.vstack((pts,[0,0,z]))@AXES.T+BASE,[(n,i,(i+1)%n) for i in range(n)],
               attr,np.tile(AXES@unit(np.array(normal,float)),(n+1,1)))
    disk(rows[-1],RUBY,FILL-.23,.97,[SLOPE,0,1],surface(0)[0])

    # A few trapped air pockets break the surface. The bottom of each
    # dome stays submerged even at the largest roll. All ride the wave.
    for x,y,r in [(1.47,1.58,.38),(1.94,1.12,.19),(1.76,1.92,.125),
                  (-.73,-2.32,.24),(-.46,-2.54,.13)][:5-g.level]:
        # At MD3 precision, a dense ring at the pole of a tiny bubble
        # quantizes to coincident points. Space the last ring by radius.
        count=min((14,10,8)[g.level],max(7,round(48*r)))
        theta=np.arange(count)*2*pi/count
        layers=[]
        weights=[]
        arcs=(-.95,0.,.48,.85,1.13) if r>=.20 else (-.95,0.,.58,1.04)
        for arc in arcs:
            px=x+r*cos(arc)*np.cos(theta)*.73
            py=y+r*cos(arc)*np.sin(theta)
            pz=FILL-SLOPE*px-.22+r*(1.14*sin(arc)-.27)
            layers.append(np.stack([px,py,pz],axis=-1))
            weights.append(np.vstack([surface(np.hypot(i,j),angle=np.arctan2(j,i))
                                      for i,j in zip(px,py)]))
        uv=np.stack(np.meshgrid(np.linspace(0,1,count+1),np.interp(arcs,[-.95,0.,.48,.85,1.13],
                            [.33,.43,.655,.72,.78])),-1)
        middle=surface(np.hypot(x,y),angle=np.arctan2(y,x))[0]
        g.rings(np.array(layers)@AXES.T+BASE,RUBY,uv=uv,weights=np.array(weights),
                capweights=[middle,middle])

    # Thick rolled end and shallow convex cap. Hold the two ends still
    # relative to the same glass joint while the internal boundary travels.
    g.bone='lower_glass'
    rows=[(ring(RADIUS,wall),surface(RADIUS),0.),
          (ring(RADIUS,END),fixed(),.51)]
    rows.extend((ring(r,z),fixed(),v) for r,z,v in [
        (3.57,14.75,.55),(3.51,14.99,.59),(3.35,15.16,.64),
        (3.10,15.25,.69),(2.75,15.24,.75),(2.35,15.17,.81),
        (1.33,15.13,.90),(.64,15.13,.97)])
    pts=np.asarray([p for p,_,_ in rows])
    normal=unit(np.cross(np.roll(pts,-1,1)-np.roll(pts,1,1),np.gradient(pts,axis=0)))
    normal[:2]=ring(1.,0.)
    normal[-1]=Z
    lathe(rows,GLASS,normal)
    disk(rows[-1],GLASS,15.13,.98,[0,0,1],fixed()[0])
