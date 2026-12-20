"""Webbed four-digit hands. Each wrist, palm and all four pads share one skin."""
from math import pi, sin, cos, sqrt
import numpy as np
from geometry import WEB, unit, ry, rz
from webbing import Surface, boundary
PALM=np.array([10.52,16.,-.21])

# Centre, half-width, half-depth, bend, sweep, wrist influence. The last
# section splits into the four openings at the knuckles.
GRIP=[
    (-5.,-3.30,.32,1.23,1.19,-12,24,0.),
    (-3.45,-2.61,.83,1.19,1.08,-6,28,0.),
    (-2.19,-1.82,.88,1.05,1.02,9,30,0.),
    (-1.33,-1.12,.66,.98,.94,14,24,0.),
    (-.72,-.63,.46,1.04,.84,12,13,0.),
    (-.24,-.22,.36,1.39,.83,9,6,0.),
    (.31,.08,.29,1.72,.76,15,2,0.),
    (.79,.26,.10,1.78,.53,31,0,0.)]
SCOUT=[
    (-3.61,0.,1.44,1.83,1.63,26,0,0.),
    (-2.47,0.,.90,1.69,1.51,25,0,.12),
    (-1.80,0.,.57,1.58,1.39,19,0,.29),
    (-1.19,0.,.27,1.64,1.29,16,0,.45),
    (-.63,0.,.09,1.87,1.22,13,0,.61),
    (-.04,0.,-.05,2.12,1.19,14,0,.76),
    (.56,0.,-.24,2.23,1.02,22,0,.91),
    (1.16,0.,-.52,2.16,.72,31,0,1.)]


def hand(g,who,side):
    """0 rests on the collar, 1 works the sleeves, 2 grips the lower welts."""
    scout=who==1
    moving=scout
    slope=.0
    if scout:
        origin=PALM*[1,side,1]
        label='left' if side>0 else 'right'
        g.bone='cuff'+label
    else:
        g.bone='coat'
        if who==0:origin=np.array([8.21,8.54*side,19.34])
        elif side>0:origin=np.array([9.48,7.6,-11.66]);slope=.08
        else:origin=np.array([9.48,-5.6,-11.66]);slope=.11

    def skin(wrist,finger=0,flex=0.):
        if moving:
            return [g.names.index(g.bone),g.names.index('grip'+label),0,0,1.-flex,flex,0.,0.]
    surf=Surface()
    across,depth=[(3,3),(2,2),(1,2)][g.level]
    rim=boundary(4*across,depth)
    rows=SCOUT if scout else GRIP
    prev=None
    for k in [range(8),(0,2,3,4,5,6,7),(0,2,4,5,6,7)][g.level]:
        x,y,z,width,height,pitch,yaw,wrist=rows[k]
        # Wind the exposed forearm round the inside of the coat edge.
        if who==0 or (who==2 and side>0):
            sweep=(0.,.19,.41,.70,1.,.77,.31,0.)[k]
            y-=sweep*(.81 if who==0 else 1.13)
            x+=sweep*(.52 if who==0 else .22)+(.24 if who==0 else 0.)
            yaw+=12.*sweep
        frame=rz(yaw)@ry(pitch)
        centre=np.array([x,y,z])
        blend=max(0.,(k-4)/3)
        ring=[]
        for i,j in rim:
            u=i/(2*across)-1.
            v=j*2/depth-1.
            # Round section at the wrist, flatter and wider at the knuckles.
            l=u*sqrt(1-(.35-.29*blend)*v*v)
            h=v*sqrt(1-(.76-.46*blend)*u*u)
            ridge=-cos(4*pi*u)*blend
            pos=centre+frame@np.array([-.16*u*u*blend,width*l,height*h*(1.+.095*ridge)])
            ring.append(surf.add(pos,l,h,.053+.049*k,.39 if k>=5 else .19,skin(wrist)))
        if prev is None:
            surf.close(ring[::-1],surf.add(centre,.0,.0,.004,.0,skin(0.)))
        else:surf.join(prev,ring)
        prev=ring

    # Each interior edge belongs to two neighbouring fingers. Both use
    # identical positions, normals, texture coordinates and bone weights.
    base=dict(zip(rim,prev))
    for i in range(across,4*across,across):
        lo,hi=(surf.points[base[i,j]] for j in (0,depth))
        for j in range(1,depth):
            f=j/depth
            pos=lo+f*(hi-lo)+frame[:,0]*.13
            base[i,j]=surf.add(pos,i/(2*across)-1.,2*f-1.,.406,.48,skin(1.))

    contour=boundary(across,depth)
    angle=(2*np.arange(len(contour))-across)*pi/len(contour)-pi*.5
    for finger in range(4):
        loop=[base[i+across*finger,j] for i,j in contour]
        f=finger-1.5
        start=np.mean([surf.points[i] for i in loop],axis=0)
        if scout:
            d=[1.67,3.42,3.77,3.06][finger]
            p1=np.array([2.03-.10*abs(f),1.14*f,-.96])
            p2=np.array([2.46-.17*abs(f),1.36*f,.88-d])
            end=np.array([2.29-.16*abs(f),1.45*f,-d])
            width=.562
            if finger==0:
                # Curl the thumb into the opposite side of the grip.
                p1=np.array([1.60,-2.14,-.51])
                p2=np.array([2.34,-2.53,-1.10])
                end=np.array([2.72,-2.06,-d])
                width=.605
        else:
            d=[1.10,1.50,1.59,1.22][finger]
            p1=np.array([1.24-.07*abs(f),.37+.87*f,-.16])
            p2=np.array([1.34-.07*abs(f),.52+.99*f,.49-d])
            end=np.array([1.19-.048*abs(f),.61+1.055*f,-d])
            width=.398
        width*=[.94,1.0,1.,.965][finger]
        def curve(t):
            q=1.-t
            center=q**3*start+3.*q*q*t*p1+3.*q*t*t*p2+t**3*end
            tangent=q*q*(p1-start)+2.*q*t*(p2-p1)+t*t*(end-p2)
            tangent[1]=0.
            return center,unit(tangent)
        # A narrow shaft, a gentle joint and a flattened, flared end.
        # The distal rings continue the shaft instead of capping it.
        root=.73 if scout else .68
        # On a short hooked finger leave room under the web for MD3's
        # 1/64-unit rounding when the entire coat rotates during recoil.
        start_t,thickness,mid,joint=(.225,1.08,.415,.56) if scout else (.34,.93,.50,.618)
        stem=[(start_t,1.,thickness,.456,.38),(mid,.81,.87,.513,.22),(joint,.75,.80,.565,.13),
              (.735,.81,.80,.606,.12),(.89,.69,.71,.65,.1),(1.,.73,.67,.69,.1)]
        pad=[(-.84,.87,.65,.739),(-.44,1.12,.65,.79),(.0,1.21,.64,.842),
             (.51,1.09,.54,.892),(.88,.76,.38,.935),(1.06,.38,.205,.965)]
        def section(c,tangent,w,h,phase,relax,weight):
            normal=np.array([-tangent[2],0,tangent[0]])
            ring=[]
            for a in angle:
                u,v=cos(a),sin(a)
                sole=.135*max(-v,0.)**3*np.exp(-((phase-.856)/.078)**2)
                pt=c+width*(np.array([0.,w*u,0.])+normal*(h*v-sole))
                ring.append(surf.add(pt,.62*u+.21*f,v,phase,relax,skin(1.,finger,weight)))
            surf.join(loop,ring)
            return ring
        for index in [range(6),(0,2,3,5),(0,2,5)][g.level]:
            t,w,h,phase,relax=stem[index]
            c,tangent=curve(t*root)
            loop=section(c,tangent,w,h,phase,relax,min(1.,.12+1.52*t))
        _,axis=curve(1.)
        for index in [range(6),(0,1,2,3,4),(1,2,4)][g.level]:
            t,w,h,phase=pad[index]
            if t<0:c,tangent=curve(1.+(1.-root)*t)
            else:c,tangent=end+axis*width*t,axis
            loop=section(c,tangent,w,h,phase,.095,1.)
        surf.close(loop,surf.add(end+axis*width*1.12,.21*f,.0,.993,.055,skin(1.,finger,1.)))
    surf.emit(g,who*16+WEB,origin,side,slope)
