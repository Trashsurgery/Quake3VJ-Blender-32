"""Anatomy in bind space. Each limb has a ball joint and two long bones."""
import numpy as np
from math import sin, cos, pi
from geometry import *
from motion import lower,upper,TONGUE,rest,orbit,hook
from visor import cap,badge
from fit import fit

def curve(g,path,r,tile,n=8,steps=2,rough=.045,**opts):
    r=np.broadcast_to(np.asarray(r,float),len(path))
    opts.setdefault('ends','end' if r[-1]<.38 else False)
    g.tube([(*v,w) for v,w in zip(path,r)],tile,n,steps,rough,**opts)

def legs(g):
    g.bone='keel'
    g.lump([-2.,0,-6],[16.,10.3,5.5],BLOOD,18,9,.09)
    # Muscular ventral seam and progressively shorter abdominal straps.
    for j in range(5 if g.level<2 else 3):
        x=6.4-j*(4.31 if g.level<2 else 8.62)
        z=-12.12+.017*(x+2.)**2
        curve(g,[[x-2,-9,-6.3],[x,-5.,z+.97],[x-.42,0,z],[x,5,z+.6],[x-2,9,-6.3]],
              [1.24,1.63,1.68,1.63,1.24],GUM if j%2 else MUSCLE,8,2,flat=.74)
    for i in range(8):
        j=i%4
        s=1 if i>=4 else -1
        a,b,c=rest(i)
        g.bone='femur'+str(i)
        beyond=unit(c*[.8,1,0])
        g.lump(a,[4.3,3.55,3.9],MARROW,8,5)
        # Proximal muscle with an ivory tendon laid down one edge.
        delta=b-a
        D=unit(delta)
        side=unit(np.cross(D,Z))
        top=unit(np.cross(side,D))
        def u(t,o=0.,z=0.):return a+t*delta+side*o+top*z
        curve(g,[a,u(.19,0,.25),u(.42,0,1),u(.65,0,1.2),u(.89,0,.28),b],
              [3.,3.5,3.26,2.06,1.79,1.87],MUSCLE,12,2,.073)
        curve(g,[u(.1),u(.28,-.35,3.52),u(.55,-.6,3.47),u(.77,-.25,2.35),b],
              [1.4,1.21,.79,.71,1.01],IVORY,8,2)
        if g.level==0 or (g.level==1 and j in (0,3)):
            curve(g,[a,u(.35,1.9,-1.43),u(.6,1.81,-1.25),b],[1.,1.04,.62,.33],FASCIA,7,2)
            curve(g,[a,u(.21,-1.,-2.68),u(.57,-.52,-2.13),b],[1.1,.97,.76,1.24],VEIN,7)
        g.bone='shin'+str(i)
        d=c-b
        D=unit(d)
        side=unit(np.cross(D,beyond))
        rim=unit(np.cross(side,D))
        def v(t,o=0.,z=0.):return b+t*d+side*o+rim*z
        # Turn the muscle over a swollen patella. The taper wraps down
        # over the joint. An oblique tendon ties it back to the shin.
        g.lump(v(.018,0,.52),[2.51,2.91,3.57],FASCIA,19,10,.092,facing(D,rim),phase=i)
        if g.level<2:
            curve(g,[v(-.027,0,.73),v(-.018,1.79,2.12),v(.05,2.68,1.51),
                     v(.124,1.99,.1),v(.16,.8,.23)],[1.,.72,.89,.54,.43],GUM,7)
            curve(g,[v(-.032,0,.95),v(.005,-2.26,2.2),v(.084,-2.18,1.56),v(.143,-1.,1.1)],
                  [.6,.45,.44,.61],VEIN,6)
        # Ossified blade starts thick and splits into two cords at the ankle.
        curve(g,[b,v(.11,0,1),v(.26,0,2),v(.43,0,2.5),v(.69,.36,1.22),v(.9,.22,.67),c],
              [1.85,2.35,2.01,1.45,1.03,.73,1.],IVORY,16,3,.041)
        curve(g,[b,v(.18,.3,.3),v(.37,.54,.3),v(.57,.45,.62),v(.74,.29,1.16),c],
              [2.06,2.5,1.91,1.33,.85,.56],MUSCLE,14,3)
        if g.level==0 or (g.level==1 and j in (0,3)):
            curve(g,[b,v(.19,-1.46,-.25),v(.4,-1.51,.46),v(.62,-.67,1.),c],
                  [1.1,1.42,.97,.74,.43],FASCIA,7,2)
        # Sickles and dark dried tips.
        curve(g,[b,v(-.074,.25,.95),v(-.132,.65,1.98),v(-.214,.43,2.52)],
              [1.86,1.52,.89,.105],IVORY,8,2)
        if j==3:
            center=v(.281,-.165,.865)
            front=unit(np.array([.92,s*.7,0.]))
            R=facing(-D,front)
            if g.level==0:fit(g,center,R,True)
            # Armband around the forward shin. A raised enamel disc faces out.
            # The stitched panel occupies a protected corner of the cloth
            # tile. Map around the arm instead of across a flat annulus.
            n=[22,13,9][g.level]
            a=np.arange(n)*2*pi/n
            shell=[center+(r*np.stack((np.cos(a),np.sin(a),np.zeros(n)),axis=1)+z*Z)@R.T
                    for z,r in [(-3.14,3.49),(-2.35,3.63),(.16,3.74),(2.74,3.72),(3.17,3.61)]]
            u,w=np.meshgrid(np.linspace(.009,.201,n+1),np.linspace(.012,.129,len(shell)))
            if s<0:u=.045+.82*u/.201
            if s<0:w=.125+.65*w/.129
            g.rings(shell,CLOTH if s==1 else BLOOD,caps=False,uv=np.stack([u,w],axis=-1))
            for sign in (-1,1):
                o=center+sign*3.12*D
                g.spin(o,[(-.29,3.27),(-.29,3.62),(-.19,3.79),(.17,3.79),(.29,3.62),(.29,3.27)],LEATHER,R,20,False)
                g.spin(o-sign*D*.46,[(-.095,3.46),(-.075,3.743),(-.04,3.766),(.04,3.766),(.075,3.743),(.095,3.46)],BRASS,R,28,False)
            N=unit(front-D*(D@front))
            radial=unit(np.cross(-D,N))
            B=np.stack([radial,-D,N],axis=1)
            g.spin(center+N*3.44,[(-.92,2.51),(.36,2.73),(.55,2.61)],IRON,B,24)
            g.spin(center+N*4.,[(-.14,2.56),(.06,2.53)],SEAL,B,24,'end')
            if g.level<2:
                for h in (-1,1):
                    P=unit(N+.98*h*radial)
                    for dv in (-2.06,2.06):
                        g.spin(center+P*3.65+D*dv,[(-.19,.27),(.12,.31),(.25,.18)],
                               BRASS,facing(P,D),8,'end')
        elif j==0 or (i==2 and g.level!=2):
            for f in [.41,.535]:
                r=2.82-(f-.41)*4
                if g.level==0:fit(g,v(f,0,1.32),facing(D,X),False)
                else:g.spin(v(f,0,1.32),[(-.57,r),(.59,r-.06)],LEATHER,facing(D,X),14,False)
        else:
            for k in range(3-g.level):
                h=.26+.089*k
                curve(g,[v(h,0,3),v(h+.03,-.14,4.27),v(h+.092,-.06,4.97-k*.29)],
                      [1.-.13*k,.57,.09],IVORY,6,1)
        g.bone='claw'+str(i)
        g.lump(c-.38*Z,[1.39,1.46,1.76],MARROW,16,10,.063)
        out=hook(i)
        # A chipped keratin hook rolls into a short flat plantar pad.
        # Horizontal rings keep every stance at exactly -24 on all LODs.
        tangent=unit(np.cross(out,Z))
        a=np.arange([17,7,5][g.level])*2*pi/[17,7,5][g.level]
        rings=[]
        for z,off,r in ((0.,0.,1.02),(-.65,.28,1.22),(-1.21,.62,1.31),(-1.67,.94,1.27),
                        (-2.1,1.24,1.15),(-2.47,1.44,1.01),(-3.1,1.65,.825),
                        (-3.66,1.72,.67),(-4.01,1.68,.55),(-4.37,1.56,.44),(-4.72,1.39,.34),(-5.,1.18,.236)):
            rings.append(c+off*out+z*Z+r*(np.cos(a)[:,None]*out+np.sin(a)[:,None]*tangent*.74))
        g.rings(rings,LEATHER,caps='end')
        g.bone='spur'+str(i)
        curve(g,[c,c-.92*out-1.04*Z,c-out*1.61-2.74*Z,c-out*1.41-3.71*Z,c-out*.85-4.39*Z],
              [1.04,.96,.69,.48,.1],IVORY,13,3,.024)
    return list(g.batches('talon',list(lower('STALK',0))))

def anatomy(g):
    rng=np.random.default_rng(65)
    g.bone='core'
    g.lump([-5,0,1],[20.,12.,10.8],BLOOD,17,10,.085,ry(5))
    g.lump([-13,0,3],[14.,11.3,10.9],MUSCLE,16,8,.142,ry(-14))
    # Split the pelvis along the spine. An exposed chain of centra continues
    # out the back, with the dorsal process left standing on each joint.
    spine=[np.array([8.-4.3*i,.5*sin(i),10.+4.8*sin(i*.47)-max(0,i-6)**1.6*1.64]) for i in range(10)]
    curve(g,spine,[2.95,2.85,2.47,2.33,2.31,2.55,2.61,2.22,1.41,.39],VEIN,9,2)
    for j,p in enumerate(spine[1:-1],1):
        R=facing(spine[j+1]-spine[j-1],Y)
        g.spin(p,[(-1.95,2.66),(-1.57,2.96),(0,2.52),(1.46,2.9),(1.91,2.6)],IVORY,R,12,False)
        if j==1:continue
        curve(g,[p,p+Z*2.8-X*.6,p+Z*(6+.55*sin(j))-X*2.8,p+Z*6.-X*4.2],
              [1.57,1.92,.73,.1],IVORY,8)
    for s in [-1,1]:
        g.bone='lung'+str(s)
        g.lump([-7.,6.7*s,5.8],[13.8,6.7,8.45],GUM if s==1 else FASCIA,17,10,.141,ry(11))
        # Loop of intestine folded back on itself. Vary depth and thickness
        # at each bend, then weave dark vein and artery along the saddle.
        path=[(4.,7.,3.),(2.,10.8,4.),(-1.,12.2,7.9),(-6.,11.5,8.4),
              (-8.7,13.,4.5),(-6.,13.1,1.4),(-1.,12.6,.7),(-.4,12.4,-3.2),(-6.,13.,-4.4),
              (-14.,11.7,-2.3),(-20.,8.47,1.2),(-17.6,10.1,4.74),(-13.,12.1,4.81),(-12.,10.6,10.1),(-16.,7.,10.3),(-17.,2.,6.)]
        path=np.array(path)*[1,s,1]
        curve(g,path,[1.68+sin(i*1.06+s)*.35 for i in range(len(path))],INTESTINE,11,3,.085)
        for n in range(2):
            path=[]
            for i in range(10):
                a=1.16+i*.28
                path.append([-8.+12.*cos(a),s*(8.+(4.34-n*.65)*sin(a)),5.53+2.53*n+2.3*sin(i*1.5+.48)])
            curve(g,path,[1,1.3,.51,.45,.7,.84,.56,.67,.7,.9],VEIN if n else BLOOD,7,2)
        # Ribs flaring backwards from the spine like the prongs of a trap.
        g.bone='rib'+str(s)
        for i,x in enumerate([5.6,1.3,-3.2,-7.9,-12.2,-16.8]):
            z=11.9+sin(.73*i)*2.3
            bend=(i-2)*.39
            path=np.array([(x,0,z-1.5),(x+.5,3.4,z+1),(x+.2,7.6,z+1.45),
                           (x-.73,11.8,z+.34),(x-1.43,14.7,z-2.4),
                           (x-1.74,16.1+bend,z-5.35),(x-1.61,17.97+bend,z-5.15)])
            path[:,1]*=s
            path[-1,2]+=rng.uniform(-2.5,.64)
            path[-1,0]-=.78+sin(i*2.3)*.79
            path[-2,2]-=.6
            path[3:6,0]+=.42*sin(i*1.62+s)
            path[4:,1]+=s*.58*cos(i+s)
            curve(g,path,[1.64,1.79,1.54,1.4,1.08,.66,.118],IVORY,9,3,.078,flat=.72,phase=i+s)
            if g.level==0:
                curve(g,[path[1]-Z,path[2]-Z*1.24,path[3]-Z*1.26,path[4]-.79*Z],
                      [.84,.45,.27,.22],BLOOD,6)
        # A blunt, pulsing mass and tendons at the open end of the trunk.
        g.bone='lung'+str(s)
        p=np.array([-22.,s*5.,1.+.62*s])
        for j in range(2 if g.level<2 else 1):
            cord=[[-15,4,7],[-21,7,8.3-j],[-24.7,8.44+j,6.-j],[-26.36,10.2,3.24-j],[-25,10.1,-.6],[-23,7.,-2.]]
            curve(g,np.array(cord)*[1,s,1],[.57,.74,.68,.45,.86,.5],VEIN if j==0 else BLOOD,7)
        g.lump(p,[6.7,6.6,7.4],GUM,14,9,.175)
        for i in range(4-g.level):
            off=(i-1.5)*2.25
            path=np.array([[-23.,5.,4.],[-27.,5.+off,1.],[-27.36,7.+off,-4.],[-29.,6.+off,-6.],[-26.8,4.+off,-6.],[-21.,3.,-3.5]])
            path[:,1]*=s
            path[:,2]+=i*1.84+.67*s*sin(i+1)
            curve(g,path,[1.09,1.36,1.17,.89,1.,1.2],INTESTINE if i%2==1 else MUSCLE,8,3)
    g.bone='core'
    # Pins and black field harness crossing the back.
    for i in range(2):
        x=-19.1+i*20.4
        for s in [-1,1]:
            path=np.array([[x-1.,0,13.],[x-2.,5.1,13.],[x-.5,10.4,10.7],[x,13.7,5.8],[x+3.,14.3,-1.1],[x+6.3,10.1,-4.7]])*[1,s,1]
            curve(g,path,[1.8,2.1,1.75,1.86,1.57,1.1],LEATHER,10,3,ref=X,flat=.38)
            if i==0:
                R=rz(118*s)@ry(-31)
                p=path[3]+.75*R[:,0]
                g.box(p,[.88,4.25,5.1],STEEL,R)
                g.box(p+R[:,0]*.49,[.44,3.31,4.32],CLOTH,R)
                g.drum(p+R[:,0]*.74,1.43,.42,SEAL,R@FWD,15)
                for dd in (-1,1):
                    g.drum(p+R[:,0]*.76+R[:,2]*1.73*dd,.23,.39,BRASS,R@FWD,7)

def eye(g,i):
    p,r,R=orbit(i)
    A,B,N=R.T
    # A recessed annular socket blends back into the brow. The iris is
    # an inset domed lens, keeping its perimeter below the lid shell.
    g.bone='skull'
    g.spin(p,np.array([(-1.83,.63),(-1.16,1.14),(-.55,1.34),(.12,1.26),
             (.39,1.15),(.43,1.04),(.14,.91)])*r,GUM,R,16,False)
    g.spin(p,np.array([(-.38,1.12),(.43,1.075),(.46,.94),(.26,.80)])*r,THROAT,R,15,False)
    g.sockets.extend([len(g.parts['skull'])-2,len(g.parts['skull'])-1])
    g.bone='eye'+str(i)
    n=20 if r>1.6 else 14
    g.spin(p,np.array([(-.75,.59),(-.24,.96),(.23,.98),(.49,.862),(.595,.788)])*r,FASCIA,R,n,False)
    g.spin(p,np.array([(.546,.844),(.735,.69),(.899,.497),(.983,.29),(1.011,.16)])*r,IRIS,R,n,'end')
    # Upper & lower lids rotate about the canthal axis, like two
    # hemispherical shutters with a thick turned wet edge.
    for s in (1,-1):
        g.bone=('lid' if s==1 else 'lowerlid')+str(i)
        n=[14,10,8][g.level] if r>1.6 else [10,8,7][g.level]
        a=np.linspace(-1.46,1.46,n)
        open_angle=49 if s==1 else 45
        # No chord may pass through the cornea when the eye closes.
        rows=[(open_angle+1,.953),(open_angle-1,1.113),(open_angle+7,1.155),
              (open_angle+34,1.16),(open_angle+61,1.15),(136,1.11)]
        pts=[]
        for theta,rad in rows:
            h=np.radians(s*theta+2.3*np.sin(2*a+i*.7))
            xyz=np.stack((np.sin(a),np.cos(a)*np.sin(h),np.cos(a)*np.cos(h)),axis=1)
            pts.append(p+(r*rad)*xyz@R.T)
        pts=np.array(pts)[::s]
        v=pts.reshape(-1,3)
        k=np.arange(n-1)[None,:]+n*np.arange(len(pts)-1)[:,None]
        k=k.reshape(-1,1)
        faces=np.vstack([k+[0,1,n+1],k+[0,n+1,n]])
        uv=[(u,w) for w in np.linspace(.16,.82,len(pts)) for u in np.linspace(.06,.94,n)]
        g.emit(v,faces,texture(GUM if s==1 else MUSCLE,uv))
    g.bone='skull'

def palate(g):
    # A continuous, weighted funnel. It stretches between the mandibles
    # instead of presenting a flat black plug through an open mouth.
    ids=list(upper('STALK',0.))
    n=[26,18,12][g.level]
    a=np.arange(n)*2*pi/n
    rows=[(15.4,10.,9.1),(18.25,8.33,8.87),(19.91,6.83,8.06),(20.3,5.86,7.24),
          (19.24,5.,6.24),(19.72,4.52,5.57),(18.62,3.81,4.46),(19.09,3.27,3.72),
          (17.92,2.82,3.04),(16.48,2.31,2.16)]
    # Tuck the roof beneath the eye shelf, retaining the lower throat.
    vault=[6.72,6.61,6.41,6.14,5.6,5.,4.11,3.72,3.04,2.16]
    rows=[(*row,roof) for row,roof in zip(rows,vault)]
    if g.level==2:rows=rows[:4]+rows[5::2]
    pts=[];weights=[]
    for j,(x,y,z,roof) in enumerate(rows):
        q=.21*np.sin(5*a+j*.49)+.13*np.sin(9*a+j*.28)
        pts.append(np.stack([x+q,(y+.41*q)*np.cos(a),-.38+(np.where(np.sin(a)>0,roof,z)+.84*q)*np.sin(a)],axis=1))
        row=[]
        for t in a:
            amount=min(1.,(y/6.7)**1.56)*abs(cos(t))**1.52
            row.append([ids.index('skull'),ids.index('jaw'+str(1 if cos(t)>0 else -1)),0,0,1.-amount,amount,0.,0.])
        weights.append(row)
    g.rings(pts,THROAT,caps='end',weights=np.array(weights))
    # The palatal folds rise around the tongue as it clears the lips.
    for s in (-1,1):
        for i in range(3-g.level):
            a=np.linspace(-1.41,1.39,11)
            p=[[19.96-.42*i+.23*sin(4*t+i+s)-2.1*(abs(t)/1.41)**5,s*(5.89-i)*cos(t),-.41+(7.21-i)*sin(t)-.84*max(0.,sin(t))**2] for t in a]
            def lining(u):
                theta=a[0]+u*(a[-1]-a[0])
                w=((5.89-i)/6.7)**1.56*abs(cos(theta))**1.52
                return [ids.index('skull'),ids.index('jaw'+str(s)),0,0,1.-w,w,0.,0.]
            curve(g,p,[.23,.39,.4,.56,.46,.59,.48,.37,.56,.42,.23],
                  BLOOD if i%2==0 else GUM,7,2,.12,ends=False,bind=lining)

def maw(g):
    rng=np.random.default_rng(94)
    g.bone='skull'
    g.lump([8.8,0.,2.6],[8.1,10.4,12.5],MUSCLE,16,10,.051)
    roof_start=len(g.parts['skull'])
    palate(g)
    g.vault=range(roof_start,len(g.parts['skull']))
    g.sockets=[]
    # The upper cranium and sweatband share a shaped perimeter in visor.py.
    g.lump([15.,-.48,-7.2],[4.8,6.6,3.7],BLOOD,16,9,.15)
    for s in (-1,1):
        # A soft brow carries the socket cluster into the skull, below the cap.
        curve(g,[[11.,2*s,12.5],[14.,6*s,12.7],[16.,7*s,11.9],[15.6,9.2*s,9.],[14.,7*s,6.2]],
              [2.,2.2,2.45,2.14,2.4],GUM,10)
        if s==-1:
            # Roll the cheek back only under the outer eye. The cheek
            # previously cut across the orbital fold and left a sharp tip.
            p,r,R=orbit(1)
            skin,normal,uv,_=g.parts['skull'][-1]
            _,v,w=((skin-p)@R/r).T
            lower_edge=np.clip((.08-v)/.48,0.,1.)
            depth=np.maximum(0.,w-.26)*lower_edge
            skin-=np.outer(r*depth,R[:,2])
            # Refresh only the normals next to the tucked strip.
            n=np.count_nonzero(uv[:,1]==uv[0,1])-1  # omit the seam copy
            grid=skin.reshape(-1,n+1,3)[:,:n]
            ns=unit(np.cross(np.roll(grid,-1,axis=1)-np.roll(grid,1,axis=1),np.gradient(grid,axis=0)))
            normal[:]=unit(np.concatenate((ns,ns[:,:1]),axis=1).reshape(-1,3))
        # Non-mirrored clusters, pupils aimed beyond the jaw.
        for index in range(3):
            eye(g,index+(3 if s>0 else 0))
        path=np.array([[14.,4.,11.],[13.,9.1,12.12],[11.,11.,11.55],[7.,12.,9.],
                       [3.,12.7,8.],[1.4,10.8,5.]])*[1,s,1]
        curve(g,path,[2.1,1.92,1.76,1.1,.84,.84],INTESTINE,10,3)
    # The infraorbital pad joins the cheeks behind the rotating mandibles.
    # Sink its upper edge into the socket backs and scallop its front under
    # the big eyes. A dark crease separates the pad from the moving gums.
    shelf_start=len(g.parts['skull'])
    root=[(12.44,-8.64,5.06),(15.27,-8.,5.42),(17.76,-6.1,6.18),
          (18.34,-4.44,6.38),(18.85,-2.34,6.97),(18.93,-.44,7.34),
          (18.96,1.34,7.13),(18.83,3.83,6.64),(17.94,5.76,6.22),
          (15.56,7.91,5.38),(12.47,8.68,4.88)]
    root=np.array(root)-[.49,0.,.035]
    curve(g,root,[1.84,1.94,1.73,1.57,1.52,1.45,1.48,1.63,1.81,2.,1.86],
          MUSCLE,11,2,.071,ref=X,flat=.49)
    crease=[np.array(p)+[1.31,0,-.35] for p in root]
    curve(g,crease,[.22,.35,.31,.23,.22,.21,.23,.26,.31,.41,.19],BLOOD,7,2,.056,
          ref=X,flat=.81,ends=False)
    g.shelf=range(shelf_start,len(g.parts['skull']))
    for s in (-1,1):
        g.bone='jaw'+str(s)
        # Each half emerges from a haunch-like jaw muscle.
        g.lump([13.4,6.75*s,-1.84],[6.6,4.84,7.49],GUM,18,10,.093,ry(7*s))
        def at(z,dx=0.,dy=0.):
            q=np.sqrt(max(.02,1.-((z-.76)/10.94)**2))
            return np.array([17.15+q*3.85+dx+s*.25*sin(.77*z),s*(1.+q*4.44+dy),z])
        # Turn the last two folds back into the cheek. Give both ridges
        # rounded ends with a smaller secondary roll behind the upper fang.
        levels=[-9.36,-7.9,-6.4,-4.94,-3.5,-2.04,-.56,.92,2.38,3.75,4.65,5.27,5.69,5.98]
        path=[at(z,-1.37-.24*max(0.,z-4.),.8) for z in levels]
        sizes=[2.21+.36*sin(i*2) for i in range(10)]+[2.04,1.58,.91,.32]
        curve(g,path,sizes,GUM,13,3,.072)
        curve(g,[at(z,-.1-.23*max(0.,z-4.),.38) for z in levels[:-1]],
              [1.26+.18*sin(i*1.23) for i in range(10)]+[1.19,.84,.27],BLOOD,8,2)
        spacing=1.25
        for j in range(12):
            z=-8.83+j*spacing+.18*s+rng.uniform(-.175,.175)
            length=rng.uniform(2.1,4.14)*(.76 if j in [0,11] else 1.)
            if j in [2,8]:length+=.73
            r=rng.uniform(.71,1.09)*(.83 if j==11 else .92)
            anchor=at(z,-.59,.56)
            # Offset the crowns along a scalloped ridge. Each curved
            # fang flattens into a blade instead of a conical pin.
            length*=1.18 if j in (2,8,9) else .92 if j%3==0 else 1.02
            # Keep a channel for the muscular root even after recoil.
            length=min(length,4.9 if j!=8 else 4.55)
            tilt=.47*sin(1.86*j+.78*s)
            if g.level==0:
                g.lump(anchor+.72*X,[1.48,1.29,.96],GUM,8,4,.082)
            else:
                anchor-=.5*X
            curve(g,[anchor,at(z,1.,.06),at(z*.97+tilt*.31,1.86,-.67),
                     at(z*.90+tilt*.74,2.23,-.62*length),at(z*.84+tilt,1.32+.32*sin(j),-length)],
                     [r*1.18,r*1.09,r*.91,r*.49,.075],IVORY,9,2,.071,ref=X,flat=.78,phase=float(j))
            if g.level<2 and j%2==1:
                curve(g,[anchor,at(z-.45,-.26,-1.1),at(z-.67,-.49,-3.12)],
                      [.58,.47,.1],IVORY,6,1)
        for i in range(4-g.level):
            p=at(-6.87+i*3.29,-.9,2.61)
            curve(g,[p,p+np.array([-2.6,2.69*s,-.8]),p+np.array([-5.2,3.54*s,.83]),
                     p+np.array([-10.21,1.47*s,2.39])],[.48,1.17,.94,.71],FASCIA if i%2 else MUSCLE,8,2)
        for j in range(2):
            z=[-8.23,-5.52][j]
            p=at(z,.67,.31*j)
            length=rng.uniform(2.22,5.32)
            curve(g,[p,p+.2*X-.76*Z,p+.25*X-length*.81*Z,p+.33*X-length*Z],[.41,.14,.089,.217],BLOOD,7,2)
    # Tongue and its longitudinal furrow share the same skin weights.
    g.bone='tongue0'
    ids=list(upper('STALK',0.))
    def tongue_weights(u):
        t=u*(len(TONGUE)-1)*4
        i=min(int(t),(len(TONGUE)-1)*4-1)
        def index(k):return ids.index('tongue'+str(k//4) if k%4==0 else 'flex'+str(k))
        return [index(i),index(i+1),0,0,1.+i-t,t-i,0.,0.]
    curve(g,TONGUE,[2.53,2.44,1.86,1.51,1.29,1.18,.85,.123],MUSCLE,15,4,.039,
          ref=Y,flat=.68,bind=tongue_weights)
    for s in (-1,1):
        p=TONGUE.copy()
        p[:,1]+=s*np.array([0.,1.88,1.54,1.22,.98,.86,.49,0.])
        curve(g,p,[.43,.57,.51,.44,.37,.32,.21,.082],GUM,7,4,.032,bind=tongue_weights)

def torso(g):
    anatomy(g)
    maw(g)
    cap(g)
    return list(g.batches('organ',list(upper('STALK',0))))

def model(level):
    return dict(lower=legs(Geometry(level)),upper=torso(Geometry(level)),head=badge(Geometry(level)))
