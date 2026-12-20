"""Grist. A snail carrying an exposed reel in a shell of intestines."""
from geometry import *
from motion import COUNT,LO,HI,PITCH,lower,upper,stalk,feeler,SNOUT

def cord(g,path,r,tile,n=7,steps=2,**opts):
    r=np.broadcast_to(r,(len(path),))
    g.tube([(*v,w) for v,w in zip(path,r)],tile,n,steps,**opts)
def hinge(names,labels):
    def bind(u):
        x=u*(len(labels)-1)
        a=min(len(labels)-2,int(x))
        return [names.index(labels[a]),names.index(labels[a+1]),0,0,1.-x+a,x-a,0.,0.]
    return bind
def ventral(g,names):
    # Each column follows a single pedal segment. The wide suction surface
    # folds back twice (a pale lip and a darker mantle) instead of loose tubes.
    profile=np.array([
        (0,0),(.32,0),(.64,0),(.83,0),(.95,.034),(1.045,.086),
        (1.075,.14),(1.062,.195),(.997,.223),(.948,.241),(.974,.268),
        (1.04,.334),(1.024,.401),(.977,.449),(.936,.466),(.956,.504),
        (.941,.584),(.834,.725),(.65,.86),(.36,.963),(0,1.)])
    ids=[list(range(21)),[0,2,3,4,6,7,9,11,12,14,16,17,18,20],[0,2,3,6,9,11,14,16,18,20]][g.level]
    def edge(i,s,j):
        u=i/(COUNT-1)
        close=min(1.,min(i,COUNT-1-i)*.51)
        m=.10+.91*sin(pi*u**1.58)**.49+.15*u+.02*u**6
        # Broaden the load-bearing end under the mouth. Roll the skirt
        # around the front in a long curve.
        if i>=21:m=(.976,.856,.715,.576)[i-21]
        w=15.27*m
        h=16.32*m*(1.-.21*max(0.,(i-20)/4))
        y=1.45*sin(2*pi*u)-2.29*sin(3*pi*u)*(1.-u)
        r,z=profile[j]
        uneven=(.036*cos(1.41*i+s*.79)+.03*sin(.56*i+s+.26*j)+.018*sin(i*2.61-.22*j))*close
        x=LO+PITCH*i-2.65*max(0.,(i-18)/6)+.56*sin(.35*j)*sin(i*.64)*r*close
        return np.array([x,y+s*w*r*(1+uneven),-24+h*z*(1.+.043*close*sin(.5*j+.9*i+s*r))])
    for s in (-1,1):
        # The two sides meet at the keel and along the back.
        p=np.array([[edge(i,s,j) for j in ids] for i in range(COUNT)])
        n=unit(s*np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0)))
        n[:,0]=-Z
        n[:,-1]=Z
        for i in (0,24):
            # Smooth tangent through the return at either end.
            dr,dz=np.gradient(profile[ids],axis=0).T
            n[i]=unit(np.c_[np.zeros(len(ids)),s*dz,-dr])
        w=np.array([[[names.index('rib'+str(i)),names.index('sole'+str(i)),0,0,
                      t*t,1.-t*t,0.,0.] for t in profile[ids,1]] for i in range(COUNT)])
        g.bone='rib0'
        for a,b,tile in [(0,3,SOLE),(3,9,FOLD),(9,14,BRINE),(14,20,FLESH)]:
            A,B=ids.index(a),ids.index(b)+1
            k=np.arange(B-A-1)[None,:]+np.arange(6)[:,None]*(B-A)
            q=k.reshape(-1,1)
            tris=np.vstack([q+[0,1,B-A+1],q+[0,B-A+1,B-A]])
            if s<0:tris=tris[:,::-1]
            for i in range(0,COUNT-1,6):
                key=np.s_[i:i+7,A:B]
                uv=np.array([[(j-a)/(b-a),v] for v in np.linspace(0,1,7) for j in ids[A:B]])
                if (i//6)%2:uv[:,1]=1.-uv[:,1]
                g.emit(p[key].reshape(-1,3),tris,np.c_[texture(tile,uv),w[key].reshape(-1,8)],n[key].reshape(-1,3))
        # Round both ends in plan view, continuing each roll and its UV
        # island across the midline. Collapse the two poles to triangle fans.
        for i,sign in ((0,-1),(24,1)):
            steps=([6,4,3] if i else [4,3,2])[g.level]
            ox,oy,_=p[i,0]
            for a,b,tile in [(0,3,SOLE),(3,9,FOLD),(9,14,BRINE),(14,20,FLESH)]:
                pts=[]; ns=[]; weights=[]; coords=[]; faces=[]
                table={}
                for k,theta in enumerate(np.linspace(0,pi*.5,steps+1)):
                    for j in range(ids.index(a),ids.index(b)+1):
                        if ids[j] in (0,20) and k:
                            table[k,j]=table[0,j]
                            continue
                        table[k,j]=len(pts)
                        _,y,z=p[i,j]
                        pts.append([ox+sign*.84*abs(y-oy)*sin(theta),oy+(y-oy)*cos(theta),z])
                        _,ny,nz=n[i,j]
                        ns.append([sign*s*ny*sin(theta)/.84,ny*cos(theta),nz])
                        weights.append(w[i,j])
                        coords.append([(ids[j]-a)/(b-a),theta*.225])
                    if not k:continue
                    for j in range(ids.index(a),ids.index(b)):
                        v=[table[k-1,j],table[k-1,j+1],table[k,j+1],table[k,j]]
                        for tri in [v[:3],[v[0],v[2],v[3]]]:
                            if len(set(tri))==3:faces.append(tri if s*sign>0 else tri[::-1])
                g.emit(pts,faces,np.c_[texture(tile,coords),weights],np.array(ns))
        # A vein nested in the top fold, with small paired blisters at its forks.
        path=[edge(i,s,14)+[0,s*.17,.15] for i in range(COUNT)]
        cord(g,path,[.08 if i in (0,24) else .49+.13*sin(i*1.6+s) for i in range(COUNT)],
             WINE,6,1,bind=hinge(names,['rib'+str(i) for i in range(COUNT)]))
        rng=np.random.default_rng(s+551)
        for i in (3,5,7,9,12,14,17,19,21,22)[::(1 if g.level==0 else 2)]:
            g.bone='rib'+str(i)
            pos=edge(i,s,16)
            for j in range(2 if not g.level else 1):
                r=rng.uniform(.71,1.14)*(1.-.42*j)
                g.lump(pos+np.array([1.43*j,-s*.21,.39+.62*j]),[r*1.51,r,r*1.21],
                       [GLAND,CLOT,SCAR][(i+j)%3],7,4,.09,ry(-23*s),phase=i)
        for i in range(1,7,2 if g.level==2 else 1):
            g.bone='rib'+str(i)
            p=edge(i,s,19)
            g.lump(p,[2.23,1.21,.94+.18*i],GUM if i%2 else SCAR,8,5,.11,rz(-s*22),i)
    g.bone='mantle'
    g.lump([-10.,0,-8.3],[28.,13.2,10.26],GORE,20,10,.115)
    for s in (-1,1):
        for j in range(0,7,2 if g.level==2 else 1):
            x=-31.+j*6.51
            p=[[x-.7,6*s,-5.6],[x-1.2,10*s,-7.6],[x+1,12.3*s,-9.4],[x+1.4,11.83*s,-12.16],[x+2.1,7.3*s,-15.82]]
            cord(g,p,[2.14,1.94,1.68,1.29,.73],SINEW if j%3 else WINE,8,2,rough=.126,caps=False)

def gear(g,count,r,depth,angle,tile):
    # External 2:1 pair. Four samples per tooth, tapered flanks and a
    # recessed web. Both faces run clear of the fixed brass bearing race.
    steps=np.tile([-.36,-.145,.145,.36],count)+np.repeat(np.arange(count),4)
    theta=angle+steps*(2*pi/count)
    tip=r+np.tile([-.66,.51,.51,-.66],count)
    radial=np.cos(theta)[:,None]*X+np.sin(theta)[:,None]*Z
    rings=[radial*rad[:,None]-d*Y for d,rad in [(depth-1.06,tip),(depth,tip),(depth,np.full_like(tip,r-1.04))]]
    g.rings(rings,tile,caps=False)

def cable(g,y,j):
    # Round cable crown with braided strands in the atlas. No unseen backs.
    slices=[48,32,24][g.level]
    v=np.linspace(0,2*pi,slices+1)
    radial=np.cos(v)[:,None]*X+np.sin(v)[:,None]*Z
    angles=np.linspace(-1.49,1.49,[5,4,3][g.level])
    # Positive progression toward -Y on the section, around +X on the drum.
    a=angles[None,:,None]
    n=radial[:,None]*np.cos(a)-Y*np.sin(a)
    p=(24.03+.08*cos(2*j))*radial[:,None]+y*Y+.905*n
    # Lay repeated braid panels end to end. No wrap into adjacent atlas tiles.
    nq=len(angles)
    nf=slices//8
    q=(np.arange(nf)[:,None]*nq+np.arange(nq-1)).reshape(-1,1)
    tris=np.vstack([q+[0,nq,nq+1],q+[0,nq+1,1]])
    uv=[[u,v] for v in np.linspace(0,1,nf+1) for u in np.linspace(0,1,nq)]
    for k in range(8):
        idx=slice(k*nf,k*nf+nf+1)
        g.emit(p[idx].reshape(-1,3),tris,texture(ROPE if j%3 else TARNISH,uv),n[idx].reshape(-1,3))

def drum(g):
    g.bone='rim'
    ax=rx(90)
    pitch=9.36
    angle=np.arctan2(7.75,-11.)
    # Gut coils on both exposed faces. A second, finer vessel threads the mesentery.
    for s in (-1,1):
        R=rx(-90*s)
        g.spin([0,0,0],[(9.,19.),(11.,21.5),(12.,21.4)],CLOT,R,34,cap="end")
        turns=1.81
        def volute(f):
            a=.79+turns*2*pi*f
            r=10.4+14.3*f
            y=s*(14.22-.47*f+.47*cos(2*a)-2.91*max(0,1-13*f))
            return np.array([r*cos(a),y,r*sin(a)])
        count=[82,55,40][g.level]
        def amount(f):return (4.52+.25*sin(48*f)+.22*cos(77*f)-.37*max(0.,cos((f-.17)*2*pi*15/.79))**6)*(1.-.61*max(0,1-13*f)-.37*max(0,11*f-10))
        fs=np.linspace(0,1,count)
        cord(g,[volute(f) for f in fs],[amount(f) for f in fs],MARBLE if s<0 else SKIN,14,1,rough=.062,ref=Y,phase=s,repeat=5,caps=False)
        # Paired vessels spread at the inside of the turn, then merge
        # into the tissue before the ferrule. Different branches on each face.
        for j in range(2 if g.level<2 else 1):
            path=[]
            for f in fs:
                x,y,z=volute(f)
                d=.38*sin(f*26+j*1.42+s)+.51*j-.31+.12*cos(23*f)
                r=amount(f)*(1.003+.012*sin(57*f+j)) * min(1.,f*16.,(1.-f)*16.)
                path.append([x+cos(.79+turns*2*pi*f)*sin(d)*r,
                             y+s*cos(d)*r,z+sin(.79+turns*2*pi*f)*sin(d)*r])
            cord(g,path,[(.61-.24*j)*(.93+.17*sin(f*36+j)) for f in fs],
                 [WINE,SUET][j],7,1,rough=.065,caps=False)
        # Copper valve pierces the open end of the intestine.
        cut=volute(1.)
        dir=unit(cut-volute(.988))
        cap=facing(dir)
        g.drum(cut,3.29,1.33,IRON,cap,16,cap=False)
        g.drum(cut+dir*.93,2.97,1.11,COPPER,cap,16,cap='end')
        g.trim(cut+dir*1.81,2.55,.59,1.33,BRASS,cap,16)
        path=[cut,cut+dir*3,cut+dir*4.83-s*Y*2.5,cut+dir*6.-s*Y*5.-X*3.5]
        cord(g,path,[1.88,1.87,1.64,2.13],GORE,9,3,rough=.12,caps=False)
        for f in np.linspace(.17,.96,16 if g.level<2 else 8):
            x,y,z=volute(f)
            a=.79+turns*2*pi*f
            u=np.array([cos(a),0,sin(a)])
            p=np.array([x,y,z])
            if f>.6:
                belt=[p+amount(f)*1.065*(u*cos(t)+s*Y*sin(t)) for t in np.linspace(-.46,3.57,9)]
                cord(g,belt,.81,LEATHER,7,1,ref=unit(np.cross(u,Y)),flat=.52,caps=False)
                # Through-rivet and folded brass keeper, tangent to the intestine.
                b=belt[4]
                normal=unit(b-p)
                plate=facing(normal,X)
                g.drum(b+normal*.34,1.04,.52,BRASS,plate,8,cap='end')
                g.drum(b+normal*.69,.55,.34,STEEL,plate,6,cap='end')
            else:
                g.lump(p+s*3.53*Y+1.26*u,[1.08,1.38,1.23],GLAND,7,4,.13,phase=f*9.)
        g.spin([0.,0.,0.],[(10.,10.2),(15.,10.),(16.4,9.15)],IRON,R,30,cap=False)
        g.trim(17.*s*Y,10.3,1.41,1.15,BRASS,R,34)
        g.drum(16.9*s*Y,9.,.46,BLACK,R,32,cap='end')
        g.bone='reel'
        g.trim(19.32*s*Y,8.63,1.38,2.12,TEAM,R,38)
        if s<0:gear(g,24,pitch,19.05,angle,STEEL)
        else:g.trim(18.97*s*Y,9.37,.85,1.16,COPPER,R,34)
        for j in range(8):
            a=j*45.
            rig=ry(a)
            g.box(rig@np.array([5.23,17.98*s,0]),[6.22,1.63,1.68],PAINT,rig)
            g.drum(rig@np.array([7.88,19.48*s,0]),.44,.49,STEEL,R,6,cap='end')
        g.spin([0,0,0],[(16.9,3.41),(19.11,3.9),(19.5,3.31)],IRON,R,24,cap="end")
        g.trim(s*Y*19.79,3.34,.5,1.13,COPPER,R,24)
        g.drum(20.*s*Y,2.13,2.11,STEEL,R,6,cap='end')
        g.drum(21.1*s*Y,1.32,.38,GREASE,R,10,cap='end')
        g.box([4.82,19.03*s,0],[4.,.36,1.02],BRASS)
        g.bone='rim'
    # The cable bed across the shell's crown and the two corroded flanges.
    g.spin([0,0,0],[(-10.8,24.),(10.8,24.)],IRON,ax,36,cap=False)
    for s in (-1,1):
        R=rx(-90*s)
        g.spin([0.,0.,0.],[(7.8,25.86),(8.,26.74),(10.3,26.75),(10.84,25.92)],TEAM,R,48)
        g.trim(s*Y*10.95,26.44,1.54,.37,STEEL,R,46)
        for j in range(17 if g.level<2 else 9):
            rot=ry(j*360./(17 if g.level<2 else 9))
            g.drum(rot@np.array([26.81,s*9.12,0]),.66,.64,STEEL,rot@FWD,6,cap='end')
    g.bone='reel'
    if g.level==2:
        # Single corrugated cable bed at distance. Preserve all nine strands.
        rows=[(-7.74+j*.86,24.96 if j%2 else 24.37) for j in range(19)]
        g.spin([0,0,0],rows,ROPE,ax,60,cap=False)
    else:
        for j in range(9):cable(g,(j-4)*1.72,j)
    g.bone='rim'
    # Backing web behind the live winding. The web also closes the recess
    # visible through the two flanges at a shallow angle.
    for s in (-1,1):
        g.spin([0.,0.,0.],[(10.79,25.84),(11.18,25.26),(11.47,21.12)],
               IRON,rx(-90*s),40,cap=False)
    # Volute return under the outer flange. The cable is clear of the housing.
    back=rz(180)@FWD
    g.hull([0,0,0],[(25.23,8.62,6.55,0,6.1),(28.35,8.62,6.55,0,6.1),(28.96,8.19,6.1,0,6.1)],TEAM,.19,back)
    g.box([-29.08,0.,6.1],[.57,15.76,11.43],BLUED)
    for j in range(5):
        g.box([-29.67,3.12,2.38+j*1.84],[.98,7.01,.81],IRON,ry(-18))
    for y in (-7.33,7.33):
        for z in (1.26,10.92):g.drum([-29.47,y,z],.41,.47,STEEL,back,6,cap='end')
    dial=np.array([-29.51,-3.49,6.22])
    g.spin(dial,[(-.65,4.11),(.12,4.41),(.79,4.25)],IRON,back,28,cap='end')
    g.trim(dial-1.39*X,4.16,.55,.86,BRASS,back,30)
    g.drum(dial-.90*X,3.69,.16,GAUGE,back,32,cap='end')
    g.drum(dial-1.32*X,.48,.65,BRASS,back,9,cap='end')
    g.bone='needle'
    # The needle pivots in the gauge plane. Avoid painting a second needle on the dial.
    g.hull([0,0,0],[(-.87,.255,.092),(.47,.154,.087),(3.08,.069,.061)],BLACK,.2,ry(90))
    g.bone='fly'
    g.spin([0.,0.,0.],[(15.64,4.02),(18.91,4.05),(19.26,3.61)],IRON,ax,24,cap='end')
    gear(g,12,pitch/2.,19.05,angle+pi+pi/12,RUST)
    g.trim(-19.69*Y,3.84,.57,.56,COPPER,ax,24)
    g.drum([0.,-19.65,0.],1.61,.94,STEEL,ax,6,cap='end')
    g.drum([0.,-20.16,0.],.91,.21,BLACK,ax,8,cap='end')
    g.drum([2.52,-19.48,0.],.54,.53,BRASS,ax,6,cap='end')
    g.bone='rim'
    # Two wide cable loops pull the flange against the living sole.
    for s in (-1,1):
        for i in [-1,1]:
            path=[[20.*i,10*s,-11],[20.6*i,14*s,-14],[18.79*i,17.7*s,-18.3],[15.55*i,15.61*s,-21.43],[14*i,11*s,-25.1]]
            cord(g,path,1.21,LEATHER,8,3,ref=X,flat=.49)
            g.drum([19.51*i,17.94*s,-17.4],1.57,1.34,BRASS,rx(-s*90),6,cap='end')
            g.drum([19.51*i,18.7*s,-17.4],.86,.41,IRON,rx(-s*90),6,cap='end')


def gun(g,s,k):
    g.bone=k+'socket'
    # A bladder grows around the remnants of the wooden grip.
    g.lump([-.95,0,-1.5],[6.,4.81,4.64],GUM,13,8,.134)
    g.lump([-3.7,s*1.27,-1.64],[4.11,3.98,3.81],SCAR,13,7,.13)
    g.hull([-5.54,0,-1.44],[(-4.31,1.45,2.46),(-3.39,1.83,2.52),(.16,1.61,2.18),(2.15,2.,2.36)],WOOD,.3,ry(27))
    g.box([-7.51,0,-5.31],[3.24,5.03,.63],BLUED,ry(27))
    g.hull([0,0,0],[(-1.69,4.61,3.12),(-.49,5.67,3.62),(.86,5.66,3.46)],IRON,.24)
    for j in (-1,1):
        for m in range(3 if g.level<2 else 2):
            x=-3.5+m*3.04
            cord(g,[[x-2.3,j*3.15,-4.17],[x-2.,j*4.81,-2.],[x-.31,j*4.18,.41],[x+1.,j*2.16,1.54]],
                 [1.5,1.46,1.23,.71],GORE if m%2 else SINEW,7,2,rough=.081,caps=False)
        g.strut([-4.31,j*3.88,-.71],[1.71,j*4.27,.72],.34,STEEL,6,cap=False)
        g.strut([1.71,j*4.27,.72],[2.21,j*1.45,.46],.32,STEEL,6,cap=False)
        g.drum([-4.36,j*4.08,-.71],.59,1.67,BRASS,rx(-90*j),7,cap='end')
    g.bone=k+'gun'
    g.box([1.,0,1.59],[14.3,5.4,4.25],BLUED)
    g.box([.73,0,3.74],[13.36,5.56,.74],IRON)
    for j in [-1,1]:
        g.box([1.,j*2.79,1.87],[9.41,.33,1.92],TEAM)
        g.box([1.3,j*3.,1.91],[5.9,.33,.56],BLACK)
        # A sliding bolt rides inside the dark receiver slot.
        g.bone=k+'bolt'
        g.drum([3.08,j*3.21,1.91],.27,.76,BRASS,rx(-90*j),8,cap='end')
        g.drum([3.08,j*3.64,1.91],.46,.38,STEEL,rx(-90*j),8,cap='end')
        g.bone=k+'gun'
        for x in [-5.,6.3]:
            g.drum([x,j*2.74,1.88],.49,.63,STEEL,rx(-90*j),7,cap='end')
    # Pan magazine with pressed radial ribs, retaining nut, rivets and base plate.
    center=np.array([.51,0.,4.3])
    g.spin(center,[(-.69,3.58),(.01,6.86),(.28,7.13),(1.84,7.11),(2.23,6.61)],PAINT,I,30)
    g.trim(center+1.82*Z,7.31,.53,.43,STEEL,I,30)
    g.drum(center+2.45*Z,2.04,.87,IRON,I,18,cap='end')
    g.drum(center+2.99*Z,.91,.69,BRASS,I,6,cap='end')
    n=[14,10,8][g.level]
    for j in range(n):
        r=rz(j*360/n)
        g.strut(center+r@np.array([1.83,0.,2.23]),center+r@np.array([6.24,0.,2.23]),.25,IRON,6,cap='end')
    # Actual apertures in the barrel shroud with a dark gas tube inside.
    c=np.array([0.,0.,1.01])
    g.drum(c+X*15.36,1.39,19.43,BLACK,FWD,16,cap=False)
    n=[24,20,16][g.level]
    hole=[7,7,5][g.level]
    b=np.arange(n)*2*pi/n
    rings=[]
    for i in range(2*hole+2):
        x=7.3+(i//2)*15.73/hole+(.53 if i%2 else 0.)
        rings.append(c+X*x+1.82*(np.cos(b)[:,None]*Y+np.sin(b)[:,None]*Z))
    mask=np.ones((len(rings)-1,n),bool)
    for j in range(hole):
        mask[2*j+1,(np.arange(n)-2*(j%2))%4<2]=False
    g.rings(rings,STEEL,mask=mask,caps=False)
    # Folded return along the cut ends of the cooling slots.
    if not g.level:
        for j in range(hole):
            for d in (0,1):
                row=rings[2*j+1+d]
                inner=c+(row-c)*[1.,.79,.79]
                rim=[row,inner] if d==0 else [inner,row]
                g.rings(rim,IRON,caps=False,mask=((np.arange(n)-2*(j%2))%4<2)[None,:])
    for x,r,h in [(7.9,2.37,1.42),(23.4,2.,1.39),(25.1,1.48,2.38),(27.,1.76,.52)]:
        g.drum(c+x*X,r,h,BLUED if x<25 else IRON,FWD,18)
    g.trim(c+28.39*X,1.81,.69,1.66,TARNISH,FWD,22)
    g.trim(c+28.43*X,1.33,.22,.18,STEEL,FWD,22)
    g.drum(c+27.36*X,1.14,.31,BLACK,FWD,14,cap='end')
    g.strut(c+X*7.6-Z*1.86,c+X*23.85-Z*1.86,.46,BLUED,9)
    g.box(c+23.3*X+2.53*Z,[1.23,.73,2.44],IRON)
    g.box(c+23.3*X+3.6*Z,[1.5,1.3,.41],STEEL)
    g.box([-5.28,0.,4.36],[1.34,3.68,1.47],IRON)
    # Spent brass peeks through torn tissue underneath the action.
    g.box([5.99,.65*s,-2.06],[1.24,2.12,4.27],LEATHER,ry(4))
    for j in range(3 if g.level<2 else 2):
        p=[7.45,.64*s,-1.18-j*.95]
        g.drum(p,.50,3.84,BRASS,FWD,8,cap='end')
        g.spin(p,[(1.91,.41),(2.8,.14)],COPPER,FWD,8,cap='end')
    cord(g,[[6.,0.,.8],[5.8,s*.4,-3.71],[2.7,s*1.6,-4.1],[-.9,s*2.6,-3.2]],1.14,CLOT,8,2,rough=.07,caps=False)
def upper_body(g,names):
    g.bone='neck'
    # A continuous folded throat reaches the back of the rasp. The last
    # two cross-sections telescope with the mouth, even in the Scour lunge.
    n=[28,22,16][g.level]
    rings=[]; weights=[]
    for i,(x,z,y,r,t) in enumerate([(7,-6,7,5,0),(12,-6,11,8,0),(17,-7,13,10,.03),
                (20,-7,12,9.6,.18),(21.5,-7,12.6,10.3,.36),(23,-7,11.8,9.5,.54),
                (24.5,-6,11.9,10.1,.69),(26,-6,10.34,9.28,.87),(28,-5.7,10.25,9.94,1),(31,-5,8.87,8.12,1)]):
        a=np.arange(n)*2*pi/n
        bulge=1+.05*np.cos(5*a+i*.62)+.03*np.sin(3*a+i*.92)
        rings.append(np.c_[x+.24*np.cos(7*a),y*np.cos(a)*bulge,z+r*np.sin(a)*bulge])
        weights.append(np.tile([names.index('neck'),names.index('cheeks'),0,0,1.-t,t,0,0],(n,1)))
    g.rings(rings,FLESH,weights=np.array(weights))
    for s,k in [(-1,'port'),(1,'star')]:
        p=stalk(s)
        labels=[k+str(j) for j in (0,0,1,2)]
        bind=hinge(names,labels)
        g.bone=k+'0'
        cord(g,p,[6.64,5.07,3.47,4.88],GORE,16,4,rough=.089,bind=bind,caps=False)
        for j in range([7,6,5][g.level]):
            path=[]
            for i,a in enumerate(p):
                angle=j*2*pi/[7,6,5][g.level]+i*.62
                w=[5.69,4.6,3.12,3.77][i]
                path.append(a+w*(X*cos(angle)+Y*sin(angle)))
            cord(g,path,[1.62,1.12,.78,.74],[SUET,WINE,SINEW,SCAR][j%4],8,3,rough=.105,bind=bind,caps=False)
        g.bone=k+'1'
        R=facing(p[2]-p[1])
        c=.57*p[2]+.43*p[1]
        g.drum(c,4.74,2.57,TEAM,R,19,cap=False)
        for j in [-1,1]:g.drum(c+j*1.21*R[:,2],4.85,.52,IRON,R,19)
        g.drum(c+4.74*s*Y,1.46,1.48,BRASS,rx(-90*s),8,cap='end')
        g.drum(c+5.52*s*Y,.81,.36,BLUED,rx(-90*s),6,cap='end')
        # Two much smaller mobile blind palps sweep for obstacles.
        # Sink each flexor and its paired vessels into the throat. The
        # first segment blends from the neck to the base of the mobile palp,
        # so a cross section cannot face the camera when it curls towards us.
        f=np.vstack([[19.8,4.4*s,-8.8],feeler(s)])
        labels=['neck']+[k+'lip'+str(j) for j in (0,0,1,2,3)]
        g.bone=labels[0]
        bind=hinge(names,labels)
        cord(g,f,[3.13,4.12,2.74,1.78,1.12,1.38],SKIN,13,4,rough=.091,bind=bind,caps=False)
        for j in [-1,1]:
            path=f+np.asarray([1.68,2.99,2.12,1.64,1.06,.94])[:,None]*Y*j
            cord(g,path,[.39,.78,.62,.36,.36,.35],WINE if j<0 else GUM,6,3,bind=bind,caps=False)
        g.bone=k+'bud'
        tip=f[-1]
        g.lump(tip,[2.18,2.01,2.89],GLAND,11,7,.096,phase=s)
        g.lump(tip+2.1*Z,[1.54,1.46,1.34],CLOT,9,5,.12)
        for j in range(4 if g.level<2 else 2):
            a=j*1.64
            v=cos(a)*X+sin(a)*Y
            cord(g,[tip+v,tip+2.45*Z+2.08*v,tip+(4.11+.5*cos(j))*Z+v*2.13,tip+(5.07+.59*cos(j))*Z+v*.92],[.87,.72,.47,.13],SUET,7,2,rough=.08,caps='end')
        # The dorsal shackle yokes the two stalks to the flesh behind them.
        g.bone='neck'
        for j in range(3):
            path=[[14.,s*(5.5+j),-.5-j],[18.,s*(8.82+j),1.9-j],[23.,s*(8.2+j),.9-j],[26.,s*7.1,-4.4-j*2.47]]
            cord(g,path,[1.14,1.21,.89,.54],GUM if j else CLOT,8,3,rough=.11,caps=False)
        gun(g,s,k)
def rasp(g):
    g.bone='rasp'
    # Recessed gullet and three circumferential ranks of inward-facing teeth.
    def point(a,r,x=0):
        return np.array([x,r*cos(a),r*sin(a)*(1.+.089*cos(3*a))])
    n=[75,50,30][g.level]
    b=np.arange(n)*2*pi/n
    # Scallop the inner lip around the roots. The rugae extend behind
    # the last tooth row, ending in shadow behind the teeth.
    folds=[(-7.5,7.92),(-3.8,10.37),(-1.5,10.67),(.71,10.39),(2.41,10.95),(4.57,10.34),
           (5.62,9.65),(6.31,9.13),(6.42,8.49),(5.65,7.61),(4.1,7.21),(3.18,6.68)]
    lip=[]
    for i,(x,r) in enumerate(folds):
        grab=np.exp(-.5*((i-8)/1.6)**2)
        lip.append([point(a,r+.26*cos(5*a)+.15*sin(9*a)+grab*.19*cos(a*25),
                     x+.21*sin(9*a+.31*i)+.16*cos(5*a)+.28*grab*cos(a*25)) for a in b])
    g.rings(lip,GUM,caps=False)
    g.rings([[point(a,r+.21*cos(11*a),x+.12*sin(7*a)) for a in b]
             for x,r in [(3.93,7.41),(2.62,6.19),(1.89,6.31),(.72,5.68),(-.46,5.3),(-1.,4.7),(-2.36,4.2)]],THROAT,caps=False)
    g.drum([-2.91,0.,0.],5.92,1.62,MAW,FWD,24,cap='end')
    for i in range(3):
        n=[25,17,12][i]
        for j in range(n):
            a=(j+.082*sin(j*2.43+i))*2*pi/n+i*.22
            x=[5.46,2.28,.32][i]+.19*cos(j*4.42)
            r=[8.79+.27*cos(5*a),6.71,5.53][i]
            L=[2.94,2.68,2.71][i]+.51*cos(j*2.48+i)+.32*sin(j*1.1)
            # Leave a soft bed for the tongue at six o'clock.
            if sin(a)<-.85:L*=.59
            rake=.09+.053*sin(3.84*j-i)
            path=[point(a,r,x),point(a+.012,r-.71,x+1.43),
                  point(a+rake*.57,r-L*.61,x+1.65),point(a+rake,r-L,x+.81+.26*sin(1.43*j))]
            cord(g,path,[.84-i*.135, .845-i*.134,.555-i*.091,.109],TOOTH,8 if not i else 7,2 if not i or g.level else 1,rough=.073,phase=j,flat=.85,caps='end')
            if i==0 and g.level<2:
                g.lump(point(a,r+.11,x+.6),[.89,1.07,.99],GORE if j%4 else CLOT,6,4,.094,phase=j)
    for j in range(26 if g.level<2 else 16):
        a=j*2*pi/(26 if g.level<2 else 16)
        p=point(a,10.18,2.41)
        g.lump(p,[2.54,1.49,1.59],[GORE,CLOT,SCAR][j%3],7,5,.132,phase=j)
        if j%3==1:
            cord(g,[point(a,9.74,1.24),point(a+.14,11.74,3.73),point(a+.27,12.51+.6*sin(j),7.38),point(a+.36,10.22+.61*cos(j),10.21+1.11*sin(j))],
                 [1.53,1.17,.71,.12],SUET if j%2 else GORE,8,3,rough=.104,caps='end')
    # Blood vessels around the mouth flare into the neck wall.
    for j in range(12):
        a=j*2*pi/12
        cord(g,[point(a,7.61,-8.29),point(a+.08,10.14,-4.9),point(a,10.32,-1.01),point(a+.12,9.94,1.84)],
             [1.51,1.37,1.14,.74],GORE if j%2 else SINEW,7,2,rough=.11)
    # Muscular tongue with a split ridge down its wet dorsal surface.
    path=np.array([[-2.4,0.,-3.28],[1.,.23,-2.52],[4.32,.81,-2.74],[7.53,.05,-3.91],
                   [9.21,.58,-5.61],[11.75,1.86,-6.34],[13.8,2.98,-5.38],[14.64,3.1,-4.1]])
    widths=np.array([1.69,1.91,1.76,1.37,1.32,1.02,.67,.12])
    cord(g,path,widths,WINE,14,3,rough=.051,ref=Y,flat=.85,caps='end')
    if g.level<2:
        axis=unit(np.gradient(path,axis=0))
        top=unit(np.cross(axis,Y))
        for s in (-1,1):
            cord(g,path+widths[:,None]*(.69*top+.41*s*Y),
                 widths*.165,GORE if s<0 else GUM,5,2,caps=False)
def model(level):
    low=Geometry(level)
    high=Geometry(level)
    head=Geometry(level)
    names=list(lower('HEAVE',0.))
    keys=list(upper('HEAVE',0.))
    ventral(low,names)
    drum(low)
    upper_body(high,keys)
    rasp(head)
    return dict(lower=list(low.batches('coil',names)),upper=list(high.batches('organ',keys)),
                head=list(head.batches('mouth',['rasp','tag_eyes'])))
