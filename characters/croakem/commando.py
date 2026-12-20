"""The lead frog's disguise, live brass and a retractable three-port wrist launcher."""
from geometry import *
from motion import ARM_BASE,ARM_R,CIGAR,COAL_R

GUN,HAIR,GLASS,WRAP,BLACK,HOT=SEAM,WOOL,TAPE,PATINA,SOOT,EDGE

FRAME=BAND

def section(g,c,rows,tile,r=I,n=32,power=.66,warp=None):
    count=4*round(n*[1,.71,.52][g.level]/4)
    a=np.arange(count)*2*pi/count
    u,v=np.cos(a),np.sin(a)
    bands=[]
    for z,x,y,offset in rows:
        p=np.c_[np.sign(u)*abs(u)**power*x+offset,np.sign(v)*abs(v)**power*y,u*0+z]
        if warp:warp(p,z,a)
        bands.append(c+p@r.T)
    if tile==GLASS:
        coords=np.array(bands)
        xy=((coords-c)@r)[:,:,1:]
        st=.5+xy*[.09,-.11]
        g.rings(bands,tile,uv=np.concatenate([st,st[:,:1]],axis=1),caps=False)
    else:g.rings(bands,tile,caps=tile!=FRAME)
    if tile in (FRAME,GLASS):
        # The frame and lenses curve around each eye. Close each concave
        # edge as a strip joining matching angles across the thickness.
        a=count//4
        tris=[]
        for j in range(count//2):
            f,b=(a+j)%count,(a-j)%count
            fn,bn=(f+1)%count,(b-1)%count
            if b!=f:tris.append((b,f,fn))
            if fn!=bn:tris.append((b,fn,bn))
        tris=np.array(tris)
        for row,idx in [(bands[0],tris[:,::-1]),(bands[-1],tris)]:
            local=(row-c)@r
            uv=.5+(local[:,:2]-local[:,:2].mean(axis=0))*[.14,.079]
            g.emit(row,idx,texture(tile,uv))

def badge(g,p,r,orientation=FWD):
    p=np.asarray(p)
    g.spin(p,[(-.49,r*.88),(-.24,r),(.27,r),(.45,r*.92)],BRASS,orientation,24)
    g.spin(p,[(.44,r*.915),(.54,r*.91)],CREST,orientation,24)

def flat_top(g):
    """One connected scalp, including the temples, rolled edge and crown.

    Unwrap the entire cut as a rounded square. The only boundary is the
    root inside the skull. Adjacent faces share positions, UVs and normals.
    """
    n=[72,52,40][g.level]
    a=np.arange(n)*2*pi/n
    c,s=np.cos(a),np.sin(a)
    r=(abs(c)**3.25+abs(s)**3.25)**(-1/3.25)
    u,v=c*r,s*r
    front=np.sign(u)*abs(u)**1.625
    # One raised lock under each spectacle arm. The lower rings lean
    # toward the rear so the ends taper naturally into the cheek.
    lock=abs(v)**5*np.exp(-((6.9*u-.88)/1.55)**4)
    strips=[]
    charts=[]
    def band(points,radius):
        strips.append(points)
        charts.append(.5+.5*radius*np.c_[v,-u])
    # Height, depth, width, center x, chart radius, temple relief and sweep.
    rows=[(1.16,6.84,8.21,-2.35,.985,.59,-.76),
          (2.78,6.94,8.49,-2.47,.928,1.53,-.42),
          (3.85,6.97,8.69,-2.51,.875,1.51,.18),
          (5.09,6.85,8.71,-2.59,.806,1.19,1.04),
          (7.07,7.13,8.93,-2.48,.722,.39,1.22),
          (9.78,7.94,9.31,-1.47,.622,.00,.00),
          (10.41,7.93,9.14,-1.30,.584,.00,.00),
          (10.71,7.54,8.61,-1.18,.548,.00,.00)]
    for z,depth,width,offset,rad,relief,sweep in rows:
        tip=np.clip((z-3.8)/6.7,0.,1.)
        comb=.135*np.sin(14*a+.3*tip)+.075*np.sin(17*a-.7*tip)
        x=offset+depth*u+tip*comb*c+sweep*abs(v)**6
        # Let the locks cradle the end of each spectacle arm.
        tuck=.41*np.exp(-((x+5.35)/1.72)**2-((z-4.4)/1.83)**2)
        y=width*v+tip*comb*s+relief*lock*np.sign(s)+tuck*v
        h=z-.99*np.clip((7-z)/4,0,1)*(1-front)**2
        h+=tip*(.13*np.sin(9*a)+comb*.52+.14*c)
        h+=lock*np.clip((5.-z)/2,0.,1.)*1.04
        band(np.c_[x,y,h],rad)
    # Planar mapping on the cutting plane keeps the grain parallel, with
    # a shallow ridge across the tips instead of a pinched center.
    for f in ([.85,.46] if g.level==0 else [.78]):
        x,y=7.54*f*u,8.61*f*v
        h=10.86+.11*(1.-f*f)+.019*x+.038*np.sin(2.1*y+.18*x)
        band(np.c_[x-1.18,y,h],.548*f)
    p=np.vstack([*strips,[-1.18,0.,10.97]])
    tex=texture(HAIR,np.vstack([*charts,[.5,.5]]))
    ids=np.arange(len(strips)*n).reshape(-1,n)
    right=np.roll(ids,-1,axis=1)
    quads=np.stack((ids[:-1],right[:-1],right[1:],ids[1:]),axis=-1).reshape(-1,4)
    end=np.c_[ids[-1],right[-1],np.full(n,len(p)-1)]
    tris=np.vstack([quads[:,[0,1,2]],quads[:,[0,2,3]],end])
    # Average normals over each quad before triangulation so the diagonal
    # cannot leave a shading line along the bevel or the temple.
    ns=np.zeros_like(p)
    p0,p1,p2,p3=p[quads].transpose(1,0,2)
    normal=unit(np.cross(p2-p0,p3-p1))
    for i in quads.T: np.add.at(ns,i,normal)
    ns[ids[-1]]+=2*Z
    ns[-1]=Z
    g.emit(p,tris,tex,ns)

def lead(g):
    """The lenses sit over the protruding eyes, clear of both eyelids."""
    g.bone='crown'
    flat_top(g)
    for s in (-1,1):
        r=rz(34*s)@ry(-5)
        c=np.array([8.94,8.63*s,4.21])
        for tile,t,w,h in [(FRAME,0.,5.39,3.65),(GLASS,.375,5.0,3.24)]:
            def lens(p,z,a):
                p[:,0]-=.039*p[:,1]**2
                p[:,2]+=.159*s*p[:,1]
            shape=[(-h,.19,w*.58,0),(-h*.84,.29,w*.83,0),(-h*.41,.32,w*.96,0),
                   (.58*h,.31,w,0),(.92*h,.27,w*.94,0),(h,.16,w*.88,0)]
            section(g,c+t*r[:,0],shape,tile,r,24,.44,lens)
        g.tube([[6.03,12.19*s,5.76,.41],[2.21,11.08*s,5.8,.44],
                [-1.44,10.01*s,5.71,.42],[-5.06,8.56*s,4.39,.37]],FRAME,9)
        # A knuckle actually bridges the gap between temple and lens.
        edge=c+r@np.array([-.62,5.12*s,1.54])
        pin=np.array([5.84,12.27*s,5.79])
        g.strut(edge,pin,.51,FRAME,9)
        g.spin(pin,[(-.81,.33),(-.66,.45),(.59,.45),(.74,.31)],BRONZE,I,10)
        g.drum(pin+.74*Z,.28,.108,BRASS,I,10,'front')
        g.box([2.03,11.17*s,5.80],[1.94,.82,.85],FRAME,rz(s*16))
        for i in (-.31,.31):
            g.box([2.03+i,11.58*s+i*s*.275,5.81],[.18,.09,.53],BRASS,rz(s*16))
        g.spin(edge,[(.11,.32),(.39,.32),(.48,.22)],BRASS,r@FWD,12,'front')
        g.tube([[10.95,s*4.39,6.88,.24],[9.59,s*6.48,7.35,.427],
                [7.15,s*9.83,7.89,.37],[6.26,s*10.97,7.65,.21]],FRAME,10)
    g.tube([[10.98,-4.98,4.69,.38],[11.68,-2.27,4.88,.43],[11.88,0.,4.97,.49],
            [11.68,2.27,4.88,.43],[10.98,4.98,4.69,.38]],FRAME,11)
    g.spin(CIGAR,[(-.31,.34),(.87,.61),(1.44,.67),(7.63,.773),(8.26,.72)],WRAP,COAL_R,20,False,True)
    for d,r,h,mat in [(5.36,.79,1.06,RIBBON),(4.88,.81,.16,BRASS),(5.81,.81,.16,BRASS)]:
        g.drum(CIGAR+COAL_R[:,2]*d,r,h,mat,COAL_R,18,False)
    # A receding cherry inside a fractured, ash-grey lip.
    g.spin(CIGAR,[(8.08,.759),(8.46,.79),(8.79,.71),(9.23,.665),(9.4,.49)],HOT,COAL_R,18,'front',True)
    n=[20,14,10][g.level]
    a=np.arange(n)*2*pi/n
    bands=[]
    for offset,rad in [(8.53,.79),(8.77,.82),(9.32,.74),(9.4,.64)]:
        d=offset+.107*np.sin(5*a)+.086*np.cos(7*a+.74)
        bands.append(CIGAR+np.c_[rad*np.cos(a),rad*np.sin(a),d]@COAL_R.T)
    g.rings(bands,ASH,caps=False)
def harness(g):
    g.bone='coat'
    # Following the lapels keeps the ammunition clear of the scout's eyes.
    for s in (-1,1):
        path=[(-7.14,s*4.4,3.1,1.75),(-9.33,s*6.56,12.,1.72),(-7.68,s*9.,17.3,1.6),
              (-3.02,s*11.65,19.17,1.65),(.84,s*12.16,19.73,1.65),(5.32,s*11.5,18.96,1.56),
              (7.66,s*10.57,15.24,1.84),(8.33,s*8.74,10.33,1.74),
              (8.61,s*6.23,6.33,1.74),(7.86,s*4.15,2.25,1.34)]
        g.tube(path,BLACK,10,2,.012,Y,flat=.32)
        for j in range(6):
            pos=np.array([8.36+.11*min(3,j),s*(10.68-j*.92),15.04-j*1.96])
            r=rx(-s*26.)
            d=r@rx(90*s)
            g.box(pos,[1.27,3.72,1.93],BLACK,r,b=.19)
            c=pos+.75*X
            g.spin(c,[(-1.9,.29),(-1.66,.59),(-1.5,.48),(-1.38,.59),(.9,.59),(1.28,.42)],BRASS,d,10,'back',True)
            g.spin(c,[(1.26,.42),(1.59,.36),(1.98,.11)],GUN,d,9,'front')
            g.box(c+.46*X,[.27,1.05,1.39],RIBBON,r)
        # External cylinder pair and compression bands.
        p=np.array([-9.65,4.64*s,10.08])
        r=rx(s*-10.)
        g.spin(p,[(-7.32,2.49),(-6.8,2.61),(6.02,2.61),(6.92,2.17),(7.33,1.21)],TRIM,r,18,'front',True)
        for z in (-4.8,4.23):
            g.spin(p+r[:,2]*z,[(-.54,2.57),(-.45,2.86),(.46,2.86),(.53,2.58)],GUN,r,18,False)
            bracket=p+r[:,2]*z-2.68*X
            g.box(bracket,[.64,1.72,1.47],BLACK,r)
            g.drum(bracket-.38*X,.47,.3,BRASS,rz(180)@FWD,10,'front')
        g.drum(p+r[:,2]*7.5,1.3,1.1,RIBBON,r,16,'front')
        g.drum(p+r[:,2]*8.23,.74,.56,BRASS,r,14,'front')
        # A saddle carries the bottles into the armored backplate.
        g.box(p+[1.83,-.58*s,0],[2.81,3.01,11.52],BLACK,r)
        g.spin(p,[(-7.82,1.92),(-7.32,2.52),(-6.72,2.72),(-6.52,2.56)],GUN,r,18,'back')
        for z in [-1.07,1.07]:
            g.spin(p+r[:,2]*z,[(-.106,2.665),(.106,2.665)],BRASS,r,18,False)
        g.tube([[p[0],p[1]+1.25*s,18.36,.36],[-9.,8.87*s,19.77,.42],
                [-5.,12.86*s,18.81,.4],[-.35,13.36*s,17.01,.43]],BLACK,9)
        g.spin(p+r[:,2]*8.56,[(-.25,.53),(.17,.54),(.33,.41)],GUN,r,12,'front')
    g.box([-10.4,0,11.65],[2.57,7.62,8.61],GUN,b=.32)
    badge(g,[-11.85,0,12.54],3.04,rz(180)@FWD)
    for z in (8.23,9.):g.box([-11.74,0,z],[.41,4.64,.42],BLACK)

def utility(g):
    g.bone='coat'
    g.box([8.13,0,1.37],[1.49,7.17,3.47],BLACK,b=.2)
    badge(g,[9.,0.,1.37],2.16)
    for s in (-1,1):
        R=rz(s*62.)
        p=np.array([5.11,10.32*s,-4.85])
        g.hull(p,[(-2.68,.87,2.69),(-2.31,1.17,2.97),(.77,1.23,2.97),(2.42,1.03,2.85)],TRIM,.24,R)
        # End gussets and a broad lower lip keep the flap readable at LOD 2.
        g.hull(p,[(-.67,.19,2.13,1.33),(-.23,.33,2.86,1.29),(1.97,.46,2.88,1.04),(2.61,.48,2.59,.81)],WELT,.24,R)
        g.box(p+1.43*R[:,0]+.40*Z,[.59,1.29,3.48],BLACK,R)
        g.drum(p+1.79*R[:,0]-.42*Z,.49,.32,BRASS,R@FWD,12,'front')
        for side in (-1,1):
            g.box(p+side*2.69*R[:,1]-.84*Z,[2.27,.51,2.48],HIDE,R)
        g.bone='foot'+('left' if s>0 else 'right')
        c=np.array([-.64,6.18*s,-21.87])
        g.spin(c,[(-1.02,2.09),(-.74,2.93),(.66,2.71),(.99,2.51)],BLACK,I,20)
        g.spin(c,[(-.64,2.86),(-.56,3.02),(-.32,3.02),(-.19,2.86)],GUN,I,18,False)
        g.bone='coat'

def launcher(g):
    # The launcher is mounted on the left forearm. The right hand
    # retains the standard weapon socket and plain cuff.
    g.bone='cuffleft'
    R=ARM_R
    origin=ARM_BASE
    def local(p):return origin+R@p
    g.box(local([0.,-2.41,0.]),[6.58,2.28,3.67],BLACK,R)
    g.box(origin,[8.,3.86,4.66],GUN,R,b=.35)
    g.spin(origin,[(-4.69,1.73),(-4.22,2.63),(-3.93,2.71),(3.77,2.79),(4.25,2.62)],BLACK,R@FWD,22,'back')
    for d in (-3.39,-2.52,2.78):
        g.spin(local([d,0.,0.]),[(-.28,2.69),(-.21,2.91),(.2,2.91),(.28,2.69)],GUN,R@FWD,20,False)
    g.spin(local([4.1,0,0]),[(-.41,2.72),(.12,2.82),(.31,2.57),(.31,2.14),(-.53,2.14)],RIBBON,R@FWD,22,False)
    g.spin(local([4.1,0,0]),[(.3,2.18),(.37,2.02),(.37,1.83),(-.56,1.81)],GUN,R@FWD,22,False)
    for side in (-1,1):
        g.box(local([.11,.77,side*2.53]),[5.59,1.18,.57],TRIM,R)
        for x in (-1.61,1.79):
            g.drum(local([x,.8,side*2.87]),.29,.15,BRASS,R@rx(90-90*side),9,'front')
    g.box(local([.02,2.63,0]),[4.84,.44,2.39],GUN,R)
    for d in (-1.,0.,1.):
        g.box(local([d,2.92,0]),[.45,.16,1.58],HOT,R@ry(17))
    g.bone='rack'
    g.spin(np.zeros(3),[(-9.72,1.45),(-9.32,1.65),(-3.4,1.76),(-2.1,1.91),(-1.82,1.92)],GUN,FWD,18,False,True)
    for x in (-5.65,-5.12,-4.59):
        g.spin([x,0.,0.],[(-.12,1.71),(-.07,1.78),(.09,1.78),(.16,1.71)],BLACK,FWD,18,False)
    g.spin(np.zeros(3),[(-2.46,1.88),(-2.36,2.32),(-1.68,2.32),(-1.47,2.16)],BLACK,FWD,22,'front')
    g.drum([-1.82,0,0],2.41,.32,BRASS,FWD,22,False)
    g.bone='rotor'
    g.spin(np.zeros(3),[(-1.51,.58),(.03,.49),(.13,.32)],BRONZE,FWD,12,'front')
    for j in range(3):
        p=rx(j*120.)@np.array([0.,0.,1.27])
        g.spin(p,[(-1.58,.88),(-.95,.93),(-.76,.85),(.19,.89),(.37,.77),(.37,.63)],GUN,FWD,14,False)
        g.spin(p,[(.37,.63),(.08,.54),(-.08,.33)],BLACK,FWD,14,False)
        g.drum(p-.11*X,.34,.09,HOT,FWD,12,'front')
