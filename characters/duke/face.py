"""Continuous cheek, muzzle and jaw. +X forward, +Y the player's left."""
from form import *

# Height, facial plane, occiput and half breadth. The back of the head
# follows its own arc. A hollow eye socket must never notch the nape.
PROFILE=[
 (.02,2.98, 1.36,1.34),(.20,3.36,-.54,1.93),(.48,3.58,-1.88,2.28),
 (.83,3.60,-2.49,2.56),(1.12,3.45,-2.85,2.76),(1.40,3.25,-3.05,2.81),
 (1.64,3.24,-3.20,2.81),(1.82,3.29,-3.28,2.80),(1.96,3.29,-3.33,2.80),
 (2.08,3.30,-3.36,2.80),(2.25,3.31,-3.40,2.81),(2.53,3.28,-3.49,2.82),
 (2.81,3.24,-3.56,2.85),(2.94,3.23,-3.59,2.86),(3.09,3.22,-3.63,2.88),
 (3.30,3.19,-3.67,2.91),(3.60,3.17,-3.72,2.95),(3.94,3.16,-3.77,2.97),
 (4.25,3.09,-3.81,2.98),(4.63,3.03,-3.85,2.95),(4.96,3.21,-3.88,2.97),
 (5.23,3.32,-3.89,3.01),(5.48,3.36,-3.90,3.03),(5.78,3.33,-3.90,3.05),
 (6.20,3.27,-3.87,3.04),(6.69,3.15,-3.80,2.99),(7.10,2.98,-3.64,2.89),
 (7.64,2.59,-3.26,2.61)]

def cranium(g):
    # Reserve most of the tile for the front and keep landmarks on the
    # same texels across detail levels. The centre column bisects the nose.
    stations=[[0,.22,.45,.69,.96,1.25,1.53,1.84,2.19,2.55,2.81,2.95,3],
              [0,.24,.5,.79,1.2,1.56,2.06,2.55,2.91,3],
              [0,.29,.69,1.22,1.78,2.46,2.89,3]][g.level]
    y=np.r_[-np.array(stations[:0:-1]),stations]
    a=abs(y)
    rear=[8,8,6][g.level]
    b=np.arange(1,rear)*pi/rear
    rows=[];uv=[]
    for z,f,r,w in PROFILE:
        mid=.5*(f+r)
        power=np.interp(z,[0,.83,1.4,2.53,3.6,3.94,5.65,7.64],
                          [3.03,3.18,3.15,2.92,2.78,2.6425,2.55,2.38])
        x=mid+(f-mid)*np.maximum(0,1-(a/3)**power)**(1/power)
        def bulge(c,width,h,depth):return np.exp(-((a-c)/width)**2-((z-h)/depth)**2)
        # Broad masseter below a short, oblique cheek ridge. Flatten the
        # plane from the outer chin to the turn of the mandible.
        arch=3.46+.34*(a-1.65)
        x+=.26*bulge(1.82,.86,arch,.49)
        x+=.143*bulge(2.41,.44,1.71,.82)-.042*bulge(1.90,.54,arch-.55,.35)
        jaw=np.clip(1-abs(z-1.10)/1.48,0,1)
        x+=jaw*np.interp(a,[0,.96,1.25,1.84,2.19,2.55,2.81,3],
                         [0,.045,.10,-.08,-.105,.062,.038,0])
        x+=.18*bulge(1.13,.86,5.29,.34)-.19*bulge(1.31,.82,4.56,.40)
        x+=.065*bulge(.81,.64,.69,.42)-.119*bulge(0,.215,.71,.29)
        # Dorsum, nasal wings, columella and the two philtral ridges
        # belong to this same sheet of skin, including under the glasses.
        bridge=np.interp(z,[2.81,2.94,3.09,3.30,3.60,3.94,4.25,4.63,4.96,5.23],
                           [0,.43,.85,.93,.78,.61,.48,.37,.21,0],left=0,right=0)
        x+=bridge*np.exp(-(a/(.43+.135*np.exp(-((z-3.23)/.27)**2)))**2)
        x+=.53*bulge(.59,.255,3.16,.255)+.088*bulge(.245,.17,2.5,.34)
        x-=.082*bulge(1.25-.78*(z-2.2),.17,2.48,.50)
        # Expose a narrow line of teeth, raising the corner gripping the cigar.
        lip=np.clip(1-(a/1.46)**2,0,1)
        x+=lip*np.interp(z,[1.64,1.82,1.96,2.08,2.25],[.12,.185,.083,.168,.114],left=0,right=0)
        x-=.112*bulge(1.29,.25,1.98,.33)
        tug=np.exp(-((y+.86)/.59)**2)
        h=z+np.exp(-((z-1.96)/.56)**2)*np.exp(-(a/1.72)**6)*(
             -.086*a**2-.03*y+.034*np.exp(-((a-.31)/.23)**2)+.199*tug)
        h+=(z-1.96)*.48*lip*np.exp(-((z-1.96)/.34)**2)
        # Continue around the skull with a separate curve for the nape.
        tail=np.c_[mid+(mid-r)*np.sin(-b),w*np.cos(b),np.full_like(b,z)]
        rows.append(np.vstack([np.c_[x,y*w/3,h],tail]))
        u=np.r_[.5+y*.119,.857+.286*np.arange(1,rear+1)/rear]
        # Seam at the occiput. Start each ring midway around its trailing arc.
        k=rear//2
        rows[-1]=np.roll(rows[-1],k,axis=0)
        u=np.r_[u[-k-1:-1]-1,u[:-k]]
        uv.append(np.c_[u,np.full_like(u,z/7.64)])
    # Four contiguous free tiles, retaining the atlas gutter on the outside.
    # Follow the neck tangent below the occipital ridge. This softens
    # the joint under the hair without rounding off the jaw line.
    p=np.array(rows)
    n=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    blend=np.clip((-p[:,:,0]-.24)/1.48,0,1)*np.clip((2.75-p[:,:,2])/1.34,0,1)
    radial=unit((p-[.12,0,0])*[1,1,0])
    n=unit(n+(radial-n)*blend[:,:,None]*.89)
    g.rings(rows,ARM,n,uv=np.array(uv)*(1.912/.912),caps=False)
    for ring in [rows[0][::-1],rows[-1]]:
        n=len(ring)
        p=np.vstack([ring,ring.mean(axis=0)])
        g.emit(p,[(n,j,(j+1)%n) for j in range(n)],texture(SKIN,.5+.11*p[:,:2]))

def ears(g):
    for s in (-1,1):
        # The upper helix takes the temple arm. The concha sits inset.
        ball(g,(-.31,s*2.94,3.82),(.65,.45,1.14),SKIN,ry(-12))
        ball(g,(-.34,s*3.24,3.94),(.38,.165,.73),SHADOW,ry(-12),12,7)
        cord(g,[(-.40,3.18*s,3.09),(-.71,3.18*s,3.67),(-.77,3.15*s,4.45),
                (-.44,3.14*s,4.79),(.04,3.12*s,4.62),(.17,3.10*s,4.24)],
             [.085,.114,.127,.126,.13,.082],SKIN,7)
        cord(g,[(-.38,3.28*s,3.38),(-.10,3.38*s,3.90),(-.43,3.36*s,4.39)],
             [.075,.111,.072],SKIN,7)

def skull(g):
    g.bone='skull'
    cranium(g)
    ears(g)
    features(g)
    return list(g.batches('face',['skull','tag_eyes']))

def features(g):
    # A clipped temple and widow's peak swept back into the flat crown.
    n=[52,36,28][g.level]
    a=np.arange(n)*2*pi/n-pi
    ca=np.cos(a)
    sa=np.sin(a)
    cut=.67*(1-ca)**2+.36*np.exp(-(a/.27)**2)+1.79*np.exp(-((np.abs(a)-1.35)/.379)**2)
    rows=[]
    for h,d,w,x,bend,e in [(7.30,3.10,2.90,-.45,1.,.85),(7.47,3.52,3.06,-.41,1.,.82),
                           (7.62,3.68,3.095,-.37,.85,.79),(7.90,3.78,3.15,-.32,.49,.73),
                           (8.65,3.79,3.21,-.24,.05,.60),(8.89,3.57,3.09,-.10,0,.59),
                           (8.97,3.06,2.80,-.06,0,.59)]:
        def curve(v):return np.sign(v)*np.abs(v)**e
        rows.append(np.c_[x+d*curve(ca)+bend*.18*np.exp(-(a/.29)**2),w*curve(sa),
                          h-bend*(cut+.043*np.sin(17*a))])
    g.rings(rows,HAIR,capmat=STREAK)
    shades(g)
    # The cigar passes between the lips at their asymmetric pinch point.
    R=facing([1,-.56,-.22])
    c=np.array([3.01,-.84,2.164])
    # Use a common radial subdivision so the wrapper stays beneath both
    # bands after the intermediate and far meshes are quantized to MD3.
    sides=12
    g.spin(c,[(0,.14),(.5,.232),(2.83,.237),(3.1,.20)],WRAP,R,sides)
    for a,b,mat in [(1.9,.27,BRASS),(2.13,.10,GOLD),(2.97,.21,HOT),(3.14,.23,ASH)]:
        g.drum(c+R[:,2]*a,.254,b,mat,R,sides)


def shades(g):
    # Rounded lower corners, a straighter brow rail and a continuous rolled
    # bezel. The lens shares its rim with the inner edge of the front bevel.
    n=[32,24,16][g.level]
    theta=np.arange(n)*2*pi/n
    cs,sn=np.cos(theta),np.sin(theta)
    sy=np.sign(cs)*abs(cs)**.70
    sz=np.sign(sn)*abs(sn)**np.where(sn>0,.59,.83)
    for s in [-1,1]:
        def ring(width,height,depth):
            y=s*1.50+width*sy*(1+.107*sz)+s*.056*sz
            z=4.635+height*sz+.055*(s*y-1.50)
            x=3.79-.126*y*y+depth+.045*sz
            return np.c_[x,y,z]
        rim=[ring(1.259,.791,-.224),ring(1.311,.843,-.15),ring(1.317,.843,-.036),
             ring(1.274,.802,.034),ring(1.143,.681,.057),ring(1.105,.649,.012)]
        g.rings(rim,BLACK,caps=False)
        # Keep the optical reflection continuous across the lens.
        glass=np.array([rim[-1],ring(.84,.486,.043),ring(.481,.279,.063)])
        # Inner contours contract about the same tilted optical axis.
        for loop,k in zip(glass[1:],[.756,.435]):
            loop[:,1]-=s*.056*sz*(1-k)
            loop[:,0]=3.79-.126*loop[:,1]**2+.045*sz*k+.08*(1-k*k)+.012
        for is_lens,loops in [(True,glass),(False,np.array([rim[0][::-1]]))]:
            p=np.vstack([*loops,loops[-1].mean(axis=0)])
            if is_lens:p[-1,0]=3.79-.126*1.5**2+.092
            faces=[]
            for i in range(len(loops)-1):
                for j in range(n):
                    v=i*n+j
                    q=i*n+(j+1)%n
                    faces.extend([(v,q,q+n),(v,q+n,v+n)])
            last=(len(loops)-1)*n
            faces.extend([(len(p)-1,last+j,last+(j+1)%n) for j in range(n)])
            uv=(p[:,1:]-[s*1.5,4.635])/[2.68,1.63]+.5
            g.emit(p,faces,texture(ROSE if is_lens else BLACK,uv))
        # The inner pads seat the frame on either side of the nasal root.
        ball(g,(3.481,.335*s,4.654),(.172,.132,.261),BLACK,ry(-11),n=10,m=6)
        cord(g,[(2.84,2.65*s,5.02),(2.56,2.89*s,5.075),(.81,3.10*s,5.02),
                (-.48,3.14*s,4.866),(-.94,3.10*s,4.47),(-1.19,2.78*s,4.18)],
                [.179,.165,.128,.128,.117,.087],BLACK,9)
        g.spin((2.68,2.846*s,5.054),[(-.139,.109),(.099,.113),(.147,.079)],BRASS,rx(-90*s),10,'top')
    cord(g,[(3.688,-.53,4.995),(3.763,0,5.062),(3.688,.53,4.995)],.158,BLACK,10)
