"""Continuous cheek, muzzle and jaw. +X forward, +Y the player's left."""
from form import *

# Height, facial plane, occiput and half breadth. The back of the head
# follows its own arc. A hollow eye socket must never notch the nape.
PROFILE=[
 (.03,2.86,1.45,.86),(.29,3.05,-.56,1.37),(.62,3.23,-1.89,1.74),
 (.95,3.29,-2.46,1.96),(1.19,3.24,-2.85,2.06),(1.40,3.18,-3.05,2.11),
 (1.64,3.21,-3.20,2.12),(1.82,3.26,-3.28,2.12),(1.96,3.26,-3.33,2.13),
 (2.08,3.28,-3.36,2.14),(2.25,3.30,-3.40,2.20),(2.53,3.29,-3.49,2.38),
 (2.81,3.24,-3.56,2.62),(2.94,3.23,-3.59,2.70),(3.09,3.22,-3.63,2.73),
 (3.30,3.19,-3.67,2.82),(3.60,3.17,-3.72,2.93),(3.94,3.23,-3.77,3.01),
 (4.25,3.09,-3.81,2.98),(4.63,3.03,-3.85,2.95),(4.96,3.21,-3.88,2.97),
 (5.23,3.32,-3.89,3.01),(5.48,3.34,-3.90,3.03),(5.78,3.32,-3.90,3.05),
 (6.20,3.27,-3.87,3.04),(6.69,3.15,-3.80,2.99),(7.27,2.93,-3.71,2.90),
 (7.98,2.39,-3.41,2.53),(8.46,1.61,-2.81,2.01),(8.84,.67,-1.97,1.24),
 (8.99,-.11,-1.19,.48)]

def cranium(g):
    # Reserve most of the tile for the front and keep landmarks on the
    # same texels across detail levels. The centre column bisects the nose.
    stations=[[0,.24,.50,.77,1.18,1.56,1.99,2.32,2.62,2.90,3],
              [0,.24,.5,.79,1.2,1.56,2.06,2.55,2.91,3],
              [0,.29,.69,1.22,1.78,2.46,2.89,3]][g.level]
    y=np.r_[-np.array(stations[:0:-1]),stations]
    a=abs(y)
    rear=[8,8,6][g.level]
    b=np.arange(1,rear)*pi/rear
    rows=[];uv=[]
    for z,f,r,w in PROFILE:
        mid=.5*(f+r)
        power=2.25 if z<6.2 else 2.12
        x=mid+(f-mid)*np.maximum(0,1-(a/3)**power)**(1/power)
        def bulge(c,width,h,depth):return np.exp(-((a-c)/width)**2-((z-h)/depth)**2)
        x+=.29*bulge(2.09,.65,3.79,.54)-.34*bulge(1.93,.53,2.65,.76)
        x+=.18*bulge(1.13,.86,5.29,.34)-.19*bulge(1.31,.82,4.56,.40)
        x+=.038*bulge(.7,.55,.70,.47)-.05*bulge(0,.18,.79,.29)
        # Dorsum, nasal wings, columella and the two philtral ridges
        # belong to this same sheet of skin, including under the glasses.
        bridge=np.interp(z,[2.81,2.94,3.09,3.30,3.60,3.94,4.25,4.63,4.96,5.23],
                           [0,.42,.94,1.04,.87,.69,.57,.44,.23,0],left=0,right=0)
        x+=bridge*np.exp(-(a/(.405+.115*np.exp(-((z-3.23)/.27)**2)))**2)
        x+=.49*bulge(.59,.245,3.14,.225)+.088*bulge(.245,.17,2.5,.34)
        x-=.082*bulge(1.25-.78*(z-2.2),.17,2.48,.50)
        # Compressed lips taper into a tight, slightly higher outer corner.
        lip=np.clip(1-(a/1.44)**2,0,1)
        x+=lip*np.interp(z,[1.64,1.82,1.96,2.08,2.25],[0,.21,.096,.19,0],left=0,right=0)
        x-=.093*bulge(1.31,.26,1.98,.3)
        h=z+np.exp(-((z-1.96)/.55)**2)*np.exp(-(a/1.69)**6)*(
             -.095*a**2+.044*np.exp(-((a-.32)/.22)**2))
        # Round the sidewall without extending the cheek hollow around the skull.
        tail=np.c_[mid+(mid-r)*np.sin(-b),w*np.cos(b),np.full_like(b,z)]
        rows.append(np.vstack([np.c_[x,y*w/3,h],tail]))
        u=np.r_[.5+y*.119,.857+.286*np.arange(1,rear+1)/rear]
        # Seam at the occiput. Start each ring midway around its trailing arc.
        k=rear//2
        rows[-1]=np.roll(rows[-1],k,axis=0)
        u=np.r_[u[-k-1:-1]-1,u[:-k]]
        uv.append(np.c_[u,np.full_like(u,z/9.)])
    p=np.array(rows)
    ns=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
    blend=np.clip((-p[:,:,0]-.24)/1.48,0,1)*np.clip((2.75-p[:,:,2])/1.34,0,1)
    radial=unit((p-[.12,0,0])*[1,1,0])
    ns=unit(ns+(radial-ns)*blend[:,:,None]*.89)
    g.rings(rows,FACE,ns,uv=np.array(uv),caps=False)
    for ring in [rows[0][::-1],rows[-1]]:
        n=len(ring)
        p=np.vstack([ring,ring.mean(axis=0)])
        g.emit(p,[(n,j,(j+1)%n) for j in range(n)],texture(SKIN,.5+.11*p[:,:2]))

def ears(g):
    for s in (-1,1):
        # The upper helix takes the temple arm. The concha sits inset.
        ball(g,(-.31,s*2.91,3.81),(.63,.41,1.16),SKIN,ry(-12))
        ball(g,(-.34,s*3.18,3.94),(.38,.143,.73),SHADOW,ry(-12),12,7)
        cord(g,[(-.40,3.18*s,3.09),(-.71,3.18*s,3.67),(-.77,3.15*s,4.45),
                (-.44,3.14*s,4.79),(.04,3.12*s,4.62),(.17,3.10*s,4.24)],
             [.085,.114,.127,.126,.13,.082],SKIN,7)
        cord(g,[(-.38,3.28*s,3.38),(-.10,3.31*s,3.90),(-.43,3.30*s,4.39)],
             [.075,.111,.072],SKIN,7)

def skull(g):
    g.bone='skull'
    cranium(g)
    ears(g)
    features(g)
    return list(g.batches('face',['skull','tag_eyes']))

def features(g):
    # Low angular brows and a receding, lacquer-black queue at the chin.
    for s in [-1,1]:
        R=rz(22*s)@rx(14*s)
        c=np.array([2.87,1.28*s,4.47])
        ball(g,c,(.304,1.078,.434),SHADOW,R)
        ball(g,c+[.101,0,0],(.266,.861,.209),EYE,R,n=10,m=7)
        center=c+R[:,0]*.331-[0,s*.13,0]
        ball(g,center,(.102,.209,.198),INK,R,n=10,m=7)
        ball(g,center+R[:,0]*.055+[0,-.071,.069],(.072,.09,.082),BONE,R,n=6,m=4)
        for dz,mat,r in [(.222,INK,.085),(-.212,SHADOW,.063)]:
            cord(g,[(3.18,.46*s,4.34+dz*.44),(3.27,1.08*s,4.4+dz),
                    (3.,1.68*s,4.58+dz),(2.62,2.26*s,4.81+dz*.55)],r,mat)
        cord(g,[(3.28,.205*s,4.93),(3.28,.96*s,5.21),(2.97,1.82*s,5.53),(2.39,2.57*s,5.19)],
            [.136,.276,.225,.051],HAIR)
        cord(g,[(3.31,.095*s,2.39),(3.29,.71*s,2.34),(3.085,1.29*s,1.96),(2.91,1.38*s,1.35),(2.54,1.10*s,.50)],
             [.12,.172,.171,.14,.049],HAIR)
    cord(g,[(3.3,0,1.56),(3.29,0,.94),(3.14,0,.47),(3.47,.02,-.4),(4.34,-.12,-2.3),(4.7,-.43,-3.46)],
        [.26,.24,.61,.98,.6,.074],HAIR,15,3,flat=.79,ref=Y)
    if g.level<2:
        for j in range(-4,5):
            cord(g,[(3.44,j*.083,.75),(3.91,.195*j,-.33),(4.45,.18*j,-1.45),(4.8,.14*j-.19,-2.54),(4.86,.07*j-.22,-3.14+.14*abs(j))],
                 [.08,.142,.158,.1,.067],STREAK if j in (-2,0,3) else HAIR,6)
    ball(g,(3.52,0,.91),(.131,.153,.138),STEEL,n=10,m=5)
