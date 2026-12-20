"""Skull, chin, temples, mouth and eye sculpture in head attachment space."""
from form import *

def skull(g):
    g.bone='skull'
    chin=.78
    rows=[(.01,.68,1.2*chin,2.18),(.25,1.86,1.78*chin,1.24),(.64,2.59,2.23*chin,.7),
          (1.1,2.94,2.64*chin,.25),(1.4,3.1,2.7*chin,.12),(1.69,3.13,2.67*chin,.16),
          (2.03,3.22,2.7*chin,.11),(2.42,3.25,2.76*chin,.02),(2.85,3.33,2.68,-.18),
          (3.38,3.46,2.9,-.19),(3.92,3.55,2.98,-.25),(4.25,3.44,2.94,-.27),
          (4.62,3.34,2.87,-.3),(4.99,3.52,2.96,-.25),(5.35,3.57,3.02,-.25),
          (5.94,3.61,3.07,-.29),(6.63,3.52,3.01,-.32),(7.27,3.32,2.9,-.39),
          (7.98,2.9,2.53,-.51),(8.46,2.21,2.01,-.6),(8.84,1.32,1.24,-.65),(9.03,.32,.31,-.65)]
    def face(b,z,a):
        y=np.abs(b[:,1])
        b[:,0]+=(np.maximum(0,np.cos(a))**3)*(
            .44*np.exp(-((y-2.04)/.76)**2-((z-3.9)/.73)**2)
            -.39*np.exp(-((y-1.95)/.52)**2-((z-2.6)/.75)**2)
            +.235*np.exp(-((y-.92)/.86)**2-((z-5.17)/.34)**2)
            +.21*np.exp(-((y)/1.23)**2-((z-.74)/.38)**2))
        return b
    section(g,rows,FACE,36,.91,detail=face)
    for s in [-1,1]:
        # The cast temple module replaces the organic ear underneath it.
        cord(g,[(3.24,.68*s,2.94),(3.064,1.08*s,2.5),(2.80,1.36*s,1.84),(2.69,1.56*s,1.33)],
            [.06,.084,.066,.046],SHADOW)
        cord(g,[(3.31,.19*s,2.86),(3.36,.25*s,2.53),(3.37,.3*s,2.3)],.072,SKIN)
    # Project the bridge out of the sockets and cut under it at the nostrils.
    section(g,[(2.81,.22,.28,3.26),(2.97,.49,.6,3.45),(3.16,.60,.63,3.49),(3.38,.59,.48,3.53),
               (3.92,.45,.39,3.28),(4.69,.38,.36,3.09),(5.2,.28,.47,3.04)],SKIN,16,.82)
    for s in [-1,1]:
        ball(g,(3.39,.55*s,3.12),(.39,.38,.246),SKIN,rz(s*-17))
        ball(g,(3.64,.52*s,3.),(.184,.202,.083),MOUTH,ry(25),10,6)
    for dz,mat,diam in [(0,ROSE,.14),(-.18,ROSE,.149),(-.076,MOUTH,.098)]:
        cord(g,[(2.93,-1.24,1.91+dz),(3.26,-.76,2.04+dz),(3.33,-.28,2.09+dz),
             (3.35,0,2.051+dz),(3.33,.32,2.08+dz),(3.27,.76,2.07+dz),(2.94,1.21,1.98+dz)],
             [.065,diam,diam,diam,diam,diam,.067],mat,8,2)
    cord(g,[(3.07,-.78,1.52),(3.25,0,1.44),(3.07,.78,1.52)],.077,SHADOW)
    features(g)
    # Bronze cheeks, temple pins, cable roots and lamp sockets.
    for s in [-1,1]:
        R=rx(-90*s)
        pivot=np.array([-.47,3.30*s,3.9])
        g.drum(pivot-.34*s*Y,1.32,.92,GUN,R,22,'top')
        g.trim(pivot+.21*s*Y,1.29,.23,.39,GOLD,R,22)
        g.drum(pivot+.24*s*Y,1.07,.38,BRASS,R,22,'top')
        g.trim(pivot+.49*s*Y,.95,.21,.13,GUN,R,18)
        g.stud(pivot+.54*s*Y,.685,.18,STEEL,R,8,PIN)
        for j in range(3):
            a=(j+.14)*pi/1.5
            g.stud(pivot+[.825*cos(a),.51*s,.825*sin(a)],.103,.077,BRASS,R,6)
        cord(g,[(-1.38,s*3.,4.2),(-2.91,s*2.71,3.44),(-3.34,s*1.91,1.91),(-1.57,s*1.58,-.37)],
             [.27,.31,.24,.22],RUBBER,9,3)
        # A short conduit between the axle and a seated contact. It used to
        # dive into the skull and appear as a disconnected line on the crown.
        cord(g,[(-.44,s*3.11,4.72),(-.41,s*3.17,5.38),(-.81,s*3.08,5.96),(-1.13,s*2.78,6.26)],
             [.17,.14,.121,.09],GUN,8,2,caps=False)
        g.stud([-1.13,s*2.94,6.24],.271,.16,BRASS,R,8,PIN)
        # Countersunk row follows the changing angle of the cheek plane.
        rail=[np.array([1.40,2.12*s,2.42]),np.array([1.91,1.97*s,2.69]),
              np.array([2.39,1.74*s,2.99]),np.array([2.65,1.53*s,3.19])]
        cord(g,rail,[.115,.16,.164,.065],GUN,7,caps=False)
        for j,p in enumerate(rail[:3]):
            T=rz(s*(60-6*j))@FWD
            g.drum(p-T[:,2]*.38,.183,.97,BRASS,T,8,'top')
            g.stud(p+.124*T[:,2],.169,.071,GOLD,T,8,PIN)
        # A segmented ridge under the orbit ties it back to the temple.
        cord(g,[(.39,s*2.94,4.37),(1.23,s*2.64,4.02),(2.14,s*2.36,3.72),
                (2.77,s*1.80,3.52),(3.06,s*1.03,3.48)],[.09,.149,.142,.097,.06],BRASS,8,caps=False)
    for pts,ns,_,_ in g.parts['skull']:pts[:]*=1.135
    return list(g.batches('face',['skull','tag_eyes']))
def features(g):
    # Low angular brows and a receding, lacquer-black queue at the chin.
    for s in [-1,1]:
        R=rz(-18*s)@rx(15*s)
        c=np.array([2.885,1.305*s,4.49])
        # Cast eye wells with recessed amber optics, iris, slit and catchlight.
        ball(g,c,(.41,1.155,.563),BLACK,R,n=18,m=10)
        ball(g,c+[.215,0,0],(.33,.819,.278),HOT,R,n=16,m=8)
        center=c+R@[.55,.216*s,.008]
        g.drum(center,.236,.089,GOLD,R@FWD,16,'top')
        g.trim(center+.073*R[:,0],.221,.052,.063,BRASS,R@FWD,18)
        ball(g,center+.082*R[:,0],(.088,.157,.174),HOT,R,n=12,m=7)
        # Project the dark pupil onto the lens. A ring preserves the slit
        # after MD3's 1/64-unit quantization even at the poles.
        g.spin(center+.159*R[:,0],[(-.056,.068),(.029,.082)],BLACK,R@FWD,8,'top')
        g.drum(center+.199*R[:,0]+[0,-.069,.085],.061,.087,BONE,R@FWD,7,'top')
        for dz,mat,r in [(.289,INK,.098),(-.231,SHADOW,.065),(-.37,SHADOW,.059)]:
            cord(g,[(3.19,.43*s,4.29+dz*.44),(3.41,1.08*s,4.4+dz),
                    (3.25,1.69*s,4.59+dz),(2.76,2.29*s,4.84+dz*.55)],r,mat,8,3,caps=False)
        cord(g,[(3.23,.22*s,4.86),(3.29,.82*s,5.),(3.1,1.79*s,5.34),(2.7,2.39*s,5.28),(2.29,2.58*s,5.15)],
            [.16,.294,.236,.14,.069],HAIR,10,3)
        cord(g,[(3.32,.18*s,2.37),(3.29,.73*s,2.32),(3.06,1.27*s,2.03),(2.96,1.41*s,1.35),(2.42,1.19*s,.52)],
             [.155,.193,.205,.17,.066],HAIR,10,3)
        if g.level<2:
            cord(g,[(3.39,.38*s,2.44),(3.43,.89*s,2.35),(3.17,1.37*s,1.97),(3.04,1.51*s,1.28)],
                 [.068,.071,.075,.046],STREAK,6,2,caps=False)
        for j in range(2):
            cord(g,[(3.01,1.4*s,3.9-j*.13),(2.6,2.12*s,4.01-j*.22),(2.24,2.37*s,4.2-j*.34)],
                .062,SHADOW)
    # Compress the forehead in an asymmetrical scowl. Sink both ends.
    for j in range(3):
        z=5.65+.345*j
        # Fit each groove to the actual faceted brow at this detail level.
        p,_,_,tri=g.parts['skull'][0]
        a,b,c=p[tri].transpose(1,0,2)
        v,w=b-a,c-a
        det=v[:,1]*w[:,2]-v[:,2]*w[:,1]
        contour=[]
        for y in np.linspace(-2.08,2.01,[17,13,11][g.level]):
            h=z+.067*y*y+.013*y
            dy,dz=y-a[:,1],h-a[:,2]
            u=(dy*w[:,2]-dz*w[:,1])/np.where(det,det,1.)
            t=(v[:,1]*dz-v[:,2]*dy)/np.where(det,det,1.)
            valid=(det>0)&(u>=0)&(t>=0)&(u+t<=1)
            x=np.max((a[:,0]+u*v[:,0]+t*w[:,0])[valid])
            contour.append([x-.022-.123*(abs(y)/2.08)**9,y,h])
        cord(g,contour,.072-.004*j,SHADOW,6,1,caps=False)
    cord(g,[(3.3,0,1.56),(3.29,0,.94),(3.14,0,.47),(3.47,.02,-.4),(4.34,-.12,-2.3),(4.7,-.43,-3.46)],
        [.26,.24,.61,.98,.6,.074],HAIR,15,3,flat=.79,ref=Y)
    if g.level<2:
        for j in range(-4,5,2 if g.level else 1):
            cord(g,[(3.44,j*.083,.75),(3.91,.195*j,-.33),(4.45,.18*j,-1.45),(4.8,.14*j-.19,-2.54),(4.86,.07*j-.22,-3.14+.14*abs(j))],
                 [.08,.142,.158,.1,.067],STREAK if j in (-2,0,3) else HAIR,6)
    g.spin([3.4,0,.88],[(-.28,.29),(-.18,.367),(.11,.352),(.19,.26)],BRASS,I,14,False)
    g.stud([3.76,0,.83],.196,.061,GOLD,FWD,10,PIN)
