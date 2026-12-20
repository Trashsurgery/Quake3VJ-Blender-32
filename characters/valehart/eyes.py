"""Matched periorbital anatomy, blind cornea, open socket and wired camera."""
from parts import *

def orbit(g,s,edge,normal,uv):
    c=np.array([18.91,3.994*s,11.29])
    fwd=unit(np.array([.946,-.321*s,-.135]))
    out=unit(np.array([.321,.946*s,0]))
    up=np.cross(fwd,out)*s
    # Opposite winding on the two sides. Distribute points evenly enough
    # around the cornea for the smallest ring to survive 1/64-unit packing.
    if s<0:edge,normal,uv=edge[::-1],normal[::-1],uv[::-1]
    a=np.unwrap(np.arctan2((edge-c)@up/.77,(edge-c)@fwd/1.16))
    a=.38*a+.62*(a[0]-s*2*pi*np.arange(len(a))/len(a))
    x=np.cos(a)
    y=np.sin(a)
    size=len(x)
    def curve(r,d):
        # Taper at the lacrimal corner. A heavy upper lid shades the wet edge.
        width=1.11*x*(1+.096*x)
        height=y*(.647-.167*x*x+.086*y-.04*x)-.076*x
        offset=d-.178*x*x*r*r-.045*y*y*r*r
        return c+(width*r)[:,None]*fwd+(height*r)[:,None]*up+offset[:,None]*out
    def strip(rows,tile,st=None,start=None):
        p=np.array(rows)
        norm=unit(np.cross(np.roll(p,-1,1)-np.roll(p,1,1),np.gradient(p,axis=0)))
        if start is not None:norm[0]=start
        g.rings(p,tile,norm,caps=False,uv=None if st is None else np.concatenate([st,st[:,:1]],1))
        return norm[-1]
    # The outer orbital surface shares its entire border and normal field with the skull.
    near=curve(1.29,.085+.086*y)
    ridge=curve(1.58,.15+.38*y-.04*x)
    st=np.array([uv*.5+[.135,.18],uv*.28+[.203,.252],uv*.16+[.245,.278]])
    strip([edge,.52*edge+.48*ridge,.88*ridge+.12*edge,near],FAWN,
          np.concatenate([uv[None],st]),normal)
    strip([near,curve(1.19,.112),curve(1.085,.168),curve(.987,.113),curve(.942,.034)],DARK)
    if g.level<2:
        lash=curve(1.052,.151)
        i=np.where(y>-.104)[0]
        i=i[np.argsort(x[i])]
        g.tube([(*lash[k],.067+.045*y[k]) for k in i],COAL,7,1)
    # The tear duct and the small preorbital crease continue into the cheek.
    g.tube([(*(c+fwd*f+out*o-up*h),r) for f,o,h,r in [
            (1.18,-.14,.064,.077),(1.29,-.203,.16,.108),
            (1.42,-.35,.29,.094),(1.56,-.65,.38,.067)]],MANE,8,3,.026)
    if s>0:
        rs=np.array([.969,.854,.694,.495,.35,.246])[:,None]
        st=np.stack([.5+.482*rs*x,.5-.482*rs*y],-1)
        end=strip([curve(r,.312-.234*r*r) for r in rs[:,0]],IRIS,st)
        mid=c+.312*out
        tile=IRIS
    else:
        # Deep, unlit orbit. The bundle enters below the forward canthus.
        rs=np.array([.942,.935,.874,.66,.34])
        end=strip([curve(r,d) for r,d in zip(rs,[.034,-.19,-.45,-.94,-1.21])],COAL)
        mid=c-1.27*out
        st=np.full((1,size,2),.5)
        tile=COAL
    loop=g.parts[g.bone][-1][0][-size-1:-1]
    g.emit(np.vstack([loop,mid]),[(size,j,(j+1)%size) for j in range(size)],
           texture(tile,np.vstack([st[-1],[.5,.5]])),np.vstack([end,out]))

def camera(g):
    # Oversized camera salvaged with its cracked clamp still attached.
    # The lens axis clears the nasal bridge and points slightly outward.
    p=np.array([22.06,-4.11,9.61])
    R=rz(-12)@ry(10)@FWD
    def at(x,y,z):return p+R@[x,y,z]
    g.box(at(1.55,-.54,-.07),(1.84,1.74,3.33),IRON,R,.21)
    g.box(at(.26,-1.44,-.26),(2.2,.39,3.1),BEARING,R,.12)
    g.spin(p,[(-2.22,1.28),(-2.06,1.45),(-1.73,1.48),(-1.62,1.677),(1.26,1.677),
              (1.49,1.58),(1.61,1.33)],STEEL,R,28)
    g.trim(at(0,0,-1.29),1.72,.172,.52,IRON,R,24)
    g.trim(at(0,0,.69),1.74,.172,.41,BEARING,R@ry(4),24)
    g.drum(at(0,0,-2.13),1.22,.33,RUBBER,R,18)
    g.drum(at(0,0,-2.34),.91,.232,BEARING,R,18)
    g.drum(at(0,0,1.84),1.39,.62,RUBBER,R,26)
    g.trim(at(0,0,1.84),1.429,.143,.22,IRON,R,24)
    g.trim(at(0,0,2.18),1.383,.164,.34,BEARING,R,28)
    g.trim(at(0,0,2.2),1.212,.128,.17,BRASS,R,26)
    g.spin(at(0,0,2.16),[(-.117,1.127),(.049,1.03),(.194,.79),(.26,.471),(.301,.182)],OPTIC,R,29)
    # Bent strap and a worm-drive clamp over the barrel, including its
    # captive slot screw, short loose tail, and differing retaining screws.
    g.box(at(-1.56,-.59,.49),(.51,.83,.61),IRON,R@rz(14))
    g.drum(at(-1.83,-.51,.51),.257,.75,BRASS,R@rx(-90),10)
    bolt(g,at(-1.853,-.072,.514),R@rx(-90)@rz(23),.235,STEEL,False)
    g.box(at(-1.29,-1.39,.52),(.241,1.03,.48),BEARING,R@rz(32))
    for j in (-1,1):
        bolt(g,at(-1.69,.17,1.31*j-.096),R@ry(-90)@rz(j*34),.214,DETAIL,j<0)
    if g.level==0:
        for j in range(9):
            S=R@rz(40*j)
            g.box(p+S@[1.393,0,1.93],(.105,.16,.256),IRON,S)
    # A short bight doubles back into the orbital cavity below the lid.
    for j,(tone,r) in enumerate([(BLUE,.119),(RUBBER,.138),(COPPER,.083),(RED,.099),(BLUE,.089)]):
        a=(j-2)*.214
        q=at(-.51+.4*abs(a),a,-2.47)
        g.drum(q,r*1.48,.354,BRASS if j%2 else DARK,R,9)
        wire(g,[q,q-.283*(R@Z)-Y*.327,
              (19.31-.16*a,-4.79+.16*a,9.87+.82*a),
              (19.03+.35*a,-4.81-.11*a,9.41+.97*a),
              (18.28+.62*a,-4.78-.31*a,9.62+.78*a),
              (18.12+.73*a,-4.64-.17*a,10.31+.49*a),
              (18.68+.76*a,-4.31-.24*a,11.13+.19*a),
              (18.91+.73*a,-3.41-.22*a,11.26+.14*a),
              (18.71+.78*a,-2.42-.16*a,11.41+.31*a)],r,tone,2,7)
    g.trim(at(-.48,0,-2.68),.632,.107,.183,IRON,R,17)
