"""Deck-to-poll connections with strain relief on both sides of each moving span."""
from functools import lru_cache
from parts import *
from deck import board,TILT

# Explicit points are shared by the plug, conductors and packing checks.
def top_jack(j):
    return np.array([15.17,.52*j,12.39+.074*j])

def stud(s,j):
    return np.array([16.69-.11*j,2.89*s,9.29+j*.454])

def ports(g):
    # The back of the poll carries the plug from a three-way appliance lead.
    # Cross into the coat so the hard edges press against the fur.
    g.bone='upper_nape'
    R=rz(180)@FWD
    g.box([15.9,0,12.02],(1.51,2.72,1.71),RUBBER,ry(-14),.35)
    g.box([15.53,0,12.42],(.64,2.48,1.07),IRON,rx(8),.22)
    for j in (-1,0,1):
        q=top_jack(j)
        g.drum(q,.297,.386,BRASS if j==0 else STEEL,R,10)
        g.drum(q-.205*X,.225,.263,RUBBER,R,10)
    for y in (-.894,.862):
        bolt(g,np.array([15.61,y,12.961+.14*y]),rx(8)@rz(37*y),.196,DETAIL,False)
    for s in (-1,1):
        S=rx(-s*90)
        p=np.array((16.79,2.54*s,9.26))
        g.box(p,(1.52,.765,1.99),IRON,ry(-13),.28)
        g.box(p+Y*s*.336,(1.23,.225,1.69),BEARING if s<0 else BOARD,ry(-13),.25)
        for j in (-1,0,1):
            q=stud(s,j)
            g.drum(q,.249,.49,COAL,S,10)
            g.drum(q+Y*s*.193,.249,.121,BRASS if j==-1 else STEEL,S,9)
        for j in (-1,1):
            bolt(g,p+[.495-.133*j,s*.465,.56*j],S@rz(31*j),.177,DETAIL,j==1)
        wire(g,[p+[.22,.14*s,-.42],[16.99,s*3.15,8.08],
                [17.36,s*3.31,7.57],[17.51,s*2.01,7.62]],.127,RUBBER if s<0 else COPPER,3)

def connections(g):
    g.bone='upper'
    # A salvaged stereo plug, collars and three different conductors emerge
    # from the unused input ahead of the tubes. The arched return comes down
    # slightly as the distance to the back of the head increases in the bow.
    c=board(12.49,3.01,5.35)
    g.spin(c,[(-.41,.85),(.31,.852),(.54,.62),(.87,.58)],RUBBER,TILT,17)
    g.drum(c+TILT@Z*.44,.798,.179,BEARING,TILT,16)
    for j,(tone,r) in zip((-1,0,1),[(COPPER,.157),(PURPLE,.204),(RUBBER,.171)]):
        q=top_jack(j)
        start=c+TILT@[0,.344*j,.67]
        path=[start,start+[-.12,.073*j,1.49],
              [9.16,2.51+.54*j,17.92+.13*j],[11.,1.44+.6*j,19.04+.24*j],
              [13.22,.64+.52*j,18.28+.19*j],[14.07,.53*j,15.65+.21*j],
              q+[-.898,0,.39],q-.23*X]
        flex(g,path,r,tone,'upper_nape',[0,.049,.184,.292,.463,.704,1,1],4,8,
             ('upper_loop'+str(j+1),[0,.094,.463,.684,.511,.238,0,0]))
    # The side looms drop below the ears, across the dark coat. The U of
    # each free span lifts as the head swings forward. The terminal rings
    # always stay in the local frame of their respective strain relief.
    for s in (-1,1):
        def side(x,y,z):return np.array([x,s*y,z])
        R=TILT@FWD
        d=board(15.14,s*4.47,.09)
        g.box(d,(.82,1.79,1.98),IRON,TILT,.26)
        g.box(d+TILT@X*.4,(.2,1.49,1.73),RUBBER,TILT)
        for j,(tone,r) in zip((-1,0,1),([(BLUE,.135),(RUBBER,.185),(RED,.118)] if s<0 else
                                         [(PURPLE,.16),(COAL,.159),(COPPER,.108)])):
            to=stud(s,j)
            start=d+TILT@[.52,j*.186*s,.507*j]
            g.drum(start,.246,.48,STEEL if j else BRASS,R,10)
            g.drum(start+TILT@X*.24,.202,.247,RUBBER,R,10)
            path=[start+TILT@X*.21,start+TILT@[.786,.147*s,-.119],
                  side(14.33+.162*j,5.19+.201*j,7.04+.53*j),
                  side(14.68+.204*j,5.24+.259*j,5.29+.54*j),
                  side(15.65+.183*j,4.95+.14*j,4.63+.57*j+.43*s),
                  side(16.42+.21*j,4.33+.29*j,5.74+.44*j+.23*s),
                  side(16.61+.331*j,3.959+.126*j,7.44+.48*j),
                  to+side(-.11,.88,-.18),to+side(0,.19,0)]
            flex(g,path,r,tone,'upper_nape',[0,0,.062,.181,.506,.751,.925,1,1],3,7,
                 ('upper_slack'+str(j+1+(3 if s>0 else 0)),[0,0,.28,.656,.477,.245,.04,0,0]))


@lru_cache(None)
def runs():
    # Sample the same centre lines and skin weights used to make the mesh.
    # Each length target is independent of the pose and the chosen detail.
    g=Geometry(0)
    connections(g)
    names=list(g.parts)
    spans=[]
    for p,_,st,_ in g.parts['upper']:
        if st.shape[1]!=10 or len(p)<40:continue
        stride=np.flatnonzero(st[1:,0]==st[0,0])[0]+1
        line=p.reshape(-1,stride,3)[:,:-1].mean(1)
        name=names[int(st[0,4])]
        span=np.linalg.norm(np.diff(line,axis=0),axis=1).sum()
        spans.append((name,line,st[::stride,7:8],np.diff(st[::stride,8]),span))
    return spans

def bend_cords(head,carrier):
    # Find the sag that keeps each arch or hanging loop at its rest
    # length. Its ends have zero sag weight, so they cannot leave a jack.
    R,d=head
    out={}
    for name,line,w,dw,span in runs():
        edges=np.diff(line+w*(line@R.T+d-line),axis=0)
        horizontal=(edges[:,:2]**2).sum(1)
        shift=0.
        for _ in range(6):
            dz=edges[:,2]+dw*shift
            length=np.sqrt(horizontal+dz*dz)
            error=length.sum()-span
            if abs(error)<.00001:break
            slope=dw@(dz/length)
            if abs(slope)<.002:break
            shift-=np.clip(error/slope,-2.,2.)
        out[name]=mul(carrier,xf(shift=Z*shift))
    return out
