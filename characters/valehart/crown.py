"""Elk poll, ears, shaggy throat and swept first-edition rack."""
from parts import *
from pelage import contour
from snout import skull
from eyes import camera

def crown(g,s):
    """Swept beams, two asymmetrical brow tines, a palm and long antler points."""
    first=len(g.parts[g.bone])
    def horn(points,mat,n):
        # The off-side rack grows slightly further back, also separating
        # tines in profile. The common skull socket stays put.
        g.tube([(x-(.94 if s>0 else 0)*max(0,min(2,(z-14)/6)),(y+min(3.4,max(0,y-3.)*.56)+max(0,9-x)*.244)*s,
                 z+max(0,.69-.089*max(0,17.-x))+(.4 if s>0 else 0)*min(2,max(0,z-14)/7),r) for x,y,z,r in points],
               mat,n-1,3,.049,ref=Y,flat=1.09,phase=s)
    horn([(17.66,1.35,11.75,1.025),(17.62,2.46,13.46,.926),
          (16.7,5.36,14.36,.975),(13.42,6.84,14.84,.92),
          (10.47,7.76,16.22,.85),(7.44,8.55,18.26,.84),
          (4.53,8.93,19.61,1.04),(2.21,9.2,19.8,.62)],PALM,17)
    horn([(15.7,5.84,14.4,.79),(17.74,6.22,15.09,.67),
          (19.32,5.46,16.74,.48),(19.81,4.23,18.56,.29),(19.55,3.48,19.92,.11)],ANTLER,12)
    horn([(11.5,7.39,15.67,.77),(13.23,8.27,16.79,.56),
          (14.83,7.43,19.37,.37),(15.27,6.61,22.36,.113)],ANTLER,13)
    horn([(6.34,8.62,18.85,.77),(8.34,9.97,19.92,.6),
          (9.74,9.52,22.8,.34),(9.86,8.43,24.84,.113)],ANTLER,12)
    horn([(4.16,8.82,19.39,.77),(2.56,9.21,20.83,1.1),(.95,8.8,23.73,.85),
          (-.32,10.08,28.84,.52),(-.82,10.49,31.37,.3),(-.61,10.34,32.77,.123)],ANTLER,15)
    horn([(4.26,8.96,19.52,.74),(2.53,9.16,19.83,1.03),(.28,9.04,19.85,.84),
          (-2.48,8.4,18.86,.46),(-5.45,7.12,16.75,.11)],ANTLER,13)
    horn([(1.14,9.11,19.82,.68),(-.45,9.07,20.59,.68),(-2.23,10.69,22.09,.42),
          (-3.37,12.02,24.44,.12)],ANTLER,12)
    # Tighten the rack above the burr. Keep each beam rooted and carry all
    # branch junctions together.
    anchor=np.array([17.62,2.46*s,14.15])
    for p,N,uv,faces in g.parts[g.bone][first:]:
        p[:]=anchor+.72*(p-anchor)
    # Irregular coronet around each pedestal.
    g.lump((17.62,2.46*s,14.15),(1.104,.934,1.017),PALM,14,7,.19)
    if g.level<2:
        for j in range(6):
            p=np.array([17.63,2.49*s,14.06])+rx(-42*s)@rz(60*j)@X*.922
            g.lump(p,(.276,.311,.366),PALM,7,4,.19)

def ear(g,s):
    # A curled pinna, with a rolled dark helix and a pale concave shell.
    # Shared margins wrap around from the concha to the shorter outer coat.
    rows=np.array([(15.93,2.45,11.72,.52),(15.36,3.63,11.64,.94),
          (14.64,4.88,11.71,1.34),(13.84,6.42,12.14,1.57),
          (13.28,7.93,12.85,1.38),(12.84,9.17,13.55,.87),
          (12.49,10.28,14.12,.31),(12.47,10.63,14.42,.192)])
    rows[:,0]+=[0,.08,.38,.67,.68,.59,.53,.5]
    if s>0:
        rows[:,2]+=np.linspace(0,.96,len(rows))
        rows[:,0]+=np.linspace(0,.57,len(rows))
    axis=unit(np.array([-.51,s,.39]))
    N=unit(np.array([1.,s*.51,0]))
    up=unit(np.cross(N,axis))*s
    n=(14,10,6)[g.level]
    a=np.linspace(0,pi,n+1)
    def leaf(inner):
        rings=[]
        for i,(x,y,z,w) in enumerate(rows):
            q=1.-2.*a/pi
            d=.42*q*q-.13+.15*q
            if not inner:d-=.39*np.sin(a)**.78
            rings.append([x,y*s,z]+w*(q[:,None]*up+d[:,None]*N))
        return np.array(rings)
    for inner in (False,True):
        p=leaf(inner)
        norm=unit(np.cross(np.gradient(p,axis=0),np.gradient(p,axis=1)))*(-s if inner else s)
        u,v=np.meshgrid(a/pi,np.linspace(0,1,len(rows)))
        for lo,hi,tile in ([(0,1,MANE),(1,n-1,COAT),(n-1,n,MANE)] if inner else [(0,n,MANE)]):
            uv=np.stack([u,.13+.76*v],-1)
            if inner and tile==COAT:
                tile=FAWN
                uv=np.stack([.77+.19*u,.1+.62*v],-1)
            k=np.arange(n)[lo:hi]+np.arange(len(rows)-1)[:,None]*(n+1)
            ids=k.reshape(-1,1)
            tri=np.vstack([ids+[0,n+1,n+2],ids+[0,n+2,1]])
            if (s>0)==inner:tri=tri[:,::-1]
            used,indices=np.unique(tri.ravel(),return_inverse=True)
            g.emit(p.reshape(-1,3)[used],indices.reshape(-1,3),
                   texture(tile,uv.reshape(-1,2)[used]),norm.reshape(-1,3)[used])
    for j in (0,n):
        g.tube([(*pt,r) for pt,r in zip(leaf(True)[:,j],[.18,.2,.19,.17,.15,.11,.08,.07])],MANE,7,2)
    # Raised folds at the entrance to the ear canal.
    g.tube([(15.98,s*3.,11.17,.23),(15.68,s*4.11,11.33,.21),
            (15.16,s*5.47,11.54,.143),(14.77,s*6.54,12.04,.066)],COAT,8,3,.03)
    g.tube([(15.9,s*2.74,11.42,.91),(15.18,s*3.67,11.38,.58),
            (14.93,s*4.48,11.54,.109)],MANE,10,3,.08,ref=Z,flat=.75)

def throat(g):
    # Shaggy dewlap narrows under the mandible. Rows run from brisket to poll.
    rows=[(-5.91,3.91,2.35,8.11),(-5.32,5.29,2.96,8.98),
          (-4.25,6.09,3.71,9.52),(-2.91,6.46,4.18,10.18),
          (-1.37,6.68,4.51,11.12),(.58,6.24,4.73,12.35),
          (2.42,5.62,4.39,13.41),(4.37,4.97,3.92,14.28),
          (5.93,4.21,3.56,14.96),(7.49,3.67,3.14,15.49),
          (9.06,3.13,2.81,15.94),(10.6,2.74,2.66,16.33),
          (12.18,1.83,1.98,16.92),(12.94,.81,1.07,17.64)]
    contour(g,np.zeros(3),I,rows,MANE,7,788,810,2.21,
            lambda h,v:np.where(v<.13,3,0),twist=.51,region=(.1,.89),tone=(.01,.81),neck=True)
    for s in (-1,1):
        for j in range(3):
            g.tube([(18.49-j*.78,s*(.88+j*.71),8.23,.788),
                    (18.61-j*.72,s*(1.04+j*.81),5.64,.909),
                    (18.93-j*.61,s*(1.29+j*.82),3.97,.76),
                    (18.47-j*.91,s*(1.12+j*1.08),1.31+.42*j,.12)],MANE,8,2,.12,ref=Y)

# Use the archived eye position as a registration point. The entire face,
# both pinnae, jaw and implant share a single similarity transform. The
# shortened rack uses its own scale above the burr.
FACE_SCALE=.72
EYE_LINE=np.array([19.05,0,11.44])
REST=ry(-10.6)
def fitted(p):
    return EYE_LINE+((np.asarray(p)-[18.91,0,11.29])*FACE_SCALE)@REST.T

def head(g):
    g.bone='upper_nape'
    throat(g)
    g.bone='head'
    for s in (-1,1):crown(g,s)
    first=len(g.parts['head'])
    for s in (-1,1):
        g.lump((17.42,2.54*s,13.73),(1.62,1.35,1.38),MANE,12,6,.065)
        ear(g,s)
    skull(g)
    camera(g)
    for p,n,uv,tri in g.parts['head'][first:]:
        p[:]=fitted(p)
        n[:]=n@REST.T
