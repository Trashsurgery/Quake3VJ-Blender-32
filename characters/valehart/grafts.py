"""Saw-cut sheet, mixed machine screws and salvage fitted to the face."""
from parts import *

def strap(g,side,rows,depth,tile):
    # Rows give X, the visible face's distance off the midline, and the
    # two sawn edges. Fold the strip round the changes in cheek width.
    p=np.array([[(x,side*(y-depth),lo),(x,side*y,lo),(x,side*y,hi),(x,side*(y-depth),hi)]
                for x,y,lo,hi in rows])
    if side<0:p=p[:,::-1]
    u=np.linspace(.012,.988,len(p))
    for i in range(4):
        path=p[:,[i,(i+1)%4]]
        tri=np.array([[j,j+1,j+3] for j in range(0,2*len(p)-2,2)]+
                     [[j,j+3,j+2] for j in range(0,2*len(p)-2,2)])
        st=np.array([(t,v) for t in u for v in (.991,.009)])
        g.emit(path.reshape(-1,3),tri,texture(tile,st))
    g.polygon(p[0,::-1],tile)
    g.polygon(p[-1],tile)

def fasten(g,s,x,y,h,r,turn=0,head=DETAIL,cross=False,washer=True):
    R=rx(-s*90)@rz(turn)
    p=np.array([x,s*y,h])
    if washer and g.level<2:
        g.drum(p,r*1.38,r*.49,COAL,R,10)
    bolt(g,p+Y*s*r*(.39 if washer and g.level<2 else .08),R,r,head,cross)

def lower_hardware(g):
    for s in (-1,1):
        R=rx(-s*90)
        def pt(x,y,h):return np.array((x,y*s,h))
        # An offcut of sheet folded under the masseter, ending in a
        # pivot from a cassette transport. Different bolts on either side.
        strap(g,s,[(15.97,3.73,6.71,7.99),(16.54,4.14,5.14,8.65),
                  (17.44,4.29,4.83,8.88),(18.17,4.17,4.62,8.24),
                  (19.29,3.87,4.75,6.76),(20.64,3.23,4.87,6.12)],
              .66,IRON)
        strap(g,s,[(16.13,3.94,7.25,8.61),(16.53,4.33,7.27,9.35),
                   (17.28,4.42,7.31,9.26),(17.72,4.36,7.54,8.25)],.72,STEEL)
        c=pt(17.31,4.29,7.16)
        g.spin(c,[(-.53,1.24),(.06,1.31),(.29,1.13)],RUBBER,R,17)
        g.drum(c+Y*s*.284,1.055,.281,STEEL if s<0 else BEARING,R,16)
        g.drum(c+Y*s*.477,.736,.177,IRON,R,12)
        fasten(g,s,17.31,4.88,7.16,.49,21*s+8,BRASS if s>0 else DETAIL,s<0,False)
        fasten(g,s,16.84,4.47,8.92,.235,48,BEARING,True)
        # Angular cheek linkage and an exposed, offset pushrod in the jaw.
        strap(g,s,[(17.14,4.32,4.88,5.54),(18.22,4.24,4.46,5.51),
                   (20.61,3.27,4.74,6.12),(21.26,2.96,5.04,6.04)],.49,
                   STEEL if s<0 else BRASS)
        fasten(g,s,18.22,4.25,5.03,.27,68,IRON)
        fasten(g,s,20.46,3.36,5.43,.287,19,DETAIL,True)
        a=pt(20.71,3.12,5.48)
        b=pt(25.56,2.21,4.69)
        g.strut(a,b,.209,STEEL,11)
        g.strut(a-.035*(b-a),a+.383*(b-a),.31,BRASS if s<0 else IRON,10)
        g.strut(a+.328*(b-a),a+.404*(b-a),.346,COAL,10)
        # Crimped under-rail. The centre stays open around the rod.
        strap(g,s,[(20.38,3.04,4.69,5.06),(21.33,2.83,4.52,5.05),
                   (23.76,2.18,4.24,4.6),(25.51,2.11,3.95,4.43),
                   (26.19,2.18,3.97,4.6)],.52,BEARING)
        # Blunt wraparound steel toe under the nasal pad.
        strap(g,s,[(24.96,2.24,4.34,5.08),(25.37,2.38,4.06,5.24),
                   (26.48,2.42,3.94,5.17),(27.52,2.37,4.02,5.16),
                   (28.19,2.,4.32,5.24),(28.64,1.37,4.64,5.26),
                   (28.91,.25,4.94,5.29)],.565,STEEL)
        fasten(g,s,25.67,2.43,4.67,.258,-33*s,IRON)
        fasten(g,s,27.51,2.38,4.61,.22,61,BRASS,s>0)
        if g.level<2:
            # A pair of bored holes left by the original use of the bracket.
            for x in (26.44,26.91):
                g.drum(pt(x,2.435,4.55),.139,.137,COAL,R,8)
        # An asymmetric patch job over the joint, with two different
        # routes down to the power take-off on the bottom of the board.
        if s>0:
            strap(g,s,[(18.14,4.34,7.19,7.84),(18.79,4.22,6.41,7.56),
                        (19.97,3.78,6.02,7.17),(20.31,3.66,6.18,6.71)],.56,BOARD)
            g.plate(pt(19.28,4.121,6.88),1.49,.725,JADE,rz(20)@R@rz(17))
            fasten(g,s,19.97,3.86,6.56,.172,15)
        else:
            wire(g,[pt(18.09,4.19,6.81),pt(18.74,4.48,6.26),pt(19.21,4.06,6.18),
                    pt(19.81,3.97,6.41),pt(20.66,3.91,7.27),pt(21.66,3.49,8.27)],.158,RUBBER,3)
            wire(g,[pt(17.91,4.24,6.48),pt(18.59,4.61,5.91),pt(19.68,4.21,5.93),
                    pt(20.48,3.87,6.32),pt(21.04,3.41,7.19),pt(21.9,3.18,8.22)],.092,COPPER,3)
    # The folded end cap seals the split between the two side cheeks.
    g.box((28.77,0,5.079),(.43,1.56,.58),BEARING,ry(13),.32)
    for y in (-.46,.46):bolt(g,np.array([29.,y,5.09]),FWD@rz(32),.164,IRON,False)

def stitches(g):
    # Bent staples driven over the insulated line in the cheek. The wire
    # dives into the hinge at one end and the jaw actuator at the other.
    for s in (-1,1):
        def p(x,y,z):return np.array([x,s*y,z])
        if s==1:
            wire(g,[p(17.6,4.17,7.65),p(18.95,4.07,8.19),p(20.03,3.82,8.7),
                    p(21.51,3.02,8.12),p(22.58,2.66,7.05),p(22.99,2.42,6.35),
                    p(23.46,2.67,5.29),p(23.74,2.18,4.72)],.123,RUBBER,3)
            wire(g,[p(17.4,3.87,8.28),p(18.75,4.18,8.47),p(20.07,3.88,8.99),
                    p(21.53,3.07,8.37),p(22.79,2.64,7.19),p(23.16,2.52,6.65),p(23.25,2.09,6.76)],.096,COPPER,3)
            g.drum(p(23.2,2.38,6.65),.202,.28,IRON,rx(-90),9)
            for x,y,h,dx in [(18.71,4.19,8.24,-.166),(20.43,3.83,8.67,.14),
                             (22.01,2.98,7.85,.29)]:
                wire(g,[p(x-dx,y-.63,h-.42),p(x-dx,y+.14,h-.37),
                        p(x+dx,y+.093,h+.44),p(x+dx,y-.63,h+.46)],.076,DETAIL,1,6)
        # Bent sheet anchors in the muzzle, raked with the angle of the nose.
        if s<0:
            strap(g,s,[(23.38,2.59,6.39,7.04),(23.92,2.55,6.26,7.55),
                        (24.96,2.44,6.14,7.98),(25.56,2.45,6.57,7.89)],.439,IRON)
            fasten(g,s,24.11,2.56,6.82,.207,23,STEEL,True)
            fasten(g,s,25.09,2.46,7.49,.19,-27,BRASS)
            g.strut(p(24.76,2.41,7.31),p(23.61,3.35,8.71),.131,BEARING)
        else:
            strap(g,s,[(15.99,3.95,9.76,10.61),(16.57,4.19,9.16,10.74),
                       (17.28,4.23,9.19,10.34)],.73,IRON)
            fasten(g,s,16.57,4.2,10.14,.29,14,STEEL)
            for x,y,h in [(24.17,2.31,7.28),(24.71,2.37,7.16),(25.31,2.44,7.21)]:
                wire(g,[p(x-.11,y-.46,h-.44),p(x-.1,y+.17,h-.34),
                        p(x+.14,y+.07,h+.32),p(x+.19,y-.46,h+.4)],.073,BEARING,1,6)


def brow_clamp(g,skin):
    # A salvaged steel strap reaches from the camera over the nasal
    # bridge to a pair of self-tappers in the far cheek. Derive the fold
    # stations from the actual skull, including the raised brow.
    n=skin.shape[1]-1
    def fit(i,a):
        v=abs(a)*n
        j=int(v)
        u=i-int(i)
        row=skin[int(i)]*(1-u)+skin[int(i)+1]*u
        return (row[j]*(1-v+j)+row[j+1]*(v-j))*[1,np.sign(a),1]
    rows=[]
    for j,(a,k,w) in enumerate([(-.354,11.04,.62),(-.281,11.04,.74),(-.177,11.08,.67),
                               (-.096,11.22,.64),(0,11.28,.67),(.109,11.39,.71),
                               (.237,11.47,.65),(.341,11.57,.77),(.421,11.62,.46)]):
        d=np.array([.0,sin(a*pi),cos(a*pi)])+.51*X
        d=unit(d)
        p,q=fit(k-w,a),fit(k+w,a)
        if j==0:
            p+=np.array([0,-.97,.082])
            q+=np.array([0,-1.,.193])
        rows.append([p-.134*d,q-.134*d,q+.172*d,p+.172*d])
    m=np.array(rows)
    for j in range(4):
        arr=m[:,[j,(j+1)%4]].reshape(-1,3)
        t=[tri for k in range(0,len(arr)-2,2) for tri in ((k,k+3,k+1),(k,k+2,k+3))]
        uv=[(u,v) for u in np.linspace(0,1,len(rows)) for v in (0,1)]
        g.emit(arr,t,texture(IRON if j==2 else BEARING,uv))
    g.polygon(m[0],IRON)
    g.polygon(m[-1,::-1],IRON)
    for j,diam,tone in [(2,.208,BRASS),(4,.187,STEEL),(7,.243,DETAIL)]:
        p=m[j,2:].mean(0)
        N=unit(m[j,2]-m[j,1])
        r=facing(N,Y)
        if j>2:g.drum(p,diam*1.33,.128,COAL,r,10)
        bolt(g,p+N*.113,r@rz(23*j),diam,tone,j==7)
    # Old insulated lead trapped against the rear edge of the strap.
    path=[(20.74,-4.18,10.83),(20.97,-3.23,11.39)]
    for j in (1,2,3,4,5,6):
        p=m[j,3]
        path.append(p+[-.106,.06,.045])
    path.append(fit(10.43,.281)-Z*.29)
    wire(g,path,.097,COPPER,2,6)
