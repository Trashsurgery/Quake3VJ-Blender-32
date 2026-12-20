"""Fitted leather cuffs and straps for Evert's six dressed limb sections."""
import numpy as np
from geometry import LEATHER
from math import pi
measurements=[]
def fit(g,center,R,front):
    # Intersect the exact, unsmoothed long bones with the strap's axial planes.
    # Both the covering and the anatomical core use the same rigid shin bone.
    shapes=g.parts[g.bone][3:6]
    triangles=np.concatenate([p[tri] for p,n,uv,tri in shapes])
    rel=(triangles-center)@R
    a,b=rel.reshape(-1,3),np.roll(rel,-1,axis=1).reshape(-1,3)
    n=28
    theta=np.arange(n)*2*pi/n
    directions=np.column_stack([np.cos(theta),np.sin(theta)])
    def ring(z,lift):
        hit=(a[:,2]>z)!=(b[:,2]>z)
        u,v=a[hit],b[hit]
        p=u[:,:2]+(v-u)[:,:2]*((z-u[:,2])/(v[:,2]-u[:,2]))[:,None]
        # Envelope of the cross section, offset along the 84 support normals.
        ang=np.arange(84)*2*pi/84
        refs=np.column_stack([np.cos(ang),np.sin(ang)])
        supports=(refs@p.T).max(axis=1)
        assert supports.min()>.18
        normals=refs@directions.T
        radii=np.min(np.where(normals>.02,(supports[:,None]+lift)/np.maximum(.02,normals),1e4),axis=0)
        measurements.append((g.bone,z,lift,float(radii.min()),float(radii.max())))
        return center+np.column_stack([directions*radii[:,None],np.full(n,z)])@R.T
    def constant(z,r):
        return center+np.column_stack([directions*r,np.full(n,z)])@R.T
    if front:
        # Under the two rolled seams, turn the leather inward toward the bones.
        # The folds sink all the way to the marrow; the visible side remains proud.
        for sign in (-1,1):
            wall=[constant(sign*3.13,3.44),constant(sign*3.32,3.48),
                  constant(sign*3.36,3.427),ring(sign*3.415,.145),
                  ring(sign*3.43,.065),ring(sign*3.37,-.075),ring(sign*3.22,-.4),constant(sign*3.04,.28)]
            g.rings(wall if sign==1 else wall[::-1],LEATHER,caps=False)
    else:
        profile=[(-.48,-.52),(-.55,-.07),(-.56,.103),(-.495,.205),(-.39,.255),
                 (-.16,.25),(.08,.24),(.34,.25),(.47,.205),(.56,.112),(.55,-.07),(.48,-.52)]
        g.rings([ring(z,r) for z,r in profile],LEATHER,caps=False)
