from geometry import *
import motion,materials,design,editable

def generate():
    # Keep the articulated hinge and its fasteners together on the outboard side of the knee.
    # Extend the radius from its existing proximal attachment. Correct normals for the shear.
    for side in design.SIDES:
        for kind in ('radius','blade'):
            for p,ns,st,t in motion.rig().parts['upper_'+kind+str(side)]:
                if kind=='blade' or p[:,0].mean()>9.:
                    p[:,1]+=4.2*side
                else:
                    u=np.clip((p[:,0]+5)/12,0.,1.)
                    p[:,1]+=side*4.2*u*u*(3-2*u)
                    ns[:,0]-=ns[:,1]*side*4.2*6*u*(1-u)/12
                    ns[:]=unit(ns)
    motion.EXTRA=[(n,120,60,True) for n in dict.fromkeys(motion.ROAM)]
    # Local palette entries for the hose anchors must match the generated skeleton.
    m={}
    for part in motion.PARTS:
        g=Geometry(0)
        g.parts={k:motion.rig().parts[k] for k in motion.joints(part)}
        m[part]=list(g.batches(part+'mesh',motion.joints(part)))
    assert motion.joints('upper')[2:5]==['upper','upper_vial-1','upper_vial1']
    frames,clips,_=motion.score()
    return editable.glb(m,frames,clips,materials.atlas('default')), []
