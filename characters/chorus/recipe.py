import numpy as np
from PIL import Image
import motion, editable, materials, sculpt
import hands, webbing as web, pigment
from geometry import *
def atlas(skin):
    tex,lights=materials.atlas(skin)
    for i in range(3):
        tile=pigment.marsh(i).crop((256,768,512,1024)).resize((128,128),Image.Resampling.LANCZOS)
        tex.paste(tile,(512*(i%2),384+512*(i//2)))
    return tex,lights

def grips(g,lower=False):
    for s in (-1,1):hands.hand(g,2 if lower else 0,s)

# A palm in a baton-local frame joins the wrist and the four independent pads.
# Calculate an extra skinning joint in cuff reference coordinates so the cuff
# and grip use the same bind space throughout the flex.
rest=motion.upper('PIPE',0.)
R=np.linalg.inv(rest['cuffleft'])@rest['baton']
def add_joint(m):
    # The exhausted wrist would twist the back of the grip into the handle.
    # Stop the roll in the fall clips at 77 degrees. Keep the tip attached.
    relative=np.linalg.inv(m['cuffleft'])@m['baton']
    pitch=np.degrees(np.arctan2(-relative[2,0],relative[2,2]))
    if pitch>77.:
        t=np.eye(4)
        t[:3,:3]=ry(77.-pitch)
        m['baton']=m['baton']@t
        m['tag_tip']=m['baton']@motion.transform([0,0,23.])
    m['grip_skin']=m['baton']@np.linalg.inv(R)
    return m
def grip(g):
    g.bone='grip_skin'
    surf=web.Surface()
    bone=[g.names.index('cuffleft'),g.names.index('grip_skin')]
    def add(p,l,d,phase,relax,t=1):
        return surf.add(np.array(p),l,d,phase,relax,[*bone,0,0,1-t,t,0,0])
    bands=[
        (-6.55,1.91,-2.63,2.13,2.05,0.),

        (-4.79,1.35,-1.93,1.85,1.68,.1),
        (-3.92,1.,-1.51,1.7,1.51,.3),
        (-3.1,.65,-1.07,1.63,1.55,.65),
        (-2.44,.24,-.73,1.69,1.8,.95),
        (-1.85,.05,-.54,1.67,1.86,1.),
        (-1.29,.0,-.53,1.61,1.74,1.)]
    # Half palms run opposite ways around the handle. Split the outer edge
    # into three contiguous loops and keep a broad opposing thenar pad.
    rim=web.boundary(6,9)
    prev=None
    for k,(x,y,z,ryy,rzz,f) in enumerate(bands):
        ring=[]
        for i,j in rim:
            u=i/3-1
            v=j/4.5-1
            l=u*np.sqrt(1-.34*v*v)
            h=v*np.sqrt(1-.58*u*u)
            p=[x+(k/6)**3*(.58*l*l-.12*h*h),y+l*ryy,z+h*rzz]
            ring.append(add(p,h,l,.05+.046*k,.26,f))
        if prev is None:surf.close(ring[::-1],add([x,y,z],0.,0.,.008,.04,0.))
        else:surf.join(prev,ring)
        prev=ring
    base=dict(zip(rim,prev))
    for j in range(1,9):
        base[3,j]=add([-1.12,-.11,-.53+1.52*(j/4.5-1)],j/4.5-1,0,.37,.35)
    for j in (3,6):
        for i in (4,5):
            u=i/3-1
            base[i,j]=add([-1.16+.48*u*u,1.6*u,-.53+1.58*(j/4.5-1)],j/4.5-1,u,.385,.38)
    for finger in range(4):
        thumb=finger==3
        length=9 if thumb else 3
        contour=web.boundary(3,length)
        loop=[base[(i if thumb else i+3),(j if thumb else 3*finger+j)] for i,j in contour]
        step=(2*np.arange(len(loop))-3)*np.pi/len(loop)-np.pi*.5
        def wrap(theta,r):
            a=np.deg2rad(theta)
            return np.array([r*np.cos(a),r*np.sin(a),0.])
        # Height and radius of each knuckle, shaft, neck, and contact disc.
        # The inside of the grip remains just outside the bronze cylinder.
        shaft=[(126,1.34,.537,.52),(109,1.31,.48,.48),(92,1.28,.455,.44),
               (75,1.26,.425,.425),(57,1.24,.402,.415),(39,1.23,.403,.396),
               (23,1.23,.373,.373),(13,1.23,.399,.41),(4,1.24,.435,.476),
               (-6,1.25,.433,.494),(-15,1.25,.378,.439),(-23,1.25,.247,.322),
               (-27,1.25,.139,.17)]
        opposition=[(-115,1.37,.58,1.24),(-105,1.33,.565,.99),(-99,1.32,.54,.73),
                    (-93,1.31,.512,.61),(-85,1.3,.44,.48),(-78,1.29,.437,.455),
                    (-71,1.29,.48,.528),(-64,1.29,.484,.55),(-56,1.29,.45,.503),
                    (-49,1.29,.318,.373),(-44,1.29,.16,.205)]
        sections=[v for k,v in enumerate(opposition) if k not in (2,7)] if thumb else shaft
        for k,(theta,r,w,h) in enumerate(sections):
            t=k/(len(sections)-1)
            z=(-.49+1.04*t) if thumb else -.53+(finger-1)*1.115-.044*t
            if not thumb:theta+=3*(1-finger)*t
            r+=.11*max(0,-z-.35)
            c=wrap(theta,r)+Z*z
            row=[]
            for a in step:
                u,v=np.cos(a),np.sin(a)
                d=-u if thumb else u
                p=c+wrap(theta,d*w)+Z*h*v
                row.append(add(p,v*.7+.17*(finger-1),d,.427+.539*t,.28 if k==0 else .11))
            surf.join(loop,row)
            loop=row
        end=wrap(theta+(2 if thumb else -2),r)+Z*z
        surf.close(loop,add(end,0.,0.,.983,.05))
    surf.emit(g,16+TOE,np.zeros(3),1.)
    p,n,_,_=g.parts[g.bone][-1]
    p[:]=p@R[:3,:3].T+R[:3,3]
    n[:]=n@R[:3,:3].T


def generate():
    sculpt.baton_skin = grip
    sculpt.hands = hands
    sculpt.grips = grips
    sculpt.upper = lambda *a: add_joint(motion.upper(*a))
    model=sculpt.model(0)
    frames,clips,_=motion.score()
    for pose in frames['upper']:add_joint(pose)
    tex=atlas('default')
    data=editable.glb(model,frames,clips,tex)
    return data, []
