import numpy as np
import json,struct
from geometry import JADE,PILOT,WEB,unit
import motion
from editable import quaternion
def soften(p,n,uv,t,r):
    # The two frogs share the green atlas quadrant. Exclude rubber, cuffs, and pad undersides.
    tiles=np.floor(uv*8).astype(int)
    material=tiles[:,0]+4*tiles[:,1]+33
    skin=np.isin(material,[PILOT,JADE,WEB])&(tiles[:,0]<4)&(tiles[:,1]<4)
    # Merge repeated tube sides and cap duplicates only within a material.
    _,j,ix=np.unique(np.c_[p,tiles],axis=0,return_index=True,return_inverse=True)
    ix=ix.ravel()
    avg=np.zeros((len(j),3));np.add.at(avg,ix,n)
    avg=unit(avg)
    groups=np.arange(len(j))
    tri=ix[t]
    while True:
        prev=groups.copy()
        for k in range(3):np.minimum.at(groups,tri[:,k],groups[tri].min(axis=1))
        groups=groups[groups]
        if np.array_equal(groups,prev):break
    select=np.where(skin[j])[0]
    sm=np.zeros_like(avg);count=np.zeros(len(j))
    for start in range(0,len(select),150):
        subset=select[start:start+150]
        d=((p[j[subset],None]-p[j[select]])**2).sum(axis=2)
        a,b=np.where((d<r*r)&(groups[subset,None]!=groups[select]))
        i,k=subset[a],select[b]
        w=np.exp(-2*d[a,b]/(r*r))*np.clip(((avg[i]*avg[k]).sum(axis=1)+.08)/.7,0,1)
        np.add.at(sm,i,avg[k]*w[:,None])
        np.add.at(count,i,w)
    q=unit(avg+.87*sm/np.maximum(1,count[:,None]))[ix]
    q[~skin]=n[~skin]
    a,b,c=p[t].transpose(1,0,2)
    faces=unit(np.cross(b-a,c-a))
    # Reconcile cap fans only where their angle permits the shared surface normal.
    for _ in range(8):
        bad=(q[t].mean(axis=1)*faces).sum(axis=1)<.07
        if not bad.any():break
        q[t[bad]]=(q[t[bad]]+n[t[bad]])*.5
        q=unit(q)
    print('old min dot',np.min((n[t].mean(axis=1)*faces).sum(axis=1)),'failed faces',((n[t].mean(axis=1)*faces).sum(axis=1)<0).sum())
    motion.flex_normals(p[None],q[None],t)
    print('new min dot',np.min((q[t].mean(axis=1)*faces).sum(axis=1)))
    assert np.min((q[t].mean(axis=1)*faces).sum(axis=1))>0
    assert np.abs(np.linalg.norm(q,axis=1)-1).max()<1e-5
    return q

def polish(obj):
    obj.nodes = obj.d['nodes']
    obj.bin=memoryview(bytearray(obj.bin))
    def update(key,x):
        arr=obj.arr(key)
        arr[:]=x
        obj.d['accessors'][key].update(min=arr.min(axis=0).tolist(),max=arr.max(axis=0).tolist())
    for m in obj.d['meshes']:
        name=m['name']
        if name not in ['upper.hull','upper.stickleft','upper.stickright','upper.saddle']:continue
        primitives=m['primitives']
        p,n,uv=[np.vstack([obj.arr(a['attributes'][k]) for a in primitives]).astype(float) for k in ('POSITION','NORMAL','TEXCOORD_0')]
        span=np.cumsum([0]+[len(obj.arr(a['attributes']['POSITION'])) for a in primitives])
        faces=np.vstack([obj.arr(a['indices']).astype(int).reshape(-1,3)+offset for a,offset in zip(primitives,span)])
        q=soften(p,n,uv,faces,1.16 if name=='upper.hull' else .47)
        for i,a in enumerate(primitives):update(a['attributes']['NORMAL'],q[span[i]:span[i+1]])
        print(name, 'modified normals > 1 deg',int(((n*q).sum(axis=1)<np.cos(np.pi/180)).sum()))
    # Restore the continuous sprocket path, which linear interpolation cuts across.
    # Use the corresponding source functions for the upper rig too.
    for act,(lo,up) in zip(obj.acts,[('ROLL','ROLL'),('CROAK','CROAK'),('LEGS_IDLE','TORSO_STAND2'),('LEGS_WALK','TORSO_STAND')]):
        clock=obj.arr(act['samplers'][0]['input']).flatten().astype(float)
        frames={'lower':[motion.lower(lo,k) for k in clock/clock[-1]],'upper':[motion.upper(up,k) for k in clock/clock[-1]]}
        for node,kind,x,y,step,s in obj.tracks(act):
            part,bone=obj.nodes[node]['name'].split('.')
            tr=np.array([fr[bone] for fr in frames[part]])
            if kind=='rotation':
                keys=np.array([quaternion(frame[:3,:3]) for frame in tr])
                for j in range(1,len(keys)):
                    if keys[j]@keys[j-1]<0:keys[j]*=-1
            else:keys=tr[:,:3,3]
            assert np.array_equal(x,clock)
            update(s['output'],keys)
    meta=json.dumps(obj.d,separators=(',',':')).encode()
    meta+=b' '*(-len(meta)%4)
    data=struct.pack('<4s4I',b'glTF',2,28+len(meta)+len(obj.bin),len(meta),0x4E4F534A)+meta+struct.pack('<I4s',len(obj.bin),b'BIN\0')+obj.bin
    return data
