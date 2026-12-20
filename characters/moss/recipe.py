import numpy as np
from PIL import Image
import motion, editable, materials, sculpt
import json,struct
from geometry import unit,JADE,WEB,BELLY,PADS,SPECKLE
import motion

def softened(points,ns,uv,faces,foot):
    # Merge cap normals with their shared rim and retain distinct dorsal and ventral webbing.
    mat=np.floor(uv*4).astype(int)@[1,4]
    p,ix,idx=np.unique(np.c_[points,mat],axis=0,return_index=True,return_inverse=True)
    idx=idx.ravel()
    n=np.zeros((len(p),3))
    np.add.at(n,idx,ns)
    n=unit(n)
    before=np.degrees(np.arccos(np.clip(np.sum(ns*n[idx],axis=1),-1,1)))
    if foot:
        # Neighboring soft skin groups have separate UV islands, even where
        # they touch at a digit root or the neck of a pad. Average only near
        # those interfaces. Exclude suction surfaces and opposite faces.
        labels=np.arange(len(p))
        t=idx[faces]
        while True:
            old=labels.copy()
            for i in [0,1,2]:np.minimum.at(labels,t[:,i],labels[t].min(axis=1))
            labels=labels[labels]
            if np.array_equal(old,labels):break
        target=np.flatnonzero(np.isin(mat[ix],[JADE,SPECKLE]))
        distance=np.zeros((len(target),len(target)))
        for j in range(3):
            q=p[target,j]
            distance+=(q[:,None]-q[None,:])**2
        a,b=np.nonzero((distance<1.36**2)&(labels[target,None]!=labels[None,target]))
        d=distance[a,b]
        i,j=target[a],target[b]
        weight=np.exp(-d/.87)*np.clip(((n[i]*n[j]).sum(axis=1)+.28)/.54,0.,1.)
        total=np.zeros(len(n))
        vec=np.zeros_like(n)
        np.add.at(total,i,weight)
        np.add.at(vec,i,n[j]*weight[:,None])
        n=unit(n+vec/np.maximum(1.,total[:,None]))
    new=n[idx]
    a,b,c=points[faces].transpose(1,0,2)
    checks=(unit(np.cross(b-a,c-a))*new[faces].mean(axis=1)).sum(axis=1)
    if checks.min()<0:raise ValueError(('reversed face',checks.min()))
    return new,int((before>3).sum())

def polish(raw):
    length=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+length])
    blob=bytearray(raw[20+length+8:])
    def arr(key):
        a=doc['accessors'][key]
        v=doc['bufferViews'][a['bufferView']]
        return np.frombuffer(blob,{5126:'<f4',5123:'<u2'}[a['componentType']],offset=v['byteOffset'],count=a['count']*{'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']]).reshape(a['count'],-1)
    patches={}
    for mesh in doc['meshes']:
        key=mesh['name']
        if not key.startswith(('arm','leg')):continue
        def arrays(attribute):
            return [arr(item['attributes'][attribute]) for item in mesh['primitives']]
        pts,normals,uv=[np.concatenate(arrays(tag)).astype(float) for tag in ['POSITION','NORMAL','TEXCOORD_0']]
        counts=[len(a) for a in arrays('POSITION')]
        offsets=np.cumsum([0]+counts)
        faces=np.concatenate([arr(item['indices']).reshape(-1,3)+offset for item,offset in zip(mesh['primitives'],offsets)])
        new,shared=softened(pts,normals,uv,faces,key.endswith('foot'))
        assert np.max(abs(np.linalg.norm(new,axis=1)-1))<1e-6
        print(key,'rim normals softened',shared,'all changed > 1 degree',int(((new*normals).sum(axis=1)<np.cos(np.pi/180)).sum()))
        for j,prim in enumerate(mesh['primitives']):
            nk=prim['attributes']['NORMAL']
            target=arr(nk)
            target[:]=new[offsets[j]:offsets[j+1]]
            doc['accessors'][nk].update(min=target.min(0).tolist(),max=target.max(0).tolist())
        patches[key]=new
    header=json.dumps(doc,separators=(',',':')).encode()
    header+=b' '*(-len(header)%4)
    data=struct.pack('<4s4I',b'glTF',2,28+len(header)+len(blob),len(header),0x4E4F534A)+header+struct.pack('<I4s',len(blob),b'BIN\x00')+blob
    return data

def generate():
    mesh = sculpt.model(0)
    frames, clips, _ = motion.score()
    return polish(editable.glb(mesh,frames,clips,materials.atlas('default'))), []
