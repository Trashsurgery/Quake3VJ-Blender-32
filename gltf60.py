"""Resample the workshop exporters to a 60 Hz glTF timeline with exact clip endpoints."""
import struct,json
import numpy as np
from pathlib import Path

def sample(t,x,y,rotation=False,step=False):
    t=np.asarray(t)
    i=np.clip(np.searchsorted(x,t+1e-7,side='right')-1,0,len(x)-1)
    if step:return y[i]
    j=np.minimum(i+1,len(x)-1)
    u=np.clip((t-x[i])/np.maximum(x[j]-x[i],1.e-8),0,1)[:,None]
    l,r=y[i],y[j]
    if not rotation:return l*(1-u)+r*u
    dot=(l*r).sum(axis=1,keepdims=True)
    r=np.where(dot<0,-r,r)
    a=np.arccos(np.minimum(abs(dot),1.))
    q=np.where(a<1.e-4,l*(1-u)+r*u,l*np.sin(a*(1-u))+r*np.sin(a*u))
    return q/np.linalg.norm(q,axis=1,keepdims=True)

class Animation:
    def __init__(self,raw):
        magic,ver,total,n,typ=struct.unpack_from('<4s4I',raw)
        assert magic==b'glTF' and ver==2 and total==len(raw)
        self.d=d=json.loads(raw[20:20+n])
        self.bin=raw[28+n:]
        self.acts=d['animations']
    def view(self,i):
        v=self.d['bufferViews'][i];p=v.get('byteOffset',0)
        assert not v.get('byteStride')
        return self.bin[p:p+v['byteLength']]
    def arr(self,i):
        a=self.d['accessors'][i]
        w={'VEC2':2,'VEC3':3,'VEC4':4,'SCALAR':1,'MAT4':16}[a['type']]
        t={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]
        return np.frombuffer(self.view(a['bufferView']),t,a['count']*w,a.get('byteOffset',0)).reshape(-1,w)
    def tracks(self,act):
        for c in act['channels']:
            s=act['samplers'][c['sampler']]
            path=c['target']['path']; step=s.get('interpolation')=='STEP'
            x=self.arr(s['input']).flatten()
            y=self.arr(s['output'])
            assert np.all(np.diff(x)>0) and np.isfinite(y).all() and len(y)==len(x)
            yield c['target']['node'],path,x,y,step,s
    def export(self,out,panels=()):
        # Keep each authored end time. Do not extend the holds of fractional-frame actions.
        import copy
        d=copy.deepcopy(self.d)
        binary=bytearray(self.bin);clock={}
        def acc(data):
            data=np.ascontiguousarray(data,dtype='<f4')
            assert np.isfinite(data).all()
            view={'buffer':0,'byteOffset':len(binary),'byteLength':data.nbytes}
            binary.extend(data.tobytes())
            item={'bufferView':len(d['bufferViews']),'componentType':5126,'count':len(data),
                  'type':{1:'SCALAR',3:'VEC3',4:'VEC4'}[data.shape[1]]}
            if data.shape[1]==1:item.update(min=[float(data[0,0])],max=[float(data[-1,0])])
            d['bufferViews'].append(view);d['accessors'].append(item)
            return len(d['accessors'])-1
        stats={}
        for a,old in zip(d['animations'],self.acts):
            longest=0
            for c,(i,path,x,y,step,s) in zip(a['channels'],self.tracks(old)):
                end=float(x[-1])
                if end not in clock:
                    t=np.arange(max(0,int(np.ceil(end*60-.0001))))/60.
                    t=np.r_[t,end]
                    clock[end]=(t,acc(t[:,None]))
                t,idx=clock[end]
                yy=sample(t,x,y,path=='rotation',step)
                a['samplers'][c['sampler']].update(input=idx,output=acc(yy))
                longest=max(longest,len(t))
            stats[a['name']]=longest
        if panels:
            # Core glTF uses STEP scale keys for mutually exclusive display planes.
            # Reuse the exact same UV/position buffers. No geometry is added to the visible surface.
            nd=d['nodes']
            ids=[i for i,q in enumerate(nd) if q.get('name','').startswith('CRT phase ')]
            assert len(ids)==16
            parent=next(n for n in nd if ids[0] in n.get('children',[]))
            mesh=d['meshes'][nd[ids[0]]['mesh']]
            mat=d['materials'][mesh['primitives'][0]['material']]
            static=next((i for i,k in enumerate(ids) if nd[k].get('scale',[1])[0]>.5),0)
            for j,img in enumerate(panels):
                payload=img
                view={'buffer':0,'byteOffset':len(binary),'byteLength':len(payload)}
                binary.extend(payload);binary.extend(bytes((-len(binary))%4))
                d['bufferViews'].append(view)
                d['images'].append({'mimeType':'image/png','bufferView':len(d['bufferViews'])-1})
                d['textures'].append({'source':len(d['images'])-1})
                title='CRT phase '+str(j)
                material=copy.deepcopy(mat)
                material.update(name=title,emissiveTexture={'index':len(d['textures'])-1})
                d['materials'].append(material)
                item=copy.deepcopy(mesh)
                item['name']=title
                for primitive in item['primitives']:primitive['material']=len(d['materials'])-1
                d['meshes'].append(item)
                if j>=len(ids):
                    ids.append(len(nd));parent['children'].append(len(nd))
                    nd.append(copy.deepcopy(nd[ids[0]]))
                nd[ids[j]].update(name=title,mesh=len(d['meshes'])-1,scale=[float(j==round(static*len(panels)/16))]*3)
            for act,old in zip(d['animations'],self.acts):
                kept=[ch for ch in act['channels'] if ch['target']['node'] not in ids]
                samplers=[act['samplers'][ch['sampler']] for ch in kept]
                for i,ch in enumerate(kept):ch['sampler']=i
                act.update(channels=kept,samplers=samplers)
                end=max(float(self.arr(s['input'])[-1,0]) for s in old['samplers'])
                t,ix=clock[end]
                cycle=np.arange(len(t))%len(ids)
                cycle[-1]=0
                for j,ixNode in enumerate(ids):
                    scales=np.repeat((cycle==j)[:,None],3,1)
                    kept.append({'sampler':len(samplers),'target':{'node':ixNode,'path':'scale'}})
                    samplers.append({'input':ix,'output':acc(scales),'interpolation':'STEP'})
        d['buffers'][0]['byteLength']=len(binary)
        d.setdefault('extras',{})['sampleRate']=60
        data=json.dumps(d,separators=(',',':')).encode()
        data+=b' '*((-len(data))%4)
        with Path(out).open('xb') as f:
            f.write(struct.pack('<4s4I',b'glTF',2,28+len(data)+len(binary),len(data),0x4E4F534A))
            f.write(data);f.write(struct.pack('<II',len(binary),0x004e4942));f.write(binary)
        return stats
