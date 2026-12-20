"""Export the rigid links and keyframed transforms in a self-contained glTF 2.0 binary."""
import struct
import json
import numpy as np
from materials import pixels

def quaternion(r):
    # Symmetric eigenvector method also works for 180-degree rotations.
    (a,b,c),(d,e,f),(g,h,i)=r
    k=np.array([[a-e-i,b+d,c+g,h-f],[b+d,e-a-i,f+h,c-g],
                [c+g,f+h,i-a-e,d-b],[h-f,c-g,d-b,a+e+i]])
    return np.linalg.eigh(k)[1][:,-1]

def glb(model,frames,clips,atlas):
    binary=bytearray()
    doc={'asset':{'version':'2.0','generator':'Resonator workshop'},'scene':0,
         'scenes':[{'nodes':[0]}],'nodes':[],'meshes':[],'animations':[],
         'bufferViews':[],'accessors':[],'textures':[],'images':[]}
    def append(field,obj):
        doc[field].append(obj)
        return len(doc[field])-1
    def view(data):
        idx=append('bufferViews',{'buffer':0,'byteOffset':len(binary),'byteLength':len(data)})
        binary.extend(data)
        binary.extend(bytes((-len(binary))%4))
        return idx
    def acc(array,index=False):
        a=np.ascontiguousarray(array,dtype='<u2' if index else '<f4')
        return append('accessors',{'bufferView':view(a.tobytes()),'componentType':5123 if index else 5126,
               'count':len(a),'type':{1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4'}[a.shape[1]],
               'min':a.min(axis=0).tolist(),'max':a.max(axis=0).tolist()})
    for im in atlas:
        tex=append('images',{'mimeType':'image/png','bufferView':view(pixels(im,'PNG'))})
        append('textures',{'source':tex})
    doc['materials']=[{'name':'Worn enamel and tungsten',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':.22,'roughnessFactor':.75},
        'emissiveTexture':{'index':1},'emissiveFactor':[.77,.77,.77]}]
    nodes=doc['nodes']
    append('nodes',{'name':'Resonator No. 08','translation':[0,.768,0],
                    'scale':[.032]*3,'rotation':[-.5,-.5,-.5,.5]})
    lookup={}
    for part in ('lower','upper','head'):
        parent={'lower':None,'upper':('lower','tag_torso'),'head':('upper','tag_head')}[part]
        for link in frames[part][0]:
            if (part,link) in [('upper','tag_torso'),('head','tag_head')]: continue
            name=part+'.'+link
            node={'name':name}
            chunks=[c for c in model[part] if c[1]==link]
            if chunks:
                primitives=[]
                for _,_,v,tr in chunks:
                    attrs={'POSITION':acc(v[:,:3]),'NORMAL':acc(v[:,3:6]),'TEXCOORD_0':acc(v[:,6:])}
                    primitives.append({'attributes':attrs,'material':0,'indices':acc(tr.reshape(-1,1),True)})
                node['mesh']=append('meshes',{'name':name,'primitives':primitives})
            default={'lower':'LEGS_IDLE','upper':'TORSO_STAND2','head':'LEGS_IDLE'}[part]
            m=frames[part][clips[default].get(part,0)][link]
            node['translation']=m[:3,3].tolist()
            node['rotation']=quaternion(m[:3,:3]).tolist()
            idx=append('nodes',node)
            lookup[part,link]=idx
            nodes[lookup[parent] if parent else 0].setdefault('children',[]).append(idx)
    actions=[('Pulse','PULSE','PULSE'),('Sweep','SWEEP','SWEEP'),('Idle','LEGS_IDLE_STUDIO','TORSO_STAND2_STUDIO'),
             ('March','LEGS_WALK','TORSO_STAND'),('Run','LEGS_RUN','TORSO_STAND'),
             ('Signal','LEGS_IDLE','TORSO_GESTURE'),('Recoil','LEGS_IDLE','TORSO_ATTACK'),
             ('Crouch','LEGS_IDLECR','TORSO_STAND')]
    for n in range(1,4):
        actions.append((f'Fall {n}',f'BOTH_DEATH{n}',f'BOTH_DEATH{n}'))
    for title,lo,up in actions:
        anim={'name':title,'samplers':[],'channels':[]}
        duration=clips[up if title in ('Signal','Recoil') else lo]
        seconds=(duration['count']-(not duration['loop']))/duration['fps']
        for part,which in [('lower',lo),('upper',up)]:
            info=clips[which]
            keys=list(range(info[part],info[part]+info['count']))
            if info['loop']:keys.append(keys[0])
            times=acc(np.linspace(0,seconds,len(keys)).reshape(-1,1))
            for (owner,bone),idx in lookup.items():
                if owner!=part: continue
                mats=np.array([frames[part][k][bone] for k in keys])
                pos=mats[:,:3,3]
                rot=np.array([quaternion(m[:3,:3]) for m in mats])
                for j in range(1,len(rot)):
                    if rot[j]@rot[j-1]<0: rot[j]*=-1
                for channel,data in [('translation',pos),('rotation',rot)]:
                    anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':idx,'path':channel}})
                    anim['samplers'].append({'input':times,'output':acc(data),'interpolation':'LINEAR'})
        append('animations',anim)
    doc['buffers']=[{'byteLength':len(binary)}]
    data=json.dumps(doc,separators=(',',':')).encode()
    data+=b' '*((-len(data))%4)
    return (struct.pack('<4s4I',b'glTF',2,28+len(data)+len(binary),len(data),0x4E4F534A)
            +data+struct.pack('<I4s',len(binary),b'BIN\0')+binary)
