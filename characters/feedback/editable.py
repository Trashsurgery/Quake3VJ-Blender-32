"""Export the weighted crawl rig and keyframed CRT in a self-contained glTF 2.0 binary."""
import struct
import json
import numpy as np
from materials import pixels
from motion import binding,SPINE,CENTRES,transform

def quaternion(r):
    # Symmetric eigenvector method also works for 180-degree rotations.
    (a,b,c),(d,e,f),(g,h,i)=r
    k=np.array([[a-e-i,b+d,c+g,h-f],[b+d,e-a-i,f+h,c-g],
                [c+g,f+h,i-a-e,d-b],[h-f,c-g,d-b,a+e+i]])
    return np.linalg.eigh(k)[1][:,-1]

def glb(model,frames,clips,atlas):
    binary=bytearray()
    doc={'asset':{'version':'2.0','generator':'Feedback workshop'},'scene':0,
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
    doc['materials']=[{'name':'Skin, enamel and phosphor',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':.05,'roughnessFactor':.43},
        'emissiveTexture':{'index':1},'emissiveFactor':[.77,.77,.77]}]
    nodes=doc['nodes']
    append('nodes',{'name':'Feedback','translation':[0,.768,0],
                    'scale':[.032]*3,'rotation':[-.5,-.5,-.5,.5]})
    # The lower-body mesh deforms across joints. Place pivots inside the
    # tissue and store inverse binds in glTF column-major order.
    parents={}
    pivot={}
    for j,name in enumerate(SPINE):
        pivot[name]=np.array([-CENTRES[j],0,-11-min(11,j*2)])
        if j:parents[name]=SPINE[j-1]
    for s,side in [(-1,'right'),(1,'left')]:
        prev='belly'
        for k,origin in [('hook',(2,s*21,-7)),('palm',(18,s*22,-22)),('tine',(31,s*21,-22))]:
            name=k+side
            pivot[name]=np.array(origin)
            parents[name]=prev
            prev=name
        pivot['pincer'+side]=np.array([21.81,27.34*s,-17.06])
        parents['pincer'+side]='palm'+side
    # Encode rotating rigid meshes about their actual mechanism. A distant
    # glTF origin bends the needle away from its dial between integer samples.
    from transmitter import METER_PIN,HORN_ROOT,ORIGIN
    from geometry import X,Y,rx
    offsets={'needle':METER_PIN,'mandible':np.array([15.,0.,5.48]),
             'horn':HORN_ROOT,'diaphragm':ORIGIN+14.22*X}
    for j,sector in enumerate(('east','top','west','bottom')):
        offsets['bite'+sector]=ORIGIN+14.22*X+3.17*(rx(j*90+11.9)@Y)
    def local(part,key,frame):
        mat=frame[key]
        if part=='upper' and key in offsets:return mat@transform(offsets[key])
        if part!='lower' or key not in pivot: return mat
        m=mat@transform(pivot[key])
        if key in parents:
            parent=parents[key]
            m=np.linalg.inv(frame[parent]@transform(pivot[parent]))@m
        return m
    lookup={}
    def primitive(v,tr):
        attrs={'POSITION':acc(v[:,:3]),'NORMAL':acc(v[:,3:6]),'TEXCOORD_0':acc(v[:,6:])}
        return {'attributes':attrs,'material':0,'indices':acc(tr.reshape(-1,1),True)}
    for part in ('lower','upper','head'):
        for link in frames[part][0]:
            if (part,link) in [('upper','tag_torso'),('head','tag_head')]: continue
            parent={'lower':None,'upper':('lower','tag_torso'),'head':('upper','tag_head')}[part]
            if part=='lower' and link in parents:parent=('lower',parents[link])
            name=part+'.'+link
            node={'name':name}
            chunks=[c for c in model[part] if c[1]==link]
            if chunks and part!='lower':
                primitives=[]
                for _,_,v,t in chunks:
                    if link in offsets:
                        v=v.copy()
                        v[:,:3]-=offsets[link]
                    primitives.append(primitive(v,t))
                node['mesh']=append('meshes',{'name':name,'primitives':primitives})
            default={'lower':'LEGS_IDLE','upper':'TORSO_STAND2','head':'LEGS_IDLE'}[part]
            m=local(part,link,frames[part][clips[default].get(part,0)])
            node['translation']=m[:3,3].tolist()
            node['rotation']=quaternion(m[:3,:3]).tolist()
            idx=append('nodes',node)
            lookup[part,link]=idx
            nodes[lookup[parent] if parent else 0].setdefault('children',[]).append(idx)
    names=list(pivot)
    ibms=np.stack([transform(-pivot[k]).T for k in names]).astype('<f4')
    ibm=append('accessors',{'bufferView':view(ibms.tobytes()),'componentType':5126,
                            'count':len(names),'type':'MAT4'})
    doc['skins']=[{'name':'Crawl','skeleton':lookup['lower','belly'],
                   'joints':[lookup['lower',k] for k in names],'inverseBindMatrices':ibm}]
    for region in dict.fromkeys(chunk[1] for chunk in model['lower']):
        primitives=[]
        for _,key,v,tr in model['lower']:
            if key!=region:continue
            bone,w=binding(key,v)
            js=np.zeros((len(v),4),dtype=np.uint16)
            weights=np.zeros((len(v),4))
            order=np.argsort(-w,axis=1)[:,:2]
            rows=np.arange(len(v))[:,None]
            js[:,:order.shape[1]]=np.array([names.index(n) for n in bone])[order]
            weights[:,:order.shape[1]]=w[rows,order]
            js[weights==0]=0
            prim=primitive(v,tr)
            prim['attributes'].update(JOINTS_0=acc(js,True),WEIGHTS_0=acc(weights))
            primitives.append(prim)
        mesh=append('meshes',{'name':region,'primitives':primitives})
        idx=append('nodes',{'name':'lower.'+region,'mesh':mesh,'skin':0})
        doc['scenes'][0]['nodes'].append(idx)
    actions=[('Haul','HAUL','HAUL'),('Howl','HOWL','HOWL'),('Idle','LEGS_IDLE','TORSO_STAND2'),
             ('Crawl','LEGS_WALK','TORSO_STAND'),('Surge','LEGS_RUN','TORSO_STAND'),
             ('Hunger','LEGS_IDLE','TORSO_GESTURE'),('Recoil','LEGS_IDLE','TORSO_ATTACK'),
             ('Crouch','LEGS_IDLECR','TORSO_STAND')]
    for n in range(1,4):
        actions.append((f'Fall {n}',f'BOTH_DEATH{n}',f'BOTH_DEATH{n}'))
    for title,lo,up in actions:
        anim={'name':title,'samplers':[],'channels':[]}
        duration=clips[up if title in ('Hunger','Recoil') else lo]
        seconds=(duration['count']-(not duration['loop']))/duration['fps']
        for part,which in [('lower',lo),('upper',up)]:
            info=clips[which]
            keys=list(range(info[part],info[part]+info['count']))
            if info['loop']:keys.append(keys[0])
            times=acc(np.linspace(0,seconds,len(keys)).reshape(-1,1))
            for (owner,bone),idx in lookup.items():
                if owner!=part: continue
                mats=np.array([local(part,bone,frames[part][k]) for k in keys])
                pos=mats[:,:3,3]
                rot=np.array([quaternion(m[:3,:3]) for m in mats])
                for j in range(1,len(rot)):
                    if rot[j]@rot[j-1]<0: rot[j]*=-1
                for channel,data in [('translation',pos),('rotation',rot)]:
                    anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':idx,'path':channel}})
                    anim['samplers'].append({'input':times,'output':acc(data),'interpolation':'LINEAR'})
        append('animations',anim)
    from crt import add_glb
    add_glb(doc,model,frames,lookup,acc,view,append)
    doc['buffers']=[{'byteLength':len(binary)}]
    data=json.dumps(doc,separators=(',',':')).encode()
    data+=b' '*((-len(data))%4)
    return (struct.pack('<4s4I',b'glTF',2,28+len(data)+len(binary),len(data),0x4E4F534A)
            +data+struct.pack('<I4s',len(binary),b'BIN\0')+binary)
