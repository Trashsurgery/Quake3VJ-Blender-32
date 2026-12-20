"""Export the articulated limbs, fixed gaze, lids and complete locomotion loop in a self-contained glTF 2.0 binary."""
import struct
import json
import numpy as np
from materials import pixels
from face import SIDES,eye_pivot
from rig import MANTLE_BONES
from motion import binding,JOINTS,PARENTS,transform,ROAM

def quaternion(r):
    # Symmetric eigenvector method also works for 180-degree rotations.
    (a,b,c),(d,e,f),(g,h,i)=r
    k=np.array([[a-e-i,b+d,c+g,h-f],[b+d,e-a-i,f+h,c-g],
                [c+g,f+h,i-a-e,d-b],[h-f,c-g,d-b,a+e+i]])
    return np.linalg.eigh(k)[1][:,-1]

def glb(model,frames,clips,atlas):
    binary=bytearray()
    doc={'asset':{'version':'2.0','generator':'Flyback workshop'},'scene':0,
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
    doc['materials']=[{'name':'Flyback · iris, skin and toe pads',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':.05,'roughnessFactor':.38},
        'emissiveTexture':{'index':1},'emissiveFactor':[.77,.77,.77]}]
    nodes=doc['nodes']
    append('nodes',{'name':'Flyback','translation':[0,.768,0],
                    'scale':[.032]*3,'rotation':[-.5,-.5,-.5,.5]})
    parents={**PARENTS,'tag_torso':'back'}
    # Local lid vertices rotate about the eye center. An orbit expressed
    # as a varying translation would cut through the globe between keys.
    pivot={k+side:eye_pivot(s) for s,side in SIDES for k in ('lid','veil')}
    def local(part,key,frame):
        if part=='head' and key in pivot:
            return frame[key]@transform(pivot[key])
        if part=='lower' and key in parents:
            return np.linalg.inv(frame[parents[key]])@frame[key]
        return frame[key]
    lookup={}
    def primitive(v,tr,origin=0.):
        attrs={'POSITION':acc(v[:,:3]-origin),'NORMAL':acc(v[:,3:6]),'TEXCOORD_0':acc(v[:,6:8])}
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
                primitives=[primitive(v,t,pivot.get(link,0.)) for _,_,v,t in chunks]
                node['mesh']=append('meshes',{'name':name,'primitives':primitives})
            default={'lower':'LEGS_IDLE','upper':'TORSO_STAND2','head':'LEGS_IDLE'}[part]
            m=local(part,link,frames[part][clips[default].get(part,0)])
            node['translation']=m[:3,3].tolist()
            node['rotation']=quaternion(m[:3,:3]).tolist()
            idx=append('nodes',node)
            lookup[part,link]=idx
            nodes[lookup[parent] if parent else 0].setdefault('children',[]).append(idx)
    names=JOINTS+MANTLE_BONES
    ibms=np.stack([np.eye(4) for k in names]).astype('<f4')
    ibm=append('accessors',{'bufferView':view(ibms.tobytes()),'componentType':5126,
                            'count':len(names),'type':'MAT4'})
    doc['skins']=[{'name':'Body, throat and limbs','skeleton':lookup['lower','back'],
                   'joints':[lookup['upper' if k in MANTLE_BONES[1:] else 'lower',k] for k in names],'inverseBindMatrices':ibm}]
    skinned=model['lower']+[chunk for chunk in model['upper'] if chunk[1]=='mantle']
    for region in dict.fromkeys(chunk[1] for chunk in skinned):
        primitives=[]
        for _,key,v,tr in skinned:
            if key!=region:continue
            bone,w=binding(key,v)
            js=np.zeros((len(v),4),dtype=np.uint16)
            weights=np.zeros((len(v),4))
            order=np.argsort(-w,axis=1)[:,:4]
            rows=np.arange(len(v))[:,None]
            js[:,:order.shape[1]]=np.array([names.index(n) for n in bone])[order]
            weights[:,:order.shape[1]]=w[rows,order]
            js[weights==0]=0
            prim=primitive(v,tr)
            prim['attributes'].update(JOINTS_0=acc(js,True),WEIGHTS_0=acc(weights))
            primitives.append(prim)
        mesh=append('meshes',{'name':region,'primitives':primitives})
        part='upper' if region=='mantle' else 'lower'
        idx=append('nodes',{'name':part+'.'+region,'mesh':mesh,'skin':0})
        doc['scenes'][0]['nodes'].append(idx)
    actions=[('Crawl','CRAWL','CRAWL'),('Scan','SCAN','SCAN'),('Call','CALL','CALL'),('Hop','HOP','HOP'),
             ('Pace','LEGS_IDLE','TORSO_STAND2'),('Walk','LEGS_WALK','TORSO_STAND'),
             ('Turn','LEGS_TURN','TORSO_STAND2'),('Reverse','LEGS_BACK','TORSO_STAND'),
             ('Scurry','LEGS_RUN','TORSO_STAND'),('Swim','LEGS_SWIM','TORSO_STAND'),
             ('Lunge','LEGS_IDLE','TORSO_ATTACK'),('Low crawl','LEGS_WALKCR','TORSO_STAND')]
    for n in range(1,4):
        actions.append((f'Fall {n}',f'BOTH_DEATH{n}',f'BOTH_DEATH{n}'))
    for title,lo,up in [('Roam',None,None)]+actions:
        anim={'name':title,'samplers':[],'channels':[]}
        for part,which in [('lower',lo),('upper',up),('head',up)]:
            keys=[]
            clock=[]
            total=0.
            for name in (ROAM if title=='Roam' else (which,)):
                info=clips[name]
                step=clips[name if title=='Roam' else up if title=='Lunge' else lo]
                seconds=(step['count']-int(not step['loop']))/step['fps']
                ids=list(info['lids']) if part=='head' else list(range(info[part],info[part]+info['count']))
                if info['loop']:ids.append(ids[0])
                knots=np.linspace(total,total+seconds,len(ids)).tolist()
                if keys:
                    keys.pop()
                    clock.pop()
                keys.extend(ids)
                clock.extend(knots)
                total+=seconds
            times=acc(np.array(clock).reshape(-1,1))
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
