"""Write one GLB with the same skin weights and poses as the MD3 files."""
import struct
import json
import numpy as np
from materials import pixels,surface_map
from motion import ROAM

def quaternion(r):
    # Symmetric eigenvector method also works for 180-degree rotations.
    (a,b,c),(d,e,f),(g,h,i)=r
    k=np.array([[a-e-i,b+d,c+g,h-f],[b+d,e-a-i,f+h,c-g],
                [c+g,f+h,i-a-e,d-b],[h-f,c-g,d-b,a+e+i]])
    return np.linalg.eigh(k)[1][:,-1]

def glb(model,frames,clips,atlas):
    binary=bytearray()
    doc={'asset':{'version':'2.0','generator':'Barrage workshop'},'scene':0,
         'scenes':[{'nodes':[0]}],'nodes':[],'meshes':[],'animations':[],
         'bufferViews':[],'accessors':[],'textures':[],'images':[],'skins':[]}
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
    for im in (*atlas,surface_map(atlas[0])):
        tex=append('images',{'mimeType':'image/png','bufferView':view(pixels(im,'PNG'))})
        append('textures',{'source':tex})
    doc['materials']=[{'name':'Barrage · tissue, cast iron and blued steel',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicRoughnessTexture':{'index':2},'metallicFactor':1.,'roughnessFactor':1.},
        'emissiveTexture':{'index':1},'emissiveFactor':[.77,.77,.77]}]
    nodes=doc['nodes']
    append('nodes',{'name':'Barrage','translation':[0,.768,0],
                    'scale':[.032]*3,'rotation':[-.5,-.5,-.5,.5]})

    lookup={}
    base={'lower':'LEGS_IDLE','upper':'TORSO_STAND2','head':None}
    for part,prefix in [('lower','foot'),('upper','yoke'),('head','rasp')]:
        parent={'lower':None,'upper':('lower','tag_torso'),'head':('upper','tag_head')}[part]
        root=lookup[parent] if parent else 0
        default=frames[part][clips[base[part]][part] if base[part] else 0]
        ids=[]
        for bone,m in default.items():
            scale=np.linalg.norm(m[:3,:3],axis=0)
            idx=append('nodes',{'name':part+'.'+bone,'translation':m[:3,3].tolist(),
                                 'rotation':quaternion(m[:3,:3]/scale).tolist(),
                                 'scale':scale.tolist()})
            lookup[part,bone]=idx
            nodes[root].setdefault('children',[]).append(idx)
            ids.append(idx)
        skin=append('skins',{'name':prefix,'skeleton':root,'joints':ids})
        prim=[]
        for name,v,t in model[part]:
            attrs={'POSITION':acc(v[:,:3]),'NORMAL':acc(v[:,3:6]),'TEXCOORD_0':acc(v[:,6:8]),
                   'JOINTS_0':acc(v[:,8:12],True),'WEIGHTS_0':acc(v[:,12:])}
            prim.append({'attributes':attrs,'material':0,'indices':acc(t.reshape(-1,1),True)})
        mesh=append('meshes',{'name':prefix,'primitives':prim})
        node=append('nodes',{'name':part+'.mesh','mesh':mesh,'skin':skin})
        doc['scenes'][0]['nodes'].append(node)
    actions=[('Cold Start',None,None)]+[(s.title(),s,s) for s in dict.fromkeys(ROAM)]
    actions.extend([('Ripple','LEGS_RUN','TORSO_STAND2'),('Breathe','LEGS_IDLE','TORSO_STAND2'),
                    ('Walk','LEGS_WALK','TORSO_STAND'),('Back','LEGS_BACK','TORSO_STAND'),
                    ('Rattle','LEGS_IDLE','TORSO_ATTACK'),('Low','LEGS_WALKCR','TORSO_STAND')])
    for j in range(1,4):actions.append((f'Fall {j}',f'BOTH_DEATH{j}',f'BOTH_DEATH{j}'))
    actions.extend([('Scuttle','LEGS_TURN','TORSO_STAND'),('Swim','LEGS_SWIM','TORSO_STAND2'),
                    ('Hunker','LEGS_IDLECR','TORSO_STAND'),('Jump','LEGS_JUMP','TORSO_STAND'),
                    ('Land','LEGS_LAND','TORSO_STAND'),('Display','LEGS_IDLE','TORSO_GESTURE'),
                    ('Salvo','LEGS_IDLE','TORSO_ATTACK2'),('Lower','LEGS_IDLE','TORSO_DROP'),
                    ('Raise','LEGS_IDLE','TORSO_RAISE')])
    for title,lo,up in actions:
        clock_source=up if title in ('Rattle','Salvo','Display','Lower','Raise') else lo
        held='lower' if clock_source!=lo else 'upper' if title in ('Jump','Land') else None
        anim={'name':title,'samplers':[],'channels':[]}
        if lo:anim['extras']={'lower':lo,'upper':up,'held':held}
        for part,which in [('lower',lo),('upper',up)]:
            keys=[]
            clock=[]
            total=0.
            for name in (ROAM if title=='Cold Start' else (which,)):
                info=clips[name]
                step=clips[name if title=='Cold Start' else clock_source]
                seconds=(step['count']-int(not step['loop']))/step['fps']
                ids=list(range(info[part],info[part]+info['count']))
                if info['loop']:ids.append(ids[0])
                if held==part:ids=[ids[0],ids[0]]
                knots=np.linspace(total,total+seconds,len(ids)).tolist()
                if keys:keys.pop();clock.pop()
                keys.extend(ids)
                clock.extend(knots)
                total+=seconds
            times=acc(np.array(clock).reshape(-1,1))
            for (owner,bone),idx in lookup.items():
                if owner!=part:continue
                mats=np.array([frames[part][k][bone] for k in keys])
                pos=mats[:,:3,3]
                scale=np.linalg.norm(mats[:,:3,:3],axis=1)
                rot=np.array([quaternion(m[:3,:3]/s) for m,s in zip(mats,scale)])
                for j in range(1,len(rot)):
                    if rot[j]@rot[j-1]<0:rot[j]*=-1
                channels=[('translation',pos),('rotation',rot)]
                if 'case' in bone:channels.append(('scale',scale))
                for channel,data in channels:
                    anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':idx,'path':channel}})
                    anim['samplers'].append({'input':times,'output':acc(data),'interpolation':'LINEAR'})
        append('animations',anim)
    doc['buffers']=[{'byteLength':len(binary)}]
    data=json.dumps(doc,separators=(',',':')).encode()
    data+=b' '*((-len(data))%4)
    return (struct.pack('<4s4I',b'glTF',2,28+len(data)+len(binary),len(data),0x4E4F534A)
            +data+struct.pack('<II',len(binary),0x004e4942)+binary)
