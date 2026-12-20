"""Write one GLB with the same skin weights and poses as the MD3 files."""
import struct
import json
import numpy as np
from materials import pixels
from motion import ROAM

def quaternion(r):
    # Symmetric eigenvector method also works for 180-degree rotations.
    (a,b,c),(d,e,f),(g,h,i)=r
    k=np.array([[a-e-i,b+d,c+g,h-f],[b+d,e-a-i,f+h,c-g],
                [c+g,f+h,i-a-e,d-b],[h-f,c-g,d-b,a+e+i]])
    return np.linalg.eigh(k)[1][:,-1]

def glb(model,frames,clips,atlas):
    binary=bytearray()
    doc={'asset':{'version':'2.0','generator':'Shellshock workshop'},'scene':0,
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
    # Several actions use the same transformations at different speeds.
    # Share byte-identical tracks without shortening any clip.
    tracks={}
    def keydata(array):
        data=np.asarray(array,dtype='<f4')
        key=(data.shape,data.tobytes())
        if key not in tracks:tracks[key]=acc(data)
        return tracks[key]
    def acc(array,index=False):
        a=np.ascontiguousarray(array,dtype='<u2' if index else '<f4')
        return append('accessors',{'bufferView':view(a.tobytes()),'componentType':5123 if index else 5126,
               'count':len(a),'type':{1:'SCALAR',2:'VEC2',3:'VEC3',4:'VEC4'}[a.shape[1]],
               'min':a.min(axis=0).tolist(),'max':a.max(axis=0).tolist()})
    for im in atlas:
        tex=append('images',{'mimeType':'image/png','bufferView':view(pixels(im,'PNG'))})
        append('textures',{'source':tex})
    doc['materials']=[{'name':'Shellshock · exposed tissues and uniform',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':.05,'roughnessFactor':.57},
        'emissiveTexture':{'index':1},'emissiveFactor':[.77,.77,.77]}]
    from geometry import STEEL,GUN,BRASS,GOLD,GLASS,ROSE,MARK,LEATHER,BLACK
    from PIL import Image
    mr=Image.new('RGB',(192,192),(255,180,10))
    for tile,r,m in [(STEEL,104,178),(GUN,141,124),(BRASS,114,151),(GOLD,78,186),
                     (GLASS,72,17),(ROSE,67,13),(MARK,134,94),(LEATHER,158,4),(BLACK,128,9)]:
        i,j=tile%6*32,tile//6*32
        mr.paste((255,r,m),(i,j,i+32,j+32))
    img=append('images',{'mimeType':'image/png','bufferView':view(pixels(mr,'PNG'))})
    doc['materials'][0]['pbrMetallicRoughness'].update(metallicFactor=1,roughnessFactor=1,
        metallicRoughnessTexture={'index':append('textures',{'source':img})})
    nodes=doc['nodes']
    append('nodes',{'name':'Shellshock','translation':[0,.768,0],
                    'scale':[.032]*3,'rotation':[-.5,-.5,-.5,.5]})

    lookup={}
    base={'lower':'LEGS_IDLE','upper':'TORSO_STAND2','head':None}
    for part,prefix in [('lower','haunches'),('upper','gut'),('head','skull')]:
        parent={'lower':None,'upper':('lower','tag_torso'),'head':('upper','tag_head')}[part]
        root=lookup[parent] if parent else 0
        default=frames[part][clips[base[part]][part] if base[part] else 0]
        ids=[]
        for bone,m in default.items():
            idx=append('nodes',{'name':part+'.'+bone,'translation':m[:3,3].tolist(),
                                 'rotation':quaternion(m[:3,:3]).tolist()})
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
    actions=[('Broadside',None,None)]+[(s.title(),s,s) for s in dict.fromkeys(ROAM)]
    actions.extend([('Scuttle','LEGS_RUN','TORSO_STAND2'),('Brace','LEGS_IDLE','TORSO_STAND2'),
                    ('Walk','LEGS_WALK','TORSO_STAND'),('Back','LEGS_BACK','TORSO_STAND'),
                    ('Strike','LEGS_IDLE','TORSO_ATTACK'),('Low','LEGS_WALKCR','TORSO_STAND')])
    for j in range(1,4):actions.append((f'Fall {j}',f'BOTH_DEATH{j}',f'BOTH_DEATH{j}'))
    for title,lo,up in actions:
        anim={'name':title,'samplers':[],'channels':[]}
        for part,which in [('lower',lo),('upper',up)]:
            keys=[]
            clock=[]
            total=0.
            for name in (ROAM if title=='Broadside' else (which,)):
                info=clips[name]
                step=clips[name if title=='Broadside' else up if title=='Strike' else lo]
                seconds=(step['count']-int(not step['loop']))/step['fps']
                ids=list(range(info[part],info[part]+info['count']))
                if info['loop']:ids.append(ids[0])
                knots=np.linspace(total,total+seconds,len(ids)).tolist()
                if keys:keys.pop();clock.pop()
                keys.extend(ids)
                clock.extend(knots)
                total+=seconds
            times=keydata(np.array(clock).reshape(-1,1))
            for (owner,bone),idx in lookup.items():
                if owner!=part:continue
                mats=np.array([frames[part][k][bone] for k in keys])
                pos=mats[:,:3,3]
                rot=np.array([quaternion(m[:3,:3]) for m in mats])
                for j in range(1,len(rot)):
                    if rot[j]@rot[j-1]<0:rot[j]*=-1
                for channel,data in [('translation',pos),('rotation',rot)]:
                    anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':idx,'path':channel}})
                    anim['samplers'].append({'input':times,'output':keydata(data),'interpolation':'LINEAR'})
        append('animations',anim)
    doc['buffers']=[{'byteLength':len(binary)}]
    data=json.dumps(doc,separators=(',',':')).encode()
    data+=b' '*((-len(data))%4)
    return (struct.pack('<4s4I',b'glTF',2,28+len(data)+len(binary),len(data),0x4E4F534A)
            +data+struct.pack('<II',len(binary),0x004e4942)+binary)
