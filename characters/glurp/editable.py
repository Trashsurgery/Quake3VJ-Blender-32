"""Write one GLB with the same skin weights and poses as the MD3 files."""
import struct
import json
import numpy as np
from materials import pixels,finish_map
from motion import ROAM, NAME, design
from gaze import PIVOT,EYES

def quaternion(r):
    # Symmetric eigenvector method also works for 180-degree rotations.
    (a,b,c),(d,e,f),(g,h,i)=r
    k=np.array([[a-e-i,b+d,c+g,h-f],[b+d,e-a-i,f+h,c-g],
                [c+g,f+h,i-a-e,d-b],[h-f,c-g,d-b,a+e+i]])
    return np.linalg.eigh(k)[1][:,-1]

def orientation(m):
    scale=np.linalg.norm(m,axis=0)
    return quaternion(m/scale),scale

def glb(model,frames,clips,atlas):
    # The MD3 baker uses absolute matrices within each part. Express the
    # two swivel joints relative to the existing paired-eye control in
    # the GLB so edits to head.head continue to drive both globes.
    def relative_eyes(frame):
        local=frame.copy()
        parent_inverse=np.linalg.inv(frame['head'])
        for bone in EYES:local[bone]=parent_inverse@frame[bone]
        return local
    frames={**frames,'head':[relative_eyes(f) for f in frames['head']]}
    binary=bytearray()
    doc={'asset':{'version':'2.0','generator':NAME+' workshop'},'scene':0,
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
    for im in (*atlas,finish_map()):
        tex=append('images',{'mimeType':'image/png','bufferView':view(pixels(im,'PNG'))})
        append('textures',{'source':tex})
    doc['materials']=[{'name':NAME+' atlas',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicRoughnessTexture':{'index':2}},
        'alphaMode':'MASK','alphaCutoff':.5,
        'emissiveTexture':{'index':1},'emissiveFactor':[.77,.77,.77]}]
    doc['materials'].append({'name':'Vial glass','alphaMode':'BLEND',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicRoughnessTexture':{'index':2}}})
    nodes=doc['nodes']
    append('nodes',{'name':NAME.title(),'translation':[0,.768,0],
                    'scale':[.032]*3,'rotation':[-.5,-.5,-.5,.5]})

    lookup={}
    base={'lower':'LEGS_IDLE','upper':'TORSO_STAND2','head':None}
    for part,prefix in [('lower','locomotion'),('upper','body'),('head','head')]:
        parent={'lower':None,'upper':('lower','tag_torso'),'head':('upper','tag_head')}[part]
        root=lookup[parent] if parent else 0
        default=frames[part][clips[base[part]][part] if base[part] else 0]
        if part=='upper':
            # Leave one unkeyed control for posing or layering live aim.
            # The muzzle stays on the original torso branch.
            look=append('nodes',{'name':'Look pivot','translation':PIVOT.tolist(),'rotation':[0,0,0,1]})
            local=append('nodes',{'name':'Face rest','translation':(-PIVOT).tolist(),'rotation':[0,0,0,1]})
            nodes[root].setdefault('children',[]).append(look)
            nodes[look]['children']=[local]
        ids=[]
        for bone,m in default.items():
            rot,scale=orientation(m[:3,:3])
            idx=append('nodes',{'name':part+'.'+bone,'translation':m[:3,3].tolist(),
                                 'rotation':rot.tolist(),'scale':scale.tolist()})
            lookup[part,bone]=idx
            parent_node=local if part=='upper' and bone not in ('tag_weapon','upper_neck') else root
            if part=='head' and bone in EYES:parent_node=lookup['head','head']
            nodes[parent_node].setdefault('children',[]).append(idx)
            ids.append(idx)
        skin=append('skins',{'name':prefix,'skeleton':root,'joints':ids})
        prim=[]
        for name,v,t in model[part]:
            attrs={'POSITION':acc(v[:,:3]),'NORMAL':acc(v[:,3:6]),'TEXCOORD_0':acc(v[:,6:8]),
                   'JOINTS_0':acc(v[:,8:12],True),'WEIGHTS_0':acc(v[:,12:])}
            prim.append({'attributes':attrs,'material':int(name.startswith('lowerglass')),
                         'indices':acc(t.reshape(-1,1),True)})
        mesh=append('meshes',{'name':prefix,'primitives':prim})
        node=append('nodes',{'name':part+'.mesh','mesh':mesh,'skin':skin})
        doc['scenes'][0]['nodes'].append(node)
    actions=[('Performance',None,None)]+[((design.TITLE if s=='SIGNATURE' else s.title()),s,s) for s in dict.fromkeys(ROAM)]
    actions.extend([('Charge','LEGS_RUN','TORSO_STAND2'),('Brace','LEGS_IDLE','TORSO_STAND2'),
                    ('Walk','LEGS_WALK','TORSO_STAND'),('Back','LEGS_BACK','TORSO_STAND'),
                    ('Fire','LEGS_IDLE','TORSO_ATTACK'),('Low','LEGS_WALKCR','TORSO_STAND')])
    for j in range(1,4):actions.append((f'Fall {j}',f'BOTH_DEATH{j}',f'BOTH_DEATH{j}'))
    actions.append(('Crawl forward','STRIDE','STRIDE'))
    actions.append(('Look around','LEGS_IDLE','LOOK'))
    for title,lo,up in actions:
        anim={'name':title,'samplers':[],'channels':[]}
        for part,which in [('lower',lo),('upper',up),('head',up)]:
            keys=[]
            clock=[]
            total=0.
            for name in (ROAM if title=='Performance' else (which,)*(3 if title=='Crawl forward' else 1)):
                info=clips[name]
                step=clips[name if title=='Performance' else up if title in ('Fire','Look around') else lo]
                seconds=(step['count']-int(not step['loop']))/step['fps']
                if part=='head':
                    ids=list(info.get('lids',[0]*info['count']))
                else:
                    ids=list(range(info[part],info[part]+info['count']))
                if info['loop']:ids.append(ids[0])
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
                rot,scale=map(np.array,zip(*(orientation(m[:3,:3]) for m in mats)))
                for j in range(1,len(rot)):
                    if rot[j]@rot[j-1]<0:rot[j]*=-1
                channels=[('translation',pos),('rotation',rot)]
                if not np.allclose(scale,1):channels.append(('scale',scale))
                for channel,data in channels:
                    anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':idx,'path':channel}})
                    anim['samplers'].append({'input':times,'output':acc(data),'interpolation':'LINEAR'})
        if title=='Crawl forward':
            # Game +X maps to +Z in the exported scene. Translate the common
            # skeleton, letting the rim slide across each fixed impact.
            base=np.asarray(nodes[0]['translation'])
            travel=3*.032*design.TRAVEL
            anim['channels'].append({'sampler':len(anim['samplers']),
                                     'target':{'node':0,'path':'translation'}})
            anim['samplers'].append({'input':acc([[0.],[total]]),
                'output':acc([base,base+[0,0,travel]]),'interpolation':'LINEAR'})
        append('animations',anim)
    doc['buffers']=[{'byteLength':len(binary)}]
    data=json.dumps(doc,separators=(',',':')).encode()
    data+=b' '*((-len(data))%4)
    return (struct.pack('<4s4I',b'glTF',2,28+len(data)+len(binary),len(data),0x4E4F534A)
            +data+struct.pack('<II',len(binary),0x004e4942)+binary)
