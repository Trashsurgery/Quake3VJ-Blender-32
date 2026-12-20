"""Clocked phosphor screens on packed Quake III and core glTF 2.0 players."""
from pathlib import Path
from io import BytesIO
from functools import lru_cache
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from materials import ROOT,pixels

COUNT=16
RATE=16
SIZE=(256,256)
BOXES=[[0.5,0.5,0.75,0.75]]
PART='upper'
TEXT=''
PANEL='CRT phase '
LINES=[16]
def key(i):return ROOT+f'crt{i:02d}.tga'

def displays(phase):
    # A continuously drifting ECG with a P wave, QRS complex, and T wave.
    # A second copy carries the trace across the edge without a reset.
    y,x=np.mgrid[:256,:256]
    u=((x-16)/224+phase/16)%1
    def peak(c,w):return np.exp(-((u-c)/w)**2)
    trace=136-13*peak(.186,.045)+16*peak(.351,.022)-82*peak(.404,.032)
    trace+=64*peak(.456,.03)-35*peak(.51,.032)-18*peak(.70,.068)
    grid=((x-16)%21<2)|((y-14)%23<2)
    delta=np.abs(y-trace)/np.sqrt(1+.42*np.gradient(trace,axis=1)**2)
    field=grid*.20+.085*np.cos(y*np.pi*.5)+.06*np.cos(x*.89+y*2.13)
    pulse=(np.exp(-(delta/4.6)**2)+.29*np.exp(-delta/14.))*(.86+.14*np.sin(phase*np.pi/4))
    field+=grid*.116
    # Soft reflection inside the bevel and a dark undercut. This is all
    # stationary with the cracks and graticule as the ECG travels past.
    glass=np.exp(-((x-56)/62)**2-((y-39-.21*x)/12)**2)
    edge=np.clip((np.minimum.reduce([x,y,255-x,255-y])-2)*.045,.23,1.)
    rgb=([4,33,25]+field[...,None]*[13,89,66]+pulse[...,None]*[166,282,196]
         +glass[...,None]*[42,77,59])*edge[...,None]
    panel=Image.fromarray(np.clip(rgb,0,255).astype('uint8'))
    d=ImageDraw.Draw(panel)
    for j in range(10,248,17):d.line([j,30,j,39],(113,193,136),3)
    for path in [[(11,26),(57,62),(68,91),(96,117)],[(56,62),(92,73),(139,57)],[(243,215),(196,188),(184,161),(126,155)],[(196,188),(192,229),(175,249)]]:
        d.line(path,(0,4,7),6)
        d.line([(u+3,v-3) for u,v in path],(92,169,137),3)
    return [panel]

def area(box,size):
    return tuple(round(v*size[j%2]) for j,v in enumerate(box))

def scanlines(display,rows):
    """Stationary horizontal beam gaps. Apply after filtering to keep the
    dark returns legible even on the smallest atlas islands."""
    y=(np.arange(display.height)+.5)[:,None]
    v=y*rows/display.height
    distance=(v+.5)%1-.5
    beam=1.13-1.07*np.exp(-(distance/.179)**2)
    pixels=np.asarray(display).astype(float)
    pixels[...,:3]*=beam[...,None]
    return Image.fromarray(np.clip(pixels+.5,0,255).astype('uint8'))

def fallback(tex):
    # Shell-only readers still see a complete message with the beam pattern.
    for target in tex:
        for box,rows in zip(BOXES,LINES,strict=True):
            rect=area(box,target.size)
            target.paste(scanlines(target.crop(rect),rows),rect)
    return tex

@lru_cache(maxsize=1)
def signals():
    frames=[]
    for index in range(COUNT):
        frame=Image.new('RGBA',SIZE)
        for box,display,rows in zip(BOXES,displays(index),LINES,strict=True):
            a,b,c,d=area(box,SIZE)
            tile=display.resize((c-a,d-b),Image.Resampling.LANCZOS)
            tile=tile.filter(ImageFilter.UnsharpMask(radius=.75,percent=115,threshold=2))
            frame.paste(scanlines(tile,rows),(a,b))
        frames.append(frame)
    return frames

def selected(uv):
    u,v=uv.T
    return np.logical_or.reduce([(a<u)&(u<c)&(b<v)&(v<d) for a,b,c,d in BOXES])

def add_glb(doc,model,frames,lookup,acc,view,append):
    # Extract the actual curved glass from the source triangles. The body
    # and skinning stay intact. All scan states share one vertex/index buffer.
    faces=[]
    verts=[]
    hosts=set()
    offset=0
    for chunk in model[PART]:
        v,t=chunk[-2:]
        inside=selected(v[:,6:8])
        ids=t[inside[t].all(1)]
        if not len(ids):continue
        use,local=np.unique(ids.ravel(),return_inverse=True)
        if len(chunk)==4:
            hosts.add(chunk[1])
        else:
            assert np.allclose(v[use,12],1.)
            joints=list(frames[PART][0])
            hosts.update(joints[int(j)] for j in v[use,8])
        faces.append(local.reshape(-1,3)+offset)
        verts.append(v[use,:8])
        offset+=len(use)
    assert len(hosts)==1,hosts
    parent=lookup[PART,hosts.pop()]
    verts=np.concatenate(verts)
    attrs={'POSITION':acc(verts[:,:3]+.019*verts[:,3:6]),'NORMAL':acc(verts[:,3:6]),'TEXCOORD_0':acc(verts[:,6:8])}
    indices=acc(np.concatenate(faces).reshape(-1,1),True)
    nodes=[]
    sampler=doc.setdefault('samplers',[])
    sample=len(sampler)
    sampler.append({'magFilter':9729,'minFilter':9729,'wrapS':33071,'wrapT':33071})
    for i,frame in enumerate(signals()):
        label=PANEL+str(i)
        img=append('images',{'name':label,'mimeType':'image/png','bufferView':view(pixels(frame,'PNG'))})
        tex=append('textures',{'source':img,'sampler':sample})
        material=append('materials',{'name':label,'emissiveTexture':{'index':tex},
                   'emissiveFactor':[1,1,1],'pbrMetallicRoughness':{'baseColorFactor':[0,0,0,1],
                   'metallicFactor':0,'roughnessFactor':1}})
        mesh=append('meshes',{'name':label,'primitives':[{'attributes':attrs,'indices':indices,'material':material}]})
        child=append('nodes',{'name':label,'mesh':mesh,'scale':[float(i==13)]*3})
        doc['nodes'][parent].setdefault('children',[]).append(child)
        nodes.append(child)
    # STEP is native glTF. At each tick exactly one thin glass layer is visible.
    for anim in doc['animations']:
        duration=max(doc['accessors'][sm['input']]['max'][0] for sm in anim['samplers'])
        turns=max(1,round(duration*RATE/COUNT))
        steps=turns*COUNT
        clock=acc(np.linspace(0,duration,steps+1).reshape(-1,1))
        for i,node in enumerate(nodes):
            scale=np.repeat(((np.arange(steps+1)%COUNT)==i)[:,None],3,axis=1)
            anim['channels'].append({'sampler':len(anim['samplers']),'target':{'node':node,'path':'scale'}})
            anim['samplers'].append({'input':clock,'output':acc(scale.astype(float)),'interpolation':'STEP'})
