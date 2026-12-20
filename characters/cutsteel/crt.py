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
BOXES=[[2/3,0.8333333333333334,1,1]]
PART='upper'
TEXT=''
PANEL='CRT phase '
LINES=[13]
def key(i):return ROOT+f'crt{i:02d}.tga'

def displays(phase):
    # A continuously drifting ECG with a P wave, QRS complex, and T wave.
    # A second copy carries the trace across the edge without a reset.
    y,x=np.mgrid[:256,:512]
    u=((x-12)/488+phase/COUNT)%1
    def peak(c,w):return np.exp(-((u-c)/w)**2)
    trace=132-16*peak(.18,.043)+18*peak(.339,.022)-85*peak(.40,.034)
    trace+=64*peak(.462,.032)-26*peak(.527,.032)-19*peak(.72,.067)
    # Measure proximity to a sampled luminous path in screen space. Very
    # steep slopes otherwise produce detached bright dots on the upstroke.
    ds=np.full_like(x,9999.,dtype=float)
    for offset in range(-17,18):
        ds=np.minimum(ds,(y-np.roll(trace,offset,axis=1))**2+offset**2)
    grid=((x-16)%40<2)|((y-9)%39<2)
    pulse=(np.exp(-ds/30)+.39*np.exp(-ds/191)+.14*np.exp(-ds/840))
    edge=np.clip(1.24-.5*((x-256)/256)**4-.53*((y-128)/128)**4,0,1)
    rgb=[6,32,30]+grid[...,None]*[8,40,33]+pulse[...,None]*[119,217,156]
    rgb+=np.exp(-((x+.37*y-145)/35)**2-((y-37)/79)**2)[...,None]*[26,45,32]
    panel=Image.fromarray(np.clip(rgb*edge[...,None],0,255).astype('uint8'))
    d=ImageDraw.Draw(panel)
    for j in range(16,500,20):
        d.line([j,29,j,40 if j%80==16 else 34],(99,185,136),3)
    return [panel]

def area(box,size):
    return tuple(round(v*size[j%2]) for j,v in enumerate(box))

def scanlines(display,rows):
    """Stationary horizontal beam gaps. Apply after filtering to keep the
    dark returns legible even on the smallest atlas islands."""
    y=(np.arange(display.height)+.5)[:,None]
    v=y*rows/display.height
    distance=(v+.5)%1-.5
    beam=1.09-.95*np.exp(-(distance/.166)**2)
    pixels=np.asarray(display).astype(float)
    pixels[...,:3]*=beam[...,None]
    return Image.fromarray(np.clip(pixels+.5,0,255).astype('uint8'))

def fallback(tex):
    # Same optical fall-back as the active CRT at phase 13.
    for box,display,rows in zip(BOXES,displays(13),LINES,strict=True):
        for target,gain in zip(tex,(.91,.53)):
            a,b,c,d=area(box,target.size)
            panel=display.resize((c-a,d-b),Image.Resampling.LANCZOS)
            target.paste(scanlines(panel.point(lambda v:gain*v),rows),(a,b))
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
