"""Clocked phosphor screens on packed Quake III and core glTF 2.0 players."""
from pathlib import Path
from io import BytesIO
from functools import lru_cache
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from materials import ROOT,pixels

COUNT=16
RATE=8
SIZE=(512,256)
BOXES=[[0.75,0,1,0.25],[0,0,0.25,0.25]]
PART='head'
TEXT='FEED ME'
PANEL='CRT phase '
LINES=[16,16]
def key(i):return ROOT+f'crt{i:02d}.tga'

def displays(phase):
    from materials import glass,scope
    def lit(pair):
        a,b=pair
        return Image.fromarray(np.clip(np.asarray(a)*.84+np.asarray(b)*.91,0,255).astype('uint8'))
    return [lit(glass(phase)),lit(scope(phase))]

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
