"""Eyebright's vascular globe, leaf venation and wet/dry cuticles."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from geometry import *

def byte(a):return Image.fromarray(np.clip(a,0,255).astype(np.uint8))
def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)
def add(a,k,col):
    return a+k[...,None]*np.array(col)

def vascular():
    # The pole is under the iris. Longitudinal vessels bifurcate, fading
    # before the limbus. Wrap crossing strokes to the far side of the tile.
    rng=np.random.default_rng(5139)
    y,x=np.mgrid[:256,:256]
    v=(y-11.264)/233.47
    u=(x-11.264)/233.47*2*pi
    tissue=3.5*np.cos(9*u+v*12)+2.1*np.sin(21*u-v*17)+2.3*np.cos(15*u+6*v)
    sclera=np.array([239,226,198])+(tissue+rng.normal(0,2,x.shape))[...,None]
    flush=.62*np.exp(-((v-.32)/.26)**2)+.51*np.exp(-((v-.785)/.044)**2)
    sclera=add(sclera,flush,[-18,-76,-56])
    sclera=add(sclera,np.sin(u+1.6),[-5,2,9])
    veins=Image.new('L',(768,768))
    pen=ImageDraw.Draw(veins)
    def branch(px,py,turn,count,strength,thickness,level):
        for i in range(count):
            turn=.83*turn+rng.normal(0,.49)
            a,b=px+turn,py+rng.uniform(1.6,4.55)
            alpha=strength*(1-.92*(i/count)**2)*min(1,max(0,(204-py)/17))
            for dx in (-233.47,0,233.47):
                pen.line((3*(px+dx),py*3,3*(a+dx),3*b),fill=int(alpha),width=max(1,round(thickness*(1-.72*i/count))))
            if level and i%6==3:
                branch(px,py,turn+rng.choice([-1,1])*1.46,int(rng.integers(4,10)),strength*.72,thickness*.6,level-1)
            px,py=a,b
    for j in range(27):
        branch(13+j*8.68+rng.normal(0,3),rng.uniform(27,79),rng.normal(),int(rng.integers(29,55)),rng.uniform(149,244),4,2)
    def mask(r):return np.asarray(veins.filter(ImageFilter.GaussianBlur(r)).resize((256,256)))/255.
    sclera=add(sclera,mask(7),[-13,-69,-63])
    sclera=add(sclera,mask(.55),[-49,-132,-107])
    return byte(sclera)

def blade(tile,base,field,grain):
    # Arc-length stations around the folded section are fixed. No geometry
    # floats over the blade and venation survives the compact LOD.
    y,x=np.mgrid[:256,:256]
    u=(x/255-.044)/.912
    h=(y/255-.044)/.912
    side=np.where(u<.5,1,-1)
    width=np.abs((u+.25)% .5-.25)*4
    face=np.cos(2*pi*u)
    variant=1 if tile==LANTERN else 0
    t=h+side*.027+.006*field
    body=base*(.68+.48*smooth(h*2)+.14*face)[...,None]
    body=add(body,field*4.13+grain*4.54,[1,.86,1.5])
    # Veins curve upward into the scallops of the margin.
    f=t*5.42-width*(.71+.33*width)+variant*.38
    dist=np.abs((f+.5)%1-.5)
    edge=smooth((h-.056)*13)*smooth((1.-h)*9)
    vein=(.43+.64*(1-width))*edge
    body=add(body,np.cos(2*pi*f+.28)*edge,[10,6,13])
    body=add(body,np.exp(-((dist-.09)/.064)**2)*vein,[-24,-16,-23])
    body=add(body,np.exp(-(dist/.036)**2)*vein,[124,87,124])
    lace=np.sin(2*pi*(f*2.89+width*4.54+.15*field))
    body=add(body,(lace**10)*width*vein,[32,25,43])
    body=add(body,np.exp(-(width/.058)**2),[95,64,88])
    margin=smooth((width-.77)*4.4)*(.61+.28*np.sin(6*pi*h+side)**2)
    blaze=(.29+.68*np.sin(2*pi*h+side*.32)**6)
    body=add(body,margin,[66,22,45])
    rim=smooth((width-.872)*9.3)*blaze
    body=add(body,rim,[128,77,57])
    glow=add(np.zeros_like(body),rim,[134,45,37])
    glow=add(glow,np.exp(-(dist/.052)**2)*vein,[24,9,28])
    return byte(body),byte(glow)

def organic(tile,base,field,brush,grain):
    y,x=np.mgrid[:256,:256]
    u=(x/255-.044)/.912
    v=(y/255-.044)/.912
    phi=2*pi*u
    rgb=base+(grain*2.8+field*4.2+brush*3.3)[...,None]
    if tile==BARK:
        ribs=9*phi+2.6*v+.41*field
        rgb=add(rgb,np.sin(ribs),[15,9,17])
        rgb=add(rgb,np.exp(-((np.cos(ribs)-1)/.097)**2),[-34,-14,-36])
        rgb=add(rgb,smooth((.46-v)*3),[-36,-26,-19])
        rgb=add(rgb,np.sin(36*v+np.cos(3*phi)+field*.74),[7,4,6])
    elif tile==SEED:
        rgb=add(rgb,np.sin(phi*8+.16*field),[19,13,8])
        rgb=add(rgb,np.sin(pi*v),[25,25,2])
    else:
        # A dark vascular bed and short, broken wet highlights where a
        # curved surface turns into the light. Root and distal edge differ.
        crease=phi*8-1.64*v+.63*np.sin(phi*3+v*4)+.24*field
        bands=np.cos(crease)
        rgb=add(rgb,bands,[14,7,7])
        rgb=add(rgb,np.maximum(0,bands)**12,[-32,-21,-12])
        rgb=add(rgb,np.cos(37*v+field+u*8),[5,2,4])
        if tile in (SCAR,GUM,PALATAL):
            rgb=add(rgb,smooth((.26-v)*3.8),[-38,-26,-13])
            rgb=add(rgb,smooth((v-.53)*2),[17,12,18])
            glaze=np.exp(-((np.sin(5*phi+v*4+.18*field))/.18)**2)
            rgb=add(rgb,glaze*smooth(.69*brush+.11)*smooth(1.5*field),[92,72,74])
    return byte(rgb)

def roughness():
    # glTF packs roughness in green and metallic in blue.
    atlas=Image.new('RGB',(384,384),(255,171,0))
    for i in range(36):
        rough=.68
        if i in (SCLERA,DEW,PUPIL,28,29,34,35):rough=.245
        if i in (SCAR,GUM,PALATAL,TONGUE,SEED,ROSE):rough=.352
        if i in (MEAT,BLOOD,DEEP,BUD):rough=.485
        if i in (*ENAMEL,TEETH):rough=.417
        if i in (ROOT,BARK):rough=.81
        x,y=i%6*64,i//6*64
        atlas.paste((255,round(255*rough),0),(x,y,x+64,y+64))
    return atlas
