import numpy as np
from PIL import Image
import motion, editable, materials, sculpt
import insignia

def generate():
    tex = list(materials.atlas("default"))
    donor = insignia.atlas("default")[0]
    def bounds(img,i):
        x,y=i%6,i//6
        return tuple(round(k*img.width/6) for k in (x,y,x+1,y+1))
    for orig,tile in [(21,19),(4,25),(22,22)]:
        box=bounds(tex[0],tile)
        part=donor.crop(bounds(donor,orig)).resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS)
        tex[0].paste(part,box)
    frames, clips, _ = motion.score()
    return editable.glb(sculpt.model(0),frames,clips,tex), []
