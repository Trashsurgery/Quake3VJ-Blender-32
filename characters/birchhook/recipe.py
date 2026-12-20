import numpy as np
from PIL import Image
import motion, editable, materials, sculpt

from claw import finish

def generate():
    frames, clips, _ = motion.score()
    tex = materials.atlas('default')
    return editable.glb(sculpt.model(0), frames, clips, [finish(tex[0])]), []
