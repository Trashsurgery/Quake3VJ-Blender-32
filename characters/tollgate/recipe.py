from geometry import *
import motion, materials, editable
from motion import design
class Smooth(Geometry):
    def spin(self,c,rows,tile,R=I,n=16,cap=True):
        if self.bone=="upper_yoke" and not cap and tile==BRASS:
            # Curve the bead back to a common perimeter with the dark lining.
            rows=[(-17.11,8.94),(-17.055,9.04)]+rows[1:]
            n=64
        if self.bone=="upper_yoke" and not cap and tile==DARK:
            rows=[(-2.65,.19)]+rows
            n=64
        if self.bone=="head" and tile==IRIS:n=48
        if self.bone=="upper" and tile==BRASS and n==12:
            # The far chime on the low bank passes through the bough.
            # Raise the skirt and its separate collar together.
            if c[0]==-10:
                dz=3.30 if c[1]<-17 else 1.65 if c[1]<-14 or c[1]>17 else 0
                rows=[(z+dz if j<2 else z,r) for j,(z,r) in enumerate(rows)]
            n=22
        if self.bone=="upper" and tile==PAINT and n==14 and c[0]==-10:
            c=c+(3.30 if c[1]<-17 else 1.65 if c[1]<-14 or c[1]>17 else 0)*Z
        super().spin(c,rows,tile,R,n,cap)
    def trim(self,c,r,w,h,tile,R=I,n=20):
        # Close exposed underside of bezels. Maintain crisp chamfers and UV clearance.
        if r==9.23:r=9.42
        b=min(h*.16,w*.16,.063)
        rows=[(-h,r-b),(-h+b,r),(-b,r),(0,r-b),(0,r-w+b),(-b,r-w),(-h+b,r-w),(-h,r-w+b),(-h,r-b)]
        self.spin(c,rows,tile,R,64 if self.bone=='upper_yoke' else 48,False)
    def lump(self,c,size,tile,n=10,m=6,rough=.11,rot=I,phase=0):
        if tile==WHITE:n,m=36,22
        elif tile==GLOW:n,m=16,10
        elif tile in (ROT,WOOD):n,m=20,11
        elif tile==FUNGUS:n,m=17,9
        super().lump(c,size,tile,n,m,rough,rot,phase)
        if tile in (WHITE,GLOW,ROT,WOOD):
            # Share the polar shading field across each ring and its cap.
            v,ns,_,_=self.parts[self.bone][-3]
            for ix,sig in [(-2,-1),(-1,1)]:
                pts,norm,_,_=self.parts[self.bone][ix]
                ids=np.arange(n)[::-1] if sig<0 else np.arange(n)+len(v)-n-1
                ns[ids]=unit(ns[ids]*.55+.45*sig*Z)
                ns[ids.min()+n]=ns[ids.min()]
                norm[:-1]=ns[ids]
    def tube(self,rows,tile,n=9,steps=2,rough=0,**kw):
        # Preserve path stations and phase of the bark grain around every root.
        if tile in (BARK,WOOD):n=round(n*1.65)
        super().tube(rows,tile,n,steps,rough,**kw)

def generate():
    motion.Geometry = Smooth
    motion.EXTRA = [(k,120,60,True) for k in dict.fromkeys(motion.ROAM)]
    parts = motion.model(0)
    frames, clips, _ = motion.score()
    return editable.glb(parts,frames,clips,materials.atlas('default')), []
