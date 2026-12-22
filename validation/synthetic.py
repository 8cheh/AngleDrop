"""Analytic rasterized spherical caps. Independent of the video comparison."""
from pathlib import Path
import sys,csv,math
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Y-L and other methods'))
from precision import measure,Unmeasurable,stabilize

def render(angle,seed,radius=130):
    y,x=np.ogrid[0:480,0:640]
    rng=np.random.default_rng(seed)
    cx=320+rng.uniform(-.5,.5)
    # Fractional placement of the stage within one pixel.
    base=354.5+rng.uniform(-.5,.5)
    cy=base+radius*np.cos(np.deg2rad(angle))
    a=222-191*np.clip(.5+radius-np.hypot(x-cx,y-cy),0,1)
    visible=np.clip(base-y+.5,0,1)
    g=cv2.GaussianBlur((a*visible+112*(1-visible)).astype(np.float32),(0,0),1.15)
    return np.clip(g+rng.normal(0,1.2,g.shape),0,255).astype('uint8'),base

if __name__=='__main__':
    cv2.setNumThreads(1)
    with open(sys.argv[1],'w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['真值_deg','随机种子','半径_px','真基线_px','自动基线_px','平均角_deg','误差_deg','备注'])
        for a in range(30,161,10):
            err=[]
            for n in range(20):
                g,b=render(a,2141+n,130)
                try:
                    r=measure(g)
                    err.append(r['avg']-a)
                    wr.writerow([a,2141+n,130,b,r['k']*320+r['b'],r['avg'],err[-1],r['warning']])
                except Unmeasurable as ex:
                    wr.writerow([a,2141+n,130,b,None,None,None,str(ex)])
            print(a,len(err),np.round([np.mean(np.abs(err)),np.max(np.abs(err))],4) if err else 'no fit')
