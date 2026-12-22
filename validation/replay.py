r"""Replay videos with no access to reference labels. Example:
python validation/replay.py --videos X:\captures --out X:\result --workers 4
"""
from pathlib import Path
import os,sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,concurrent.futures,time
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Y-L and other methods'))
import precision as pr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'DesktopApp'))
from video_source import open_video

def replay(args):
    path,out=args
    cv2.setNumThreads(1)
    t=time.time()
    cap=open_video(path)
    n=int(cap.get(7))
    assert n>1,path
    def sample():
        for j in np.unique(np.linspace(0,n-1,min(n,17)).astype(int)):
            cap.set(1,int(j))
            ret,im=cap.read()
            if ret:yield im
    plane=pr.lock_plane(sample())
    cap.set(1,0)
    rows=[]
    raw=[]
    for i in range(n):
        ok,im=cap.read()
        if not ok: raise RuntimeError(f"{path} decode failed at {i}")
        try:
            r=pr.measure(im,plane)
            l,h=r['left'],r['right']
            raw.append([l['angle'],h['angle']])
            row=[i,l['x'],l['y'],h['x'],h['y'],l['rms'],h['rms'],r['source'],r['warning']]
        except pr.Unmeasurable as ex:
            raw.append([np.nan,np.nan])
            row=[i]+['']*7+[str(ex)]
        rows.append(row)
    cap.release()
    a=np.array(raw)
    filt=pr.stabilize(a,9)
    with (out/(path.stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('frame xL yL xR yR rmsL rmsR source warning left right mean filtered_left filtered_right filtered_mean'.split())
        for row,(l,r),(p,q) in zip(rows,a,filt):
            wr.writerow(row+[u if np.isfinite(u) else '' for u in [l,r,(l+r)/2,p,q,(p+q)/2]])
    print(path.stem,'frames',n,'ok',np.isfinite(a[:,0]).sum(),np.round(np.nanmedian(a,axis=0),2),plane[2],round(plane[1]+im.shape[1]*.5*plane[0],1),round(time.time()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--videos',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--suffix',default='mkv')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(replay,[(args.videos/('video'+('' if i==1 else str(i))+'.'+args.suffix),args.out) for i in range(1,15)]))
