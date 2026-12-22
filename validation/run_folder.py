r"""Replay every original file through the same Flask routes as the workbench.
No XLS or reference angle is loaded here. One immutable result per input path.
Example: python validation/run_folder.py --videos X:\recordings --out X:\checks
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'DesktopApp'))
import server
from video_source import open_video

def video_test(path, out):
    started=time.monotonic()
    client=server.app.test_client()
    with path.open('rb') as handle:
        digest=hashlib.file_digest(handle,'sha256').hexdigest()
    with path.open('rb') as handle:
        upload=client.post('/lab/video',data={'file':(handle,path.name),'window':'9'})
    if upload.status_code!=200:
        raise ValueError(upload.get_json())
    config=upload.get_json()
    uid=config.pop('id')
    n=config['n']
    url='/lab/video/'+uid
    checks={}
    try:
        for j in sorted({0,1,n//2,n-1}):
            reply=client.get(url+'/frame/'+str(j))
            if reply.status_code!=200 or reply.mimetype!='image/png':
                raise RuntimeError(f'{path.name} frame {j}: {reply.status_code}')
            frame=cv2.imdecode(np.frombuffer(reply.data,dtype=np.uint8),cv2.IMREAD_COLOR)
            if frame is None or frame.shape!=(config['h'],config['w'],3):
                raise ValueError('Invalid PNG preview')
            checks[j]=hashlib.sha256(frame).hexdigest()
        # Fingerprint decoded BGR pixels in display order for independent comparisons.
        source=open_video(path)
        stream=hashlib.sha256()
        try:
            for j in range(n):
                ok,img=source.read()
                if not ok:
                    raise ValueError('Short video')
                if j in checks and checks[j]!=hashlib.sha256(img).hexdigest():
                    raise ValueError('Preview and sequential pixels differ')
                stream.update(img)
            if source.read()[0]:
                raise ValueError('Extra video frame')
        finally:
            source.release()
        while time.monotonic()-started<1800:
            st=client.get(url).get_json()
            if st['status']!='running':
                break
            time.sleep(.2)
        if st['status']!='done' or len(st['rows'])!=n:
            raise RuntimeError(st.get('error') or 'Video processing timeout')
        if path.stat().st_size>0:
            result=dict(version=client.get('/api/ping').get_json()['version'],file=path.name,
                        fileSize=path.stat().st_size,modified=datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
                        sha256=digest,bgrSHA256=stream.hexdigest(),previewFrames=checks,
                        window=st['window'],manual=False,**config,rows=st['rows'])
            (out/(path.name+'.json')).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf8')
        print(path.name,config['decoder'],n,sum(r['avg'] is not None for r in st['rows']),
              result['bgrSHA256'][:12],round(time.monotonic()-started,1),'s',flush=True)
    finally:
        client.delete(url)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--videos',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    paths=sorted([p for p in args.videos.rglob('*') if p.suffix.lower() in
                  {'.avi','.mp4','.mov','.m4v','.mkv','.webm'} and p.is_file()],key=lambda p:p.stat().st_mtime)
    if len({x.name for x in paths})!=len(paths):
        raise ValueError('Multiple folders contain the same filename. Process the folders separately.')
    failures=[]
    for p in paths:
        try:
            video_test(p,args.out)
        except Exception as ex:
            failures.append([str(p),str(ex)])
            print('Failed',p.name,str(ex),flush=True)
    if failures:
        raise SystemExit(failures)
    print('Completed',len(paths),'recordings')
