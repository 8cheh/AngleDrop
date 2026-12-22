"""Local-only single-image and fixed-camera video analysis for AngleDrop."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import threading
import time
import uuid
import cv2
import numpy as np
from flask import Blueprint, jsonify, request, Response
import precision as pr
from video_source import open_video

lab = Blueprint('studio', __name__, url_prefix='/lab')
_jobs = {}
_guard = threading.RLock()
_temp = TemporaryDirectory(prefix='AngleDrop-', ignore_cleanup_errors=True)


def _plane(height, width):
    value=request.form.get('plane','')
    if not value:
        return None
    ends=json.loads(value)
    if not isinstance(ends,list) or len(ends)!=2:
        raise ValueError('请指定两个基线端点')
    a,b=map(float,ends)
    if not 0<=a<height or not 0<=b<height:
        raise ValueError('端点超出图像')
    return (b-a)/(width-1),a,'manual',0.


def pack(r, trace=False):
    l,h=r['left'],r['right']
    row=dict(left=l['angle'],right=h['angle'],avg=r['avg'],k=r['k'],b=r['b'],
             x1=l['x'],y1=l['y'],x2=h['x'],y2=h['y'],width=r['width'],
             rmsL=l['rms'],rmsR=h['rms'],points=l['n']+h['n'],
             sensitivityL=l['sensitivity'],sensitivityR=h['sensitivity'],
             source=r['source'],polarity=r['polarity'],warning=r['warning'],pooled=r['pooled'])
    if trace:
        row['traces']=[v['trace'].round(3).tolist() for v in (l,h)]
    return row


@lab.post('/image')
def analyze_image():
    file=request.files.get('file')
    raw=file.read() if file else b''
    if not raw:
        return jsonify(error='请选择图片'),400
    frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error='无法读取该图片，请改用 PNG 或 JPG'),400
    try:
        h,w=frame.shape[:2]
        r=pr.measure(frame,_plane(h,w))
        import base64
        png_bytes=cv2.imencode('.png',frame)[1].tobytes()
        return jsonify(row=pack(r,True),w=w,h=h,preview='data:image/png;base64,'+base64.b64encode(png_bytes).decode('ascii'))
    except (ValueError,TypeError,np.linalg.LinAlgError) as exc:
        return jsonify(error=str(exc)),422


def _data(frame,fmt='.png'):
    result,buf=cv2.imencode(fmt,frame)
    if not result:
        return 'decode failure',400
    return Response(buf.tobytes(),mimetype='image/png' if fmt=='.png' else 'image/jpeg')


def sample(theta=82.,w=1200,h=740):
    """Render a mathematical spherical cap, stylised reflection and highlight.
    Its measurements are computed from these pixels, never from theta."""
    Y,X=np.ogrid[0:h,0:w]
    y0=round(h*.773)-.5
    R=.304*w
    X=(X-(w-1)*.5)/R
    yy=(Y-y0)/R
    a=math.radians(theta)
    # The lower mirror has a shorter optical depth of field.
    Z=-np.abs(yy)-math.cos(a)
    rad=np.hypot(X,Z)
    depth=np.sqrt(np.maximum(0,1-rad**2))
    edge=np.clip((1-rad)*R+.5,0,1)
    bg=1-.056*X**2-.035*(yy+.6)**2
    tone=np.exp(-((X-.16)**2/.85+(Z+.27)**2/.35))*depth
    spec=np.exp(-((X+.57)**2/.057+(Z+.67-.52*(X+.57))**2/.0055))*depth
    gloss=.5*np.exp(-((rad-.96)/.023)**2)*np.clip(-Z-.1,0,1)
    light=np.exp(-((X-.23)**2/.25+(Z+.35)**2/.032))
    fields=[]
    for c,(air,core,shine,table) in enumerate(((254,50,84,196),(250,25,55,182),(247,10,22,168))):
        drop=core+tone*shine+spec*252+gloss*48+light*17
        upper=air*bg*(1-edge)+edge*drop
        lower=table*bg-(table-drop)*edge*np.exp(-np.maximum(yy,0)*7)*.86
        fields.append(np.where(yy>0,lower,upper))
    return np.clip(cv2.GaussianBlur(np.stack(fields,axis=-1).astype('float32'),(0,0),1.05),0,255).astype('uint8')


@lab.get('/sample.png')
def sample_png():
    return _data(sample())


def _example_at(i):
    return sample(82+7*math.sin(i*math.pi/32)*math.exp(-i/92),640,400)


def _open(job):
    if job['sample']:
        return None
    cap=open_video(job['path'])
    if not cap.isOpened():
        cap.release()
        raise ValueError('无法解码，请尝试 H.264 MP4、AVI 或 MKV。')
    return cap


def _read(cap,index=None,skip=0):
    if cap is None:
        return _example_at(index)
    if index is not None and not cap.set(cv2.CAP_PROP_POS_FRAMES,int(index)):
        raise ValueError('无法定位帧，请转成可随机访问的视频')
    for _ in range(skip):
        if not cap.grab():
            raise ValueError('无法解码完整录像')
    ok,frame=cap.read()
    if not ok:
        raise ValueError('视频提前结束或含损坏帧，请检查原文件')
    return frame


def _release(jid):
    job=_jobs.get(jid)
    if not job:
        return
    if job['status']=='running':
        job['cancel']=True
        return
    if job['path']:
        try:
            job['path'].unlink(missing_ok=True)
        except PermissionError:
            return
    _jobs.pop(jid,None)


def _analyze(job):
    cap=None
    try:
        cap=_open(job)
        n=job['n']
        plane=job['plane']
        if plane is None:
            def frames():
                pos=0
                for i in np.linspace(0,n-1,min(17,n)).astype(int):
                    if job['cancel']:
                        return
                    if job.get('sequential'):
                        yield _read(cap,skip=int(i)-pos)
                        pos=int(i)+1
                    else:
                        yield _read(cap,int(i))
            plane=pr.lock_plane(frames())
        job['source']=plane[2]
        if cap is not None:
            cap.release()
            cap=_open(job)
        rows=[]
        angles=[]
        for i in range(n):
            if job['cancel']:
                return
            im=_read(cap,i if cap is None else None)
            try:
                res=pack(pr.measure(im,plane))
                angles.append([res['left'],res['right']])
            except (pr.Unmeasurable,np.linalg.LinAlgError) as ex:
                res={'warning':str(ex),'avg':None,'left':None,'right':None,
                     'k':plane[0],'b':plane[1],'source':plane[2]}
                angles.append([np.nan,np.nan])
            rows.append(res)
            job['done']=i+1
        filt=pr.stabilize(angles,job['window'])
        for row,(left,right) in zip(rows,filt):
            if row['avg'] is not None:
                row.update(smoothLeft=float(left),smoothRight=float(right),smoothAvg=float((left+right)/2))
        if not np.isfinite(angles).any():
            raise ValueError('基线已定位，但没有帧能同时拟合两侧轮廓。请检查遮挡、对焦和液滴对比度。')
        job.update(rows=rows,status='done')
    except Exception as ex:
        job.update(error=str(ex),status='error')
    finally:
        if cap is not None:
            cap.release()
        with _guard:
            if job['cancel']:
                job['status']='cancelled'
                _release(job['id'])


@lab.post('/video')
def analyze_video():
    is_demo=request.form.get('sample')=='1'
    jid=uuid.uuid4().hex
    path=None
    cap=None
    try:
        with _guard:
            for key,item in list(_jobs.items()):
                if time.time()-item['started']>7200 and item['status']!='running':
                    _release(key)
            if len(_jobs)>=5:
                raise ValueError('同时保留的录像过多，请先关闭不用的录像')
        window=int(request.form.get('window',9))
        if window not in (1,5,9,15):
            raise ValueError('无效平滑窗口')
        if not is_demo:
            file=request.files.get('file')
            suffix=Path(file.filename or '').suffix.lower() if file else ''
            if suffix not in ('.avi','.mp4','.mkv','.mov','.webm','.m4v'):
                raise ValueError('请选择标准视频文件')
            path=Path(_temp.name)/(jid+suffix)
            file.save(str(path))
        job={'id':jid,'sample':is_demo,'path':path,'done':0,'window':window,
             'status':'running','started':time.time(),'cancel':False}
        cap=_open(job)
        if is_demo:
            w,h,n,fps=640,400,96,40.
        else:
            w,h=(int(cap.get(k)) for k in (3,4))
            total=cap.get(cv2.CAP_PROP_FRAME_COUNT)
            n=int(total) if math.isfinite(total) else 0
            fps=float(cap.get(5))
            # Browser MediaRecorder WebM files may not contain an index or duration.
            if n<=0 or suffix=='.webm':
                job['sequential']=True
                n=0
                while n<=50000 and cap.grab():
                    n+=1
            if not 1<=n<=50000 or min(w,h)<96 or max(w,h)>8192:
                raise ValueError('视频尺寸或帧数无效，请导入不超过 50,000 帧的原始视频。')
            if not .01<fps<10000:
                fps=None
        job.update(w=w,h=h,fps=fps,n=n,plane=_plane(h,w),
                   decoder='sample' if is_demo else getattr(cap,'backend','OpenCV'))
        with _guard:
            _jobs[jid]=job
        threading.Thread(target=_analyze,args=(job,),daemon=True).start()
        return jsonify(id=jid,w=w,h=h,n=n,fps=fps,decoder=job['decoder'])
    except (ValueError,TypeError,OSError,cv2.error) as ex:
        if cap is not None:
            cap.release()
        if path:
            path.unlink(missing_ok=True)
        return jsonify(error=str(ex)),422
    finally:
        if cap is not None:
            cap.release()


@lab.route('/video/<jid>',methods=['GET','DELETE'])
def job_info(jid):
    with _guard:
        if request.method=='DELETE':
            _release(jid)
            return jsonify(ok=True)
        job=_jobs.get(jid)
        if job is None:
            return jsonify(error='录像缓存已释放，请重新分析'),404
        job['started']=time.time()
        return jsonify({k:job.get(k) for k in ('status','done','n','rows','error','window','fps','source')})


@lab.get('/video/<jid>/frame/<int:index>')
def get_frame(jid,index):
    cap=None
    try:
        with _guard:
            job=_jobs.get(jid)
            if not job or not 0<=index<job['n']:
                return jsonify(error='帧号无效或录像已关闭'),404
            cap=_open(job)
        if job.get('sequential'):
            image=_read(cap,skip=index)
        else:
            try:
                image=_read(cap,index)
            except (ValueError,cv2.error):
                if cap is None:
                    raise
                cap.release()
                cap=_open(job)
                image=_read(cap,skip=index)
        return _data(image)
    except (ValueError,OSError,cv2.error) as exc:
        return jsonify(error=str(exc)),422
    finally:
        if cap is not None:
            cap.release()
