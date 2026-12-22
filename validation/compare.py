"""Audit the 20261116 sequence. Estimates are computed before the XLS/CSV join.
Use replay.py for inference, then compare.py for scoring. No calibration is fit.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(path,cols,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(cols.split())
        for row in rows:
            writer.writerow([x if not isinstance(x,(float,np.floating)) or np.isfinite(x) else '' for x in row])


def metrics(pred,target):
    err=pred-target
    ae=abs(err)
    return [np.mean(ae), np.sqrt(np.mean(err*err)), np.median(ae),
            np.percentile(ae,95), np.mean(err), np.mean(ae<=.1)]


def jitter(a,use):
    # Zero-based frames 240..399. Never bridge missing samples.
    x=np.where(use,a,np.nan)[240:400]
    delta=np.diff(x)
    return np.sqrt(np.nanmean(delta**2))


def compare(reference,replay,out):
    out.mkdir(exist_ok=True,parents=True)
    dataset={}
    for r in read(reference):
        rows=dataset.setdefault(r['组别'],{})
        j=int(r['帧号'])
        if j in rows:
            raise ValueError('重复帧 '+r['组别']+' '+str(j))
        rows[j]=r
    detail,groups,conflicts,series,all_data=[],[],[],{},[]
    for i in range(1,15):
        g=f'G{i:02d}'
        stem='video'+(str(i) if i>1 else '')
        raw=read(replay/(stem+'.csv'))
        n=len(raw)
        if set(dataset[g])!=set(range(n)) or any(int(r['frame'])!=j for j,r in enumerate(raw)):
            raise ValueError('录像与参考帧不对应 '+g)
        def arr(col,src):
            return np.array([float(src[j][col] or np.nan) if j in src else np.nan for j in range(n)])
        def new(col):
            return np.array([float(r[col] or np.nan) for r in raw])
        old=arr('平均角_液滴_deg',dataset[g])
        target=arr('平均角_仪器_deg',dataset[g])
        alt=arr('平均角_仪器_deg',dataset.get(g+'-1',{}))
        time=arr('仪器时间_s',dataset[g])
        pred,filt=new('mean'),new('filtered_mean')
        altset=alt if g+'-1' in dataset else target
        ok=np.isfinite(old+target+pred+filt)
        js=[jitter(r,ok) for r in (old,pred,filt)]
        mae=[metrics(r[ok],target[ok])[0] for r in (old,pred,filt)]
        common=np.isfinite(alt+target)
        if common.any():
            diff=np.abs(alt[common]-target[common])
            conflicts.append([g,int(common.sum()),int((diff>.2).sum()),np.mean(diff),np.median(diff),np.max(diff)])
        groups.append([g,n,int(ok.sum()),*mae,*js,np.mean(abs(pred[ok]-target[ok])<=.1),
                       np.mean(pred[ok]-target[ok]),sum(bool(row['warning']) for row in raw),
                       raw[0]['source'], int(np.isfinite(alt+pred).sum()),
                       np.nanmean(abs(alt-pred)) if common.any() else None])
        for j,row in enumerate(raw):
            detail.append([g,stem,j,time[j],int(ok[j]),target[j],alt[j],old[j],pred[j],filt[j],
                           pred[j]-target[j],filt[j]-target[j],row['left'],row['right'],row['filtered_left'],
                           row['filtered_right'],row['xL'],row['yL'],row['xR'],row['yR'],row['rmsL'],row['rmsR'],
                           row['source'],row['warning']])
        all_data.append([old,target,pred,filt,altset])
        series[g]=[[round(float(x),5) if np.isfinite(x) else None for x in a] for a in (target,old,pred,filt,alt)]
    all_data=np.hstack(all_data)
    x,y,a,b,u=all_data
    summary=[]
    for label,z in [('主参考',y),('有备选的组改用备选',u)]:
        ok=np.isfinite(x+z+a+b)
        for name,v in [('旧报告修正值',x),('新版原始',a),('新版平滑',b)]:
            summary.append([label,name,int(ok.sum()),*metrics(v[ok],z[ok])])
    write(out/'逐帧复测.csv','组别 录像 帧号 仪器时间_s 纳入主比较 主参考_deg 备选参考_deg 旧报告修正_deg 新原始_deg 新平滑_deg 原始减主参考_deg 平滑减主参考_deg 原始左_deg 原始右_deg 平滑左_deg 平滑右_deg 左x_px 左y_px 右x_px 右y_px 左局部残差_px 右局部残差_px 基线来源 复核提示',detail)
    write(out/'分组复测.csv','组别 总帧数 共同有效帧 旧MAE_deg 新原始MAE_deg 新平滑MAE_deg 后段旧波动_deg 后段新原始波动_deg 后段新平滑波动_deg 新原始绝对误差不超过0.1占比 新原始偏差_deg 含提示帧数 基线来源 备选可比帧 新原始对备选MAE_deg',groups)
    write(out/'参考差异.csv','组别 两份均有效 差距超过0.2度帧数 平均绝对差_deg 绝对差中位数_deg 最大绝对差_deg',conflicts)
    write(out/'总体复测.csv','参考方式 版本 帧数 MAE_deg RMSE_deg 绝对误差中位数_deg 绝对误差P95_deg 带符号偏差_deg 绝对误差不超过0.1占比',summary)
    print('Paired metrics',np.round(np.array([row[2:] for row in summary]),5))
    print('Median adjacent RMS',np.median([r[6:9] for r in groups],axis=0))
    return summary,groups,conflicts,series,detail


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('reference','replay','out'):
        p.add_argument('--'+key,type=Path,required=True)
    compare(**vars(p.parse_args()))
