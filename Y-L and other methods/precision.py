"""Sub-pixel measurement for bright and dark upright sessile drops.

Coordinates refer to original pixel centres. No reference readings or file names
are used for localization or fitting. The user can override the optical horizon.
"""
import math
import cv2
import numpy as np


class Unmeasurable(ValueError):
    pass


def _gray(frame):
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if min(gray.shape) < 96:
        raise Unmeasurable("图像过小，请使用原始分辨率。")
    return gray


def horizon(gray):
    """Two-sided estimate of the substrate, allowing a small camera tilt."""
    h, w = gray.shape
    xs = np.rint(w * np.r_[np.linspace(.036, .175, 7), np.linspace(.825, .964, 7)]).astype(int)
    r = max(2, w // 90)
    cols = np.stack([gray[:, x-r:x+r].mean(1) for x in xs], 1)
    cols = cv2.GaussianBlur(cols,(1,0),0,sigmaY=max(1,h/360))
    start, end = round(.38*h), round(.97*h)
    dark = np.percentile(cols[start:end], 4, axis=0)
    bright = np.percentile(cols[start:end], 90, axis=0)
    ok = (bright-dark > 20)
    below = cols[start:end] < .5*(dark+bright)
    # Last bright run, to ignore dust above the plate.
    y = (end-1) - np.argmax(~below[::-1],axis=0)
    ok &= (y < end-1) & (y > start+3)
    p = np.arange(len(xs))
    y = y + np.clip((cols[y,p]-.5*(dark+bright))/np.maximum(0.01,cols[y,p]-cols[y+1,p]),0,1)
    # Initialise with the median on each side before attempting least squares.
    if ok[:7].sum()<3 or ok[7:].sum()<3:
        raise Unmeasurable("两侧亮度变化不足，请手动指定基线。")
    a,c=np.median(y[:7][ok[:7]]),np.median(y[7:][ok[7:]])
    k=(c-a)/(xs[10]-xs[3])
    err=np.abs(y-a-k*(xs-xs[3]))
    ok &= err < max(.008*h,4*np.median(err[ok]))
    for _ in range(3):
        if ok[:7].sum()<3 or ok[7:].sum()<3:
            raise Unmeasurable("两侧基板不清晰，试用手动基线或切换经典模式。")
        k,b = np.polyfit(xs[ok],y[ok],1)
        err = np.abs(y-k*xs-b)
        ok &= err < max(.006*h,3*np.median(err[ok]))
    if abs(k)>.18:
        raise Unmeasurable("基板倾斜过大，请调整机位或手动指定基线。")
    return float(k),float(b),float(np.median(err[ok]))


def _flanks(gray, line):
    """Follow polarity-aware outer edges. Discard a thin syringe and holes."""
    h,w=gray.shape
    k,b=line
    yc=b+k*w/2
    lo=max(1,int(yc-.8*h))
    hi=min(h-1,int(yc+.14*h))
    if hi-lo<24 or yc<20 or yc>=h:
        raise Unmeasurable('基线位置无效。')
    im=cv2.GaussianBlur(gray[lo:hi].astype(np.float32),(5,3),.85)
    rows=np.arange(lo,hi)
    # Find a broad silhouette in a band safely above the contact plane.
    anchor=(rows>yc-.10*h)&(rows<yc-.04*h)
    if not anchor.any():
        raise Unmeasurable('缺少可用轮廓。')
    scan=im[anchor].mean(0)
    back=np.percentile(scan,84)
    low=np.percentile(scan,7)
    if back-low<55:
        # Shallow spherical caps may lie completely below the normal anchor.
        near=(rows>yc-.031*h)&(rows<yc-.012*h)
        if near.any():
            scan=im[near].mean(0)
            back=np.percentile(scan,84)
            low=np.percentile(scan,7)
    if back-low<40:
        raise Unmeasurable("基板上方缺少连续的液滴轮廓，请检查对焦与照明。")
    mask=scan<(low*.50+back*.50)
    # Mark only substantial runs (specular highlights may split a drop).
    idx=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    idx=idx[(np.diff(idx,axis=1).ravel()>.03*w)&(idx[:,1]>.16*w)&(idx[:,0]<.84*w)]
    if not len(idx):
        raise Unmeasurable("基板上方未发现清晰的液滴外缘。")
    left,right=idx[0,0],idx[-1,1]
    cx=(left+right)/2
    width=int(right-left)
    if width < .095*w or left<3 or right>w-3:
        raise Unmeasurable("主体过小或接触图像边界，请重新裁切。")
    gy=im[:,2:]-im[:,:-2]
    out=[]
    for sign,x0 in ((-1,left),(1,right)):
        # Falloff outside the initial contact footprint suppresses side debris.
        xlo=max(3,round(x0-.54*width)) if sign==-1 else round(cx+.095*width)
        xhi=min(w-3,round(x0+.54*width)) if sign==1 else round(cx-.095*width)
        xx=np.arange(xlo,xhi)
        if len(xx)<5:
            raise Unmeasurable('边缘超出视野。')
        grad=gy[:,xlo-1:xhi-1]*sign
        peak=np.argmax(grad/(1+((xx-x0)/(.35*width))**4),axis=1)+xlo
        delta=np.arange(-1,2)
        weights=np.maximum(0,gy[np.arange(len(rows))[:,None],peak[:,None]-1+delta]*sign)
        # Peak interpolation in log intensity-gradient space.
        a,v,c=np.log(np.maximum(weights,.05)).T
        offset=np.clip(.5*(a-c)/np.minimum(a-2*v+c,-.01),-.5,.5)
        x=peak+offset
        power=weights[:,1]*.5
        level=rows-(k*x+b)
        out.append((x,power,level))
    return rows,out,width,cx


def _junction(traces,h):
    """Find the symmetric cusp at the start of a reflection, if visible."""
    r=max(4,round(.014*h))
    grid=np.arange(-round(.055*h),round(.055*h)+1)
    scores=[]
    for x,p,v in traces:
        # Use raw image rows for differences; score only coherent, strong edges.
        mid=np.arange(r,len(x)-r)
        mid=mid[np.abs(v[mid])<.065*h]
        if len(mid)<3:
            return 0.,0.
        prev=x[mid]-x[mid-r]
        nxt=x[mid]-x[mid+r]
        support=cv2.erode(p.astype(np.float32)[:,None],np.ones((2*r+1,1),np.uint8)).ravel()[mid]
        jump=cv2.dilate(np.abs(np.gradient(x)).astype(np.float32)[:,None],np.ones((2*r+1,1),np.uint8)).ravel()[mid]
        signed=np.sign(prev)*np.where(prev*nxt>0,np.minimum(abs(prev),abs(nxt)),0.)
        score=signed*np.clip((support-1.5)/6,0,1)*(jump<3.5)
        order=np.argsort(v[mid])
        s=np.interp(grid,v[mid][order],score[order],left=0,right=0)
        scores.append(np.convolve(s,[.10,.23,.34,.23,.10],mode='same'))
    a,b=scores
    # Opposite image coordinates, identical direction in radius.
    joint=np.sqrt(np.maximum(0,-a*b))*np.exp(-.5*(grid/(.038*h))**2)
    j=int(np.argmax(joint))
    if joint[j]<.13:
        return 0.,0.
    m=np.abs(grid-grid[j])<=max(2,r//2)
    off=np.average(grid[m],weights=joint[m])
    return float(off),float(joint[j])


def estimate(gray):
    k,b,noise=horizon(gray)
    _,traces,_,_=_flanks(gray,(k,b))
    dy,strong=_junction(traces,len(gray))
    if noise>.005*len(gray) and abs(dy)>.035*len(gray):
        dy=strong=0.
    return k,b+dy,dy,strong,noise


def _arc(t,x,weight):
    """Robust local circle in a centred and scaled coordinate frame."""
    unit=max(1,np.ptp(t))
    xc=np.median(x)
    a=(x-xc)/unit
    z=t/unit
    M=np.column_stack([2*a,2*z,np.ones(len(t))])
    y=a*a+z*z
    wt=weight.copy()
    for _ in range(4):
        u,v,q=np.linalg.lstsq(M*wt[:,None],y*wt,rcond=None)[0]
        R=math.sqrt(max(1e-10,q+u*u+v*v))
        err=(np.hypot(a-u,z-v)-R)*unit
        scale=max(.12,1.48*np.median(abs(err)))
        wt=weight/np.sqrt(1+(err/(2.25*scale))**2)
    m,c=np.linalg.lstsq(np.column_stack([t,np.ones_like(t)])*weight[:,None],x*weight,rcond=None)[0]
    lin=np.sqrt(np.average((x-m*t-c)**2,weights=weight**2))/np.hypot(1,m)
    arc=np.sqrt(np.average(err**2,weights=wt**2))
    ratio=arc/max(lin,.01)
    line=math.degrees(math.atan2(1,m))
    if R<.12 or abs(v)>=R or u>0 or R>30 or ratio>=.80:
        # Nearly straight or concave: avoid changing branches of a circle.
        # Report an extrapolated tangent with a review flag.
        return line,c,lin,None
    angle=math.degrees(math.acos(np.clip(v/R,-1,1)))
    contact=(u+math.sqrt(R*R-v*v))*unit+xc
    factor=np.clip((.8-ratio)/.18,0.,1.)
    factor=factor*factor*(3-2*factor)
    return line+(angle-line)*factor,c+(contact-c)*factor,lin+(arc-lin)*factor, (xc+u*unit,v*unit,R*unit)


def sidefit(t,x,p,width,scale=1.):
    span=width*.29*scale
    near=max(2,width*.013)
    good=(t< -near)&(t> -span)&(p>5)&(abs(np.gradient(x))<3.5)
    ids=np.flatnonzero(good)
    idx=max(np.split(ids,np.where(np.diff(ids)>3)[0]+1),key=len)
    if len(idx)<10 or max(t[idx])<-.12*width or np.ptp(t[idx])<min(14,.28*span):
        raise Unmeasurable('接触点附近没有连续边缘。')
    weight=np.clip(np.sqrt(p[idx]/35),.36,1.)
    weight*=np.clip((span+t[idx])/(span*.17),0,1)*np.clip((-t[idx]-near)/(.04*span),0,1)
    return _arc(t[idx],x[idx],weight),idx


def _upper_surface(gray):
    """Locate a long material edge independently of the liquid and its polarity.

    Short vertical strips on both sides supply subpixel gradient peaks. Compare
    to the air above each peak so a stripe's lower rim is not its contact plane.
    """
    h,w=gray.shape
    xs=np.rint(w*np.r_[np.linspace(.043,.278,14),np.linspace(.722,.957,14)]).astype(int)
    radius=max(1,int(round(w/225)))
    strips=np.stack([gray[:,x-radius:x+radius+1].mean(1) for x in xs],axis=1)
    smooth=cv2.GaussianBlur(strips,(1,0),0,sigmaY=max(.7,min(1.5,h/820)))
    grad=np.diff(smooth,axis=0)
    mag=np.abs(grad)
    y=np.arange(round(.22*h),round(.96*h))
    above=np.median(np.stack([smooth[y-max(3,round(h*t))] for t in (.022,.045,.068)]),axis=0)
    span=max(2,round(.004*h))
    # Reward the first persistent departure from the local background.
    jump=smooth[y+span]-above
    contrast=jump*np.sign(grad[y])
    score=np.minimum(mag[y],np.maximum(0,contrast)*.55)
    score/=1+np.abs(smooth[y-span]-above)/np.maximum(15,abs(jump))
    j=np.argmax(score,axis=0)
    ix=np.arange(len(xs))
    peaks=y[j]
    sign=np.sign(grad[peaks,ix])
    a,b,c=(mag[peaks+offset,ix] for offset in (-1,0,1))
    delta=.5*(a-c)/np.minimum(-.001,a-2*b+c)
    yy=peaks+.5+np.clip(delta,-.5,.5)
    valid=(score[j,ix]>5)&(contrast[j,ix]>18)
    # Maximise support over left-right pairs. A highlight on just one
    # side or a droplet crossing a few of the strips cannot determine a line.
    l,r=np.nonzero(valid[:14,None]&valid[None,14:]&(sign[:14,None]==sign[None,14:]))
    if not len(l):
        return None
    r+=14
    k=(yy[r]-yy[l])/(xs[r]-xs[l])
    residual=np.abs(yy-yy[l,None]-k[:,None]*(xs-xs[l,None]))
    good=(residual<max(1.45,h*.003))&valid&(sign==sign[l,None])
    nL,nR=good[:,:14].sum(1),good[:,14:].sum(1)
    votes=np.where((abs(k)<.18)&(nL>=6)&(nR>=6),nL+nR+np.minimum(nL,nR),0)
    winner=int(np.argmax(votes))
    if votes[winner]<23:
        return None
    ok=good[winner]
    for _ in range(2):
        slope,base=np.polyfit(xs[ok],yy[ok],1)
        err=np.abs(yy-base-slope*xs)
        ok&=err<max(.8,3.5*np.median(err[ok]))
        if ok[:14].sum()<5 or ok[14:].sum()<5:
            return None
    if abs(slope)>.18 or min(base,base+slope*(w-1))<4 or max(base,base+slope*(w-1))>=h-1:
        return None
    return float(slope),float(base),float(np.median(err[ok]))


def _silhouette(gray,k,b):
    """Compare the centre to both sides along the plate, not to a fixed gray level."""
    h,w=gray.shape
    x=np.linspace(0,w-1,min(w,320)).round().astype(int)
    offsets=np.linspace(max(4,h*.014),max(10,h*.085),11)
    ys=(b+k*x-offsets[:,None]).round().astype(int)
    samples=gray[np.clip(ys,0,h-1),x].astype(float)
    margin=max(3,len(x)//9)
    outside=np.median(samples[:,:margin],1)[:,None]
    other=np.median(samples[:,-margin:],1)[:,None]
    air=outside+(other-outside)*x/(w-1)
    change=(samples-air)[:,margin:-margin]
    # Require support in a band rather than a single specular point.
    profile=np.median(change,axis=0)
    low,high=np.percentile(profile,[5,95])
    if max(-low,high)<26:
        low,high=np.percentile(np.median(change[:4],axis=0),[5,95])
    if high>max(24,-1.18*low):
        return 'bright'
    if -low>max(24,1.18*high):
        return 'dark'
    return None


def _candidates(gray):
    """Separate evidence for a physical plate from a successful contour fit."""
    top=_upper_surface(gray)
    kind=_silhouette(gray,*top[:2]) if top else None
    old=None
    if kind!='bright':
        try:
            old=estimate(gray)
        except Unmeasurable:
            pass
    return top,kind,old


def _edge_plane(surfaces,kinds,w,h):
    if not surfaces:
        raise Unmeasurable('两侧未检测到连续的基板边缘。请保留台面两端，或手动指定基线。')
    k,b,noise=np.asarray(surfaces).T
    left=b+k*.15*w
    right=b+k*.85*w
    stable=(np.abs(left-np.median(left))<max(2.5,.006*h))&(np.abs(right-np.median(right))<max(2.5,.006*h))
    if np.mean(stable)<.70:
        raise Unmeasurable('基板在录像中移动，请按固定机位拆分录像。')
    selected=[t for t,s in zip(kinds,stable) if s]
    kind='bright' if selected.count('bright')>selected.count('dark') else 'dark'
    # The drop may be present only in frames between our sparse samples.
    if not selected.count(kind):
        kind='auto'
    m=float(np.median(k[stable]))
    value=float(np.median((b+.5*w*k)[stable]))
    return m,value-.5*w*m,'upper_'+kind,float(np.median(noise[stable]))


def lock_plane(images):
    """Robust optical plane from a sparse set of frames of one fixed camera."""
    planes=[]
    surfaces=[]
    kinds=[]
    h=w=0
    for image in images:
        gray=_gray(image)
        h,w=gray.shape
        top,kind,old=_candidates(gray)
        if top is not None:
            surfaces.append(top)
            kinds.append(kind)
        if old is not None:
            planes.append(old)
    if not planes or kinds.count('bright')>max(kinds.count('dark'),len(planes)):
        return _edge_plane(surfaces,kinds,w,h)
    vals=np.array(planes)
    k,b,dy,strength,noise=vals.T
    mid=b+.5*w*k
    y0=mid-dy
    valid=np.abs(y0-np.median(y0))<.022*h
    if np.mean(valid)<.70 or not valid.any():
        raise Unmeasurable("基板位移过大，请按固定机位拆分录像。")
    use=valid&(strength>.18)
    turn=int(use.sum())>=max(1,math.ceil(.35*len(planes)))
    if turn:
        # A transient turn during dispensing is not a stationary reflection.
        if np.median(np.abs(mid[use]-np.median(mid[use])))>.0035*h:
            use &= False
        if use.any():
            use &= np.abs(mid-np.median(mid[use])) < .008*h
        turn=use.sum()>=max(1,math.ceil(.28*len(planes)))
    value=np.median(mid[use]) if turn else np.median(y0[valid])
    slope=float(np.median(k[valid]))
    return (slope,float(value-.5*w*slope),
            'reflection' if turn else 'horizon',float(np.median(noise[valid])))


def measure(frame, plane=None):
    """Fit both flanks in true tangent/normal coordinates; do not round angles."""
    g=_gray(frame)
    h,w=g.shape
    if plane is None:
        top,kind,old=_candidates(g)
        if old is not None:
            k,b,dy,power,noise=old
            source='reflection' if power>.0 else 'horizon'
        else:
            k,b,source,noise=_edge_plane([top] if top else [],[kind] if top else [],w,h)
    else:
        k,b,source,noise=plane
    if not np.isfinite([k,b]).all() or abs(k)>.36:
        raise Unmeasurable('基线参数无效。')
    if source=='upper_auto':
        kind=_silhouette(g,k,b)
        if kind is None:
            raise Unmeasurable('已找到基板，上方没有清晰的液滴。请检查拍摄范围和照明。')
        source='upper_'+kind
    bright=source=='upper_bright' or (source=='manual' and _silhouette(g,k,b)=='bright')
    if bright:
        g=cv2.bitwise_not(g)
    y,traces,width,cx=_flanks(g,(k,b))
    q=math.hypot(1,k)
    results=[]
    warnings=[]
    if source=='horizon':
        warnings.append('倒影交界不清，已用基板明暗过渡估计，请核对基线')
    if noise>1.5:
        warnings.append('两侧基板纹理不均')
    pairs=[]
    for s,(x,p,v) in zip((-1,1),traces):
        t=v/q
        r=s*(x+k*(y-b))/q
        fit,ids=sidefit(t,r,p,width,1.18)
        pairs.append((s,t,r,p,x,fit,ids))
    # Both sides use the same support taper. Blend over a range of residuals
    # so that a threshold crossing cannot abruptly switch the fitting window.
    err=max(a[5][2] for a in pairs)/max(1,width/300)
    alpha=float(np.clip((err-.25)/.38,0,1))
    alpha=alpha*alpha*(3-2*alpha)
    for s,t,r,p,x,fit,ids in pairs:
        theta,contact,rms,model=fit
        if alpha>0:
            near,short=sidefit(t,r,p,width,.78)
            theta,contact,rms=[(1-alpha)*a+alpha*z for a,z in zip(fit[:3],near[:3])]
            if alpha>=.5:
                model,ids=near[3],short
            warnings.append('宽窗偏离圆弧，已增加近端权重')
        xc=s*contact/q
        yc=k*xc+b
        if not 6<theta<174 or not 0<xc<w or not 0<yc<h or abs(xc-cx)>1.25*width:
            raise Unmeasurable('接触角或位置超出测量范围。')
        if model is None:
            warnings.append('轮廓局部近直线或凹陷，使用直线外推')
            sensitivity=None
        else:
            sensitivity=math.degrees(1/max(1.,math.sqrt(max(0.,model[2]**2-model[1]**2))))
        if rms>max(.35,width*.0017):
            warnings.append('轮廓偏离圆弧')
        results.append(dict(angle=float(theta),x=float(xc),y=float(yc),
                            rms=float(rms),n=len(ids),sensitivity=sensitivity,
                            trace=np.column_stack([x[ids],y[ids]])))
    l,r=results
    # For very short contact arcs the two independent radii are ill-conditioned.
    # Only pool them if extensive, symmetric data support a single circle.
    pooled=False
    avg=(l['angle']+r['angle'])/2
    if (avg<55 or avg>132) and abs(l['angle']-r['angle'])<5:
        coords=[]
        for s,t,x,p,_,_,_ in pairs:
            good=(t<-max(3,width*.018))&(p>9)&(abs(np.gradient(x))<3.7)
            coords.append(np.column_stack([s*x[good],t[good]]))
        pts=np.vstack(coords)
        if avg<55:
            # Shallow cap: sampling at the apex along columns measures curvature
            # better than trying to invert an almost horizontal tangent.
            xs=np.arange(max(1,int(l['x']+4)),min(w-1,int(r['x']-4)))
            crop=g[max(0,int(b+k*cx-width*.6)):min(h,int(b+k*cx)+3)]
            if crop.shape[0]>8 and len(xs)>=16:
                origin=max(0,int(b+k*cx-width*.6))
                patch=cv2.GaussianBlur(crop.astype(np.float32),(3,5),.8)
                grad=patch[:-2,xs]-patch[2:,xs]
                peaks=np.clip(np.argmax(grad,axis=0),1,len(grad)-2)
                a,val,c=np.log(np.maximum(grad[peaks[None,:]+np.arange(-1,2)[:,None],np.arange(len(xs))],.05))
                yy=origin+peaks+1+np.clip(.5*(a-c)/np.minimum(a-2*val+c,-.01),-.5,.5)
                z=(yy-k*xs-b)/q
                good=(z<-4)&(val>3.0)&(abs(np.gradient(yy))<2)
                if good.sum()>.52*len(xs):
                    pts=np.column_stack([((xs+k*(yy-b))/q)[good],z[good]])
        if len(pts)>=20:
            xx,zz=pts.T
            u,v,o=np.linalg.lstsq(np.column_stack([2*xx,2*zz,np.ones_like(xx)]),xx*xx+zz*zz,rcond=None)[0]
            R=math.sqrt(max(1e-8,o+u*u+v*v))
            spread=np.sqrt(np.mean((np.hypot(xx-u,zz-v)-R)**2))
            if spread<.145 and abs(v)<R:
                ang=math.degrees(math.acos(v/R))
                if abs(ang-avg)<3:
                    pooled=True
                    d=math.sqrt(R**2-v**2)
                    for s,item in zip((-1,1),results):
                        xp=(u+s*d)/q
                        item.update(angle=ang,x=float(xp),y=float(k*xp+b),rms=float(spread),
                                    sensitivity=math.degrees(1/d))
    if r['x']-l['x']<.1*w:
        raise Unmeasurable('两接触点间距过短。')
    if abs(l['angle']-r['angle'])>8:
        warnings.append('两侧角差较大')
    return dict(left=l,right=r,avg=(l['angle']+r['angle'])/2,k=float(k),b=float(b),
                source=source,warning='；'.join(dict.fromkeys(warnings)),
                width=(r['x']-l['x'])*q,noise=float(noise),pooled=pooled,
                polarity='bright' if bright else 'dark')


def stabilize(angles, window=9):
    """Offline symmetric quadratic smoothing. Never fill a missing frame.
    Split at gaps. Short isolated spikes are bounded using local medians.
    """
    arr=np.asarray(angles,dtype=float)
    out=arr.copy()
    if window<=1:
        return out
    if window not in (5,9,15):
        raise ValueError('无效的时间窗口')
    valid=np.flatnonzero(np.isfinite(arr).all(axis=1))
    for group in np.split(valid,np.flatnonzero(np.diff(valid)>1)+1):
        size=min(window, len(group) if len(group)%2 else len(group)-1)
        if size<5:
            continue
        y=arr[group]
        pad=size//2
        chunks=np.lib.stride_tricks.sliding_window_view(y,size,axis=0)
        grid=np.arange(-pad,pad+1,dtype=float)
        design=np.column_stack([grid**2,grid,np.ones(size)])
        weights=np.linalg.pinv(design)
        mid=np.median(chunks,axis=-1)
        mad=np.median(np.abs(chunks-mid[:,:,None]),axis=-1)
        tol=np.maximum(.4,mad*5.)
        isolated=(abs(y[pad:-pad]-mid)>tol)&(abs(y[pad-1:-pad-1]-y[pad+1:len(y)-pad+1])<tol*.7)
        clean=y.copy()
        clean[pad:-pad]=np.where(isolated,mid,y[pad:-pad])
        values=np.lib.stride_tricks.sliding_window_view(clean,size,axis=0)
        fit=values@weights.T
        est=np.vstack([design[:pad]@fit[0].T,fit[:,:,2],design[-pad:]@fit[-1].T])
        # Large deviations at a true transition should retain temporal detail.
        change=np.max(np.abs(est-clean),axis=1)
        alpha=np.minimum(1.,.35/np.maximum(change,1e-10))
        out[group]=clean+(est-clean)*alpha[:,None]
    return out
