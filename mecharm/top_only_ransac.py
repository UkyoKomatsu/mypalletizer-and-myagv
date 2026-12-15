"""Offline tabletop-constrained DUPLO top estimator; no hardware APIs."""
import math
from collections.abc import Mapping
import cv2
import numpy as np

DEFAULT = dict(inner_px=6, outer_px=30, table_tol=1.25, top_tol=1.15,
               height_range=(13., 29.), expected_height=19.2,
               parallel_deg=7., gravity_deg=18., min_table=100, min_top=65,
               min_top_fraction=.12, max_missing=.60, size_ratios=(.77, 1.15),
               trials=144, pool_size=1100, seed=707)
KINDS = {"2x4": (32.2,64.4,180), "2x2": (32.2,32.2,90)}

def norm(v):
    return v / np.linalg.norm(v)

def angle(a,b):
    return math.degrees(math.acos(float(np.clip(a@b,-1,1))))

def residual(p,n,d):
    return p[:,0]*n[0]+p[:,1]*n[1]+p[:,2]*n[2]-d

def plane_ls(p, ref):
    if len(p)<3:
        return None
    m=p.mean(0)
    q=p-m
    eig,axes=np.linalg.eigh(q.T@q)
    if eig[1]<1e-7:
        return None
    n=axes[:,0]*(-1 if axes[:,0]@ref<0 else 1)
    return n,float(n@m)

def sample(p,rng,c):
    return p if len(p)<=c["pool_size"] else p[rng.choice(len(p),c["pool_size"],replace=False)]

def candidates(p,ref,lim,rng,c):
    q=p[rng.integers(len(p),size=(c["trials"],3))]
    n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    lengths=np.linalg.norm(n,axis=1)
    good=lengths>1e-7
    n=n[good]/lengths[good,None]
    n*=np.where(n@ref<0,-1.,1.)[:,None]
    keep=n@ref>=math.cos(math.radians(lim))
    for v,o in zip(n[keep],q[good,0][keep]):
        yield v,float(v@o)

def refine(p,n,d,ref,lim,tol):
    for _ in range(2):
        inc=np.abs(residual(p,n,d))<=tol
        v=plane_ls(p[inc],ref)
        if v is None or angle(v[0],ref)>lim:
            break
        n,d=v
    return n,d,np.abs(residual(p,n,d))<=tol

def table_plane(p,ref,lim,rng,c):
    pool=sample(p,rng,c)
    best=None
    bestkey=(-1,0)
    for n,d in candidates(pool,ref,lim,rng,c):
        err=np.abs(residual(pool,n,d))
        mask=err<=c["table_tol"]
        count=int(mask.sum())
        if count:
            key=(count,-float(np.mean(err[mask])))
            if key>bestkey:
                bestkey,best=key,(n,d)
    return None if best is None else refine(p,*best,ref,lim,c["table_tol"])

def basis_for(n):
    right=np.array([1.,0.,0.])-n[0]*n
    if np.linalg.norm(right)<1e-6:
        right=np.array([0.,1.,0.])-n[1]*n
    right=norm(right)
    return np.column_stack((right,np.cross(n,right)))

def estimate_top_only(depth_mm,intrinsics,contour,brick_kind,*,gravity_camera=None,options=None):
    """Use aligned, undistorted mm depth. Fit table outside the contour and top
    above and parallel to it. Footprint uses only top-plane depth inliers.
    Yaw uses projected camera +X and fitted down normal crossed with +X.
    Center is on the fitted plate, not a calibrated grasp point."""
    cfg={**DEFAULT,**(options or {})}
    diagnostics={}
    result=dict(ok=False,reason=None,center_camera_mm=None,dimensions_mm=None,
                yaw_deg=None,long_axis_camera=None,corners_camera_mm=None,diagnostics=diagnostics)
    def fail(reason):
        result["reason"]=reason
        return result

    key=str(brick_kind).lower().replace("×","x")
    key=(key[5:] if key.startswith("lego_") else key).replace("_","x")
    if key not in KINDS:
        return fail("unsupported_brick_kind")
    es,el,sym=KINDS[key]
    try:
        z=np.asarray(depth_mm,dtype=np.float64)
        if z.ndim!=2:
            return fail("invalid_depth_image")
        h,w=z.shape
        get=(intrinsics.get if isinstance(intrinsics,Mapping) else
             lambda key:getattr(intrinsics,key,None))
        fx,fy,px,py=(float(get(i)) for i in ("fx","fy","ppx","ppy"))
        if not np.isfinite([fx,fy,px,py]).all() or min(fx,fy)<=0:
            return fail("invalid_intrinsics")
        if (get("width") not in (None,w) or get("height") not in (None,h)):
            return fail("intrinsics_image_size_mismatch")
        coeff=get("coeffs")
        if coeff is not None and np.any(np.abs(np.asarray(coeff,float))>1e-9):
            return fail("nonzero_distortion_requires_rectification")
        uv=np.asarray(contour,dtype=float).reshape(-1,2)
        if len(uv)<3 or not np.isfinite(uv).all():
            return fail("invalid_contour")
        if np.any(uv<2) or np.any(uv[:,0]>w-3) or np.any(uv[:,1]>h-3):
            return fail("contour_truncated")
        g=None if gravity_camera is None else np.asarray(gravity_camera,float)
        if g is not None:
            if g.shape!=(3,) or not np.isfinite(g).all() or np.linalg.norm(g)<1e-9:
                return fail("invalid_gravity")
            g=norm(g)*(-1 if g[2]<0 else 1)
    except (TypeError,ValueError,OverflowError):
        return fail("invalid_inputs")

    inner,outer=cfg["inner_px"],cfg["outer_px"]
    if not 0<inner<outer:
        return fail("invalid_options")
    u0,v0=np.maximum(0,np.floor(uv.min(0)).astype(int)-outer-2)
    u1,v1=np.minimum((w,h),np.ceil(uv.max(0)).astype(int)+outer+3)
    tile=z[v0:v1,u0:u1]
    region=np.zeros(tile.shape,np.uint8)
    cv2.fillPoly(region,[np.rint(uv-[u0,v0]).astype(np.int32)],1)
    valid=(tile>0) & np.isfinite(tile)
    def mask_dilate(r):
        return cv2.dilate(region,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
    def points(mask):
        vs,us=np.nonzero(mask & valid)
        zs=tile[vs,us]
        return np.column_stack(((us+u0-px)*zs/fx,(vs+v0-py)*zs/fy,zs))

    rc=int(region.sum())
    if rc<65:
        return fail("insufficient_roi_area")
    obj=points(region!=0)
    missing=1-len(obj)/rc
    diagnostics.update(roi_pixels=rc,valid_roi_depth=len(obj),missing_depth=missing,
                       missing_depth_fraction=missing)
    if missing>cfg["max_missing"] or len(obj)<cfg["min_top"]:
        return fail("insufficient_brick_depth_coverage")
    tm=mask_dilate(outer) & ~mask_dilate(inner)
    tbl=points(tm)
    diagnostics.update(table_depth_pixels=len(tbl),table_ring_pixels=int(tm.sum()),
                       table_missing_depth_fraction=1-len(tbl)/max(1,int(tm.sum())))
    if len(tbl)<cfg["min_table"]:
        return fail("insufficient_neighboring_table_depth")
    rng=np.random.default_rng(cfg["seed"])
    ref,lim=(g,cfg["gravity_deg"]) if g is not None else (np.array([0.,0.,1.]),82.)
    t=table_plane(tbl,ref,lim,rng,cfg)
    if t is None:
        return fail("no_table_plane")
    nt,dt,tin=t
    ns=int(tin.sum())
    diagnostics.update(table_normal_camera=nt.tolist(),table_plane_offset_mm=dt,
                       table_gravity_angle_deg=None if g is None else angle(nt,g),
                       table_support=ns,table_support_fraction=ns/len(tbl))
    if ns<cfg["min_table"] or ns/len(tbl)<.35:
        return fail("ambiguous_table_plane")
    er=residual(tbl[tin],nt,dt)
    diagnostics["table_residual_mm"]=float(np.sqrt(np.mean(er*er)))

    low,high=cfg["height_range"]
    levels=-residual(obj,nt,dt)
    band=(levels>=low)&(levels<=high)
    pts=obj[band]
    diagnostics["height_band_points"]=len(pts)
    if len(pts)<cfg["min_top"]:
        return fail("no_elevated_top_plane")
    tol=cfg["top_tol"]
    expected=cfg["expected_height"]
    pool=sample(pts,rng,cfg)
    heights=np.arange(low,high+.6,.65)
    votes=np.count_nonzero(np.abs(levels[band,None]-heights[None,:])<=tol,axis=0)
    guesses=[(nt,dt-heights[j]) for j in np.argsort(-votes,kind="stable")[:12]]
    guesses.extend(candidates(pool,nt,cfg["parallel_deg"],rng,cfg))
    ranked=[]
    for n,d in guesses:
        a=np.abs(residual(pool,n,d))<=tol
        if int(a.sum())>=3:
            ht=dt-float(nt@pool[a].mean(0))
            ranked.append((int(a.sum())*(1-.009*abs(ht-expected)),n,d))
    ranked.sort(key=lambda a:-a[0])

    best,bad,seen=None,None,set()
    lo,hi=cfg["size_ratios"]
    for _,n,d in ranked[:28]:
        n,d,ins=refine(pts,n,d,nt,cfg["parallel_deg"],tol)
        key=tuple(np.round(n,3))+(round(d,1),)
        if key in seen:
            continue
        seen.add(key)
        chosen=pts[ins]
        npts=len(chosen)
        if npts<cfg["min_top"] or npts/len(obj)<cfg["min_top_fraction"]:
            continue
        base=basis_for(n)
        xy=chosen@base
        rect=cv2.minAreaRect(xy.astype(np.float32))
        if min(rect[1])<=0:
            continue
        corners=cv2.boxPoints(rect)
        edge=np.roll(corners,-1,axis=0)-corners
        ax=norm(edge[np.argmax(np.linalg.norm(edge,axis=1))])
        ay=np.array([-ax[1],ax[0]])
        dirs=np.column_stack((ax,ay))
        box=xy@dirs
        minmax=np.percentile(box,(.6,99.4),axis=0)
        wid=minmax[1]-minmax[0]
        s,l=sorted(map(float,wid))
        center=base@dirs@minmax.mean(0)+n*d
        axis=ay if wid[1]>wid[0] else ax
        cell=np.clip(np.floor(4*(box-minmax[0])/np.maximum(wid,1e-8)).astype(int),0,3)
        coverage=len(np.unique(cell[:,0]+4*cell[:,1]))/16
        ht=dt-float(nt@center)
        rr=residual(chosen,n,d)
        rms=float(np.sqrt(np.mean(rr*rr)))
        deg=angle(n,nt)
        err=abs(s-es)/es+abs(l-el)/el
        score=npts/len(obj)-.40*err-.011*abs(ht-expected)-.025*rms
        info=dict(top_support=npts,support=npts,top_support_fraction=npts/len(obj),
                  top_residual_mm=rms,residual_mm=rms,top_table_angle_deg=deg,angle_deg=deg,
                  top_height_above_table_mm=ht,top_coverage_fraction=coverage,
                  top_normal_camera=n.tolist())
        if not (lo*es<=s<=hi*es and lo*el<=l<=hi*el and low<=ht<=high and coverage>=.69):
            if bad is None or score>bad[0]:
                bad=score,(s,l),info
            continue
        if best is None or score>best[0]:
            best=score,center,(s,l),base,axis,dirs,minmax,n,d,info
    if best is None:
        if bad is not None:
            diagnostics.update(bad[2],rejected_dimensions_mm=bad[1])
            return fail("unsupported_top_footprint")
        return fail("insufficient_top_plane_support")
    _,cen,dims,base,axis,dirs,extents,n,d,info=best
    xy_corners=np.array([[extents[0,0],extents[0,1]],
                         [extents[1,0],extents[0,1]],
                         [extents[1,0],extents[1,1]],
                         [extents[0,0],extents[1,1]]])
    corners=xy_corners @ (base @ dirs).T + n*d
    qr=residual(obj,n,d)
    # Sign is along the oriented down normal; geometric counts, not semantic labels.
    lower=qr>tol
    upper=qr<(-tol)
    diagnostics.update(info, top_body_plane_offset_mm=d,
                       above_body_plane_in_roi=int(upper.sum()),
                       below_body_plane_in_roi=int(lower.sum()),
                       near_body_plane_in_roi=int((~(upper | lower)).sum()),
                       plate_separation_tolerance_mm=tol)
    yaw=(math.degrees(math.atan2(float(axis[1]),float(axis[0])))+sym/2)%sym-sym/2
    result.update(ok=True,center_camera_mm=cen.tolist(),dimensions_mm=dims,yaw_deg=yaw,
                  long_axis_camera=(base@axis).tolist(),corners_camera_mm=corners.tolist())
    return result
