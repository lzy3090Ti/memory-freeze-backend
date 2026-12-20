"""Pose-aware experimental scan fusion. No screen-space single-photo pruning.

SHARP unproject() expects WORLD-TO-CAMERA extrinsics (verified in upstream
get_unprojection_matrix). We unproject once with identity, then transform the
camera-space means AND covariance orientation with T_ARCore @ diag(1,-1,-1,1).
ARCore poses alone do not measure predicted depth error: sparse tracked feature
observations supply metric depth correspondences for robust per-frame scaling.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from wim import plyio, spz

MAX_FRAMES = 36


def validate_manifest(data):
    if not isinstance(data, dict) or data.get('coordinateSystem') not in ('ARCore-world','monocular-world'):
        raise ValueError('coordinateSystem 必须为 ARCore-world 或 monocular-world')
    frames = data.get('frames')
    if not isinstance(frames, list) or not 3 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f'请提供 3–{MAX_FRAMES} 个带位姿的关键帧')
    names = set()
    for i, frame in enumerate(frames):
        expected = f'frames/frame_{i:03d}.jpg'
        if frame.get('image') != expected or expected in names:
            raise ValueError('关键帧必须按 frames/frame_000.jpg 顺序命名')
        names.add(expected)
        pose = np.asarray(frame.get('camera_to_world', []), dtype=float)
        if pose.size != 16 or not np.isfinite(pose).all():
            raise ValueError('camera_to_world 必须包含 16 个有限浮点数，列主序')
        pose = pose.reshape(4, 4, order='F')
        if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-4) or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=2e-3) or np.linalg.det(pose[:3,:3]) < .99:
            raise ValueError('相机位姿必须是有效刚体变换，不可包含缩放或反射')
        for field in ('width', 'height'):
            if not isinstance(frame.get(field), int) or not 32 <= frame[field] <= 4096:
                raise ValueError('关键帧宽高必须在 32–4096 像素之间')
        for field in ('fx', 'fy'):
            value = float(frame.get(field, frame.get('focal_px', 0)))
            if not np.isfinite(value) or not 10 <= value <= 20000:
                raise ValueError('关键帧缺少有效的像素焦距')
            frame[field] = value
        frame.setdefault('cx', frame['width']/2)
        frame.setdefault('cy', frame['height']/2)
        if not np.isfinite([frame['cx'],frame['cy'],frame.get('sharpness',0)]).all():
            raise ValueError('关键帧内参和清晰度必须为有限数值')
        depth = np.asarray(frame.get('sparse_depth', []), dtype=float)
        if depth.size and (depth.ndim != 2 or depth.shape[1] != 4 or len(depth) > 4000 or not np.isfinite(depth).all()):
            raise ValueError('sparse_depth 格式为 [u, v, depth_m, confidence]，最多 4000 条')
    if 'center' in data:
        center=np.asarray(data['center'],dtype=float)
        if center.shape!=(3,) or not np.isfinite(center).all():raise ValueError('center 必须是米制世界坐标三元组')
    return data


def metric_scale(v, frame):
    """Fit scale from image-space matched metric depth; never fit camera locations.

    Return calibration diagnostics so an uncertain result cannot masquerade as
    a validated 360-degree reconstruction.
    """
    samples = np.asarray(frame.get('sparse_depth', []), dtype=float).reshape(-1,4)
    if len(samples) < 8:
        raise ValueError('关键帧缺少可靠的真实深度，请缓慢扫描有纹理的物体后重试')
    xyz = plyio.positions(v)
    alpha = plyio.sigmoid(v['opacity'])
    valid = np.isfinite(xyz).all(1) & (xyz[:,2]>.1) & (alpha>.15)
    xyz = xyz[valid]
    uv = np.column_stack((frame['fx']*xyz[:,0]/xyz[:,2]+frame['cx'], frame['fy']*xyz[:,1]/xyz[:,2]+frame['cy']))
    if not len(uv):raise ValueError('关键帧没有可校准的高斯')
    distances, index = cKDTree(uv).query(samples[:,:2], k=1)
    good = (distances < max(frame['width'],frame['height'])*.008) & (samples[:,2]>.1) & (samples[:,2]<25) & (samples[:,3]>.35)
    ratios = samples[good,2]/xyz[index[good],2]
    if len(ratios)<8:raise ValueError('真实深度与预测图像的匹配不足，请增加物体纹理和光照')
    median = float(np.median(ratios));mad=float(np.median(np.abs(ratios-median)))
    inliers = np.abs(ratios-median)<max(.08*median,2.5*mad)
    if inliers.sum()<8 or inliers.mean()<.55 or mad/max(median,1e-6)>.3:
        raise ValueError('本次扫描深度不一致，请保持物体静止并缓慢移动')
    scale=float(np.median(ratios[inliers]))
    if not .02 <= scale <= 50:raise ValueError('预测尺度与真实空间差异过大，请重新扫描')
    return scale,dict(scale=scale,depthMatches=int(inliers.sum()),relativeMAD=mad/median)


def camera_to_world(v, frame, scale):
    pose=np.asarray(frame['camera_to_world'],dtype=float).reshape(4,4,order='F')
    rotation=pose[:3,:3] @ np.diag([1.,-1.,-1.])
    result=v.copy()
    xyz=plyio.positions(v)*scale @ rotation.T+pose[:3,3]
    for j,key in enumerate(('x','y','z')):result[key]=xyz[:,j]
    for key in ('scale_0','scale_1','scale_2'):result[key]+=np.log(scale)
    q=plyio.quat_mul(plyio.mat_to_quat(rotation),plyio.quats(v))
    for j in range(4):result[f'rot_{j}']=q[:,j]
    return result


def prune(v, budget, voxel=.008):
    """World-space coverage first. Prefer opaque, compact contributions in each
    voxel; keep different colors separate at an occlusion boundary. Memory is
    bounded by pruning after every frame, rather than concatenating all raw sets.
    """
    xyz=plyio.positions(v);alpha=plyio.sigmoid(v['opacity']);sizes=plyio.scales(v)
    valid=np.isfinite(xyz).all(1)&np.isfinite(sizes).all(1)&(sizes.max(1)<2)&(alpha>.06)&(np.abs(xyz).max(1)<500)
    v=v[valid];xyz=xyz[valid];alpha=alpha[valid];sizes=sizes[valid]
    if not len(v):raise ValueError('扫描没有生成有效空间数据')
    keys=np.floor(xyz/voxel).astype(np.int32)
    score=alpha/(1+sizes.max(1)*10)
    order=np.argsort(-score,kind='stable')
    _,first=np.unique(keys[order],axis=0,return_index=True)
    chosen=order[first]
    # Coarsen only the world coverage cells to fit the budget, not the geometry.
    cell=voxel
    while len(chosen)>budget:
        cell*=1.35
        _,first=np.unique(np.floor(xyz[order]/cell).astype(np.int32),axis=0,return_index=True)
        chosen=order[first]
    if len(chosen)<min(budget,len(v)):
        used=np.zeros(len(v),bool);used[chosen]=True
        extra=order[~used[order]][:budget-len(chosen)]
        chosen=np.concatenate((chosen,extra))
    return v[np.sort(chosen[:budget])].copy()


def export_world(v, folder, budget, manifest, calibrations):
    """ARCore is already gravity-aligned. Re-estimating gravity from one source
    image would destroy its metric frame. Only translate to the scanned floor.
    wim.spz takes CV-like right/down/forward, then flips y/z on disk.
    """
    xyz=plyio.positions(v)
    floor=float(manifest.get('floor_y',np.quantile(xyz[:,1],.02)))
    rotation=np.diag([1.,-1.,-1.])
    out=v.copy();positions=xyz @ rotation.T
    for j,key in enumerate(('x','y','z')):out[key]=positions[:,j]
    q=plyio.quat_mul(plyio.mat_to_quat(rotation),plyio.quats(v))
    for j in range(4):out[f'rot_{j}']=q[:,j]
    spz.write(folder/'scene.spz',out)
    center=np.median(xyz,axis=0)
    meta={'kind':'panorama','version':1,'coordinateSystem':manifest['coordinateSystem'],'scaleKnown':manifest.get('scaleKnown',manifest['coordinateSystem']=='ARCore-world'),'frameCount':len(manifest['frames']),
          'calibration':calibrations,'floorEstimated':'floor_y' not in manifest,
          'mobile':{'budget':budget,'count':len(out),'center':[float(center[0]),0,float(center[2])],
                    'floorY':floor,'coordinateSystem':'right-up-back','source':'SHARP + '+manifest['coordinateSystem'],
                    'pruning':'world-voxel','experimental':True}}
    (folder/'scene.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    return meta


def fuse_folder(folder, budget):
    manifest=validate_manifest(json.loads((folder/'frames.json').read_text()))
    merged=None;calibrations=[]
    for i,frame in enumerate(manifest['frames']):
        local=plyio.read(folder/f'frame_{i:03d}.ply').vertex
        scale,diagnostics=metric_scale(local,frame);calibrations.append(diagnostics)
        world=camera_to_world(local,frame,scale)
        world=prune(world,min(budget*2,400000))
        merged=world if merged is None else prune(np.concatenate((merged,world)),min(budget*3,800000))
    return export_world(prune(merged,budget),folder,budget,manifest,calibrations)
