"""LAN photo-to-3D jobs API. Run with ./start.sh from this directory."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('SPATIAL_DATA_DIR', str(ROOT / 'data')))
MODEL = Path(os.environ.get('SHARP_CHECKPOINT', str(ROOT / 'models/sharp_2572gikvuh.pt')))
DEVICE = os.environ.get('SHARP_DEVICE', 'auto')
PHONE_CPU = os.environ.get('SPATIAL_PHONE_CPU') == '1'
MAX_UPLOAD = 25 * 1024 * 1024
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix='sharp')
LOCK = threading.RLock()
RUNNING: dict[str, subprocess.Popen] = {}
STAGES = {'scan_reconstructing':'逐帧重建空间','scan_fusing':'校准尺度并融合场景','queued':'等待前面的任务', 'loading_model':'加载 3D 模型', 'reconstructing':'从照片重建 3D', 'unprojecting':'生成空间高斯', 'aligning_floor':'摆正地面并压缩', 'ready':'转换完成', 'failed':'转换失败', 'cancelled':'已取消'}
Image.MAX_IMAGE_PIXELS = 40_000_000


def folder_for(job_id):
    if not re.fullmatch('[0-9a-f]{32}', job_id): raise HTTPException(404, '任务不存在')
    folder = DATA / job_id
    if not (folder/'job.json').exists(): raise HTTPException(404, '任务不存在')
    return folder


def update(folder, **fields):
    with LOCK:
        dest=folder/'job.json'
        data=json.loads(dest.read_text()) if dest.exists() else {}
        data.update(fields); data['updatedAt']=time.time()
        tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(data, ensure_ascii=False)); tmp.replace(dest)
        return data


def status_of(folder):
    with LOCK:
        data=json.loads((folder/'job.json').read_text())
        if data['status']=='running' and (folder/'phase.json').exists():
            try: data.update(json.loads((folder/'phase.json').read_text()))
            except (ValueError,OSError): pass
    data['message']=STAGES.get(data.get('stage',data['status']), data['status'])
    data['downloadUrl']=f"/jobs/{data['id']}/result" if data['status']=='ready' else None
    return data


def execute(job_id):
    folder=DATA/job_id
    with LOCK:
        if status_of(folder)['status']=='cancelled': return
        update(folder,status='running',stage='loading_model',progress=5)
    try:
        cmd=[sys.executable, '-u', str(ROOT/'worker.py'), str(folder), '--checkpoint',str(MODEL),'--budget',str(status_of(folder)['points']),'--device',DEVICE]
        if PHONE_CPU:
            cmd.extend(['--serial-tiles'])
        with (folder/'worker.log').open('w') as log:
            with LOCK:
                if status_of(folder)['status']=='cancelled': return
                process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUNBUFFERED':'1','PYTORCH_ENABLE_MPS_FALLBACK':'1'})
                RUNNING[job_id]=process
            try: code=process.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(); raise RuntimeError('转换超过一小时，请降低质量重试')
        if status_of(folder)['status']=='cancelled': return
        if code == -9 and PHONE_CPU:
            raise RuntimeError('手机系统终止了推理进程，可能是内存不足或后台限制。请查看 Termux 日志。')
        if code != 0:
            tail=(folder/'worker.log').read_text(errors='replace')[-2000:]
            raise RuntimeError('3D 转换失败。'+tail)
        with zipfile.ZipFile(folder/'scene.zip','w',zipfile.ZIP_DEFLATED) as archive:
            for name in ('scene.spz','scene.json','photo.jpg'):
                archive.write(folder/name,name)
        with LOCK:
            if status_of(folder)['status']=='cancelled': return
            update(folder,status='ready',stage='ready',progress=100,error=None)
        # Raw inference files are rebuildable and huge; keep only the finished
        # SPZ, metadata, source photo and log in each job.
        for name in ('raw.ply','scene.ply'):
            (folder/name).unlink(missing_ok=True)
    except Exception as exc:
        if status_of(folder)['status']!='cancelled': update(folder,status='failed',stage='failed',error=str(exc),progress=0)
    finally:
        with LOCK: RUNNING.pop(job_id,None)


@asynccontextmanager
async def lifespan(app):
    DATA.mkdir(exist_ok=True,parents=True)
    for path in DATA.glob('*/job.json'):
        try:
            data=json.loads(path.read_text())
            if data['status'] in ('queued','running'): update(path.parent,status='failed',stage='failed',error='服务已重新启动，请重试')
        except (OSError,ValueError,KeyError): pass
    yield


app=FastAPI(title='回忆定格',version='1.0.0',lifespan=lifespan)

@app.get('/health')
def health():
    dependencies=all(importlib.util.find_spec(m) for m in ('sharp','torch','torchvision','numpy','scipy','plyfile','cv2'))
    model_ready=MODEL.is_file() and MODEL.stat().st_size > 2_000_000_000
    return {'ok':True,'ready':bool(dependencies and model_ready),'sharp':bool(dependencies),'modelReady':model_ready,'version':'0.2.0','runningJobs':len(RUNNING),'scanSupported':not PHONE_CPU,'engine':'android-cpu' if PHONE_CPU else 'computer'}

@app.get('/', response_class=HTMLResponse)
def home():
    return (ROOT/'portal.html').read_text()

@app.get('/download/android')
def apk():
    path=ROOT.parent/'android/app/build/outputs/apk/debug/app-debug.apk'
    if not path.exists(): raise HTTPException(404,'APK 尚未构建')
    return FileResponse(path,media_type='application/vnd.android.package-archive',filename='回忆定格-1.0.0.apk',headers={'Cache-Control':'no-store'})

@app.post('/jobs',status_code=202)
async def create_job(photo: UploadFile=File(...), points: int=Form(120000)):
    if not health()['ready']: raise HTTPException(503,'SHARP 模型尚未就绪，请稍后重试')
    if points not in (60000,120000,180000,200000,400000): raise HTTPException(422,'points 必须是 60000、120000 或 400000（兼容旧版精细档 180000 / 200000）')
    # Preserve the installed app's preset values while upgrading its server budget.
    fine = points in (180000,200000,400000)
    if fine: points = 400000
    blob=bytearray()
    while chunk:=await photo.read(1024*1024):
        blob.extend(chunk)
        if len(blob)>MAX_UPLOAD: raise HTTPException(413,'照片不能超过 25 MB')
    try:
        with Image.open(io.BytesIO(blob)) as source:
            source.load()
            # Same EXIF orientation and 35mm focal conventions as
            # ml-sharp-web/src/lib/focal.ts. Preserve focal metadata after resize.
            exif=source.getexif(); sub=exif.get_ifd(0x8769)
            f35=sub.get(41989,exif.get(41989))
            fmm=sub.get(37386,exif.get(37386))
            focal=float(f35) if f35 and float(f35)>=1 else (float(fmm) if fmm else 30.0)
            if focal<10: focal*=8.4
            image=ImageOps.exif_transpose(source).convert('RGB')
            side = 3072 if fine else 2048
            image.thumbnail((side,side),Image.Resampling.LANCZOS)
            metadata=Image.Exif(); metadata[0x8769]={41989:int(round(focal))}
            job_id=uuid.uuid4().hex; folder=DATA/job_id; folder.mkdir(parents=True)
            if fine:
                image.save(folder/'photo.jpg',quality=98,subsampling=0,exif=metadata)
            else:
                image.save(folder/'photo.jpg',quality=95,exif=metadata)
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError): raise HTTPException(415,'无法读取照片，请选择 JPG、PNG 或 WebP 图片')
    update(folder,id=job_id,status='queued',stage='queued',progress=0,points=points,createdAt=time.time(),error=None)
    POOL.submit(execute,job_id)
    return status_of(folder)

@app.post('/jobs/scan',status_code=202)
async def create_scan(frames: list[UploadFile]=File(...), manifest: str=Form(...), points: int=Form(120000)):
    if not health()['ready']:raise HTTPException(503,'SHARP 模型尚未就绪，请稍后重试')
    if PHONE_CPU:raise HTTPException(422,'全景扫描需要连接电脑生成')
    if points not in (60000,120000,400000):raise HTTPException(422,'请选择有效的高斯预算')
    from fuse import validate_manifest
    try:
        if len(manifest)>4_000_000:raise ValueError('扫描元数据过大')
        data=validate_manifest(json.loads(manifest))
        if len(frames)!=len(data['frames']):raise ValueError('关键帧数量与位姿记录不一致')
    except (ValueError,TypeError,KeyError,OverflowError) as exc:raise HTTPException(422,str(exc))
    job_id=uuid.uuid4().hex;folder=DATA/job_id;folder.mkdir(parents=True)
    (folder/'frames').mkdir();total=0
    try:
        for i,upload in enumerate(frames):
            blob=bytearray()
            while chunk:=await upload.read(1024*1024):
                blob.extend(chunk);total+=len(chunk)
                if len(blob)>MAX_UPLOAD or total>160*1024*1024:raise HTTPException(413,'扫描图片超过 160 MB 或单帧超过 25 MB')
            with Image.open(io.BytesIO(blob)) as source:
                source.load()
                if source.size!=(data['frames'][i]['width'],data['frames'][i]['height']):raise HTTPException(422,'图片尺寸与相机内参记录不一致')
                # Never auto-rotate or resize a calibrated frame without updating K.
                if source.getexif().get(274,1)!=1:raise HTTPException(422,'扫描关键帧必须已归一化方向')
                source.convert('RGB').save(folder/data['frames'][i]['image'],quality=97,subsampling=0)
        (folder/'frames.json').write_text(json.dumps(data,ensure_ascii=False))
    except HTTPException:
        import shutil
        shutil.rmtree(folder,ignore_errors=True);raise
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):
        import shutil
        shutil.rmtree(folder,ignore_errors=True);raise HTTPException(415,'无法读取扫描关键帧')
    update(folder,id=job_id,kind='scan',status='queued',stage='queued',progress=0,points=points,frameCount=len(frames),createdAt=time.time(),error=None)
    POOL.submit(execute,job_id)
    return status_of(folder)

@app.get('/jobs/{job_id}')
def job_status(job_id: str): return status_of(folder_for(job_id))

@app.post('/jobs/{job_id}/cancel')
def cancel(job_id: str):
    folder=folder_for(job_id)
    with LOCK:
        if status_of(folder)['status'] in ('queued','running'):
            update(folder,status='cancelled',stage='cancelled',progress=0)
            if job_id in RUNNING: RUNNING[job_id].terminate()
    return status_of(folder)

@app.get('/jobs/{job_id}/result')
def result(job_id: str):
    folder=folder_for(job_id)
    if status_of(folder)['status']!='ready': raise HTTPException(409,'场景尚未转换完成')
    return FileResponse(folder/'scene.zip',media_type='application/zip',filename='memory-'+job_id[:8]+'.zip')
