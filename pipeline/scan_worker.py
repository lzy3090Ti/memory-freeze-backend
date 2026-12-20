"""Serial multi-view SHARP inference. One model load, one prediction in memory."""
from pathlib import Path
import gc
import json
import os
import shutil
from worker import phase


def run(folder:Path,checkpoint:Path,budget:int,device:str):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from sharp.models import PredictorParams,create_predictor
    from sharp.utils.gaussians import unproject_gaussians,save_ply
    from fuse import validate_manifest,fuse_folder
    manifest=validate_manifest(json.loads((folder/'frames.json').read_text()))
    if device=='auto':device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    torch.set_num_threads(min(4,os.cpu_count() or 2))
    phase(folder,'loading_model',5)
    state=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
    with torch.device('meta'):model=create_predictor(PredictorParams())
    model.load_state_dict(state,assign=True);del state
    model.eval().to(device)
    # Row-wise large convolutions and serial encoder tiles bound CPU scratch RAM.
    if device=='cpu':
        from android.low_memory import configure
        configure(model)
    with torch.inference_mode():
        for i,frame in enumerate(manifest['frames']):
            phase(folder,'scan_reconstructing',int(10+65*i/len(manifest['frames'])))
            image=np.asarray(Image.open(folder/frame['image']).convert('RGB')).copy()
            height,width=image.shape[:2];size=1536
            rgb=torch.from_numpy(image).to(device).float().permute(2,0,1)[None]/255
            rgb=F.interpolate(rgb,(size,size),mode='bilinear',align_corners=True)
            pred=model(rgb,torch.tensor([frame['fx']/width],dtype=torch.float32,device=device))
            K=torch.tensor([[frame['fx']*size/width,0,frame['cx']*size/width,0],
                            [0,frame['fy']*size/height,frame['cy']*size/height,0],
                            [0,0,1,0],[0,0,0,1]],dtype=torch.float32,device=device)
            if device=='cpu':
                from android.low_memory import unproject_in_chunks
                gaussians=unproject_in_chunks(pred,K,size)
            else:gaussians=unproject_gaussians(pred,torch.eye(4,device=device),K,(size,size))
            save_ply(gaussians,frame['fx'],(height,width),folder/f'frame_{i:03d}.ply')
            del pred,gaussians,rgb,image
            gc.collect()
            if device=='mps':torch.mps.empty_cache()
            if device=='cuda':torch.cuda.empty_cache()
    del model;gc.collect()
    if device=='mps':torch.mps.empty_cache()
    if device=='cuda':torch.cuda.empty_cache()
    phase(folder,'scan_fusing',80)
    fuse_folder(folder,budget)
    shutil.copyfile(folder/manifest['frames'][0]['image'],folder/'photo.jpg')
    for file in folder.glob('frame_*.ply'):file.unlink()
    phase(folder,'ready',100)
