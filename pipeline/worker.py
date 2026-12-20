"""Isolated inference worker. Exits after a job to release model/GPU memory."""
from pathlib import Path
import argparse
import gc
import json
import logging
import os
import time


def phase(folder, name, progress):
    p = folder / 'phase.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps({'stage': name, 'progress': progress}))
    tmp.replace(p)
    print(f'{name}: {progress}%', flush=True)


def run(folder, checkpoint, budget, device, serial_tiles=False):
    if (folder/'frames.json').exists():
        from scan_worker import run as run_scan
        return run_scan(folder,checkpoint,budget,device)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils.gaussians import unproject_gaussians, save_ply
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    phase(folder, 'loading_model', 10)
    # Memory-map the 2.8GB checkpoint; avoid a second initialized weight copy.
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
    with torch.device('meta'):
        model = create_predictor(PredictorParams())
    model.load_state_dict(state, assign=True)
    del state
    model.eval().to(device)
    if serial_tiles:
        from android.low_memory import configure
        configure(model)
    phase(folder, 'reconstructing', 25)
    if serial_tiles:
        from android.low_memory import load_job_photo
        image, focal = load_job_photo(folder / 'photo.jpg')
    else:
        from sharp.utils.io import load_rgb
        image, _, focal = load_rgb(folder / 'photo.jpg')
    height, width = image.shape[:2]
    with torch.inference_mode():
        rgb = torch.from_numpy(image.copy()).to(device).float().permute(2,0,1)[None] / 255
        size = 1536
        rgb = F.interpolate(rgb, (size,size), mode='bilinear', align_corners=True)
        disparity = torch.tensor([focal / width], device=device, dtype=torch.float32)
        # Full-precision default matches upstream SHARP. CUDA/MPS work without
        # any phone-side model installation.
        pred = model(rgb, disparity)
        phase(folder, 'unprojecting', 65)
        K = torch.tensor([[focal*size/width,0,size/2,0],[0,focal*size/height,size/2,0],[0,0,1,0],[0,0,0,1]], dtype=torch.float32, device=device)
        if serial_tiles:
            # The encoder is no longer needed. Bound SVD scratch space independently
            # of the full 1.18M-Gaussian scene before writing the common PLY format.
            del model
            gc.collect()
            from android.low_memory import unproject_in_chunks
            gaussians = unproject_in_chunks(pred, K, size)
        else:
            gaussians = unproject_gaussians(pred, torch.eye(4,device=device), K, (size,size))
        save_ply(gaussians, focal, (height,width), folder / 'raw.ply')
    if not serial_tiles:
        del model
    del pred, gaussians, rgb
    gc.collect()
    if device == 'mps': torch.mps.empty_cache()
    if device == 'cuda': torch.cuda.empty_cache()
    phase(folder, 'aligning_floor', 75)
    from mobile_pack import pack
    pack(folder / 'raw.ply', folder / 'photo.jpg', folder, budget)
    phase(folder, 'ready', 100)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=120000)
    parser.add_argument('--device', default='auto', choices=['auto','cpu','mps','cuda'])
    parser.add_argument('--serial-tiles', action='store_true')
    args=parser.parse_args()
    run(args.folder, args.checkpoint, args.budget, args.device, args.serial_tiles)
