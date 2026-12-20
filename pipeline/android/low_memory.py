"""CPU execution for the phone. The predictor still sees the full 1536px image."""

import torch
from torch import nn


def load_job_photo(path):
    """The upload endpoint already rotates the JPEG and writes its 35mm EXIF tag."""
    import math
    import numpy as np
    from PIL import Image
    with Image.open(path) as photo:
        focal_mm = photo.getexif().get_ifd(0x8769).get(41989, 30)
        focal_px = float(focal_mm) * math.hypot(*photo.size) / math.hypot(36, 24)
        return np.asarray(photo.convert("RGB")), focal_px


class SerialPatchEncoder(nn.Module):
    """Only the per-tile ViT is separable. SPN fusion and the decoder remain global."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def reshape_feature(self, tokens):
        return self.encoder.reshape_feature(tokens)

    def forward(self, tiles):
        # Preallocate once to avoid holding both a list of tile outputs and its concatenation.
        outputs = None
        taps = {}
        for i in range(tiles.shape[0]):
            image, layers = self.encoder(tiles[i:i + 1])
            if outputs is None:
                outputs = image.new_empty((tiles.shape[0], *image.shape[1:]))
                taps = {k: t.new_empty((tiles.shape[0], *t.shape[1:])) for k, t in layers.items()}
            outputs[i].copy_(image[0])
            for key, value in layers.items():
                taps[key][i].copy_(value[0])
        return outputs, taps


class RowConv(nn.Module):
    """Bound the im2col scratch space. Crop a one-pixel halo from each 3x3 strip."""
    def __init__(self, layer, scratch_bytes=64 << 20):
        super().__init__()
        self.layer = layer
        self.scratch_bytes = scratch_bytes

    def forward(self, x):
        height, width = x.shape[-2:]
        rows = max(1, self.scratch_bytes // (x.shape[0] * x.shape[1] * width * 9 * x.element_size()))
        if rows >= height:
            return self.layer(x)
        result = x.new_empty((x.shape[0], self.layer.out_channels, height, width))
        for y in range(0, height, rows):
            end = min(height, y + rows)
            top = max(y - 1, 0)
            tile = self.layer(x[:, :, top:min(height, end + 1), :])
            result[:, :, y:end].copy_(tile[:, :, y-top:end-top])
        return result


class RowUpsample(nn.Module):
    """A 2x2 transpose-convolution of stride two has no overlap between input rows."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        h, w = x.shape[-2:]
        if h < 192:
            return self.layer(x)
        out = x.new_empty((x.shape[0], self.layer.out_channels, h * 2, w * 2))
        for y in range(0, h, 32):
            end = min(y + 32, h)
            out[:, :, 2*y:2*end].copy_(self.layer(x[:, :, y:end]))
        return out


def configure(model):
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3) and layer.stride == layer.padding == layer.dilation == (1, 1):
            model.set_submodule(name, RowConv(layer))
        elif isinstance(layer, nn.ConvTranspose2d) and layer.kernel_size == layer.stride == (2, 2) and layer.padding == layer.output_padding == (0, 0) and layer.dilation == (1, 1):
            model.set_submodule(name, RowUpsample(layer))
    pyramid = model.monodepth_model.monodepth_predictor.encoder
    pyramid.patch_encoder = SerialPatchEncoder(pyramid.patch_encoder)
    return model


def unproject_in_chunks(pred, intrinsics, size, chunk_size=16384):
    from sharp.utils.gaussians import Gaussians3D, unproject_gaussians
    outputs = [torch.empty_like(field) for field in pred]
    identity = torch.eye(4, device=intrinsics.device)
    for start in range(0, pred.mean_vectors.shape[1], chunk_size):
        take = slice(start, start + chunk_size)
        part = Gaussians3D(*(field[:, take] for field in pred))
        metric = unproject_gaussians(part, identity, intrinsics, (size, size))
        for target, field in zip(outputs, metric):
            target[:, take].copy_(field)
    return Gaussians3D(*outputs)
