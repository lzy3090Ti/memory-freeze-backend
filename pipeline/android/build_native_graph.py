"""Make the native CPU graph read the pinned Apple checkpoint as external tensor data.

Input export from https://ml-sharp.quassum.com/sharp_web_predictor.onnx .
No model weights need to be copied or transposed on the phone.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import torch
from torch._subclasses.fake_tensor import FakeTensorMode


def attach_checkpoint(model, checkpoint):
    with FakeTensorMode():
        state = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    uses = {value: node for node in model.graph.node for value in node.input}
    transpose = []
    for tensor in model.graph.initializer:
        if not tensor.external_data:
            continue
        name = tensor.name.removeprefix("predictor.")
        if name not in state:
            node = uses[tensor.name]
            assert node.op_type == "MatMul" and tensor.name.startswith("onnx::MatMul")
            name = node.name.split("/encoder/", 1)[1].removesuffix("/MatMul").replace("/", ".")
            name = "monodepth_model.monodepth_predictor.encoder." + name + ".weight"
            original = tensor.name
            tensor.name = name + "_storage"
            tensor.dims.reverse()
            transpose.append(helper.make_node("Transpose", [tensor.name], [original], perm=[1, 0]))
        data = state[name]
        assert list(data.shape) == list(tensor.dims) and data.is_contiguous()
        offset = data.untyped_storage()._checkpoint_offset + data.storage_offset() * data.element_size()
        del tensor.external_data[:]
        for key, value in dict(location=checkpoint.name, offset=offset, length=data.nbytes).items():
            tensor.external_data.add(key=key, value=str(value))
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(transpose + nodes)


def serialize_tiles(model):
    prefix = "/predictor/monodepth_model/encoder/patch_encoder/"
    nodes = list(model.graph.node)
    encoder = [n for n in nodes if n.name.startswith(prefix)]
    outputs = {v for n in encoder for v in n.output}
    taps = sorted(outputs.intersection(v for n in nodes if not n.name.startswith(prefix) for v in n.input))
    assert len(taps) == 3
    tiles = encoder[0].input[0]
    axis = numpy_helper.from_array(np.array([0], dtype="int64"), "tile_axis")
    body_nodes = [helper.make_node("Unsqueeze", ["tile_rgb", axis.name], ["tile_batch"])]
    for n in encoder:
        for i, value in enumerate(n.input):
            if value == tiles:
                n.input[i] = "tile_batch"
        if n.op_type == "Constant":
            t = n.attribute[0].t
            a = numpy_helper.to_array(t)
            if a.dtype == np.int64 and a.ndim == 1 and a.size and a[0] == 35:
                a = a.copy()
                a[0] = 1
                t.CopyFrom(numpy_helper.from_array(a))
        body_nodes.append(n)
    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
    scan_outputs = []
    for idx, tap in enumerate(taps):
        result = f"feature_{idx}"
        inner = tap + "_tile"
        for n in encoder:
            for slot, val in enumerate(n.output):
                if val == tap:
                    n.output[slot] = inner
            for slot, val in enumerate(n.input):
                if val == tap:
                    n.input[slot] = inner
        body_nodes.append(helper.make_node("Squeeze", [inner, axis.name], [result]))
        scan_outputs.append(info(result, [1024, 24, 24] if tap.endswith("/Transpose_output_0") else [577, 1024]))
    body = helper.make_graph(body_nodes, "single_patch", [info("tile_rgb", [3, 384, 384])], scan_outputs, [axis])
    scan = helper.make_node("Scan", [tiles], taps, name="SerialTileEncoder", body=body, num_scan_inputs=1)
    result = []
    for n in nodes:
        if n is encoder[0]:
            result.append(scan)
        if not n.name.startswith(prefix):
            result.append(n)
    del model.graph.node[:]
    model.graph.node.extend(result)


def stripe_depth(model):
    """The final depth residuals and head are spatially local. Preserve a six-row halo."""
    from copy import deepcopy
    nodes = list(model.graph.node)
    names = [n.name for n in nodes]
    start = names.index("/predictor/monodepth_model/decoder/fusions.0/resnet1/residual/residual.0/Relu")
    end = names.index("/predictor/monodepth_model/head/head.5/Relu") + 1
    block = nodes[start:end]
    outputs = {v for n in block for v in n.output}
    inputs = sorted({v for n in block for v in n.input if v.startswith("/") and v not in outputs})
    assert len(inputs) == 2 and outputs.intersection(v for n in nodes[end:] for v in n.input) == {block[-1].output[0]}
    result = []
    cuts = []
    def const(n):
        key = f"strip_index_{n}"
        if key not in added:
            model.graph.initializer.append(numpy_helper.from_array(np.array([n], dtype=np.int64), key))
            added.add(key)
        return key
    added = set()
    for y in range(0, 768, 32):
        lo, hi = max(0, y-6), min(768, y+32+6)
        aliases = {}
        for v in inputs:
            aliases[v] = f"{v}_strip{y}"
            result.append(helper.make_node("Slice", [v, const(lo), const(hi), const(2)], [aliases[v]]))
        for n in block:
            copy = deepcopy(n)
            copy.name += f"_strip{y}"
            for i, v in enumerate(n.input):
                copy.input[i] = aliases.get(v, v)
            for i, v in enumerate(n.output):
                aliases[v] = copy.output[i] = f"{v}_strip{y}"
            result.append(copy)
        cut = f"depth_rows_{y}"
        result.append(helper.make_node("Slice", [aliases[block[-1].output[0]], const(2*(y-lo)),
                                                const(2*(y+32-lo)), const(2)], [cut]))
        cuts.append(cut)
    result.append(helper.make_node("Concat", cuts, [block[-1].output[0]], axis=2))
    del model.graph.node[:]
    model.graph.node.extend(nodes[:start] + result + nodes[end:])


def write_stages(model, folder):
    # The three sessions own disjoint large parameter sets. Intermediate feature tensors
    # stay native and are passed to the next session without a Java array conversion.
    nodes = list(model.graph.node)
    providers = {v:i for i,n in enumerate(nodes) for v in n.output}
    initializers = {t.name:t for t in model.graph.initializer}
    scan = next(n for n in nodes if n.op_type == "Scan")
    patch = list(scan.output)
    overview = "/predictor/monodepth_model/encoder/image_encoder/Transpose_output_0"
    info = {v.name:v for v in [*model.graph.input, *model.graph.output]}
    for v in patch + [overview]:
        shape = [35, 577, 1024] if "blocks." in v else [35 if v in patch else 1, 1024, 24, 24]
        info[v] = helper.make_tensor_value_info(v, TensorProto.FLOAT, shape)
    def export(name, targets, boundaries):
        selected, params, feeds = set(), set(), set()
        def visit(v):
            if not v: return
            if v in boundaries: feeds.add(v); return
            if v in initializers: params.add(v); return
            idx = providers[v]
            if idx in selected: return
            selected.add(idx)
            n = nodes[idx]
            for i in n.input: visit(i)
            if n.op_type == "Scan":
                g = next(a.g for a in n.attribute if a.name == "body")
                local = {v for child in g.node for v in child.output} | {i.name for i in g.input} | {i.name for i in g.initializer}
                for dep in {i for child in g.node for i in child.input} - local:
                    visit(dep)
        for t in targets: visit(t)
        graph = helper.make_graph([nodes[i] for i in sorted(selected)], name, [info[v] for v in sorted(feeds)],
                                  [info[v] for v in targets], [initializers[k] for k in sorted(params)])
        m = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
        onnx.save(m, folder / (name+".onnx"))
    base = {v.name for v in model.graph.input}
    folder.mkdir(exist_ok=True, parents=True)
    export("patches", patch, base)
    export("overview", [overview], base)
    export("scene", [v.name for v in model.graph.output], base | set(patch) | {overview})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("web_graph", "checkpoint", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if hashlib.sha256(args.web_graph.read_bytes()).hexdigest() != "0b4fe997707309598bbfb6393f9700d8bf537fbedfc979356827e31e6b9c7139":
        raise ValueError("Unexpected upstream graph")
    model = onnx.load(args.web_graph, load_external_data=False)
    attach_checkpoint(model, args.checkpoint)
    serialize_tiles(model)
    stripe_depth(model)
    write_stages(model, args.output)
    from split_progress import split_progress
    split_progress(args.output)
