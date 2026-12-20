"""Expose completed SHARP work units without changing any weights or operators.

The original Scan body becomes a reusable one-tile session. The existing depth
stripes become separate sessions with the same six-row halo and exact slices.
Only execution boundaries change; resolution and FP32 checkpoint stay intact.
"""
from copy import deepcopy
from pathlib import Path
import onnx
from onnx import helper, TensorProto


def split_progress(folder):
    folder = Path(folder)

    def export(model, name, targets, boundaries, extra_info=()):
        nodes = list(model.graph.node)
        providers = {v:i for i,n in enumerate(nodes) for v in n.output}
        params = {v.name:v for v in model.graph.initializer}
        info = {v.name:v for v in [*model.graph.input, *model.graph.output, *model.graph.value_info, *extra_info]}
        chosen, weights, feeds = set(), set(), set()
        def visit(v):
            if not v: return
            if v in boundaries: feeds.add(v); return
            if v in params: weights.add(v); return
            idx = providers[v]
            if idx in chosen: return
            chosen.add(idx)
            for dep in nodes[idx].input: visit(dep)
        for v in targets: visit(v)
        graph = helper.make_graph([nodes[i] for i in sorted(chosen)], name,
            [info[v] for v in sorted(feeds)], [info[v] for v in targets], [params[v] for v in sorted(weights)])
        result = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
        onnx.save(result, folder / f"{name}.onnx")
        return result

    patches = onnx.load(folder / "patches.onnx", load_external_data=False)
    scan = next(n for n in patches.graph.node if n.op_type == "Scan")
    body = deepcopy(next(a.g for a in scan.attribute if a.name == "body"))
    tile_info = helper.make_tensor_value_info(scan.input[0], TensorProto.FLOAT, [35,3,384,384])
    export(patches, "patches_prepare", [scan.input[0]], {"image"}, [tile_info])
    # Add the captured outer transpose nodes and tensors to the body, then prune
    # unused dependencies. In particular no full-weight copy is embedded here.
    step = deepcopy(patches)
    del step.graph.node[:]
    step.graph.node.extend([n for n in patches.graph.node if n is not scan and n.op_type != "Scan"])
    step.graph.node.extend(body.node)
    step.graph.initializer.extend(body.initializer)
    step.graph.input.extend(body.input)
    step.graph.output.extend(body.output)
    export(step, "patches_step", [v.name for v in body.output], {"tile_rgb"})

    scene = onnx.shape_inference.infer_shapes(onnx.load(folder / "scene.onnx", load_external_data=False))
    nodes = list(scene.graph.node)
    first = next(i for i,n in enumerate(nodes) if any(v.endswith("_strip0") for v in n.output))
    concat = next(n for n in nodes if n.op_type == "Concat" and list(n.input) == [f"depth_rows_{y}" for y in range(0,768,32)])
    end = nodes.index(concat)
    providers = {v:i for i,n in enumerate(nodes) for v in n.output}
    base = {v.name for v in scene.graph.input}
    live = sorted({v for n in nodes[first:] for v in n.input if v in providers and providers[v] < first})
    export(scene, "scene_prepare", live, base)
    for i,y in enumerate(range(0,768,32)):
        export(scene, f"depth_{i:02}", [f"depth_rows_{y}"], set(live))
    # Feed the 24 completed stripe tensors into the original decoder. Split
    # at live-tensor frontiers so last-use input tensors can be closed between
    # residual blocks instead of pinning 1.4 GiB for the entire decoder run.
    finish = export(scene, "scene_finish", [v.name for v in scene.graph.output], base | set(live) | set(concat.input))
    finish = onnx.shape_inference.infer_shapes(finish)
    for value in [*finish.graph.input, *finish.graph.output, *finish.graph.value_info]:
        for i,d in enumerate(value.type.tensor_type.shape.dim):
            if d.HasField("dim_param") or (d.HasField("dim_value") and d.dim_value == 0):
                d.ClearField("dim_value"); d.dim_param = f"dynamic_{i}"
    fn = list(finish.graph.node)
    fp = {v:i for i,n in enumerate(fn) for v in n.output}
    fb = {v.name for v in finish.graph.input}
    final = [v.name for v in finish.graph.output]
    # Boundaries follow existing decoder branches. No convolution is tiled
    # differently, approximated, quantized or replaced.
    cut_names = [
        "/predictor/feature_model/decoder/convs.4/Conv",
        "/predictor/feature_model/decoder/convs.3/Conv",
        "/predictor/feature_model/decoder/convs.2/Conv",
        "/predictor/feature_model/decoder/convs.1/Conv",
        "/predictor/feature_model/decoder/convs.0/Conv",
        "/predictor/feature_model/decoder/fusions.0/resnet1/residual/residual.0/Relu",
        "/predictor/feature_model/image_encoder/conv/Conv",
        "/predictor/feature_model/texture_head/texture_head.0/residual/residual.0/Constant",
        "/predictor/feature_model/geometry_head/geometry_head.0/residual/residual.0/Constant",
        "/predictor/prediction_head/geometry_prediction_head/Conv",
    ]
    cuts = sorted({next(i for i,n in enumerate(fn) if n.name == name) for name in cut_names}) + [len(fn)]
    front = fb
    finish_names = []
    for index,cut in enumerate(cuts):
        target = sorted({v for n in fn[cut:] for v in n.input if v in fp and fp[v] < cut}
                        | {v for v in final if fp[v] < cut})
        name = f"gaussians_{index:02}"
        export(finish, name, [v for v in target if v not in front], front)
        finish_names.append(name);front = fb | set(target)
    import json
    names = ["scene_prepare"] + [f"depth_{i:02}" for i in range(24)] + finish_names
    stages = []
    for name in names:
        m = onnx.load(folder / f"{name}.onnx", load_external_data=False)
        if name == "scene_prepare": label,begin,done = "准备精细深度",69,75
        elif name.startswith("depth_"):
            i = int(name.split("_")[1]);label,begin,done = f"重建深度 {i+1} / 24",75+i*13//24,75+(i+1)*13//24
        else:
            i = finish_names.index(name);label,begin,done = f"重建高斯 {i+1} / {len(finish_names)}",88+i*5//len(finish_names),88+(i+1)*5//len(finish_names)
        stages.append(dict(name=name, label=label, begin=begin, completed=done,
            inputs=[v.name for v in m.graph.input], outputs=[v.name for v in m.graph.output]))
    manifest = dict(patchOutputs=list(scan.output), patchShapes=[[d.dim_value for d in v.type.tensor_type.shape.dim] for v in patches.graph.output], stages=stages)
    (folder / "execution.json").write_text(json.dumps(manifest))
    return list(scan.output)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument("folder", type=Path)
    split_progress(parser.parse_args().folder)
