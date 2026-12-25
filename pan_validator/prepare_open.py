"""One-time conversion of checksum-pinned OpenCV YuNet and Intel retail weights."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

BASE = Path(__file__).resolve().parent
SOURCE = BASE.parent / ".bench" / "open-weights"
DEST = BASE / "models" / "permissive"
YUNET = "face_detection_yunet_2023mar.onnx"
INTEL = "age-gender-recognition-retail-0013"
HASHES = {
    YUNET: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    INTEL+".xml": "ab3efa2de0566ceba6e1b3c55774ad9e93e71f9be81506df90d4e7a8055aa98673211af6ef91d848d78849c0cdcb72bc",
    INTEL+".bin": "a84d760d1d287b7105879c5e93cf5ebd6cbbd34fa809068b118c6adefc62448fefd8d06322dd2266f5ed98b8dd3901fc",
}


def read(name):
    raw = (SOURCE / name).read_bytes()
    hash_fn = hashlib.sha256 if name == YUNET else hashlib.sha384
    if hash_fn(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"Source checksum mismatch for {name}")
    return raw


def yunet(size=128):
    model = onnx.load_from_string(read(YUNET))
    g = model.graph
    del g.value_info[:]
    g.input[0].CopyFrom(h.make_tensor_value_info("input", T.FLOAT, ["B", 3, size, size]))
    del g.output[9:]
    for out in g.output:
        tag, stride = out.name.split("_")
        shape = ["B", (size // int(stride)) ** 2, 4 if tag == "bbox" else 1]
        out.CopyFrom(h.make_tensor_value_info(out.name, T.FLOAT, shape))
    # Drop unused landmark heads, leaving scores and box regression unchanged.
    needed = {out.name for out in g.output}
    for i in reversed(range(len(g.node))):
        if needed.intersection(g.node[i].output):
            needed.update(g.node[i].input)
        else:
            del g.node[i]
    for i in reversed(range(len(g.initializer))):
        t = g.initializer[i]
        if t.name not in needed:
            del g.initializer[i]
        elif t.name in {"290", "362"}:
            shape = nh.to_array(t).copy()
            shape[0] = 0
            t.CopyFrom(nh.from_array(shape, t.name))
    model.doc_string = ("Modified OpenCV YuNet March 2023, MIT, Copyright 2020 Shiqi Yu. "
                        "Batched input, changed spatial dimensions, omitted landmark heads.")
    return model


def intel():
    # Translate just the ancestors of prob. The age branch is never exported.
    root = ET.fromstring(read(INTEL + ".xml"))
    weights = read(INTEL + ".bin")
    layers = {l.get("id"): l for l in root.findall("layers/layer")}
    edges = {}
    for edge in root.findall("edges/edge"):
        edges.setdefault(edge.get("to-layer"), {})[int(edge.get("to-port"))] = edge.get("from-layer")
    nodes, constants, done = [], [], set()

    def ints(value):
        return [int(v) for v in value.split(",")]

    def visit(key):
        if key in done:
            return
        layer = layers[key]
        op = layer.get("type")
        data = layer.find("data")
        args = [edges[key][i] for i in sorted(edges.get(key, {}))]
        for arg in args:
            visit(arg)
        if op == "Const":
            shape = ints(data.get("shape"))
            arr = np.frombuffer(weights, "<f4", int(data.get("size"))//4,
                                int(data.get("offset"))).reshape(shape)
            constants.append(nh.from_array(arr, key))
        elif op != "Parameter":
            attrs = {}
            if op in ("Convolution", "MaxPool"):
                attrs["pads"] = ints(data.get("pads_begin")) + ints(data.get("pads_end"))
                attrs["strides"] = ints(data.get("strides"))
                attrs["dilations"] = ints(data.get("dilations"))
            if op == "MaxPool":
                attrs.update(kernel_shape=ints(data.get("kernel")),
                             ceil_mode=int(data.get("rounding_type") == "ceil"))
            if op == "SoftMax":
                attrs["axis"] = int(data.get("axis"))
            translated = {"Convolution": "Conv", "ReLU": "Relu", "SoftMax": "Softmax",
                          "Add": "Add", "MaxPool": "MaxPool"}[op]
            nodes.append(h.make_node(translated, args, [key], name=layer.get("name"), **attrs))
        done.add(key)

    prob, = [k for k, layer in layers.items() if layer.get("name") == "prob"]
    visit(prob)
    nodes.append(h.make_node("Flatten", [prob], ["prob"], axis=1))
    graph = h.make_graph(nodes, INTEL, [h.make_tensor_value_info("0", T.FLOAT, ["B", 3, 62, 62])],
                         [h.make_tensor_value_info("prob", T.FLOAT, ["B", 2])], constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    model.doc_string = ("Modified Intel age-gender-recognition-retail-0013. Apache-2.0. "
                        "Converted OpenVINO IR to ONNX, batched, retained only prob, flattened output.")
    return model


def export(model, name, fp16):
    if fp16:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        model = convert_float_to_float16(model, keep_io_types=True)
    g = model.graph
    inp = g.input[0]
    size = inp.type.tensor_type.shape.dim[2].dim_value
    orig = inp.name
    inp.CopyFrom(h.make_tensor_value_info("bgr", T.UINT8, ["B", size, size, 3]))
    staged = [h.make_node("Cast", ["bgr"], ["bgr_float"], to=T.FLOAT),
              h.make_node("Transpose", ["bgr_float"], [orig], perm=[0, 3, 1, 2])]
    pending = list(g.node)
    del g.node[:]
    g.node.extend(staged)
    available = {orig, ""} | {w.name for w in g.initializer}
    while pending:
        wait = []
        for n in pending:
            if set(n.input) <= available:
                g.node.append(n)
                available.update(n.output)
            else:
                wait.append(n)
        if len(wait) == len(pending):
            raise ValueError("Unresolved ONNX inputs")
        pending = wait
    precision = "fp16" if fp16 else "fp32"
    model.doc_string += f" Converted to {precision} with uint8 NHWC BGR input. See MODEL-LICENSES.md."
    onnx.checker.check_model(model)
    path = DEST / f"{name}_{precision}.onnx"
    onnx.save(model, path)
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for half in (False, True):
        export(yunet(), "yunet128", half)
        export(intel(), "retail62", half)
