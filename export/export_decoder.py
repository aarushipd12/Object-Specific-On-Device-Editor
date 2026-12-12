import sys, functools, torch
repo, ckpt, out = sys.argv[1:4]
sys.path.insert(0, f"{repo}/scripts")
# The official script predates the new default exporter.
torch.onnx.export = functools.partial(torch.onnx.export, dynamo=False)
from export_onnx_model import run_export
run_export("vit_t", ckpt, out, opset=16, return_single_mask=False)
