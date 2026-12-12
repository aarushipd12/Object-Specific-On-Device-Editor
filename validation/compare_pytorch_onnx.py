import sys, numpy as np, onnxruntime as ort
from PIL import Image
from mobile_sam import sam_model_registry, SamPredictor
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

ckpt, enc_path, dec_path, img_path = sys.argv[1:5]

print("Loading input image...")
img = np.array(Image.open(img_path).convert("RGB"))
H, W = img.shape[:2]
print("Image dimensions:", H, W)

print("Loading PyTorch model...")
p = SamPredictor(sam_model_registry["vit_t"](checkpoint=ckpt).eval())

print("Running PyTorch image encoder...")
p.set_image(img)
print("PyTorch image encoder completed.")

cpu = ["CPUExecutionProvider"]

options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1

print("Loading ONNX encoder...")
enc = ort.InferenceSession(enc_path, sess_options=options, providers=cpu)

print("Loading ONNX decoder...")
dec = ort.InferenceSession(dec_path, sess_options=options, providers=cpu)

print("Preprocessing image for ONNX...")
x = p.transform.apply_image(img).transpose(2, 0, 1)[None].astype(np.float32)

print("Running ONNX image encoder...")
emb = enc.run(None, {"image": x})[0]
print("ONNX image encoder completed.")

print("embedding max abs diff:", np.abs(emb - p.get_image_embedding().numpy()).max())

def onnx_predict(points=(), labels=(), box=None, size=(H, W), low_res=None):
    c = np.array(points, float).reshape(-1, 2)
    l = np.array(labels, float)
    if box is None:                      # padding point (0,0), label -1
        c, l = np.vstack([c, [0, 0]]), np.append(l, -1)
    else:                                # box corners: labels 2 and 3
        c = np.vstack([c, np.array(box, float).reshape(2, 2)])
        l = np.append(l, [2, 3])
    c = p.transform.apply_coords(c, (H, W))
    mask = np.zeros((1, 1, 256, 256), np.float32) if low_res is None else low_res
    return dec.run(None, {
        "image_embeddings": emb,
        "point_coords": c[None].astype(np.float32),
        "point_labels": l[None].astype(np.float32),
        "mask_input": mask.astype(np.float32),
        "has_mask_input": np.array([low_res is not None], np.float32),
        "orig_im_size": np.array(size, np.float32)})

def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)

def at(fx, fy):
    return [fx * W, fy * H]

box = at(.25, .25) + at(.67, .82)
cases = {
    "1 point": dict(points=[at(.43, .47)], labels=[1]),
    "pos + neg": dict(points=[at(.29, .31), at(.43, .47)], labels=[1, 0]),
    "box": dict(box=box),
    "box + neg": dict(box=box, points=[at(.43, .47)], labels=[0]),
}
for name, kw in cases.items():
    print(f"\nTesting: {name}")
    print("Running PyTorch prediction...")
    m, s, low = p.predict(
        np.array(kw["points"]) if "points" in kw else None,
        np.array(kw["labels"]) if "labels" in kw else None,
        np.array(kw["box"]) if "box" in kw else None)
    print("Running ONNX prediction...")
    om, os_, olow = onnx_predict(**kw)
    i, k = 1 + os_[0, 1:].argmax(), s.argmax()
    print(f"{name:10s} IoU={iou(om[0, i] > 0, m[k]):.4f} "
          f"score diff={np.abs(os_[0, 1:] - s).max():.1e}")
    if name == "1 point":
        # display-sized output
        sh, sw = round(H / 2), round(W / 2)
        small = onnx_predict(size=(sh, sw), **kw)[0][0, i] > 0
        ref = np.array(Image.fromarray(m[k]).resize((sw, sh), Image.NEAREST))
        print(f"half-size  IoU={iou(small, ref):.4f}")
        # refinement with previous low-res logits
        more = dict(points=[at(.43, .47), at(.29, .31)], labels=[1, 1])
        rm, rs, _ = p.predict(np.array(more["points"]), np.array(more["labels"]),
                              mask_input=low[k:k+1], multimask_output=True)
        om2, os2, _ = onnx_predict(low_res=olow[:, i:i+1], **more)
        j = 1 + os2[0, 1:].argmax()
        print(f"refine     IoU={iou(om2[0, j] > 0, rm[rs.argmax()]):.4f}")
