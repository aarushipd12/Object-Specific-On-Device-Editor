import argparse
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from mobile_sam import SamPredictor, sam_model_registry


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare MobileSAM PyTorch predictions with ONNX predictions."
    )
    parser.add_argument("checkpoint", help="MobileSAM .pt checkpoint")
    parser.add_argument("encoder", help="Image encoder ONNX file")
    parser.add_argument("decoder", help="Prompt encoder and mask decoder ONNX file")
    parser.add_argument("images", help="An image file or a folder of images")
    parser.add_argument(
        "--output-dir", default="validation_results",
        help="Folder for masks and CSV summary (default: validation_results)",
    )
    parser.add_argument(
        "--positive-point", nargs=2, type=float, metavar=("X", "Y"),
        default=(0.43, 0.47),
        help="Positive point as fractions of image width and height (default: 0.43 0.47)",
    )
    parser.add_argument(
        "--negative-point", nargs=2, type=float, metavar=("X", "Y"),
        default=(0.29, 0.31),
        help="Negative point as fractions of image width and height (default: 0.29 0.31)",
    )
    return parser.parse_args()


def collect_images(source):
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {source}")
        return [source]
    if source.is_dir():
        images = sorted(
            path for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            return images
        raise ValueError(f"No supported images found in folder: {source}")
    raise FileNotFoundError(f"Image file or folder does not exist: {source}")


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def main():
    args = parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    image_paths = collect_images(args.images)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(image_paths)} image(s). Results: {output_dir.resolve()}")

    print("Loading PyTorch model...")
    predictor = SamPredictor(
        sam_model_registry["vit_t"](checkpoint=args.checkpoint).eval()
    )

    cpu = ["CPUExecutionProvider"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    print("Loading ONNX encoder and decoder...")
    encoder = ort.InferenceSession(args.encoder, sess_options=options, providers=cpu)
    decoder = ort.InferenceSession(args.decoder, sess_options=options, providers=cpu)

    rows = []
    for image_number, image_path in enumerate(image_paths, start=1):
        print(f"\n[{image_number}/{len(image_paths)}] {image_path}")
        img = np.array(Image.open(image_path).convert("RGB"))
        height, width = img.shape[:2]
        print(f"Image dimensions: {height} x {width}")

        predictor.set_image(img)
        x = predictor.transform.apply_image(img).transpose(2, 0, 1)[None].astype(np.float32)
        emb = encoder.run(None, {"image": x})[0]
        embedding_diff = float(
            np.abs(emb - predictor.get_image_embedding().numpy()).max()
        )
        print(f"embedding max abs diff: {embedding_diff:.3e}")

        def at(point):
            return [point[0] * width, point[1] * height]

        positive = at(args.positive_point)
        negative = at(args.negative_point)
        box = at((0.25, 0.25)) + at((0.67, 0.82))
        cases = {
            "1 point": dict(points=[positive], labels=[1]),
            "pos + neg": dict(points=[positive, negative], labels=[1, 0]),
            "box": dict(box=box),
            "box + neg": dict(box=box, points=[positive], labels=[0]),
        }

        def onnx_predict(points=(), labels=(), box=None, size=(height, width), low_res=None):
            coords = np.array(points, float).reshape(-1, 2)
            point_labels = np.array(labels, float)
            if box is None:
                coords, point_labels = (
                    np.vstack([coords, [0, 0]]), np.append(point_labels, -1)
                )
            else:
                coords = np.vstack([coords, np.array(box, float).reshape(2, 2)])
                point_labels = np.append(point_labels, [2, 3])
            coords = predictor.transform.apply_coords(coords, (height, width))
            mask_input = (
                np.zeros((1, 1, 256, 256), np.float32)
                if low_res is None else low_res
            )
            return decoder.run(None, {
                "image_embeddings": emb,
                "point_coords": coords[None].astype(np.float32),
                "point_labels": point_labels[None].astype(np.float32),
                "mask_input": mask_input.astype(np.float32),
                "has_mask_input": np.array([low_res is not None], np.float32),
                "orig_im_size": np.array(size, np.float32),
            })

        mask_dir = output_dir / f"{image_number:02d}_{image_path.stem}"
        mask_dir.mkdir(parents=True, exist_ok=True)
        point_state = None
        for name, kwargs in cases.items():
            print(f"Testing: {name}")
            masks, scores, low_res = predictor.predict(
                np.array(kwargs["points"]) if "points" in kwargs else None,
                np.array(kwargs["labels"]) if "labels" in kwargs else None,
                np.array(kwargs["box"]) if "box" in kwargs else None,
            )
            onnx_masks, onnx_scores, onnx_low_res = onnx_predict(**kwargs)
            onnx_index = 1 + onnx_scores[0, 1:].argmax()
            pytorch_index = scores.argmax()
            mask_iou = float(iou(onnx_masks[0, onnx_index] > 0, masks[pytorch_index]))
            score_diff = float(np.abs(onnx_scores[0, 1:] - scores).max())
            print(f"  IoU={mask_iou:.4f} score diff={score_diff:.3e}")
            rows.append({
                "image": str(image_path), "width": width, "height": height,
                "case": name, "embedding_max_abs_diff": embedding_diff,
                "iou": mask_iou, "score_max_abs_diff": score_diff,
            })

            if name == "1 point":
                Image.fromarray(masks[pytorch_index].astype(np.uint8) * 255).save(
                    mask_dir / "pytorch_mask.png"
                )
                Image.fromarray((onnx_masks[0, onnx_index] > 0).astype(np.uint8) * 255).save(
                    mask_dir / "onnx_mask.png"
                )
                point_state = (masks, scores, low_res, onnx_scores, onnx_low_res,
                               onnx_index, pytorch_index, kwargs)

        masks, scores, low_res, onnx_scores, onnx_low_res, onnx_index, pytorch_index, kwargs = point_state
        small_size = (round(height / 2), round(width / 2))
        small_mask = onnx_predict(size=small_size, **kwargs)[0][0, onnx_index] > 0
        small_ref = np.array(
            Image.fromarray(masks[pytorch_index].astype(np.uint8)).resize(
                (small_size[1], small_size[0]), Image.Resampling.NEAREST
            )
        ).astype(bool)
        half_iou = float(iou(small_mask, small_ref))
        print(f"  half-size IoU={half_iou:.4f}")
        rows.append({
            "image": str(image_path), "width": width, "height": height,
            "case": "half-size", "embedding_max_abs_diff": embedding_diff,
            "iou": half_iou, "score_max_abs_diff": "",
        })

        refinement_points = [positive, negative]
        refinement_labels = [1, 1]
        refined_masks, refined_scores, _ = predictor.predict(
            np.array(refinement_points), np.array(refinement_labels),
            mask_input=low_res[pytorch_index:pytorch_index + 1], multimask_output=True,
        )
        refined_onnx, refined_onnx_scores, _ = onnx_predict(
            points=refinement_points, labels=refinement_labels,
            low_res=onnx_low_res[:, onnx_index:onnx_index + 1],
        )
        refined_index = 1 + refined_onnx_scores[0, 1:].argmax()
        refine_iou = float(iou(
            refined_onnx[0, refined_index] > 0,
            refined_masks[refined_scores.argmax()],
        ))
        print(f"  refine IoU={refine_iou:.4f}")
        rows.append({
            "image": str(image_path), "width": width, "height": height,
            "case": "refine", "embedding_max_abs_diff": embedding_diff,
            "iou": refine_iou,
            "score_max_abs_diff": float(
                np.abs(refined_onnx_scores[0, 1:] - refined_scores).max()
            ),
        })

    report_path = output_dir / "comparison_results.csv"
    with report_path.open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=[
            "image", "width", "height", "case", "embedding_max_abs_diff",
            "iou", "score_max_abs_diff",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved comparison report: {report_path.resolve()}")
    print(f"Saved point-prompt masks under: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
