from __future__ import annotations

import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from humanpro.abpn import ABPNRetouchEngine
from humanpro.abpn_native import NativeABPNBackend
from humanpro.image_io import decode_image
from humanpro.model_manager import download_asset
from humanpro.portrait_ai import FaceMasker


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def compare_image(
    display_path: str,
    image: np.ndarray,
    masker: FaceMasker,
    python_engine: ABPNRetouchEngine,
    native_engine: ABPNRetouchEngine,
) -> dict[str, object]:
    mask, boxes = masker.mask_and_boxes(image)
    if not boxes:
        return {"file": display_path, "status": "no_faces", "face_count": 0}

    python_result = python_engine.retouch(image, mask, boxes, strength=1.0)
    native_result = native_engine.retouch(image, mask, boxes, strength=1.0)
    if python_result.shape != image.shape or native_result.shape != image.shape:
        raise ValueError("Retouch backend changed source image dimensions")
    if python_result.dtype != np.uint8 or native_result.dtype != np.uint8:
        raise ValueError("Retouch backend must return uint8 BGR images")

    delta = np.abs(
        python_result.astype(np.int16) - native_result.astype(np.int16)
    )
    clipped_faces = 0
    height, width = image.shape[:2]
    for box in boxes:
        x0, y0, x1, y1 = ABPNRetouchEngine._square_box(box, width, height)
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            clipped_faces += 1

    mse = float(np.mean(delta.astype(np.float64) ** 2)) if delta.size else 0.0
    return {
        "file": display_path,
        "status": "compared",
        "image_size": [width, height],
        "face_count": len(boxes),
        "edge_clipped_faces": clipped_faces,
        "max_abs_error": int(delta.max(initial=0)),
        "mean_abs_error": float(delta.mean()) if delta.size else 0.0,
        "p95_abs_error": float(np.percentile(delta, 95)) if delta.size else 0.0,
        "pixels_with_any_difference": int(np.count_nonzero(np.any(delta != 0, axis=2))),
        "psnr_db": None if mse == 0.0 else float(20.0 * np.log10(255.0 / np.sqrt(mse))),
    }


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: compare_abpn_real_corpus.py <image-directory> "
            "<native-library> <report.json>"
        )
    corpus_dir, library_path, report_path = map(Path, sys.argv[1:])
    if not corpus_dir.is_dir():
        raise SystemExit(f"image corpus directory not found: {corpus_dir}")

    image_paths = sorted(
        path for path in corpus_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"no supported images found in: {corpus_dir}")

    results: list[dict[str, object]] = []
    with ExitStack() as cleanup:
        smooth_model = download_asset("abpn_smooth")
        blemish_model = download_asset("abpn_blemish")
        masker = FaceMasker(
            download_asset("face_landmarker"),
            download_asset("face_parsing"),
        )
        cleanup.callback(masker.close)

        python_engine = ABPNRetouchEngine()
        cleanup.callback(python_engine.close)

        native_backend = NativeABPNBackend(
            library_path, smooth_model, blemish_model
        )
        cleanup.callback(native_backend.close)
        native_engine = ABPNRetouchEngine(inference_backend=native_backend)
        cleanup.callback(native_engine.close)

        for path in image_paths:
            display_path = path.relative_to(corpus_dir).as_posix()
            try:
                image = decode_image(path)
                result = compare_image(
                    display_path, image, masker, python_engine, native_engine
                )
                results.append(result)
                if result["status"] == "compared":
                    psnr = result["psnr_db"]
                    psnr_label = "∞" if psnr is None else f"{psnr:.2f} dB"
                    print(
                        f"{display_path}: faces={result['face_count']}; "
                        f"edge_faces={result['edge_clipped_faces']}; "
                        f"max={result['max_abs_error']}; "
                        f"mean={result['mean_abs_error']:.6f}; "
                        f"p95={result['p95_abs_error']:.3f}; "
                        f"PSNR={psnr_label}"
                    )
                else:
                    print(f"{display_path}: no faces detected")
            except Exception as exc:  # noqa: BLE001 - retain per-file corpus diagnostics
                results.append({
                    "file": display_path,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"{display_path}: ERROR: {type(exc).__name__}: {exc}")

    compared = [item for item in results if item["status"] == "compared"]
    report = {
        "backend_pair": ["python-litert", "native-litert"],
        "corpus_directory": str(corpus_dir.resolve()),
        "images_found": len(image_paths),
        "images_compared": len(compared),
        "images_without_faces": sum(item["status"] == "no_faces" for item in results),
        "images_with_errors": sum(item["status"] == "error" for item in results),
        "results": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Report written to {report_path}")
    return 0 if compared and not report["images_with_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
