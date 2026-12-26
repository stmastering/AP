from __future__ import annotations

import json
import sys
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
    delta = np.abs(
        python_result.astype(np.int16) - native_result.astype(np.int16)
    )
    clipped_faces = 0
    height, width = image.shape[:2]
    for box in boxes:
        x0, y0, x1, y1 = ABPNRetouchEngine._square_box(box, width, height)
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            clipped_faces += 1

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
        "psnr_db": (
            None if not np.any(delta)
            else float(20.0 * np.log10(255.0 / np.sqrt(np.mean(delta.astype(np.float64) ** 2))))
        ),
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

    smooth_model = download_asset("abpn_smooth")
    blemish_model = download_asset("abpn_blemish")
    masker = FaceMasker(download_asset("face_landmarker"), download_asset("face_parsing"))
    python_engine = ABPNRetouchEngine()
    native_backend = NativeABPNBackend(library_path, smooth_model, blemish_model)
    native_engine = ABPNRetouchEngine(inference_backend=native_backend)

    results: list[dict[str, object]] = []
    try:
        for path in image_paths:
            try:
                image = decode_image(path)
                if image is None:
                    raise ValueError("unsupported or unreadable image")
                result = compare_image(
                    path.relative_to(corpus_dir).as_posix(), image,
                    masker, python_engine, native_engine
                )
                results.append(result)
                if result["status"] == "compared":
                    print(
                        f"{path.name}: faces={result['face_count']}; "
                        f"edge_faces={result['edge_clipped_faces']}; "
                        f"max={result['max_abs_error']}; "
                        f"mean={result['mean_abs_error']:.6f}; "
                        f"p95={result['p95_abs_error']:.3f}; "
                        f"PSNR={result['psnr_db'] if result['psnr_db'] is not None else '∞'} dB"
                    )
                else:
                    print(f"{path.relative_to(corpus_dir)}: no faces detected")
            except Exception as exc:  # noqa: BLE001 - retain per-file corpus diagnostics
                results.append({
                    "file": path.relative_to(corpus_dir).as_posix(),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"{path.relative_to(corpus_dir)}: ERROR: {type(exc).__name__}: {exc}")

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
    finally:
        native_engine.close()
        python_engine.close()
        masker.close()


if __name__ == "__main__":
    raise SystemExit(main())
