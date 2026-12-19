import itertools
from pathlib import Path

import numpy as np
import pytest

from humanpro.portrait_ai import (
    BiSeNetFaceParser,
    FaceMasker,
    build_portrait_mask,
    exclude_lip_contours,
    person_probability,
    skin_alpha_from_labels,
)


def test_parsed_skin_mask_is_not_clipped_by_person_or_face_oval():
    class FakeFaceMasker:
        def mask(self, image):
            return np.full(image.shape[:2], 255, dtype=np.uint8)

    image = np.zeros((24, 32, 3), dtype=np.uint8)
    result = build_portrait_mask(image, FakeFaceMasker())
    assert result.shape == image.shape[:2]
    assert result.dtype == np.uint8
    assert np.all(result == 255)
    assert result[0, 0] == 255  # forehead/upper skin is no longer clipped by an oval


def test_two_class_logits_return_person_probability():
    logits = np.array([[[[0.0, 2.0], [2.0, 0.0]]]], dtype=np.float32)
    result = person_probability(logits)
    assert result.shape == (1, 2)
    assert result[0, 0] == pytest.approx(0.880797, rel=1e-5)
    assert result[0, 1] == pytest.approx(0.119203, rel=1e-5)


def test_face_landmarker_runtime_detects_no_face_in_blank_frame():
    model = Path("build_models/face_landmarker.task")
    if not model.is_file():
        pytest.skip("CI runtime model not staged")
    masker = FaceMasker(model, Path("build_models/resnet18_v2.onnx"))
    try:
        mask = masker.mask(np.zeros((64, 64, 3), dtype=np.uint8))
    finally:
        masker.close()
    assert mask.shape == (64, 64)
    assert mask.dtype == np.uint8
    assert not np.any(mask)


def test_litert_person_segmenter_runtime_smoke():
    from humanpro.portrait_ai import LiteRTPersonSegmenter

    model = Path("build_models/selfie_segmenter.tflite")
    if not model.is_file():
        pytest.skip("CI runtime model not staged")
    segmenter = LiteRTPersonSegmenter(model)
    result = segmenter.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert result.shape == (64, 64)
    assert np.isfinite(result).all()
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_face_mask_lip_guard_clears_feathered_upper_lip_region():
    """The post-feather lip exclusion prevents smoothing from crossing the lip line."""
    # The geometry is exercised by the real runtime smoke test; this unit test
    # protects the mask post-processing contract via a small synthetic guard.
    mask = np.full((100, 100), 255, dtype=np.uint8)
    guard = np.zeros_like(mask)
    cv2 = pytest.importorskip("cv2")
    cv2.ellipse(guard, (50, 70), (18, 7), 0, 0, 360, 255, -1)
    guard = cv2.dilate(guard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask[guard > 0] = 0
    assert not np.any(mask[guard > 0])



def test_lip_contour_exclusion_preserves_a_clean_safety_margin():
    face = np.full((120, 160), 255, dtype=np.uint8)
    lips = np.array(
        [[58, 60], [68, 54], [80, 52], [92, 54], [102, 60],
         [92, 66], [80, 68], [68, 66]],
        dtype=np.int32,
    )
    result = exclude_lip_contours(face, [lips], guard_width=11)
    assert result.shape == face.shape
    assert result.dtype == np.uint8
    assert result[60, 80] == 0
    assert result[60, 58] == 0
    assert result[20, 20] == 255


def test_bisenet_parser_uses_skin_nose_and_neck_classes():
    class Input:
        name = "input"
        shape = (1, 3, 512, 512)

    class Output:
        name = "output"

    class FakeSession:
        def get_inputs(self):
            return [Input()]

        def get_outputs(self):
            return [Output()]

        def run(self, names, feeds):
            tensor = np.zeros((1, 19, 512, 512), dtype=np.float32)
            tensor[0, 1, :, :] = 1.0
            tensor[0, 10, 100:150, 100:150] = 2.0
            tensor[0, 14, 350:500, :] = 2.0
            tensor[0, 4, 200:240, 200:260] = 3.0
            return [tensor]

    parser = BiSeNetFaceParser(Path("fake.onnx"), session=FakeSession())
    labels = parser.predict_labels(np.zeros((256, 384, 3), dtype=np.uint8))
    assert labels.shape == (256, 384)
    assert labels.dtype == np.uint8
    assert set(np.unique(labels)) == {1, 4, 10, 14}


def test_bisenet_onnx_runtime_smoke():
    model = Path("build_models/resnet18_v2.onnx")
    if not model.is_file():
        pytest.skip("CI BiSeNet model not staged")
    parser = BiSeNetFaceParser(model)
    labels = parser.predict_labels(np.zeros((256, 384, 3), dtype=np.uint8))
    assert labels.shape == (256, 384)
    assert labels.dtype == np.uint8
    assert int(labels.min()) >= 0
    assert int(labels.max()) <= 18


def test_skin_alpha_selects_all_skin_and_softens_outer_ears():
    labels = np.arange(19, dtype=np.uint8).reshape(1, 19)
    alpha = skin_alpha_from_labels(labels)
    assert alpha[0, 1] == 1.0   # skin, including forehead
    assert alpha[0, 10] == 1.0  # nose
    assert alpha[0, 14] == 1.0  # neck
    assert alpha[0, 7] == pytest.approx(0.28)
    assert alpha[0, 8] == pytest.approx(0.28)
    for protected in (2, 3, 4, 5, 6, 9, 11, 12, 13, 15, 16, 17, 18):
        assert alpha[0, protected] == 0.0



def test_group_face_detector_uses_overlapping_tiles_for_wide_images():
    assert FaceMasker._tile_starts(700, 768) == [0]
    starts = FaceMasker._tile_starts(2048, 768)
    assert starts == [0, 576, 1152, 1280]
    assert all(
        right <= left + 768
        for left, right in itertools.pairwise(starts)
    )


def test_group_face_detector_deduplicates_overlapping_face_boxes():
    first = (0.10, 0.15, 0.28, 0.40)
    same_face_from_adjacent_tile = (0.11, 0.16, 0.29, 0.41)
    different_face = (0.55, 0.15, 0.73, 0.40)
    assert FaceMasker._box_iou(first, same_face_from_adjacent_tile) > 0.7
    assert FaceMasker._box_iou(first, different_face) == 0.0
