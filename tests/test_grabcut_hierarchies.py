"""Tests for GrabCut, alpha-expansion, hierarchical watersheds, component trees, and MSER."""
import numpy as np
import pytest
import slimcv


def test_grabcut_rect_and_mask_modes():
    rng = np.random.default_rng(42)
    h, w = 48, 48
    img = np.zeros((h, w, 3), dtype=np.float64)
    yy, xx = np.ogrid[:h, :w]
    fg_gt = ((yy - 24) ** 2 + (xx - 24) ** 2) <= 10 ** 2
    img[fg_gt] = [230.0, 20.0, 20.0]
    img[~fg_gt] = [20.0, 30.0, 220.0]
    img = np.clip(img + rng.normal(0.0, 4.0, size=img.shape), 0.0, 255.0)

    mask, bgd_model, fgd_model = slimcv.segmentation.grabcut(
        img, (10, 10, 28, 28), iter_count=5, mode="init_with_rect"
    )
    assert mask.shape == (h, w)
    assert mask.dtype == np.uint8
    assert bgd_model.shape == (65,) and bgd_model.dtype == np.float64
    assert fgd_model.shape == (65,) and fgd_model.dtype == np.float64

    pred_fg = (mask == 1) | (mask == 3)
    acc = np.mean(pred_fg == fg_gt)
    assert acc > 0.98

    mask2, _, _ = slimcv.segmentation.grabcut(
        img, mask, iter_count=2, mode="eval", bgd_model=bgd_model, fgd_model=fgd_model
    )
    assert np.array_equal(mask2, mask)


def test_alpha_expansion_denoising():
    h, w, n_labels = 16, 24, 3
    unary = np.full((h, w, n_labels), 2.5, dtype=np.float64)
    gt = np.zeros((h, w), dtype=np.int64)
    gt[:, 8:16] = 1
    gt[:, 16:] = 2
    for r in range(h):
        for c in range(w):
            unary[r, c, gt[r, c]] = 0.2
    unary[4, 4, 2] = 0.0
    unary[4, 4, 0] = 1.5
    unary[10, 12, 0] = 0.0
    unary[10, 12, 1] = 1.5

    pair_right = np.full((h, w - 1), 2.0, dtype=np.float64)
    pair_down = np.full((h - 1, w), 2.0, dtype=np.float64)
    labels = slimcv.segmentation.alpha_expansion(unary, pair_right, pair_down, max_iters=5)
    assert labels.shape == (h, w)
    assert labels.dtype == np.int64
    assert np.array_equal(labels, gt)


def test_min_tree_and_tree_of_shapes():
    img = np.array(
        [
            [10, 10, 10, 10, 10],
            [10, 30, 30, 30, 10],
            [10, 30, 2, 30, 10],
            [10, 30, 30, 30, 10],
            [10, 10, 10, 10, 10],
        ],
        dtype=np.uint8,
    )
    parent, s = slimcv.morphology.min_tree(img, connectivity=1)
    assert parent.shape == img.shape
    assert s.shape == (img.size,)
    root = int(s[0])
    assert int(parent.ravel()[root]) == root
    assert img.ravel()[root] == 30

    tos_parent, tos_s, imm_shape = slimcv.morphology.tree_of_shapes(img)
    assert imm_shape == (11, 11)
    assert tos_parent.shape == (11, 11)
    assert tos_s.shape == (121,)
    tos_root = int(tos_s[0])
    assert int(tos_parent.ravel()[tos_root]) == tos_root


def test_alpha_tree_and_extinction_values():
    img = np.zeros((4, 4, 3), dtype=np.float64)
    img[:, 2:, :] = [10.0, 0.0, 0.0]
    parent, alt, attr = slimcv.morphology.alpha_tree(img, metric="l1")
    assert parent.shape == alt.shape == attr.shape
    assert attr[-1] == pytest.approx(16.0)
    assert alt[-1] == pytest.approx(10.0)
    assert np.all(alt[parent] >= alt)

    relief = np.array([0.0, 10.0, 7.0, 15.0, 15.0, 15.0, 15.0, 0.0], dtype=np.float64)
    ext_dyn = slimcv.morphology.extinction_values(relief, attribute="dynamics", connectivity=1)
    assert ext_dyn[1] == pytest.approx(3.0)
    assert ext_dyn[3] == pytest.approx(15.0)
    assert ext_dyn[0] == 0.0


def test_watershed_cuts_hierarchical_and_ucm():
    grad = np.array(
        [
            [0.0, 0.1, 5.0, 0.1, 0.0],
            [0.0, 0.1, 5.0, 0.1, 0.0],
            [0.0, 0.1, 5.0, 0.1, 0.0],
            [0.0, 0.1, 5.0, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    labels = slimcv.morphology.watershed_cuts(grad, connectivity=1)
    assert labels.shape == grad.shape
    assert labels[0, 0] != labels[0, 4]
    assert np.all(labels[:, 0] == labels[0, 0])
    assert np.all(labels[:, 4] == labels[0, 4])

    parent, alt, base_labels = slimcv.segmentation.hierarchical_watershed(grad)
    assert parent.ndim == 1 and alt.ndim == 1 and parent.shape == alt.shape
    assert base_labels.shape == grad.shape

    ucm = slimcv.segmentation.ultrametric_contour_map(grad, hierarchy_method="dynamics")
    assert ucm.shape == (2 * grad.shape[0] - 1, 2 * grad.shape[1] - 1)
    assert np.all(ucm >= 0.0)
    assert np.max(ucm[:, 3:6]) > 0.0


def test_mser_detection():
    img = np.full((64, 64), 128, dtype=np.uint8)
    yy, xx = np.ogrid[:64, :64]
    img[((yy - 20) ** 2 + (xx - 20) ** 2) <= 36] = 230
    img[((yy - 44) ** 2 + (xx - 44) ** 2) <= 36] = 25

    regions, bboxes, areas = slimcv.feature.mser(
        img, delta=5, min_area=60, max_area=500, max_variation=0.25, min_diversity=0.2
    )
    assert len(regions) == bboxes.shape[0] == areas.shape[0]
    assert bboxes.ndim == 2 and bboxes.shape[1] == 4
    assert len(regions) >= 2
    assert np.all((areas >= 60) & (areas <= 500))
