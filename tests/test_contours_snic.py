import numpy as np
import pytest

import slimcv as xx


def _assert_labels_4connected(labels: np.ndarray, mask: np.ndarray | None, missing: int) -> None:
    h, w = labels.shape
    visited = np.zeros_like(labels, dtype=bool)
    seen: set[int] = set()
    for r in range(h):
        for c in range(w):
            lbl = int(labels[r, c])
            if mask is not None and not mask[r, c]:
                assert lbl == missing
                continue
            assert lbl != missing
            if visited[r, c]:
                continue
            assert lbl not in seen, f"label {lbl} is disconnected"
            seen.add(lbl)
            stack = [(r, c)]
            visited[r, c] = True
            while stack:
                cr, cc = stack.pop()
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and int(labels[nr, nc]) == lbl:
                        visited[nr, nc] = True
                        stack.append((nr, nc))


def _euler_from_tree_hierarchy(hierarchy: np.ndarray) -> int:
    euler = 0
    for i in range(len(hierarchy)):
        depth = 0
        p = int(hierarchy[i, 3])
        while p >= 0:
            depth += 1
            p = int(hierarchy[p, 3])
        euler += 1 if (depth % 2 == 0) else -1
    return euler


@pytest.mark.parametrize("mode", ["tree", "ccomp", "list", "external"])
@pytest.mark.parametrize("method", ["simple", "none"])
def test_find_contours_hierarchy_concentric_rings(mode: str, method: str):
    img = np.zeros((21, 21), dtype=np.uint8)
    img[1:20, 1:20] = 1
    img[3:18, 3:18] = 0
    img[5:16, 5:16] = 1
    img[7:14, 7:14] = 0
    img[9:12, 9:12] = 1

    contours, hierarchy = xx.measure.find_contours_hierarchy(img, mode=mode, method=method)
    assert hierarchy.dtype == np.int32
    assert hierarchy.ndim == 2 and hierarchy.shape[1] == 4

    if mode == "external":
        assert len(contours) == 1
        assert hierarchy.shape == (1, 4)
        np.testing.assert_array_equal(hierarchy[0], [-1, -1, -1, -1])
    else:
        assert len(contours) == 5
        assert hierarchy.shape == (5, 4)
        if mode == "tree":
            assert _euler_from_tree_hierarchy(hierarchy) == 1
            assert int(hierarchy[0, 3]) == -1
            assert int(hierarchy[1, 3]) == 0
            assert int(hierarchy[2, 3]) == 1
            assert int(hierarchy[3, 3]) == 2
            assert int(hierarchy[4, 3]) == 3
        elif mode == "ccomp":
            # Outers (0, 2, 4) at top level, holes (1, 3) are their children
            assert int(hierarchy[0, 3]) == -1
            assert int(hierarchy[1, 3]) == 0
            assert int(hierarchy[2, 3]) == -1
            assert int(hierarchy[3, 3]) == 2
            assert int(hierarchy[4, 3]) == -1
        elif mode == "list":
            assert np.all(hierarchy[:, 2] == -1)
            assert np.all(hierarchy[:, 3] == -1)

    for idx, c in enumerate(contours):
        assert c.dtype == np.int32
        assert c.ndim == 2 and c.shape[1] == 2
        if method == "simple":
            # Suzuki-Abe 8-connected outer rectangular contours have 4 corners,
            # while 8-connected rectangular hole borders step diagonally (8 corners).
            assert c.shape[0] == (4 if idx % 2 == 0 else 8)


def test_find_contours_hierarchy_euler_two_holes():
    img = np.zeros((11, 13), dtype=bool)
    img[1:10, 1:12] = True
    img[3:8, 3:5] = False
    img[3:8, 8:10] = False

    contours, hierarchy = xx.measure.find_contours_hierarchy(img, mode="tree", method="simple")
    assert len(contours) == 3
    assert _euler_from_tree_hierarchy(hierarchy) == -1
    assert xx.measure.euler_number(img, connectivity=2) == -1


@pytest.mark.parametrize("start_label", [0, 1])
def test_snic_2d_rgb_and_masked(start_label: int):
    rng = np.random.default_rng(2026)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    labels = xx.segmentation.snic(img, n_segments=16, compactness=10.0, start_label=start_label)
    assert labels.shape == (32, 32)
    assert labels.dtype == np.intp
    _assert_labels_4connected(labels, None, start_label - 1)

    mask = np.zeros((32, 32), dtype=bool)
    mask[2:13, 2:13] = True
    mask[18:29, 18:29] = True
    labels_m = xx.segmentation.snic(
        img.astype(np.float64) / 255.0,
        n_segments=12,
        compactness=10.0,
        mask=mask,
        start_label=start_label,
    )
    _assert_labels_4connected(labels_m, mask, start_label - 1)


def test_snic_3d_volume():
    rng = np.random.default_rng(7)
    vol = rng.random((6, 12, 12), dtype=np.float32)
    labels = xx.segmentation.snic(vol, n_segments=8, compactness=0.5, spacing=(2.0, 1.0, 1.0))
    assert labels.shape == (6, 12, 12)
    assert labels.min() >= 1


def test_slic_mask_and_openmp_determinism():
    rng = np.random.default_rng(42)
    img = rng.random((48, 48, 3), dtype=np.float64)
    mask = np.zeros((48, 48), dtype=bool)
    mask[6:42, 6:42] = True
    img[~mask] = np.nan

    for start_label in (0, 1):
        out = xx.segmentation.slic(
            img, n_segments=16, compactness=10.0, mask=mask, start_label=start_label
        )
        assert out.shape == (48, 48)
        assert out.dtype == np.intp
        assert np.all(out[~mask] == start_label - 1)
        assert np.all(out[mask] >= start_label)

    # Verify OpenMP worker determinism on unmasked SLIC
    img_clean = rng.random((64, 64, 3), dtype=np.float64)
    prev = xx.get_num_threads()
    try:
        xx.set_num_threads(1)
        ref = xx.segmentation.slic(img_clean, n_segments=25, compactness=10.0)
        xx.set_num_threads(4)
        par = xx.segmentation.slic(img_clean, n_segments=25, compactness=10.0)
        np.testing.assert_array_equal(ref, par)
    finally:
        xx.set_num_threads(prev)
