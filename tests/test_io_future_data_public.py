"""Standalone tests for slimcv.io, slimcv.future, and bundled offline slimcv.data."""
import hashlib
import io as pyio
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import slimcv
from slimcv import data, future, io


OFFLINE_ASSETS = (
    ("brick", (512, 512), np.uint8, "664a145c5253f0d66db1a12776785f0ea35a44cc7447ffc933f6d6118dc58643"),
    ("camera", (512, 512), np.uint8, "5cb24482a53416f99052258be2b1ee38cd31c559a70c8a8b321cba231b332e21"),
    ("chelsea", (300, 451, 3), np.uint8, "416b729128bfb2c3d1eb69bf9b1734a796293abc17939267b2dc94f8a5784031"),
    ("cat", (300, 451, 3), np.uint8, "416b729128bfb2c3d1eb69bf9b1734a796293abc17939267b2dc94f8a5784031"),
    ("clock", (300, 400), np.uint8, "ad313afa739ea86c00ce55d190f1fa284c1982e9bc70eb4c9b21ac29c5c7a85c"),
    ("coffee", (400, 600, 3), np.uint8, "0ce2b51640b9c95f19617f03eabf40c3f0368589cc1ee1190b70966165ac184f"),
    ("grass", (512, 512), np.uint8, "b18dae4c68bf850a7a7b28a29d1846c76be890665117b57fd125fe29c4d4ede6"),
    ("gravel", (512, 512), np.uint8, "3d51ad45f789cd8b98534b7af6bce774e499ead45421135afd757358c7230009"),
    ("horse", (328, 400), np.bool_, "1c40c41499d11d4864907189c6d278bf0cb47e7dbf889ae1f5fb0359659a24ab"),
    ("text", (172, 448), np.uint8, "6705caed21e6281799a52591c27498da5526cace39f2b6af3141b2ff11e2e517"),
)


@pytest.mark.parametrize("name,shape,dtype,digest", OFFLINE_ASSETS)
def test_offline_data_loaders(name, shape, dtype, digest):
    loader = getattr(data, name)
    arr = loader()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == shape
    assert arr.dtype == np.dtype(dtype)
    assert arr.flags.c_contiguous
    assert hashlib.sha256(arr.tobytes()).hexdigest() == digest
    arr_copy = arr.copy()
    arr.fill(0)
    assert np.array_equal(loader(), arr_copy)


def test_cat_matches_chelsea():
    np.testing.assert_array_equal(data.cat(), data.chelsea(), strict=True)


def test_io_bmp_netpbm_npy_roundtrip(tmp_path):
    gray = np.arange(24, dtype=np.uint8).reshape(4, 6) * 10
    rgb = np.stack([gray, 255 - gray, np.full_like(gray, 80)], axis=-1)
    rgba = np.concatenate([rgb, np.full((*gray.shape, 1), 200, dtype=np.uint8)], axis=-1)

    for ext, img in [("gray.bmp", gray), ("rgb.bmp", rgb), ("rgba.bmp", rgba),
                     ("gray.pgm", gray), ("rgb.ppm", rgb), ("arr.npy", rgb)]:
        path = tmp_path / ext
        io.imsave(path, img, check_contrast=False)
        loaded = io.imread(path)
        np.testing.assert_array_equal(loaded, img)

    as_gray = io.imread(tmp_path / "rgb.bmp", as_gray=True)
    assert as_gray.shape == gray.shape and as_gray.dtype == np.float64

    p2 = tmp_path / "ascii.pgm"
    p2.write_text("P2\n# comment\n3 2\n255\n0 128 255\n10 20 30\n", encoding="ascii")
    np.testing.assert_array_equal(io.imread(p2), np.array([[0, 128, 255], [10, 20, 30]], dtype=np.uint8))

    const = np.full((8, 8), 42, dtype=np.uint8)
    with pytest.warns(UserWarning, match="low contrast"):
        io.imsave(tmp_path / "const.bmp", const, check_contrast=True)


def test_io_collections_multiimage_stack_and_features(tmp_path):
    f0 = tmp_path / "img_0.pgm"
    f1 = tmp_path / "img_1.pgm"
    a0 = np.arange(12, dtype=np.uint8).reshape(3, 4) * 20
    a1 = a0 + 5
    io.imsave(f0, a0, check_contrast=False)
    io.imsave(f1, a1, check_contrast=False)

    ic = io.imread_collection(str(tmp_path / "img_*.pgm"), conserve_memory=False)
    assert len(ic) == 2
    assert ic.files == [str(f0), str(f1)]
    np.testing.assert_array_equal(ic[0], a0)
    np.testing.assert_array_equal(ic[-1], a1)
    sliced = ic[1:]
    assert isinstance(sliced, io.ImageCollection) and len(sliced) == 1
    np.testing.assert_array_equal(sliced[0], a1)
    ic.reload()
    stacked = ic.concatenate()
    assert stacked.shape == (2, 3, 4)
    np.testing.assert_array_equal(stacked[0], a0)
    np.testing.assert_array_equal(stacked[1], a1)

    wrapped = io.imread_collection_wrapper(lambda p: io.imread(p) + 1)
    ic_w = wrapped(f"{f0}{os.pathsep}{f1}")
    np.testing.assert_array_equal(io.concatenate_images(ic_w)[0], a0 + 1)

    mi = io.MultiImage(f0, conserve_memory=True, dtype=np.float32)
    assert mi.filename == str(f0) and len(mi) == 1
    assert mi[0].dtype == np.float32
    np.testing.assert_array_equal(list(mi)[0], a0.astype(np.float32))

    io.push(a0)
    io.push(a1)
    np.testing.assert_array_equal(io.pop(), a1)
    np.testing.assert_array_equal(io.pop(), a0)
    with pytest.raises(IndexError):
        io.pop()

    sift_txt = "2 4\n1.5 2.5 3.0 0.5 1 2 3 4\n4.0 5.0 2.0 -0.5 5 6 7 8\n"
    sift = io.load_sift(pyio.StringIO(sift_txt))
    assert len(sift) == 2 and list(sift.dtype.names) == ["row", "column", "scale", "orientation", "data"]
    assert sift["row"][0] == pytest.approx(1.5)
    np.testing.assert_allclose(sift["data"][1], [5, 6, 7, 8])

    surf_txt = "3\n1\n10.0 20.0 0.1 0.2 0.3 1 9 8\n"
    surf = io.load_surf(surf_txt.encode("ascii"))
    assert len(surf) == 1 and list(surf.dtype.names) == ["column", "row", "second_moment", "sign", "data"]
    np.testing.assert_allclose(surf["second_moment"][0], [0.1, 0.2, 0.3])


def test_future_trainable_segmenter_and_manual_shapes():
    img = np.zeros((32, 32), dtype=np.float64)
    img[:, 16:] = 1.0
    labels = np.zeros((32, 32), dtype=np.uint8)
    labels[2:30, 2:10] = 1
    labels[2:30, 22:30] = 2

    seg = future.TrainableSegmenter()
    feats = seg.compute_features(img)
    assert feats.shape[:2] == img.shape
    seg.fit(img, labels)
    pred = seg.predict(img)
    assert pred.shape == img.shape
    assert np.mean(pred[:, :12] == 1) > 0.9
    assert np.mean(pred[:, 20:] == 2) > 0.9

    class ThresholdClf:
        def fit(self, X, y):
            self.threshold = float(X[:, 0].mean())
            return self

        def predict(self, X):
            return np.where(X[:, 0] > self.threshold, 2, 1).astype(np.int32)

    clf = future.fit_segmenter(labels, img[..., None], ThresholdClf())
    pred2 = future.predict_segmenter(img[..., None], clf)
    assert pred2.shape == img.shape
    assert np.all(pred2[:, :16] == 1) and np.all(pred2[:, 16:] == 2)

    empty_mask = future.manual_polygon_segmentation(img)
    assert empty_mask.shape == img.shape and not np.any(empty_mask)

    polys = [[(2, 2), (10, 2), (10, 10), (2, 10)], [(18, 18), (26, 18), (26, 26), (18, 26)]]
    merged = future.manual_polygon_segmentation(img, selections=polys)
    assert merged[5, 5] == 1 and merged[22, 22] == 2
    all_masks = future.manual_lasso_segmentation(img, return_all=True, selections=polys)
    assert all_masks.shape == (2, 32, 32)
    assert all_masks[0, 5, 5] == 1 and all_masks[1, 22, 22] == 2


def test_io_future_data_standalone_no_heavy_deps(tmp_path):
    program = """\
import sys
for blocked in ('skimage', 'scipy', 'matplotlib', 'sklearn', 'PIL', 'imageio', 'networkx', 'dask'):
    assert blocked not in sys.modules
class BlockHeavy:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split('.')[0]
        if root in ('skimage', 'scipy', 'matplotlib', 'sklearn', 'PIL', 'imageio', 'networkx', 'dask'):
            raise ModuleNotFoundError(root, name=root)
sys.meta_path.insert(0, BlockHeavy())

import numpy as np
import slimcv
assert slimcv.data.camera().shape == (512, 512)
assert slimcv.data.horse().dtype == np.bool_
p = sys.argv[1] + '/sample.bmp'
img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
slimcv.io.imsave(p, img, check_contrast=False)
np.testing.assert_array_equal(slimcv.io.imread(p), img)
seg = slimcv.future.TrainableSegmenter()
lbl = np.zeros((16, 16), dtype=np.uint8)
lbl[:4, :4] = 1
lbl[12:, 12:] = 2
patch = np.zeros((16, 16), dtype=np.float64)
patch[8:, 8:] = 1.0
seg.fit(patch, lbl)
assert seg.predict(patch).shape == (16, 16)
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True)
