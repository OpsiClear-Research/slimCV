"""Tests for native multi-page TIFF, Radiance HDR, and OpenEXR codecs in slimcv.io."""

import inspect
import struct

import numpy as np
import pytest
import slimcv


def _build_be_multipage_tiff(arr: np.ndarray) -> bytes:
    """Construct a big-endian ('MM') multi-page TIFF directly from a 3D (Z, H, W) array."""
    assert arr.ndim == 3
    z_dim, h, w = arr.shape
    if arr.dtype == np.uint16:
        bps, sfmt = 16, 1
    elif arr.dtype == np.float32:
        bps, sfmt = 32, 3
    else:
        raise AssertionError("Expected uint16 or float32")

    buf = bytearray(b"MM\x00\x2a\x00\x00\x00\x00")
    prev_next_patch = 4
    be_dtype = arr.dtype.newbyteorder(">")

    for z in range(z_dim):
        strip_off = len(buf)
        strip_bytes = np.ascontiguousarray(arr[z].astype(be_dtype)).tobytes()
        buf.extend(strip_bytes)
        ifd_off = len(buf)
        struct.pack_into(">I", buf, prev_next_patch, ifd_off)

        def entry_short(tag: int, val: int) -> bytes:
            return struct.pack(">HHII", tag, 3, 1, (val << 16))

        def entry_long(tag: int, val: int) -> bytes:
            return struct.pack(">HHII", tag, 4, 1, val)

        buf.extend(struct.pack(">H", 10))
        buf.extend(entry_long(256, w))
        buf.extend(entry_long(257, h))
        buf.extend(entry_short(258, bps))
        buf.extend(entry_short(259, 1))
        buf.extend(entry_short(262, 1))
        buf.extend(entry_long(273, strip_off))
        buf.extend(entry_short(277, 1))
        buf.extend(entry_long(278, h))
        buf.extend(entry_long(279, len(strip_bytes)))
        buf.extend(entry_short(339, sfmt))
        prev_next_patch = len(buf)
        buf.extend(struct.pack(">I", 0))

    return bytes(buf)


def test_exports_and_signatures():
    io_mod = slimcv.io
    for name in (
        "decode_tiff",
        "encode_tiff",
        "decode_hdr",
        "encode_hdr",
        "decode_exr",
        "encode_exr",
    ):
        assert hasattr(io_mod, name), f"Missing slimcv.io.{name}"

    sig_et = inspect.signature(io_mod.encode_tiff)
    assert list(sig_et.parameters.keys()) == ["image", "compression"]
    assert sig_et.parameters["compression"].default == "none"

    sig_dt = inspect.signature(io_mod.decode_tiff)
    assert list(sig_dt.parameters.keys()) == ["data"]

    sig_eh = inspect.signature(io_mod.encode_hdr)
    assert list(sig_eh.parameters.keys()) == ["image"]

    sig_dh = inspect.signature(io_mod.decode_hdr)
    assert list(sig_dh.parameters.keys()) == ["data"]

    sig_ee = inspect.signature(io_mod.encode_exr)
    assert list(sig_ee.parameters.keys()) == ["image", "pixel_type", "compression"]
    assert sig_ee.parameters["pixel_type"].default == "half"
    assert sig_ee.parameters["compression"].default == "rle"

    sig_de = inspect.signature(io_mod.decode_exr)
    assert list(sig_de.parameters.keys()) == ["data"]


@pytest.mark.parametrize("compression", ["none", "lzw", "packbits"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32, np.float64])
@pytest.mark.parametrize("shape", [(17, 23), (13, 19, 3), (11, 15, 4)])
def test_tiff_single_page_roundtrip(compression, dtype, shape):
    rng = np.random.default_rng(42)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        arr = rng.integers(info.min, info.max + 1, size=shape, dtype=dtype)
    else:
        arr = rng.normal(scale=25.0, size=shape).astype(dtype)

    encoded = slimcv.io.encode_tiff(arr, compression=compression)
    assert isinstance(encoded, bytes)
    assert encoded[:4] == b"II\x2a\x00"

    decoded = slimcv.io.decode_tiff(encoded)
    assert decoded.dtype == arr.dtype
    assert decoded.shape == arr.shape
    np.testing.assert_array_equal(decoded, arr)


@pytest.mark.parametrize("compression", ["none", "lzw", "packbits"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(5, 16, 20), (4, 14, 18, 3)])
def test_tiff_multipage_stack_roundtrip(compression, dtype, shape):
    rng = np.random.default_rng(101)
    if dtype == np.uint16:
        arr = rng.integers(0, 65535, size=shape, dtype=dtype)
    else:
        arr = (rng.uniform(-10.0, 100.0, size=shape)).astype(dtype)

    encoded = slimcv.io.encode_tiff(arr, compression)
    decoded = slimcv.io.decode_tiff(encoded)
    assert decoded.dtype == arr.dtype
    assert decoded.shape == arr.shape
    np.testing.assert_array_equal(decoded, arr)


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_tiff_big_endian_multipage_decode(dtype):
    rng = np.random.default_rng(7)
    if dtype == np.uint16:
        arr = rng.integers(0, 60000, size=(3, 12, 15), dtype=dtype)
    else:
        arr = rng.normal(size=(3, 12, 15)).astype(dtype)
    be_bytes = _build_be_multipage_tiff(arr)
    decoded = slimcv.io.decode_tiff(be_bytes)
    assert decoded.dtype == arr.dtype
    assert decoded.shape == arr.shape
    np.testing.assert_array_equal(decoded, arr)


def test_tiff_multistrip_lzw_and_buffer_types():
    # Exceed 64KB strip size and 4096 LZW dictionary entries
    y, x = np.mgrid[0:220, 0:210]
    img = np.stack(
        [
            ((x * 3 + y * 5) % 256).astype(np.uint8),
            ((x ^ y) % 256).astype(np.uint8),
            ((x * 7 + (y >> 1)) % 256).astype(np.uint8),
        ],
        axis=-1,
    )
    enc = slimcv.io.encode_tiff(img[::2, ::2].copy(), "lzw")
    dec = slimcv.io.decode_tiff(bytearray(enc))
    np.testing.assert_array_equal(dec, img[::2, ::2])

    enc_full = slimcv.io.encode_tiff(img, "lzw")
    dec_mv = slimcv.io.decode_tiff(memoryview(enc_full))
    np.testing.assert_array_equal(dec_mv, img)
    dec_u8 = slimcv.io.decode_tiff(np.frombuffer(enc_full, dtype=np.uint8))
    np.testing.assert_array_equal(dec_u8, img)

    # Structured smooth/tiled image should compress well under LZW
    tiled = (((x // 8) * 17 + (y // 8) * 31) % 256).astype(np.uint8)
    enc_tiled = slimcv.io.encode_tiff(tiled, "lzw")
    assert len(enc_tiled) < tiled.nbytes // 2
    np.testing.assert_array_equal(slimcv.io.decode_tiff(enc_tiled), tiled)

    # Non-native endian input array & strided view
    be_view = img.astype(">u2")[::2, ::3, :]
    enc_be_in = slimcv.io.encode_tiff(be_view, "packbits")
    dec_be_in = slimcv.io.decode_tiff(enc_be_in)
    np.testing.assert_array_equal(dec_be_in, np.asarray(be_view, dtype=np.uint16))


@pytest.mark.parametrize("width", [253, 254, 255, 256, 260, 1200, 5000, 12000])
def test_tiff_lzw_bit_width_transitions(width):
    idx = np.arange(width, dtype=np.int64)
    arr = ((idx + (idx // 256) * 13) & 0xFF).astype(np.uint8).reshape(1, width)
    enc = slimcv.io.encode_tiff(arr, "lzw")
    dec = slimcv.io.decode_tiff(enc)
    np.testing.assert_array_equal(dec, arr)


def test_tiff_lzw_kwkwk_constant_runs():
    arr = np.full((64, 64), 0xAB, dtype=np.uint8)
    enc = slimcv.io.encode_tiff(arr, "lzw")
    assert len(enc) < arr.nbytes // 4
    dec = slimcv.io.decode_tiff(enc)
    np.testing.assert_array_equal(dec, arr)


def test_tiff_invalid_inputs():
    with pytest.raises((ValueError, TypeError)):
        slimcv.io.encode_tiff(np.zeros((4, 4), dtype=np.complex64))
    with pytest.raises(ValueError):
        slimcv.io.encode_tiff(np.zeros((4, 4), dtype=np.uint8), compression="zip")
    with pytest.raises(ValueError):
        slimcv.io.decode_tiff(b"NOT_A_TIFF")
    valid = slimcv.io.encode_tiff(np.arange(64, dtype=np.uint8).reshape(8, 8), "lzw")
    with pytest.raises(ValueError):
        slimcv.io.decode_tiff(valid[:-4])


@pytest.mark.parametrize("shape", [(4, 5, 3), (18, 32, 3)])
@pytest.mark.parametrize("in_dtype", [np.float32, np.float64])
def test_hdr_rgbe_wide_dynamic_range(shape, in_dtype):
    h, w, _ = shape
    t = np.linspace(-4.0, 4.0, h * w, dtype=np.float64).reshape(h, w)
    lum = np.power(10.0, t)
    img = np.stack([lum, 0.5 * lum, np.where((np.arange(w)[None, :] % 3) == 0, 0.0, 0.25 * lum)], axis=-1)
    img = img.astype(in_dtype)

    encoded = slimcv.io.encode_hdr(img)
    assert encoded.startswith(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
    decoded = slimcv.io.decode_hdr(encoded)
    assert decoded.dtype == np.float32
    assert decoded.shape == (h, w, 3)

    ref = img.astype(np.float32)
    zero_mask = ref == 0.0
    np.testing.assert_array_equal(decoded[zero_mask], 0.0)
    nz = ~zero_mask
    rel_err = np.abs(decoded[nz] - ref[nz]) / ref[nz]
    assert np.max(rel_err) < 0.015


def test_hdr_invalid_inputs():
    with pytest.raises(ValueError):
        slimcv.io.encode_hdr(np.zeros((8, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        slimcv.io.encode_hdr(np.array([[[np.nan, 1.0, 1.0]]], dtype=np.float32))
    with pytest.raises(ValueError):
        slimcv.io.decode_hdr(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 10 +X 10\n")


@pytest.mark.parametrize("pixel_type", ["half", "float"])
@pytest.mark.parametrize("compression", ["none", "rle"])
@pytest.mark.parametrize("shape", [(16, 24), (14, 19, 3), (12, 17, 4)])
def test_exr_roundtrip(pixel_type, compression, shape):
    rng = np.random.default_rng(99)
    arr = (rng.normal(scale=12.0, size=shape)).astype(np.float32)
    if pixel_type == "half":
        # Quantize to IEEE binary16 so round-trip is exact
        arr = arr.astype(np.float16).astype(np.float32)

    encoded = slimcv.io.encode_exr(arr, pixel_type=pixel_type, compression=compression)
    assert encoded[:4] == b"\x76\x2f\x31\x01"
    if len(shape) == 3 and shape[2] == 3:
        # Alphabetical channel order B, G, R in chlist
        assert encoded.index(b"B\x00") < encoded.index(b"G\x00") < encoded.index(b"R\x00")
    elif len(shape) == 3 and shape[2] == 4:
        assert encoded.index(b"A\x00") < encoded.index(b"B\x00") < encoded.index(b"G\x00") < encoded.index(b"R\x00")

    decoded = slimcv.io.decode_exr(encoded)
    assert decoded.dtype == np.float32
    assert decoded.shape == shape
    np.testing.assert_array_equal(decoded, arr)


def test_exr_half_subnormals_inf_nan_and_rle_ratio():
    special = np.array(
        [
            [0.0, -0.0, 2.0**-24, 2.0**-14],
            [65504.0, np.inf, -np.inf, np.nan],
        ],
        dtype=np.float32,
    )
    enc = slimcv.io.encode_exr(special, pixel_type="half", compression="rle")
    dec = slimcv.io.decode_exr(enc)
    assert dec.shape == (2, 4)
    np.testing.assert_array_equal(dec[0], special[0])
    assert dec[1, 0] == 65504.0
    assert np.isposinf(dec[1, 1])
    assert np.isneginf(dec[1, 2])
    assert np.isnan(dec[1, 3])

    # Smooth image compresses significantly with RLE + horizontal predictor
    smooth = np.full((64, 64, 3), 2.5, dtype=np.float64)
    enc_none = slimcv.io.encode_exr(smooth, pixel_type="half", compression="none")
    enc_rle = slimcv.io.encode_exr(smooth, pixel_type="half", compression="rle")
    assert len(enc_rle) < len(enc_none) // 2
    dec_rle = slimcv.io.decode_exr(enc_rle)
    np.testing.assert_array_equal(dec_rle, smooth.astype(np.float32))

    # Invalid inputs
    with pytest.raises(ValueError):
        slimcv.io.encode_exr(smooth, pixel_type="int16")
    with pytest.raises(ValueError):
        slimcv.io.encode_exr(smooth, compression="piz")
    with pytest.raises(ValueError):
        slimcv.io.decode_exr(enc_rle[:-3])
