"""Tests for native zero-dependency PNG & JPEG codecs in slimcv.io."""

import inspect
import io as pyio
import struct
import zlib

import numpy as np
import pytest

from slimcv import io

SIGNATURE = b"\x89PNG\r\n\x1a\n"
ADAM7 = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def _png_chunk(name: bytes, data: bytes = b"") -> bytes:
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def _build_adam7_png(image: np.ndarray) -> bytes:
    h, w = image.shape[:2]
    ch = 1 if image.ndim == 2 else image.shape[2]
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[ch]
    bit_depth = image.dtype.itemsize * 8
    bpp = ch * image.dtype.itemsize
    wire = bytearray()
    for x, y, dx, dy in ADAM7:
        sub = image[y::dy, x::dx]
        if sub.size == 0:
            continue
        raw_rows = sub.astype(image.dtype.newbyteorder(">"), copy=False).tobytes()
        n = sub.shape[1] * bpp
        prev = bytes(n)
        for i in range(sub.shape[0]):
            row = raw_rows[i * n : (i + 1) * n]
            kind = (i + x + y) % 5
            wire.append(kind)
            for j, sample in enumerate(row):
                left = row[j - bpp] if j >= bpp else 0
                up = prev[j]
                corner = prev[j - bpp] if j >= bpp else 0
                p = left + up - corner
                paeth = min((left, up, corner), key=lambda v: abs(p - v))
                pred = (0, left, up, (left + up) // 2, paeth)[kind]
                wire.append((sample - pred) & 0xFF)
            prev = row
    ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 1))
    z = zlib.compress(bytes(wire))
    mid = len(z) // 2
    idat = _png_chunk(b"IDAT", z[:mid]) + _png_chunk(b"IDAT", z[mid:])
    return SIGNATURE + ihdr + idat + _png_chunk(b"IEND")


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * np.log10((255.0 * 255.0) / mse)


def test_exports_and_signatures():
    for name in ("decode_png", "encode_png", "decode_jpeg", "encode_jpeg"):
        assert hasattr(io, name)
        assert callable(getattr(io, name))

    sig_dec_png = inspect.signature(io.decode_png)
    assert list(sig_dec_png.parameters) == ["data"]

    sig_enc_png = inspect.signature(io.encode_png)
    assert list(sig_enc_png.parameters) == ["image", "compression_level"]
    assert sig_enc_png.parameters["compression_level"].default == 6

    sig_dec_jpg = inspect.signature(io.decode_jpeg)
    assert list(sig_dec_jpg.parameters) == ["data"]

    sig_enc_jpg = inspect.signature(io.encode_jpeg)
    assert list(sig_enc_jpg.parameters) == ["image", "quality", "subsampling"]
    assert sig_enc_jpg.parameters["quality"].default == 90
    assert sig_enc_jpg.parameters["subsampling"].default == "420"


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("level", [0, 1, 6, 9])
def test_png_roundtrip_u8_u16_all_channels(channels, dtype, level):
    rng = np.random.default_rng(100 + channels + level)
    hi = 256 if dtype == np.uint8 else 65536
    shape = (23, 31) if channels == 1 else (23, 31, channels)
    img = rng.integers(0, hi, size=shape, dtype=dtype)

    blob = io.encode_png(img, compression_level=level)
    assert isinstance(blob, bytes)
    assert blob.startswith(SIGNATURE)

    restored = io.decode_png(blob)
    assert restored.dtype == np.dtype(dtype)
    assert restored.shape == shape
    np.testing.assert_array_equal(restored, img)


def test_png_strided_and_buffer_inputs():
    rng = np.random.default_rng(7)
    base = rng.integers(0, 65536, size=(20, 24, 3), dtype=np.uint16).astype(">u2")
    strided = base[::-2, ::-2, :]
    blob = io.encode_png(strided)
    for buf in (blob, bytearray(blob), memoryview(blob)):
        dec = io.decode_png(buf)
        assert dec.dtype == np.uint16
        np.testing.assert_array_equal(dec, strided)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_png_adam7_and_palette_trns(dtype):
    rng = np.random.default_rng(19)
    hi = 256 if dtype == np.uint8 else 65536
    img = rng.integers(0, hi, size=(15, 19, 4), dtype=dtype)
    blob = _build_adam7_png(img)
    dec = io.decode_png(blob)
    assert dec.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(dec, img)

    # Palette + tRNS (color type 3, 4-bit)
    plte = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90], [200, 150, 100]], dtype=np.uint8)
    trns = bytes([0, 128])
    rows = bytes([0, (0 << 4) | 1, 0, (2 << 4) | 3])
    pal_png = (
        SIGNATURE
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 4, 3, 0, 0, 0))
        + _png_chunk(b"PLTE", plte.tobytes())
        + _png_chunk(b"tRNS", trns)
        + _png_chunk(b"IDAT", zlib.compress(rows))
        + _png_chunk(b"IEND")
    )
    pal_dec = io.decode_png(pal_png)
    expected = np.array(
        [
            [[10, 20, 30, 0], [40, 50, 60, 128]],
            [[70, 80, 90, 255], [200, 150, 100, 255]],
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(pal_dec, expected)


def test_jpeg_baseline_gray_and_rgb_420_444():
    y, x = np.mgrid[0:61, 0:73]
    gray = np.clip(128.0 + 90.0 * np.sin(0.15 * x) * np.cos(0.18 * y), 0, 255).astype(np.uint8)
    jpg_gray = io.encode_jpeg(gray, quality=92)
    assert jpg_gray.startswith(b"\xff\xd8") and jpg_gray.endswith(b"\xff\xd9")
    dec_gray = io.decode_jpeg(jpg_gray)
    assert dec_gray.dtype == np.uint8 and dec_gray.shape == gray.shape
    assert _psnr(gray, dec_gray) > 36.0

    rgb = np.stack(
        [
            np.clip(128.0 + 100.0 * np.sin(0.2 * x + 0.1 * y), 0, 255),
            np.clip(128.0 + 100.0 * np.cos(0.18 * y), 0, 255),
            np.clip(128.0 + 100.0 * np.sin(0.12 * x - 0.15 * y), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    jpg_444 = io.encode_jpeg(rgb, quality=92, subsampling="444")
    dec_444 = io.decode_jpeg(jpg_444)
    assert dec_444.dtype == np.uint8 and dec_444.shape == rgb.shape
    assert _psnr(rgb, dec_444) > 34.0

    jpg_420 = io.encode_jpeg(rgb, quality=92, subsampling="420")
    dec_420 = io.decode_jpeg(jpg_420)
    assert dec_420.dtype == np.uint8 and dec_420.shape == rgb.shape
    psnr_420 = _psnr(rgb, dec_420)
    assert psnr_420 > 31.0

    jpg_low = io.encode_jpeg(rgb, quality=25, subsampling="420")
    dec_low = io.decode_jpeg(jpg_low)
    assert psnr_420 > _psnr(rgb, dec_low)
    assert len(jpg_420) > len(jpg_low)


def test_pil_interop_if_available():
    PIL_Image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(2026)
    y, x = np.mgrid[0:45, 0:57]
    rgb = np.stack(
        [
            np.clip(128.0 + 95.0 * np.sin(0.17 * x), 0, 255),
            np.clip(128.0 + 95.0 * np.cos(0.19 * y), 0, 255),
            np.clip(128.0 + 80.0 * np.sin(0.11 * x + 0.13 * y), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    # PIL progressive JPEG -> slimcv.io.decode_jpeg
    buf = pyio.BytesIO()
    PIL_Image.fromarray(rgb).save(buf, format="JPEG", quality=92, progressive=True)
    dec_prog = io.decode_jpeg(buf.getvalue())
    assert dec_prog.shape == rgb.shape
    assert _psnr(rgb, dec_prog) > 31.0

    # slimcv.io.encode_jpeg -> PIL.Image.open
    our_jpg = io.encode_jpeg(rgb, quality=90, subsampling="420")
    pil_dec = np.asarray(PIL_Image.open(pyio.BytesIO(our_jpg)))
    assert pil_dec.shape == rgb.shape
    assert _psnr(rgb, pil_dec) > 31.0

    # PIL Adam7 PNG -> slimcv.io.decode_png
    rgba = rng.integers(0, 256, size=(29, 35, 4), dtype=np.uint8)
    pbuf = pyio.BytesIO()
    PIL_Image.fromarray(rgba).save(pbuf, format="PNG")
    np.testing.assert_array_equal(io.decode_png(pbuf.getvalue()), rgba)


def test_error_handling_on_corrupt_and_invalid_inputs():
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    png = bytearray(io.encode_png(img))

    # Corrupt chunk CRC
    bad_crc = bytearray(png)
    bad_crc[20] ^= 0xFF
    with pytest.raises((ValueError, RuntimeError)):
        io.decode_png(bytes(bad_crc))

    # Truncated PNG
    with pytest.raises((ValueError, RuntimeError)):
        io.decode_png(bytes(png[:-6]))

    # Bad signature
    with pytest.raises((ValueError, RuntimeError)):
        io.decode_png(b"NOTAPNG!")
    with pytest.raises((ValueError, RuntimeError)):
        io.decode_jpeg(b"NOTAJPEG!")

    # Truncated JPEG
    jpg = io.encode_jpeg(img)
    with pytest.raises((ValueError, RuntimeError)):
        io.decode_jpeg(jpg[:-2])

    # Invalid encoder arguments
    with pytest.raises((ValueError, RuntimeError)):
        io.encode_png(img.astype(np.float32))
    with pytest.raises((ValueError, RuntimeError)):
        io.encode_png(img, compression_level=10)
    with pytest.raises((ValueError, RuntimeError)):
        io.encode_jpeg(img.astype(np.uint16))
    with pytest.raises((ValueError, RuntimeError)):
        io.encode_jpeg(np.zeros((8, 8, 4), dtype=np.uint8))
    with pytest.raises((ValueError, RuntimeError)):
        io.encode_jpeg(img, quality=0)
    with pytest.raises((ValueError, RuntimeError)):
        io.encode_jpeg(img, subsampling="422")
