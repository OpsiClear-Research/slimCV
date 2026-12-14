"""PNG wire-format fixtures independent of external image readers and writers."""

import struct
import zlib

import numpy as np
import pytest

from slimcv import color, io, util


SIGNATURE = b"\x89PNG\r\n\x1a\n"
ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
         (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def _chunk(name, data=b""):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def _header(w, h, depth, kind, interlace=0):
    return _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, kind, 0, 0, interlace))


def _png(header, rows, *metadata):
    data = zlib.compress(rows)
    # Split inside the zlib header and trailer, including a legal empty IDAT.
    parts = (b"", data[:1], data[1:-2], data[-2:])
    return (SIGNATURE + header + b"".join(metadata)
            + b"".join(_chunk(b"IDAT", part) for part in parts) + _chunk(b"IEND"))


def _inspect(path):
    blob = path.read_bytes()
    assert blob.startswith(SIGNATURE)
    pos = len(SIGNATURE)
    chunks = {}
    while pos < len(blob):
        n, name = struct.unpack_from(">I4s", blob, pos)
        payload = blob[pos + 8:pos + 8 + n]
        assert blob[pos:pos + n + 12] == _chunk(name, payload)
        chunks[name] = chunks.get(name, b"") + payload
        pos += n + 12
    assert next(iter(chunks)) == b"IHDR" and next(reversed(chunks)) == b"IEND"
    assert chunks[b"IEND"] == b""
    return struct.unpack(">IIBBBBB", chunks[b"IHDR"]), zlib.decompress(chunks[b"IDAT"])


def _filtered(image, interlace, *, encoded=None):
    """Predict wire bytes using independent PNG byte-wise filters and pass order."""
    wire = bytearray()
    bpp = image.dtype.itemsize * (image.shape[2] if image.ndim == 3 else 1)
    for x, y, dx, dy in ADAM7 if interlace else ((0, 0, 1, 1),):
        pixels = image[y::dy, x::dx]
        if not pixels.size:
            continue
        rows = pixels.astype(image.dtype.newbyteorder(">"), copy=False).tobytes()
        n = pixels.shape[1] * bpp
        prev = bytes(n)
        for i in range(pixels.shape[0]):
            row = rows[i * n:(i + 1) * n]
            kind = encoded[len(wire)] if encoded is not None else (4 + i) % 5
            wire.append(kind)
            for j, sample in enumerate(row):
                left = row[j - bpp] if j >= bpp else 0
                up = prev[j]
                corner = prev[j - bpp] if j >= bpp else 0
                p = left + up - corner
                paeth = min((left, up, corner), key=lambda v: abs(p - v))
                predictor = (0, left, up, (left + up) // 2, paeth)[kind]
                wire.append((sample - predictor) % 256)
            prev = row
    return bytes(wire)


@pytest.mark.parametrize("channels,kind", [(1, 0), (2, 4), (3, 2), (4, 6)])
@pytest.mark.parametrize("dtype,interlace", [("u1", False), ("<u2", True), (">u2", False)])
def test_png_strided_samples_and_wire_order(tmp_path, channels, kind, dtype, interlace):
    path = tmp_path / "image.PNG"
    data = np.arange(9 * 11 * channels).reshape(9, 11, channels)
    original = (data * 469 + 93).astype(dtype)[::-1, ::-2, ::-1]
    io.imsave(path, original, check_contrast=False, interlace=interlace)
    header, encoded = _inspect(path)
    assert header == (6, 9, original.itemsize * 8, kind, 0, 0, interlace)
    assert encoded == _filtered(original, interlace, encoded=encoded)
    expected = original[..., 0] if channels == 1 else original
    restored = io.imread(path)
    assert restored.dtype == original.dtype.newbyteorder("=")
    assert restored.flags.c_contiguous and restored.flags.writeable
    np.testing.assert_array_equal(restored, expected)
    if channels == 2:
        gray, alpha = np.moveaxis(restored.astype(float) / np.iinfo(restored.dtype).max, -1, 0)
        np.testing.assert_allclose(io.imread(path, as_gray=True), (1 - alpha) + gray * alpha)


@pytest.mark.parametrize("dtype,interlace", [("u1", False), ("u2", True)])
def test_png_all_filters_split_idat_and_ancillary_chunks(tmp_path, dtype, interlace):
    path = tmp_path / "pixels.dat"
    image = np.random.default_rng(7).integers(0, 1 << (8 * np.dtype(dtype).itemsize), (13, 11, 4), dtype=dtype)
    path.write_bytes(_png(_header(11, 13, image.itemsize * 8, 6, interlace),
                          _filtered(image, interlace), _chunk(b"gAMA", struct.pack(">I", 45455)),
                          _chunk(b"tEXt", b"Comment\x00test"), _chunk(b"vpAg", b"private")))
    np.testing.assert_array_equal(io.imread(path), image)
    np.testing.assert_array_equal(io.imread(path, as_gray=True), color.rgb2gray(color.rgba2rgb(image)))
    io.imsave(path, image, format="png", check_contrast=False, interlace=interlace)
    _, encoded = _inspect(path)
    assert encoded == _filtered(image, interlace, encoded=encoded)


@pytest.mark.parametrize("bits", [1, 2, 4])
def test_packed_grayscale_padding_transparency_and_empty_adam7_passes(tmp_path, bits):
    path = tmp_path / "packed.png"
    mask = (1 << bits) - 1
    values = np.array([[0, 1, mask, 1, 0]], dtype=np.uint8)
    gray = values * (255 // mask)
    # Unused bits at the end of a scanline need not be zero.
    packed = np.packbits(np.unpackbits(values[:, :, None], axis=-1)[..., -bits:]).tobytes()
    path.write_bytes(_png(_header(5, 1, bits, 0), b"\0" + packed[:-1] + bytes([packed[-1] | 1]),
                          _chunk(b"tRNS", b"\x00\x01")))
    expected = np.stack([gray, (values != 1).astype(np.uint8) * 255], axis=2)
    np.testing.assert_array_equal(io.imread(path), expected)
    io.imsave(path, gray, bits=bits, interlace=True, check_contrast=False)
    assert _inspect(path)[0] == (5, 1, bits, 0, 0, 0, 1)
    np.testing.assert_array_equal(io.imread(path, as_gray=True), gray)


def test_palette_partial_alpha_and_interlaced_index_write(tmp_path):
    path = tmp_path / "index.png"
    colors = np.array([[1, 4, 6, 0], [5, 2, 3, 128], [9, 8, 7, 255]], dtype=np.uint8)
    indices = np.array([[0, 1, 2, 1, 0], [1, 2, 1, 0, 2]], dtype=np.uint8)
    path.write_bytes(_png(_header(5, 2, 2, 3), b"\x00\x19\x00\x00\x64\x80",
                          _chunk(b"PLTE", colors[:, :3].tobytes()), _chunk(b"tRNS", b"\x00\x80")))
    np.testing.assert_array_equal(io.imread(path), colors[indices])
    for palette in (colors, colors[:, :3]):
        io.imsave(path, indices, palette=palette, bits=2, interlace=True, check_contrast=False)
        assert _inspect(path)[0] == (5, 2, 2, 3, 0, 0, 1)
        np.testing.assert_array_equal(io.imread(path), palette[indices])


def test_rgb_transparency_compares_all_sixteen_bits(tmp_path):
    image = np.array([[[2, 128, 65534], [2, 128, 65535]]], dtype=np.uint16)
    path = tmp_path / "key.png"
    path.write_bytes(_png(_header(2, 1, 16, 2), b"\x00" + image.astype(">u2").tobytes(),
                          _chunk(b"tRNS", struct.pack(">HHH", 2, 128, 65534))))
    expected = np.concatenate((image, np.array([[[0], [65535]]], dtype=np.uint16)), axis=2)
    np.testing.assert_array_equal(io.imread(path), expected)


def test_png_format_conversion_contrast_and_collections(tmp_path):
    image = np.linspace(0, 1, 72).reshape(4, 6, 3)
    paths = [tmp_path / "a.dat", tmp_path / "b.dat"]
    for path, data in zip(paths, (image, image > 0.5)):
        io.imsave(path, data, format="PNG", compress_level=0, check_contrast=False)
        np.testing.assert_array_equal(io.imread(path), util.img_as_ubyte(data))
    images = io.imread_collection(paths, as_gray=True, conserve_memory=False)
    expected = np.stack([color.rgb2gray(util.img_as_ubyte(a)) for a in (image, image > 0.5)])
    np.testing.assert_array_equal(images.concatenate(), expected)
    np.testing.assert_array_equal(io.MultiImage(paths[0], as_gray=True, dtype=np.float32)[0], expected[0].astype("f4"))
    with pytest.warns(UserWarning, match="low contrast"):
        io.imsave(tmp_path / "constant.png", np.zeros((4, 6), dtype=np.uint8))


def _invalid_streams():
    header = _header(1, 1, 8, 0)
    data = zlib.compress(b"\x00\xff")
    body = _chunk(b"IDAT", data)
    end = _chunk(b"IEND")
    corrupt = bytearray(_chunk(b"tEXt", b"k\0v"))
    corrupt[-1] ^= 1
    for name, bad in {
        "oversized": _header(0x7FFFFFFF, 0x7FFFFFFF, 16, 6),
        "empty": _header(0, 1, 8, 0),
        "depth": _header(1, 1, 4, 2),
        "color": _header(1, 1, 8, 5),
        "interlace": _header(1, 1, 8, 0, 2),
        "duplicate": header + header,
        "critical": header + _chunk(b"TEST"),
        "metadata_crc": header + bytes(corrupt),
        "transparency": header + _chunk(b"tRNS", b"\x01\x00"),
        "missing_palette": _header(1, 1, 8, 3),
        "palette_index": _header(1, 1, 8, 3) + _chunk(b"PLTE", b"abc"),
        "palette_size": _header(1, 1, 1, 3) + _chunk(b"PLTE", b"abc" * 3),
    }.items():
        yield pytest.param(SIGNATURE + bad + body + end, id=name)
    for name, bad in {
        "short_pixels": _chunk(b"IDAT", zlib.compress(b"\x00")) + end,
        "excess_pixels": _chunk(b"IDAT", zlib.compress(bytes(65536))) + end,
        "filter": _chunk(b"IDAT", zlib.compress(b"\x05\x00")) + end,
        "invalid_zlib": _chunk(b"IDAT", b"not zlib") + end,
        "truncated_zlib": _chunk(b"IDAT", data[:-1]) + end,
        "extra_zlib": _chunk(b"IDAT", data + data) + end,
        "noncontiguous": body + _chunk(b"tEXt", b"k\0v") + _chunk(b"IDAT") + end,
        "late_transparency": body + _chunk(b"tRNS", b"\0\0") + end,
        "length": b"\xff\xff\xff\xff" + body[4:] + end,
        "truncated": body + end[:-1],
        "missing_end": body,
        "trailing": body + end + b"\x00",
    }.items():
        yield pytest.param(SIGNATURE + header + bad, id=name)


@pytest.mark.parametrize("blob", _invalid_streams())
def test_png_rejects_malformed_streams(tmp_path, blob):
    path = tmp_path / "malformed.png"
    path.write_bytes(blob)
    with pytest.raises(ValueError, match="PNG"):
        io.imread(path)


@pytest.mark.parametrize("shape,options", [((0, 1), {}), ((1, 2, 5), {}), ((2, 2, 3), {"bits": 4}),
                                         ((2, 2), {"bits": 16}), ((1, 1), {"compress_level": 10}),
                                         ((2, 2), {"palette": np.zeros((1, 3), dtype=np.uint8)})])
def test_png_encoder_rejects_invalid_inputs_before_opening(tmp_path, shape, options):
    path = tmp_path / "target.png"
    path.write_bytes(b"existing")
    with pytest.raises(ValueError, match="PNG"):
        io.imsave(path, np.ones(shape, dtype=np.uint8), check_contrast=False, **options)
    assert path.read_bytes() == b"existing"
