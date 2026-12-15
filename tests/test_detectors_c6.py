"""Tests for Cycle 6 detectors and descriptors in slimcv.calib3d and slimcv.feature."""

import numpy as np
import pytest

import slimcv.calib3d as calib3d
import slimcv.feature as feature


# ---------------------------------------------------------------------------
# 1. PatchMatch Stereo (Slanted Planes)
# ---------------------------------------------------------------------------

def test_stereo_patchmatch_slanted_plane():
    h, w = 72, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    def tex(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        v = (
            0.35 * np.sin(0.31 * x + 0.17 * y)
            + 0.30 * np.cos(0.53 * y - 0.23 * x)
            + 0.20 * np.sin(0.79 * x + 0.67 * y)
            + 0.15 * np.cos(1.13 * x - 0.89 * y)
        )
        return 127.5 + 105.0 * v

    a_gt, b_gt, c_gt = 0.20, 0.10, 5.0
    inv_n = 1.0 / np.sqrt(a_gt * a_gt + b_gt * b_gt + 1.0)
    n_gt = np.array([-a_gt * inv_n, -b_gt * inv_n, inv_n], dtype=np.float64)

    left = tex(yy, xx)
    x_l = (xx + b_gt * yy + c_gt) / (1.0 - a_gt)
    right = tex(yy, x_l)

    disp, normals = calib3d.stereo_patchmatch(
        left.astype(np.uint8),
        right.astype(np.uint8),
        max_disparity=32,
        patch_radius=5,
        iterations=3,
    )
    assert disp.shape == (h, w) and disp.dtype == np.float64
    assert normals.shape == (h, w, 3) and normals.dtype == np.float64

    norm_len = np.linalg.norm(normals, axis=-1)
    assert np.allclose(norm_len, 1.0, atol=1e-10)

    d_gt = a_gt * xx + b_gt * yy + c_gt
    roi = (slice(8, h - 8), slice(28, w - 8))
    mae = float(np.mean(np.abs(disp[roi] - d_gt[roi])))
    mean_cos = float(np.mean(np.sum(normals[roi] * n_gt[None, None, :], axis=-1)))
    assert mae < 0.25
    assert mean_cos > 0.99

    # Also verify [0, 1] RGB float input
    left_rgb = np.stack([left, np.roll(left, 1, axis=0), left * 0.8], axis=-1) / 255.0
    right_rgb = np.stack([right, np.roll(right, 1, axis=0), right * 0.8], axis=-1) / 255.0
    disp_rgb, normals_rgb = calib3d.stereo_patchmatch(
        left_rgb, right_rgb, max_disparity=32, patch_radius=5, iterations=3
    )
    assert disp_rgb.shape == (h, w)
    assert float(np.mean(np.abs(disp_rgb[roi] - d_gt[roi]))) < 0.35
    assert float(np.mean(np.sum(normals_rgb[roi] * n_gt[None, None, :], axis=-1))) > 0.98


# ---------------------------------------------------------------------------
# 2 & 3. LBD Compute & Match
# ---------------------------------------------------------------------------

def test_lbd_compute_and_match_rotated():
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    defs = [
        (35.0, 35.0, 35.0, 80.0, 0.25),
        (65.0, 40.0, 105.0, 40.0, 0.50),
        (55.0, 95.0, 95.0, 125.0, 0.80),
        (115.0, 65.0, 125.0, 120.0, 1.15),
    ]

    def eval_scene(y_grid: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
        val = np.full_like(y_grid, 30.0)
        for y1, x1, y2, x2, freq in defs:
            dy, dx = y2 - y1, x2 - x1
            length = float(np.hypot(dy, dx))
            d_along = ((y_grid - y1) * dy + (x_grid - x1) * dx) / length
            d_perp = ((y_grid - y1) * (-dx) + (x_grid - x1) * dy) / length
            mask = (d_along >= -2.0) & (d_along <= length + 2.0) & (np.abs(d_perp) <= 18.0)
            side = np.where(d_perp >= 0.0, 1.0, -0.3)
            mod = 100.0 + 70.0 * np.sin(freq * d_along) * side
            cand = 40.0 + mod * np.exp(-0.02 * d_perp * d_perp)
            val = np.where(mask, np.maximum(val, cand), val)
        return val

    img1 = eval_scene(yy, xx)
    cy, cx = 80.0, 80.0
    theta = np.deg2rad(32.0)
    ct, st = np.cos(theta), np.sin(theta)
    oy = cy + ((yy - cy) * ct - (xx - cx) * st)
    ox = cx + ((yy - cy) * st + (xx - cx) * ct)
    img2 = eval_scene(oy, ox)

    lines1 = np.array([[d[0], d[1], d[2], d[3]] for d in defs], dtype=np.float64)
    lines2 = np.zeros_like(lines1)
    for i, (y1, x1, y2, x2, _) in enumerate(defs):
        lines2[i, 0] = cy + ((y1 - cy) * ct + (x1 - cx) * st)
        lines2[i, 1] = cx + (-(y1 - cy) * st + (x1 - cx) * ct)
        lines2[i, 2] = cy + ((y2 - cy) * ct + (x2 - cx) * st)
        lines2[i, 3] = cx + (-(y2 - cy) * st + (x2 - cx) * ct)

    desc1 = feature.compute_lbd(img1, lines1, n_bands=9, band_width=7)
    desc2 = feature.compute_lbd(img2, lines2, n_bands=9, band_width=7)
    assert desc1.shape == (4, 72) and desc1.dtype == np.float64
    assert desc2.shape == (4, 72) and desc2.dtype == np.float64
    assert np.allclose(np.linalg.norm(desc1, axis=1), 1.0, atol=1e-10)

    matches, distances = feature.match_lbd(desc1, desc2, ratio_thresh=0.85)
    assert matches.ndim == 2 and matches.shape[1] == 2 and matches.dtype == np.int64
    assert distances.shape == (len(matches),) and distances.dtype == np.float64
    assert len(matches) >= 3
    assert np.all(matches[:, 0] == matches[:, 1])


# ---------------------------------------------------------------------------
# 4. Phase Congruency
# ---------------------------------------------------------------------------

def test_phase_congruency_contrast_invariance():
    h, w = 64, 64
    low_step = np.full((h, w), 0.50, dtype=np.float64)
    low_step[:, 32] = 0.51
    low_step[:, 33:] = 0.52

    high_step = np.full((h, w), 10.0, dtype=np.float64)
    high_step[:, 32] = 125.0
    high_step[:, 33:] = 240.0

    pc_low, ori_low, ft_low = feature.phase_congruency(low_step)
    pc_high, ori_high, ft_high = feature.phase_congruency(high_step)

    assert pc_low.shape == (h, w) and pc_low.dtype == np.float64
    assert ori_low.shape == (h, w) and ori_low.dtype == np.float64
    assert ft_low.shape == (h, w) and ft_low.dtype == np.float64

    assert pc_low[32, 32] > 0.80
    assert pc_high[32, 32] > 0.80
    assert abs(pc_low[32, 32] - pc_high[32, 32]) < 1e-4
    assert pc_low[32, 8] < 0.05
    assert abs(ft_low[32, 32]) < 0.05

    # Even line ridge -> |feature_type| near pi/2
    xx = np.arange(w, dtype=np.float64)[None, :] - 32.0
    line_img = np.broadcast_to(np.exp(-0.5 * xx * xx), (h, w)).copy()
    pc_line, _, ft_line = feature.phase_congruency(line_img)
    assert pc_line[32, 32] > 0.70
    assert abs(ft_line[32, 32]) > 1.0


# ---------------------------------------------------------------------------
# 5. Generalized Hough Transform
# ---------------------------------------------------------------------------

def test_hough_generalized_rotated_template():
    th, tw = 31, 31
    tpl = np.zeros((th, tw), dtype=np.float64)
    tpl[20, 5:26] = 1.0
    tpl[5:21, 8] = 1.0

    h, w = 150, 170
    img = np.zeros((h, w), dtype=np.float64)
    cy_gt, cx_gt, ang_gt = 74.0, 96.0, 45.0
    rad = np.deg2rad(ang_gt)
    ca, sa = np.cos(rad), np.sin(rad)

    ty_idx, tx_idx = np.nonzero(tpl)
    for ty, tx in zip(ty_idx, tx_idx):
        dy = float(ty) - 15.0
        dx = float(tx) - 15.0
        iy = int(round(cy_gt + (dx * sa + dy * ca)))
        ix = int(round(cx_gt + (dx * ca - dy * sa)))
        if 0 <= iy < h and 0 <= ix < w:
            img[iy, ix] = 1.0

    dets, scores = feature.hough_generalized(
        img, tpl, angle_step=15.0, scale_min=1.0, scale_max=1.0, scale_step=0.1, threshold=0.6
    )
    assert dets.ndim == 2 and dets.shape[1] == 4 and dets.dtype == np.float64
    assert scores.shape == (len(dets),) and scores.dtype == np.float64
    assert len(dets) >= 1
    assert scores[0] >= 0.75
    assert np.hypot(dets[0, 0] - cy_gt, dets[0, 1] - cx_gt) <= 2.0
    assert abs(dets[0, 3] - ang_gt) <= 15.0


# ---------------------------------------------------------------------------
# 6. Pure-Array QR Code (GF(256) RS + Perspective Warp + Byte/Alnum/Numeric)
# ---------------------------------------------------------------------------

def _gf256_tables():
    exp_t = [0] * 512
    log_t = [0] * 256
    x = 1
    for i in range(255):
        exp_t[i] = x
        log_t[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp_t[i] = exp_t[i - 255]
    return exp_t, log_t


def _rs_encode(data_cw: list[int], n_ecc: int) -> list[int]:
    exp_t, log_t = _gf256_tables()

    def gf_mul(a: int, b: int) -> int:
        return 0 if (a == 0 or b == 0) else exp_t[log_t[a] + log_t[b]]

    gen = [0] * (n_ecc + 1)
    gen[0] = 1
    for i in range(n_ecc):
        r = exp_t[i]
        for j in range(i + 1, 0, -1):
            gen[j] = gf_mul(gen[j], r) ^ gen[j - 1]
        gen[0] = gf_mul(gen[0], r)
    gen = gen[::-1]

    rem = list(data_cw) + [0] * n_ecc
    for i in range(len(data_cw)):
        f = rem[i]
        if f != 0:
            for j in range(n_ecc + 1):
                rem[i + j] ^= gf_mul(gen[j], f)
    return list(data_cw) + rem[len(data_cw) :]


def _make_qr_matrix(version: int, mode: str, text: str, mask_id: int = 2, corrupt_bytes: int = 0) -> np.ndarray:
    assert version in (1, 2)
    n = 21 + 4 * (version - 1)
    mod = np.full((n, n), -1, dtype=np.int32)

    def draw_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < n and 0 <= c < n:
                    if 0 <= dr <= 6 and 0 <= dc <= 6:
                        d = max(abs(dr - 3), abs(dc - 3))
                        mod[r, c] = 1 if d in (0, 1, 3) else 0
                    else:
                        mod[r, c] = 0

    draw_finder(0, 0)
    draw_finder(0, n - 7)
    draw_finder(n - 7, 0)

    if version == 2:
        ac = n - 7
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                d = max(abs(dr), abs(dc))
                mod[ac + dr, ac + dc] = 1 if d in (0, 2) else 0

    for i in range(8, n - 8):
        mod[6, i] = 1 if i % 2 == 0 else 0
        mod[i, 6] = 1 if i % 2 == 0 else 0
    mod[n - 8, 8] = 1

    # Format info: EC=M (00)
    fmt_data = (0 << 3) | (mask_id & 7)
    v = fmt_data << 10
    for i in range(14, 9, -1):
        if (v >> i) & 1:
            v ^= 0x537 << (i - 10)
    fmt_word = ((fmt_data << 10) | v) ^ 0x5412
    c1 = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    for i in range(15):
        bit = (fmt_word >> (14 - i)) & 1
        mod[c1[i]] = bit
        if i < 7:
            mod[n - 1 - i, 8] = bit
        else:
            mod[8, n - 15 + i] = bit

    data_len = 16 if version == 1 else 28
    ecc_len = 10 if version == 1 else 16

    bits: list[int] = []

    def push(val: int, nb: int) -> None:
        for i in range(nb - 1, -1, -1):
            bits.append((val >> i) & 1)

    if mode == "byte":
        push(4, 4)
        push(len(text), 8)
        for ch in text.encode("ascii"):
            push(ch, 8)
    elif mode == "alnum":
        table = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
        push(2, 4)
        push(len(text), 9)
        for i in range(0, len(text), 2):
            if i + 1 < len(text):
                push(table.index(text[i]) * 45 + table.index(text[i + 1]), 11)
            else:
                push(table.index(text[i]), 6)
    elif mode == "numeric":
        push(1, 4)
        push(len(text), 10)
        for i in range(0, len(text), 3):
            chunk = text[i : i + 3]
            if len(chunk) == 3:
                push(int(chunk), 10)
            elif len(chunk) == 2:
                push(int(chunk), 7)
            else:
                push(int(chunk), 4)
    push(0, 4)
    while len(bits) % 8 != 0:
        bits.append(0)
    data_cw = []
    for i in range(0, len(bits), 8):
        b = 0
        for k in range(8):
            b = (b << 1) | bits[i + k]
        data_cw.append(b)
    pad = [0xEC, 0x11]
    while len(data_cw) < data_len:
        data_cw.append(pad[len(data_cw) % 2])

    cw = _rs_encode(data_cw, ecc_len)
    for i in range(corrupt_bytes):
        cw[1 + 4 * i] ^= 0x5A

    def mask_bit(r: int, c: int) -> int:
        if mask_id == 0:
            return 1 if ((r + c) % 2 == 0) else 0
        if mask_id == 2:
            return 1 if (c % 3 == 0) else 0
        raise ValueError(mask_id)

    bit_idx = 0
    upward = True
    col = n - 1
    while col > 0:
        if col == 6:
            col -= 1
        for step in range(n):
            r = (n - 1 - step) if upward else step
            for c_off in range(2):
                c = col - c_off
                if mod[r, c] != -1:
                    continue
                b = 0
                if bit_idx < len(cw) * 8:
                    b = (cw[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1
                    bit_idx += 1
                mod[r, c] = b ^ mask_bit(r, c)
        col -= 2
        upward = not upward
    return mod.astype(np.uint8)


def _solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        u, v = src[i]
        y, x = dst[i]
        A[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -u * y, -v * y]
        b[2 * i] = y
        A[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -u * x, -v * x]
        b[2 * i + 1] = x
    h = np.linalg.solve(A, b)
    return np.array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0]).reshape(3, 3)


def test_qr_perspective_rs_and_modes():
    # 1) V1 Byte mode + perspective trapezoid + 2 corrupted bytes (RS corrects up to 5)
    qr1 = _make_qr_matrix(1, "byte", "SlimCV-QR!", mask_id=2, corrupt_bytes=2)
    n1 = qr1.shape[0]
    src_q = np.array([[0, 0], [0, n1], [n1, n1], [n1, 0]], dtype=np.float64)
    dst_q = np.array([[32.0, 38.0], [26.0, 172.0], [176.0, 160.0], [164.0, 30.0]], dtype=np.float64)
    H_inv = _solve_homography(dst_q, src_q)

    h, w = 210, 210
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    denom = H_inv[2, 0] * yy + H_inv[2, 1] * xx + H_inv[2, 2]
    mr = (H_inv[0, 0] * yy + H_inv[0, 1] * xx + H_inv[0, 2]) / denom
    mc = (H_inv[1, 0] * yy + H_inv[1, 1] * xx + H_inv[1, 2]) / denom
    ir = np.floor(mr).astype(np.int64)
    ic = np.floor(mc).astype(np.int64)
    inside = (ir >= 0) & (ir < n1) & (ic >= 0) & (ic < n1)
    img = np.full((h, w), 245.0, dtype=np.float64)
    img[inside] = np.where(qr1[ir[inside], ic[inside]] > 0, 15.0, 245.0)

    dets = feature.detect_and_decode_qr(img.astype(np.uint8))
    assert len(dets) == 1
    text, quad = dets[0]
    assert text == "SlimCV-QR!"
    assert quad.shape == (4, 2) and quad.dtype == np.float64
    assert np.max(np.linalg.norm(quad - dst_q, axis=1)) < 3.0

    # 2) V2 Alphanumeric mode with mask 0 and 3 corrupted bytes
    qr2 = _make_qr_matrix(2, "alnum", "HTTPS://SLIMCV.ORG", mask_id=0, corrupt_bytes=3)
    n2 = qr2.shape[0]
    img2 = np.full((220, 220), 250.0, dtype=np.float64)
    mod_px = 6
    ox, oy = 35, 35
    for r in range(n2):
        for c in range(n2):
            if qr2[r, c] > 0:
                img2[oy + r * mod_px : oy + (r + 1) * mod_px, ox + c * mod_px : ox + (c + 1) * mod_px] = 10.0
    dets2 = feature.detect_and_decode_qr(img2 / 255.0)
    assert len(dets2) == 1
    assert dets2[0][0] == "HTTPS://SLIMCV.ORG"


# ---------------------------------------------------------------------------
# 7. Barcodes (Code-128, Code-39, EAN-13)
# ---------------------------------------------------------------------------

_CODE128_PATTERNS = [
    "212222","222122","222221","121223","121322","131222","122213","122312","132212","221213",
    "221312","231212","112232","122132","122231","113222","123122","123221","223211","221132",
    "221231","213212","223112","312131","311222","321122","321221","312212","322112","322211",
    "212123","212321","232121","111323","131123","131321","112313","132113","132311","211313",
    "231113","231311","112133","112331","132131","113123","113321","133121","313121","211331",
    "231131","213113","213311","213131","311123","311321","331121","312113","312311","332111",
    "314111","221411","431111","111224","111422","121124","121421","141122","141221","112214",
    "112412","122114","122411","142112","142211","241211","221114","413111","241112","134111",
    "111242","121142","121241","114212","124112","124211","411212","421112","421211","212141",
    "214121","412121","111143","111341","131141","114113","114311","411113","411311","113141",
    "114131","311141","411131","211412","211214","211232","2331112",
]


def _render_code128b(text: str) -> str:
    codes = [104] + [ord(c) - 32 for c in text]
    chk = codes[0]
    for i, c in enumerate(codes[1:], start=1):
        chk += i * c
    codes.append(chk % 103)
    codes.append(106)
    bits = []
    for c in codes:
        pat = _CODE128_PATTERNS[c]
        for idx, ch in enumerate(pat):
            bits.append(("1" if idx % 2 == 0 else "0") * int(ch))
    return "".join(bits)


def _render_ean13(digits13: str) -> str:
    L = ["0001101","0011001","0010011","0111101","0100011","0110001","0101111","0111011","0110111","0001011"]
    G = ["0100111","0110011","0011011","0100001","0011101","0111001","0000101","0010001","0001001","0010111"]
    R = ["1110010","1100110","1101100","1000010","1011100","1001110","1010000","1000100","1001000","1110100"]
    par_tbl = ["LLLLLL","LLGLGG","LLGGLG","LLGGGL","LGLLGG","LGGLLG","LGGGLL","LGLGLG","LGLGGL","LGGLGL"]
    d = [int(ch) for ch in digits13]
    par = par_tbl[d[0]]
    bits = ["101"]
    for i in range(6):
        bits.append(L[d[i + 1]] if par[i] == "L" else G[d[i + 1]])
    bits.append("01010")
    for i in range(6):
        bits.append(R[d[i + 7]])
    bits.append("101")
    return "".join(bits)


def _render_code39(text: str) -> str:
    # 9-bit wide/narrow masks (LSB=elem8)
    tbl = {
        "0": 0x034, "1": 0x121, "2": 0x061, "3": 0x160, "4": 0x031,
        "5": 0x130, "6": 0x070, "7": 0x025, "8": 0x124, "9": 0x064,
        "A": 0x109, "B": 0x049, "C": 0x148, "D": 0x019, "E": 0x118,
        "F": 0x058, "G": 0x00D, "H": 0x10C, "I": 0x04C, "J": 0x01C,
        "K": 0x103, "L": 0x043, "M": 0x142, "N": 0x013, "O": 0x112,
        "P": 0x052, "Q": 0x007, "R": 0x106, "S": 0x046, "T": 0x016,
        "U": 0x181, "V": 0x0C1, "W": 0x1C0, "X": 0x091, "Y": 0x190,
        "Z": 0x0D0, "-": 0x085, ".": 0x184, " ": 0x0C4, "*": 0x094,
    }
    full = "*" + text + "*"
    bits = []
    for ci, ch in enumerate(full):
        mask = tbl[ch]
        for k in range(9):
            w = 3 if ((mask >> (8 - k)) & 1) else 1
            bits.append(("1" if k % 2 == 0 else "0") * w)
        if ci + 1 < len(full):
            bits.append("0")
    return "".join(bits)


def _paint_barcode(img: np.ndarray, bits: str, y0: int, y1: int, x0: int, mod_w: int) -> None:
    for i, b in enumerate(bits):
        if b == "1":
            img[y0:y1, x0 + i * mod_w : x0 + (i + 1) * mod_w] = 10.0


def test_barcodes_multi_symbology():
    h, w = 260, 460
    img = np.full((h, w), 250.0, dtype=np.float64)

    bits_128 = _render_code128b("SLIMCV-128")
    bits_ean = _render_ean13("4006381333931")
    bits_39 = _render_code39("CV39")

    _paint_barcode(img, bits_128, 25, 75, 30, 2)
    _paint_barcode(img, bits_ean, 105, 155, 45, 3)
    _paint_barcode(img, bits_39, 185, 235, 35, 2)

    dets = feature.detect_barcodes(img.astype(np.uint8))
    found = {(sym, txt): bbox for sym, txt, bbox in dets}
    assert ("CODE128", "SLIMCV-128") in found
    assert ("EAN13", "4006381333931") in found
    assert ("CODE39", "CV39") in found
    for _, _, bbox in dets:
        assert bbox.shape == (4,) and bbox.dtype == np.int64
        assert bbox[2] > bbox[0] and bbox[3] > bbox[1]
