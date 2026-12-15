#include "slimcv/slimcv_c.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_ASSERT(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);\
            return 1;                                                         \
        }                                                                     \
    } while (0)

static void rodrigues_matrix(const double rvec[3], double R[9]) {
    const double theta = sqrt(rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]);
    if (theta < 1e-15) {
        R[0] = 1.0; R[1] = 0.0; R[2] = 0.0;
        R[3] = 0.0; R[4] = 1.0; R[5] = 0.0;
        R[6] = 0.0; R[7] = 0.0; R[8] = 1.0;
        return;
    }
    const double kx = rvec[0] / theta;
    const double ky = rvec[1] / theta;
    const double kz = rvec[2] / theta;
    const double c = cos(theta);
    const double s = sin(theta);
    const double v = 1.0 - c;

    R[0] = c + kx * kx * v;
    R[1] = kx * ky * v - kz * s;
    R[2] = kx * kz * v + ky * s;
    R[3] = ky * kx * v + kz * s;
    R[4] = c + ky * ky * v;
    R[5] = ky * kz * v - kx * s;
    R[6] = kz * kx * v - ky * s;
    R[7] = kz * ky * v + kx * s;
    R[8] = c + kz * kz * v;
}

static int test_error_handling(void) {
    double buf[12];
    slimcv_tsdf_t* bad_tsdf = NULL;
    slimcv_mot_t* bad_mot = NULL;
    slimcv_status_t st;

    const int api_ver = SLIMCV_C_API_VERSION;

    TEST_ASSERT(api_ver == 1);
    TEST_ASSERT(strcmp(slimcv_abi_version(), "1.0.0") == 0);

    st = slimcv_rgb2gray_f64(NULL, buf, 2, 2);
    TEST_ASSERT(st == SLIMCV_ERR_NULL);
    TEST_ASSERT(slimcv_last_error() != NULL);
    TEST_ASSERT(strlen(slimcv_last_error()) > 0);

    memset(buf, 0, sizeof(buf));
    st = slimcv_gaussian_f64(buf, buf + 4, 2, 2, -1.0, 0);
    TEST_ASSERT(st == SLIMCV_ERR_INVALID_ARG);
    TEST_ASSERT(strlen(slimcv_last_error()) > 0);

    bad_tsdf = slimcv_tsdf_create(-0.5, 0.1, 8);
    TEST_ASSERT(bad_tsdf == NULL);
    TEST_ASSERT(strlen(slimcv_last_error()) > 0);

    bad_mot = slimcv_mot_create(-1, 2, 0.3, 0.5, 0.1);
    TEST_ASSERT(bad_mot == NULL);
    TEST_ASSERT(strlen(slimcv_last_error()) > 0);

    /* Destroy on NULL must be safe */
    slimcv_pipeline_destroy(NULL);
    slimcv_tsdf_destroy(NULL);
    slimcv_mot_destroy(NULL);
    return 0;
}

static int test_rgb2gray_gaussian_sobel(void) {
    const double rgb[12] = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.5, 0.5, 0.5
    };
    double gray[4] = {0.0, 0.0, 0.0, 0.0};
    slimcv_status_t st = slimcv_rgb2gray_f64(rgb, gray, 2, 2);
    TEST_ASSERT(st == SLIMCV_OK);
    TEST_ASSERT(fabs(gray[0] - 0.2125) < 1e-12);
    TEST_ASSERT(fabs(gray[1] - 0.7154) < 1e-12);
    TEST_ASSERT(fabs(gray[2] - 0.0721) < 1e-12);
    TEST_ASSERT(fabs(gray[3] - 0.5) < 1e-12);

    /* Gaussian impulse preservation of mass */
    double impulse[81];
    double blurred[81];
    double sum = 0.0;
    size_t i;
    for (i = 0; i < 81; ++i) {
        impulse[i] = 0.0;
    }
    impulse[4 * 9 + 4] = 1.0;
    st = slimcv_gaussian_f64(impulse, blurred, 9, 9, 1.0, 1);
    TEST_ASSERT(st == SLIMCV_OK);
    for (i = 0; i < 81; ++i) {
        TEST_ASSERT(blurred[i] >= 0.0);
        sum += blurred[i];
    }
    TEST_ASSERT(fabs(sum - 1.0) < 1e-5);
    TEST_ASSERT(blurred[4 * 9 + 4] > blurred[4 * 9 + 5]);
    TEST_ASSERT(blurred[4 * 9 + 5] > blurred[0]);

    /* Sobel vertical step edge */
    double step_img[64];
    double edges[64];
    size_t r, c;
    for (r = 0; r < 8; ++r) {
        for (c = 0; c < 8; ++c) {
            step_img[r * 8 + c] = (c < 4) ? 0.0 : 1.0;
        }
    }
    st = slimcv_sobel_f64(step_img, edges, 8, 8);
    TEST_ASSERT(st == SLIMCV_OK);
    TEST_ASSERT(edges[4 * 8 + 0] < 1e-12);
    TEST_ASSERT(edges[4 * 8 + 7] < 1e-12);
    TEST_ASSERT(edges[4 * 8 + 3] > 0.4);
    TEST_ASSERT(edges[4 * 8 + 4] > 0.4);
    return 0;
}

static int test_resize_and_remap(void) {
    /* Resize constant 3-channel image */
    double src3[4 * 4 * 3];
    double dst3[6 * 8 * 3];
    size_t i;
    slimcv_status_t st;

    for (i = 0; i < 16; ++i) {
        src3[i * 3 + 0] = 0.2;
        src3[i * 3 + 1] = 0.5;
        src3[i * 3 + 2] = 0.8;
    }
    st = slimcv_resize_f64(src3, 4, 4, dst3, 6, 8, 3);
    TEST_ASSERT(st == SLIMCV_OK);
    for (i = 0; i < 48; ++i) {
        TEST_ASSERT(fabs(dst3[i * 3 + 0] - 0.2) < 1e-12);
        TEST_ASSERT(fabs(dst3[i * 3 + 1] - 0.5) < 1e-12);
        TEST_ASSERT(fabs(dst3[i * 3 + 2] - 0.8) < 1e-12);
    }

    /* Remap float32 2-channel with bilinear + constant border */
    float rsrc[4 * 4 * 2];
    float map_y[4 * 4];
    float map_x[4 * 4];
    float rdst[4 * 4 * 2];
    size_t r, c;
    for (r = 0; r < 4; ++r) {
        for (c = 0; c < 4; ++c) {
            const size_t idx = (r * 4 + c) * 2;
            rsrc[idx + 0] = (float)(10 * r + c);
            rsrc[idx + 1] = (float)(100 + r + 2 * c);
            map_y[r * 4 + c] = (float)r + 0.5f;
            map_x[r * 4 + c] = (float)c + 0.5f;
        }
    }
    map_y[0] = -2.0f;
    map_x[0] = -2.0f;

    st = slimcv_remap_f32(
        rsrc, 4, 4, 2,
        map_y, map_x, rdst, 4, 4,
        1, SLIMCV_BORDER_CONSTANT, -1.0f);
    TEST_ASSERT(st == SLIMCV_OK);

    /* Out-of-bounds pixel uses cval = -1.0f */
    TEST_ASSERT(fabsf(rdst[0] - (-1.0f)) < 1e-6f);
    TEST_ASSERT(fabsf(rdst[1] - (-1.0f)) < 1e-6f);

    /* Pixel (1, 1) samples (1.5, 1.5) = avg of (1,1), (1,2), (2,1), (2,2) */
    {
        const float expected_c0 = 0.25f * (11.0f + 12.0f + 21.0f + 22.0f);
        const float expected_c1 = 0.25f * (103.0f + 105.0f + 104.0f + 106.0f);
        const size_t p11 = (1 * 4 + 1) * 2;
        TEST_ASSERT(fabsf(rdst[p11 + 0] - expected_c0) < 1e-5f);
        TEST_ASSERT(fabsf(rdst[p11 + 1] - expected_c1) < 1e-5f);
    }
    return 0;
}

static int test_distance_transform_edt(void) {
    uint8_t mask[25];
    double dist[25];
    size_t r, c;
    slimcv_status_t st;

    for (r = 0; r < 5; ++r) {
        for (c = 0; c < 5; ++c) {
            mask[r * 5 + c] = 1;
        }
    }
    mask[2 * 5 + 2] = 0;

    st = slimcv_distance_transform_edt_f64(mask, dist, 5, 5);
    TEST_ASSERT(st == SLIMCV_OK);
    for (r = 0; r < 5; ++r) {
        for (c = 0; c < 5; ++c) {
            const double dr = (double)r - 2.0;
            const double dc = (double)c - 2.0;
            const double expected = sqrt(dr * dr + dc * dc);
            TEST_ASSERT(fabs(dist[r * 5 + c] - expected) < 1e-12);
        }
    }
    return 0;
}

static int test_stereo_sgm(void) {
    const size_t H = 32;
    const size_t W = 64;
    uint8_t left[32 * 64];
    uint8_t right[32 * 64];
    float disp[32 * 64];
    size_t r, c;
    int good = 0;
    int total = 0;
    slimcv_status_t st;

    /* Deterministic pseudo-random texture with horizontal shift of +5 in right */
    for (r = 0; r < H; ++r) {
        for (c = 0; c < W; ++c) {
            const uint32_t v_l = (uint32_t)((r * 73u + c * 139u + (r ^ c) * 29u + (c * c) * 7u) & 0xFFu);
            const size_t cr = (c + 5 < W) ? (c + 5) : (W - 1);
            const uint32_t v_r = (uint32_t)((r * 73u + cr * 139u + (r ^ cr) * 29u + (cr * cr) * 7u) & 0xFFu);
            left[r * W + c] = (uint8_t)v_l;
            right[r * W + c] = (uint8_t)v_r;
        }
    }

    st = slimcv_stereo_sgm_u8(left, right, disp, H, W, 0, 16, 5, 10, 120);
    TEST_ASSERT(st == SLIMCV_OK);

    for (r = 6; r < H - 6; ++r) {
        for (c = 12; c < W - 8; ++c) {
            ++total;
            if (fabsf(disp[r * W + c] - 5.0f) <= 1.0f) {
                ++good;
            }
        }
    }
    TEST_ASSERT(good * 2 > total);
    return 0;
}

static int test_solve_pnp_sqpnp(void) {
    const double K[9] = {
        500.0, 0.0, 320.0,
        0.0, 500.0, 240.0,
        0.0, 0.0, 1.0
    };
    const double rvec_true[3] = {0.10, -0.20, 0.15};
    const double tvec_true[3] = {0.30, -0.20, 4.00};
    const double obj_pts[8 * 3] = {
        -0.5, -0.5, 0.0,
         0.5, -0.5, 0.1,
         0.5,  0.5, -0.1,
        -0.5,  0.5, 0.2,
        -0.3,  0.0, 0.4,
         0.3,  0.2, -0.3,
         0.0, -0.4, 0.3,
         0.2,  0.4, 0.5
    };
    double img_pts[8 * 2];
    double R[9];
    double rvec_out[3] = {0.0, 0.0, 0.0};
    double tvec_out[3] = {0.0, 0.0, 0.0};
    size_t i;
    slimcv_status_t st;

    rodrigues_matrix(rvec_true, R);
    for (i = 0; i < 8; ++i) {
        const double X = obj_pts[3 * i + 0];
        const double Y = obj_pts[3 * i + 1];
        const double Z = obj_pts[3 * i + 2];
        const double xc = R[0] * X + R[1] * Y + R[2] * Z + tvec_true[0];
        const double yc = R[3] * X + R[4] * Y + R[5] * Z + tvec_true[1];
        const double zc = R[6] * X + R[7] * Y + R[8] * Z + tvec_true[2];
        img_pts[2 * i + 0] = K[0] * (xc / zc) + K[2];
        img_pts[2 * i + 1] = K[4] * (yc / zc) + K[5];
    }

    st = slimcv_solve_pnp_sqpnp(obj_pts, img_pts, 8, K, NULL, 0, rvec_out, tvec_out);
    TEST_ASSERT(st == SLIMCV_OK);
    for (i = 0; i < 3; ++i) {
        TEST_ASSERT(fabs(rvec_out[i] - rvec_true[i]) < 1e-6);
        TEST_ASSERT(fabs(tvec_out[i] - tvec_true[i]) < 1e-6);
    }
    return 0;
}

static int test_pipeline_handle(void) {
    const size_t H = 16;
    const size_t W = 16;
    double rgb[16 * 16 * 3];
    double dst[16 * 16];
    size_t r, c;
    slimcv_pipeline_t* pipe = slimcv_pipeline_create();
    slimcv_status_t st;

    TEST_ASSERT(pipe != NULL);

    for (r = 0; r < H; ++r) {
        for (c = 0; c < W; ++c) {
            const double val = (c < 8) ? 0.0 : 1.0;
            const size_t idx = (r * W + c) * 3;
            rgb[idx + 0] = val;
            rgb[idx + 1] = val;
            rgb[idx + 2] = val;
        }
    }

    st = slimcv_pipeline_run_rgb_sobel_f64(pipe, rgb, dst, H, W, 1.0);
    TEST_ASSERT(st == SLIMCV_OK);
    TEST_ASSERT(dst[8 * W + 0] < 1e-9);
    TEST_ASSERT(dst[8 * W + 15] < 1e-9);
    TEST_ASSERT(dst[8 * W + 7] > 0.1);
    TEST_ASSERT(dst[8 * W + 8] > 0.1);

    /* Declarative chain covering rgb2gray, scale, add, clamp, box_filter, iir_gaussian */
    {
        slimcv_array_view_t view;
        slimcv_pipeline_op_t ops[6];
        view.data = rgb;
        view.rows = H;
        view.cols = W;
        view.channels = 3;
        view.dtype = SLIMCV_DTYPE_F64;

        ops[0].op = SLIMCV_OP_RGB2GRAY;
        ops[0].parameter = 0.0;
        ops[0].border_reflect = 0;

        ops[1].op = SLIMCV_OP_SCALE;
        ops[1].parameter = 2.0;
        ops[1].border_reflect = 0;

        ops[2].op = SLIMCV_OP_ADD;
        ops[2].parameter = 0.1;
        ops[2].border_reflect = 0;

        ops[3].op = SLIMCV_OP_CLAMP;
        ops[3].parameter = 0.0;
        ops[3].border_reflect = 0;

        ops[4].op = SLIMCV_OP_BOX_FILTER;
        ops[4].parameter = 1.0;
        ops[4].border_reflect = 1;

        ops[5].op = SLIMCV_OP_IIR_GAUSSIAN;
        ops[5].parameter = 1.0;
        ops[5].border_reflect = 1;

        /* Insufficient dst_bytes rejected */
        st = slimcv_pipeline_run(pipe, &view, ops, 6, dst, 8);
        TEST_ASSERT(st == SLIMCV_ERR_INVALID_ARG);

        st = slimcv_pipeline_run(pipe, &view, ops, 6, dst, sizeof(dst));
        TEST_ASSERT(st == SLIMCV_OK);
        for (r = 0; r < H * W; ++r) {
            TEST_ASSERT(dst[r] >= 0.08 && dst[r] <= 1.02);
        }
        TEST_ASSERT(fabs(dst[8 * W + 0] - 0.1) < 0.01);
        TEST_ASSERT(fabs(dst[8 * W + 15] - 1.0) < 0.01);
    }

    slimcv_pipeline_destroy(pipe);
    return 0;
}

static int test_tsdf_handle(void) {
    const double K[9] = {
        100.0, 0.0, 8.0,
        0.0, 100.0, 8.0,
        0.0, 0.0, 1.0
    };
    const double pose[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    double depth[16 * 16];
    size_t i;
    size_t blocks = 0;
    slimcv_tsdf_t* vol = slimcv_tsdf_create(0.05, 0.15, 8);
    slimcv_status_t st;

    TEST_ASSERT(vol != NULL);
    for (i = 0; i < 256; ++i) {
        depth[i] = 2.0;
    }

    st = slimcv_tsdf_integrate(vol, depth, 16, 16, K, pose, NULL, 1.0, 5.0);
    TEST_ASSERT(st == SLIMCV_OK);
    st = slimcv_tsdf_num_blocks(vol, &blocks);
    TEST_ASSERT(st == SLIMCV_OK);
    TEST_ASSERT(blocks > 0);

    slimcv_tsdf_destroy(vol);
    return 0;
}

static int test_mot_handle(void) {
    slimcv_mot_t* mot = slimcv_mot_create(10, 2, 0.3, 0.5, 0.1);
    double tracks[8 * 6];
    size_t count = 0;
    int frame;
    slimcv_status_t st;

    TEST_ASSERT(mot != NULL);

    for (frame = 0; frame < 3; ++frame) {
        const double dets[2 * 4] = {
            10.0 + 2.0 * frame, 10.0 + 1.0 * frame, 50.0 + 2.0 * frame, 50.0 + 1.0 * frame,
            200.0 - 1.0 * frame, 200.0 + 2.0 * frame, 260.0 - 1.0 * frame, 260.0 + 2.0 * frame
        };
        const double scores[2] = {0.9, 0.85};
        st = slimcv_mot_update(mot, dets, 2, scores, tracks, 8, &count);
        TEST_ASSERT(st == SLIMCV_OK);
    }
    TEST_ASSERT(count == 2);
    TEST_ASSERT(tracks[4] > 0.0 && tracks[6 + 4] > 0.0);
    TEST_ASSERT(tracks[4] != tracks[6 + 4]);

    slimcv_mot_destroy(mot);
    return 0;
}

int main(void) {
    if (test_error_handling() != 0) return 1;
    if (test_rgb2gray_gaussian_sobel() != 0) return 1;
    if (test_resize_and_remap() != 0) return 1;
    if (test_distance_transform_edt() != 0) return 1;
    if (test_stereo_sgm() != 0) return 1;
    if (test_solve_pnp_sqpnp() != 0) return 1;
    if (test_pipeline_handle() != 0) return 1;
    if (test_tsdf_handle() != 0) return 1;
    if (test_mot_handle() != 0) return 1;

    printf("ALL C99 ABI TESTS PASSED\n");
    return 0;
}
