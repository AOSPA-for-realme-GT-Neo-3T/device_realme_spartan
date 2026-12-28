// SPDX-License-Identifier: Apache-2.0
#include "raw10.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed at %d\n", __LINE__); exit(1); } } while (0)

static void check_frame(size_t w, size_t h, size_t stride, enum raw10_bayer pattern,
                        enum yuv420_order format)
{
    size_t size = h * stride, pitch = w / 2 + 8;
    uint8_t *src = calloc(1, size);
    struct camera_plane y = { malloc(pitch*h/2), pitch*h/2, pitch };
    struct camera_plane uv = { malloc(pitch*h/4), pitch*h/4, pitch };
    CHECK(src && y.data && uv.data);
    memset(y.data, 0x44, y.size);
    memset(uv.data, 0x44, uv.size);
    // Red field in each Bayer layout, with nonzero row padding.
    for (size_t row = 0; row < h; row++) {
        uint8_t *a = src + stride * row;
        if (row & 1) {
            for (size_t i = 0; i < w / 4; i++) {
                unsigned pos = pattern == RAW10_BGGR ? 1 : 0;
                a[5*i+pos] = a[5*i+pos+2] = 255;
                a[5*i+4] = pattern == RAW10_BGGR ? 0xcc : 0x33;
            }
        }
        memset(a+w/4*5, 0xff, stride-w/4*5);
    }
    struct raw10_curve lut = {0};
    lut.red[1023] = 255;
    CHECK(raw10_to_yuv420(src, size, stride, w, h, pattern, &lut, format, y, uv));
    for (size_t i = 0; i < y.size; i++)
        CHECK(y.data[i] == (i % pitch < w/2 ? 77 : 0x44));
    for (size_t i = 0; i < uv.size; i++) {
        int u = format == YUV420_NV12 ? 0 : 1;
        CHECK(uv.data[i] == (i % pitch < w/2 ? ((int)(i % 2) == u ? 85 : 255) : 0x44));
    }
    CHECK(!raw10_to_yuv420(src, size-stride, stride, w, h, pattern, NULL, format, y, uv));
    CHECK(!raw10_to_yuv420(src, size, 0, w, h, pattern, NULL, format, y, uv));
    CHECK(!raw10_to_yuv420(src, size, stride, w-2, h, pattern, NULL, format, y, uv));
    CHECK(!raw10_to_yuv420(src, size, stride, w, 0, pattern, NULL, format, y, uv));
    CHECK(!raw10_to_yuv420(src, size, stride, SIZE_MAX-3, h, pattern, NULL, format, y, uv));
    memset(src, 255, size);
    CHECK(raw10_to_yuv420(src, size, stride, w, h, pattern, NULL, format, y, uv));
    CHECK(y.data[0]==255 && uv.data[0]==128 && uv.data[1]==128);
    uv.size -= pitch;
    CHECK(!raw10_to_yuv420(src, size, stride, w, h, pattern, NULL, format, y, uv));
    free(y.data);
    free(uv.data);
    free(src);
}

// A frame and the same frame with its pixels laid out as Quad Bayer must give the
// same bytes in every function.
static void check_quad(size_t w, size_t h, size_t stride, enum raw10_bayer pattern)
{
    const enum raw10_bayer quad = (enum raw10_bayer)(pattern | RAW10_QUAD);
    const size_t size = h * stride, full = w * h, n = 2 * full;
    uint8_t *plain = malloc(size), *mixed = calloc(1, size), *out[2] = { malloc(n), malloc(n) };
    uint8_t tone[RAW10_TONE_N];
    struct raw10_shading lsc;
    struct raw10_stats stats[2];
    const struct raw10_cal *cal = raw10_calibration(1);
    CHECK(plain && mixed && out[0] && out[1] && cal);
    memset(stats, 0, sizeof(stats));
    unsigned seed = 1;
    for (size_t i = 0; i < size; ++i) {
        seed = seed * 1103515245u + 12345u;
        plain[i] = (uint8_t)((seed >> 16) % 5 ? 40 + i / 97 % 120 + (seed >> 20) % 40 : seed >> 24);
    }
    for (size_t y = 0; y < h; ++y)
        for (size_t x = 0; x < w; ++x) {
            const uint8_t *s = plain + y * stride + x / 4 * 5;
            uint8_t *d = mixed + raw10_place(y, true) * stride + x / 4 * 5;
            const size_t to = raw10_place(x, true) & 3;
            d[to] = s[x & 3];
            d[4] |= (uint8_t)(((s[4] >> (2 * (x & 3))) & 3) << (2 * to));
        }
    CHECK(memcmp(plain, mixed, size));
    raw10_make_shading(cal, 200.0f, 1.0f, &lsc);
    raw10_tone_curve(0.03f, tone);
    struct raw10_isp isp = { .tone = tone, .lsc = &lsc, .black = 64, .gain_q8 = { 2200, 1100, 1900 },
                             .ccm_q8 = { 330, -60, -14, -40, 340, -44, 6, -90, 340 } };
    for (int stage = 0; stage < 4; ++stage) {
        for (int i = 0; i < 2; ++i) {
            const uint8_t *src = i ? mixed : plain;
            const enum raw10_bayer order = i ? quad : pattern;
            const struct camera_plane y = { out[i], full, w }, u = { out[i] + full, full / 4, w / 2 };
            const struct camera_plane v = { out[i] + full + full / 4, full / 4, w / 2 };
            const struct camera_plane uv = { out[i] + full, full / 2, w };
            memset(out[i], 0x55, n);
            if (stage == 0)
                CHECK(raw10_to_yuv420(src, size, stride, w, h, order, NULL, YUV420_NV12, y, uv));
            else if (stage == 1)
                CHECK(raw10_to_yuv420_tuned(src, size, stride, w, h, order, &isp, 0, h, YUV420_NV12, y, uv));
            else if (stage == 2)
                CHECK(raw10_to_i420_full_rows(src, size, stride, w, h, order, &isp, 0, h, y, u, v));
            else
                CHECK(raw10_unpack_raw16(src, size, stride, w, h, order, (uint16_t *)out[i], n, 2 * w));
        }
        CHECK(!memcmp(out[0], out[1], n));
    }
    CHECK(raw10_measure(plain, size, stride, w, h, pattern, 64, cal, &lsc, 0.0f, &stats[0]));
    CHECK(raw10_measure(mixed, size, stride, w, h, quad, 64, cal, &lsc, 0.0f, &stats[1]));
    CHECK(!memcmp(&stats[0], &stats[1], sizeof(stats[0])));
    free(plain);
    free(mixed);
    free(out[0]);
    free(out[1]);
}

int main(void)
{
    check_quad(4656, 3496, 5824, RAW10_BGGR);
    check_quad(648, 488, 816, RAW10_GBRG);
    check_quad(648, 488, 816, RAW10_RGGB);
    check_quad(648, 488, 816, RAW10_GRBG);
    puts("PASS Quad Bayer frames give the bytes of their Bayer frames");
    check_frame(2328, 1748, 2912, RAW10_BGGR, YUV420_NV12);
    check_frame(3264, 2448, 4080, RAW10_GBRG, YUV420_NV21);
    puts("PASS synthetic RAW10 to NV12/NV21, both sensor sizes, strides, bounds and low bits");
    return 0;
}
