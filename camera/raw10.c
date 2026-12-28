// SPDX-License-Identifier: Apache-2.0
#include "raw10_private.h"
#include <stdlib.h>
#include <string.h>

static inline int clamp8(int v)
{
    return v < 0 ? 0 : (v > 255 ? 255 : v);
}

static inline bool valid_bayer(enum raw10_bayer bayer)
{
    return (unsigned)bayer <= RAW10_QUAD_GRBG;
}

static inline void unpack_rgb(const uint8_t *a, const uint8_t *b, unsigned dx,
                              enum raw10_bayer bayer,
                              unsigned *r10, unsigned *g10, unsigned *b10)
{
    const bool quad = raw10_is_quad(bayer);
    bayer = raw10_order(bayer);
    const bool green_diag_00 = (bayer == RAW10_GBRG || bayer == RAW10_GRBG);
    const bool swap_rb = (bayer == RAW10_RGGB || bayer == RAW10_GRBG);
    const unsigned at = dx + (green_diag_00 ? 1u : 0u);
    const unsigned i = (unsigned)raw10_place(at, quad);
    const unsigned j = (unsigned)raw10_place(at ^ 1u, quad);
    const unsigned c0 = sample(b, j);
    const unsigned c1 = sample(a, i);
    *g10 = (sample(a, j) + sample(b, i) + 1) / 2;
    *r10 = swap_rb ? c1 : c0;
    *b10 = swap_rb ? c0 : c1;
}

bool raw10_to_yuv420(const uint8_t *raw, size_t raw_size, size_t stride,
                     size_t width, size_t height, enum raw10_bayer bayer,
                     const struct raw10_curve *curve, enum yuv420_order order,
                     struct camera_plane y, struct camera_plane uv)
{
    if (!raw || !y.data || !uv.data || (width | height) % 4 ||
        width / 4 > SIZE_MAX / 5 ||
        !valid_bayer(bayer) ||
        (order != YUV420_NV12 && order != YUV420_NV21) ||
        !fits(raw_size, stride, width / 4 * 5, height) ||
        !fits(y.size, y.stride, width / 2, height / 2) ||
        !fits(uv.size, uv.stride, width / 2, height / 4))
        return false;

    const unsigned u = order == YUV420_NV12 ? 0 : 1;
    const bool quad = raw10_is_quad(bayer);
    for (size_t row = 0; row < height; row += 4) {
        uint8_t *chroma = uv.data + (row / 4) * uv.stride;
        for (size_t col = 0; col < width; col += 4) {
            int rs = 0, gs = 0, bs = 0;
            for (unsigned dy = 0; dy < 4; dy += 2) {
                const uint8_t *a = raw + raw10_place(row + dy, quad) * stride + col / 4 * 5;
                const uint8_t *b = raw + raw10_place(row + dy + 1, quad) * stride + col / 4 * 5;
                uint8_t *luma = y.data + ((row + dy) / 2) * y.stride + col / 2;
                for (unsigned dx = 0; dx < 4; dx += 2) {
                    unsigned r10, g10, b10;
                    unpack_rgb(a, b, dx, bayer, &r10, &g10, &b10);
                    int r = curve ? curve->red[r10] : r10 >> 2;
                    int g = curve ? curve->green[g10] : g10 >> 2;
                    int bl = curve ? curve->blue[b10] : b10 >> 2;
                    luma[dx / 2] = (uint8_t)((77 * r + 150 * g + 29 * bl + 128) >> 8);
                    rs += r;
                    gs += g;
                    bs += bl;
                }
            }
            chroma[col / 2 + u] =
                (uint8_t)clamp8((128 * 1024 - 43 * rs - 85 * gs + 128 * bs + 512) / 1024);
            chroma[col / 2 + (u ^ 1)] =
                (uint8_t)clamp8((128 * 1024 + 128 * rs - 107 * gs - 21 * bs + 512) / 1024);
        }
    }
    return true;
}

static inline int clamp12(int v)
{
    return v < 0 ? 0 : (v > 4095 ? 4095 : v);
}

/* RAW codes above black to 12-bit linear light, Q8, with the shading gains of
 * this place (Q10); the cap keeps a 10-bit code times it below 2^31. */
static inline void linear_gains(const struct raw10_isp *isp, const unsigned lsc[3], unsigned k[3])
{
    for (int c = 0; c < 3; ++c) {
        k[c] = ((unsigned)isp->gain_q8[c] * lsc[c] + 512) >> 10;
        if (k[c] > 2097151) k[c] = 2097151;
    }
}

/* One pixel from RAW10 to display RGB: black level, shading and white balance,
 * the colour matrix in linear light, then the tone curve. */
static inline void colour(const struct raw10_isp *isp, const unsigned k[3], int raw_r, int raw_g,
                          int raw_b, int *r, int *g, int *b)
{
    const int in[3] = { raw_r, raw_g, raw_b };
    int l[3], out[3];
    for (int c = 0; c < 3; ++c) {
        const unsigned v = in[c] > isp->black ? (unsigned)(in[c] - isp->black) : 0;
        const unsigned lin = (v * k[c] + 128) >> 8;
        l[c] = lin > 4095 ? 4095 : (int)lin;
    }
    for (int c = 0; c < 3; ++c) {
        const int16_t *m = isp->ccm_q8 + 3 * c;
        const int lin = clamp12((m[0] * l[0] + m[1] * l[1] + m[2] * l[2] + 128) >> 8);
        out[c] = isp->tone[raw10_tone_index((unsigned)lin)];
    }
    *r = out[0];
    *g = out[1];
    *b = out[2];
}

static bool valid_isp(const struct raw10_isp *isp)
{
    if (!isp || !isp->tone || !isp->lsc || isp->black < 0 || isp->black > 1023) return false;
    for (int c = 0; c < 3; ++c)
        if (isp->gain_q8[c] < 0 || isp->gain_q8[c] > 131071) return false;
    return true;
}

bool raw10_to_yuv420_tuned(const uint8_t *raw, size_t raw_size, size_t stride,
                           size_t width, size_t height, enum raw10_bayer bayer,
                           const struct raw10_isp *isp, size_t row0, size_t row1,
                           enum yuv420_order order,
                           struct camera_plane y, struct camera_plane uv)
{
    if (!raw || !y.data || !uv.data || (width | height) % 4 ||
        width / 4 > SIZE_MAX / 5 || !valid_isp(isp) ||
        (row0 | row1) % 4 || row0 >= row1 || row1 > height ||
        !valid_bayer(bayer) ||
        (order != YUV420_NV12 && order != YUV420_NV21) ||
        !fits(raw_size, stride, width / 4 * 5, height) ||
        !fits(y.size, y.stride, width / 2, height / 2) ||
        !fits(uv.size, uv.stride, width / 2, height / 4))
        return false;

    const int sat = isp->sat_q8 > 0 ? isp->sat_q8 : 256;
    const unsigned u = order == YUV420_NV12 ? 0 : 1;
    const bool quad = raw10_is_quad(bayer);

    for (size_t row = row0; row < row1; row += 4) {
        uint8_t *chroma = uv.data + (row / 4) * uv.stride;
        struct lsc_row shade;
        lsc_load_row(isp->lsc, (unsigned)(row / 4), (unsigned)(height / 4), &shade);
        for (size_t col = 0; col < width; col += 4) {
            int rs = 0, gs = 0, bs = 0;
            unsigned lsc[3], k[3];
            lsc_gain(&shade, (unsigned)(col / 4), (unsigned)(width / 4), lsc);
            linear_gains(isp, lsc, k);
            for (unsigned dy = 0; dy < 4; dy += 2) {
                const uint8_t *a = raw + raw10_place(row + dy, quad) * stride + col / 4 * 5;
                const uint8_t *b = raw + raw10_place(row + dy + 1, quad) * stride + col / 4 * 5;
                uint8_t *luma = y.data + ((row + dy) / 2) * y.stride + col / 2;
                for (unsigned dx = 0; dx < 4; dx += 2) {
                    unsigned r10, g10, b10;
                    int r, g, bl;
                    unpack_rgb(a, b, dx, bayer, &r10, &g10, &b10);
                    colour(isp, k, (int)r10, (int)g10, (int)b10, &r, &g, &bl);
                    luma[dx / 2] = (uint8_t)((77 * r + 150 * g + 29 * bl + 128) >> 8);
                    rs += r;
                    gs += g;
                    bs += bl;
                }
            }
            const int cbn = -43 * rs - 85 * gs + 128 * bs;
            const int crn = 128 * rs - 107 * gs - 21 * bs;
            int cb = (cbn + (cbn >= 0 ? 512 : -512)) / 1024;
            int cr = (crn + (crn >= 0 ? 512 : -512)) / 1024;
            cb = (cb * sat + (cb >= 0 ? 128 : -128)) / 256;
            cr = (cr * sat + (cr >= 0 ? 128 : -128)) / 256;
            chroma[col / 2 + u] = (uint8_t)clamp8(128 + cb);
            chroma[col / 2 + (u ^ 1)] = (uint8_t)clamp8(128 + cr);
        }
    }
    return true;
}

/* ---- Full-resolution path, used for still captures ----
 *
 * Malvar-He-Cutler gradient-corrected interpolation (5x5, integer /16) on the
 * linear RAW10 samples, then the same colour() and YCbCr maths as the 2x2
 * preview path. Edges are mirrored with Bayer parity kept. */

enum px_type { PX_R, PX_GR, PX_GB, PX_B }; /* GR: green on a red row, GB: on a blue row */

static inline int clamp10(int v)
{
    return v < 0 ? 0 : (v > 1023 ? 1023 : v);
}

static void bayer_types(enum raw10_bayer bayer, unsigned char t[2][2])
{
    /* t[y & 1][x & 1] */
    switch (raw10_order(bayer)) {
    case RAW10_RGGB: t[0][0] = PX_R;  t[0][1] = PX_GR; t[1][0] = PX_GB; t[1][1] = PX_B;  break;
    case RAW10_BGGR: t[0][0] = PX_B;  t[0][1] = PX_GB; t[1][0] = PX_GR; t[1][1] = PX_R;  break;
    case RAW10_GBRG: t[0][0] = PX_GB; t[0][1] = PX_B;  t[1][0] = PX_R;  t[1][1] = PX_GR; break;
    default:         t[0][0] = PX_GR; t[0][1] = PX_R;  t[1][0] = PX_B;  t[1][1] = PX_GB; break;
    }
}

static size_t mirror_index(long i, size_t n)
{
    if (i < 0) return (size_t)(-i);
    if ((size_t)i >= n) return 2 * n - 2 - (size_t)i;
    return (size_t)i;
}

/* Unpacks one RAW10 row into dst[2 .. width+1], with two mirrored samples on each side. */
static void unpack_row(const uint8_t *src, size_t width, bool quad, uint16_t *dst)
{
    uint16_t *d = dst + 2;
    const size_t one = raw10_place(1, quad), two = raw10_place(2, quad);
    for (size_t x = 0; x < width; x += 4) {
        const uint8_t *g = src + x / 4 * 5;
        const unsigned lo = g[4];
        d[x] = (uint16_t)((g[0] << 2) | (lo & 3));
        d[x + one] = (uint16_t)((g[1] << 2) | ((lo >> 2) & 3));
        d[x + two] = (uint16_t)((g[2] << 2) | ((lo >> 4) & 3));
        d[x + 3] = (uint16_t)((g[3] << 2) | ((lo >> 6) & 3));
    }
    dst[0] = d[2];
    dst[1] = d[1];
    d[width] = d[width - 2];
    d[width + 1] = d[width - 3];
}

/* r[0..4] are rows y-2..y+2, each pointing at sample x=0 of a padded row. */
static inline void mhc_pixel(const uint16_t *const r[5], size_t x, unsigned type,
                             int *R, int *G, int *B)
{
    const uint16_t *m2 = r[0], *m1 = r[1], *c0 = r[2], *p1 = r[3], *p2 = r[4];
    const int c = c0[x];
    const int diag = m1[x - 1] + m1[x + 1] + p1[x - 1] + p1[x + 1];
    if (type == PX_R || type == PX_B) {
        const int far = m2[x] + p2[x] + c0[x - 2] + c0[x + 2];
        const int g = (8 * c + 4 * (m1[x] + p1[x] + c0[x - 1] + c0[x + 1]) - 2 * far + 8) >> 4;
        const int o = (12 * c + 4 * diag - 3 * far + 8) >> 4;
        *G = g;
        if (type == PX_R) { *R = c; *B = o; } else { *B = c; *R = o; }
    } else {
        const int vfar = m2[x] + p2[x], hfar = c0[x - 2] + c0[x + 2];
        const int h = (10 * c + 8 * (c0[x - 1] + c0[x + 1]) - 2 * hfar - 2 * diag + vfar + 8) >> 4;
        const int v = (10 * c + 8 * (m1[x] + p1[x]) - 2 * vfar - 2 * diag + hfar + 8) >> 4;
        *G = c;
        if (type == PX_GR) { *R = h; *B = v; } else { *B = h; *R = v; }
    }
}

bool raw10_to_i420_full_rows(const uint8_t *raw, size_t raw_size, size_t stride,
                             size_t width, size_t height, enum raw10_bayer bayer,
                             const struct raw10_isp *isp, size_t row0, size_t row1,
                             struct camera_plane y, struct camera_plane u,
                             struct camera_plane v)
{
    if (!raw || !y.data || !u.data || !v.data || (width | height) % 4 ||
        width < 8 || height < 8 || width / 4 > SIZE_MAX / 5 || !valid_bayer(bayer) ||
        !valid_isp(isp) || (row0 | row1) % 2 || row0 >= row1 || row1 > height ||
        !fits(raw_size, stride, width / 4 * 5, height) ||
        !fits(y.size, y.stride, width, height) ||
        !fits(u.size, u.stride, width / 2, height / 2) ||
        !fits(v.size, v.stride, width / 2, height / 2))
        return false;

    const int sat = isp->sat_q8 > 0 ? isp->sat_q8 : 256;
    unsigned char types[2][2];
    bayer_types(bayer, types);
    const bool quad = raw10_is_quad(bayer);

    const size_t pw = width + 4, cw = width / 2;
    uint16_t *ring = malloc(6 * pw * sizeof(*ring));
    int *sums = malloc(3 * cw * sizeof(*sums));
    unsigned (*gains)[3] = malloc(cw * sizeof(*gains));
    if (!ring || !sums || !gains) {
        free(ring);
        free(sums);
        free(gains);
        return false;
    }

    long loaded = (long)row0 - 3; /* last logical row unpacked into the ring */
    for (size_t row = row0; row < row1; row += 2) {
        while (loaded < (long)row + 3) {
            ++loaded;
            unpack_row(raw + raw10_place(mirror_index(loaded, height), quad) * stride, width, quad,
                       ring + (size_t)((loaded + 12) % 6) * pw);
        }
        memset(sums, 0, 3 * cw * sizeof(*sums));
        struct lsc_row shade;
        lsc_load_row(isp->lsc, (unsigned)(row / 2), (unsigned)(height / 2), &shade);
        for (size_t c = 0; c < cw; ++c) {
            unsigned lsc[3];
            lsc_gain(&shade, (unsigned)c, (unsigned)cw, lsc);
            linear_gains(isp, lsc, gains[c]);
        }
        for (unsigned dy = 0; dy < 2; ++dy) {
            const size_t yy = row + dy;
            const uint16_t *r[5];
            for (int k = 0; k < 5; ++k)
                r[k] = ring + (size_t)(((long)yy - 2 + k + 12) % 6) * pw + 2;
            uint8_t *luma = y.data + yy * y.stride;
            const unsigned t0 = types[yy & 1][0], t1 = types[yy & 1][1];
            for (size_t x = 0; x < width; ++x) {
                int R, G, B;
                mhc_pixel(r, x, (x & 1) ? t1 : t0, &R, &G, &B);
                R = clamp10(R);
                G = clamp10(G);
                B = clamp10(B);
                int r0, g0, b0;
                colour(isp, gains[x / 2], R, G, B, &r0, &g0, &b0);
                luma[x] = (uint8_t)((77 * r0 + 150 * g0 + 29 * b0 + 128) >> 8);
                int *s = sums + (x / 2) * 3;
                s[0] += r0;
                s[1] += g0;
                s[2] += b0;
            }
        }
        uint8_t *cu = u.data + (row / 2) * u.stride;
        uint8_t *cv = v.data + (row / 2) * v.stride;
        for (size_t c = 0; c < cw; ++c) {
            const int *s = sums + c * 3;
            const int cbn = -43 * s[0] - 85 * s[1] + 128 * s[2];
            const int crn = 128 * s[0] - 107 * s[1] - 21 * s[2];
            int cb = (cbn + (cbn >= 0 ? 512 : -512)) / 1024;
            int cr = (crn + (crn >= 0 ? 512 : -512)) / 1024;
            cb = (cb * sat + (cb >= 0 ? 128 : -128)) / 256;
            cr = (cr * sat + (cr >= 0 ? 128 : -128)) / 256;
            cu[c] = (uint8_t)clamp8(128 + cb);
            cv[c] = (uint8_t)clamp8(128 + cr);
        }
    }
    free(ring);
    free(sums);
    free(gains);
    return true;
}

/* Separable [1 2 1]/4 smoothing of one planar chroma plane, row-major passes only. */
static void smooth_plane_3x3(struct camera_plane p, size_t w, size_t h)
{
    if (w < 3 || h < 3) return;
    uint8_t *buf = malloc(2 * w);
    if (!buf) return;
    for (size_t r = 0; r < h; ++r) {
        uint8_t *line = p.data + r * p.stride;
        int prev = line[0];
        for (size_t c = 1; c + 1 < w; ++c) {
            const int cur = line[c];
            line[c] = (uint8_t)((prev + 2 * cur + line[c + 1] + 2) >> 2);
            prev = cur;
        }
    }
    uint8_t *prev = buf, *save = buf + w;
    memcpy(prev, p.data, w);
    for (size_t r = 1; r + 1 < h; ++r) {
        uint8_t *cur = p.data + r * p.stride;
        const uint8_t *next = cur + p.stride;
        memcpy(save, cur, w);
        for (size_t c = 0; c < w; ++c)
            cur[c] = (uint8_t)((prev[c] + 2 * save[c] + next[c] + 2) >> 2);
        uint8_t *t = prev;
        prev = save;
        save = t;
    }
    free(buf);
}

/* Averages each sample with the eight that lie step apart and differ by at
 * most thresh ([1 2 1] weights, renormalised), so chroma speckle goes and
 * colour edges stay. Neighbours outside the plane are left out. */
static void sigma_plane(const uint8_t *src, uint8_t *dst, size_t stride, long w, long h, long step,
                        int thresh)
{
    /* 65536 / total weight, which is 4 .. 16 */
    static const int recip[17] = { 0, 0, 0, 0, 16384, 13107, 10923, 9362, 8192,
                                   7282, 6554, 5958, 5461, 5041, 4681, 4369, 4096 };
    for (long r = 0; r < h; ++r) {
        const uint8_t *rows[3] = { r >= step ? src + (size_t)(r - step) * stride : NULL,
                                   src + (size_t)r * stride,
                                   r + step < h ? src + (size_t)(r + step) * stride : NULL };
        uint8_t *out = dst + (size_t)r * stride;
        for (long c = 0; c < w; ++c) {
            const int center = rows[1][c];
            int sum = 4 * center, wt = 4;
            for (int dy = 0; dy < 3; ++dy) {
                if (!rows[dy]) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const long x = c + dx * step;
                    if ((dy == 1 && !dx) || x < 0 || x >= w) continue;
                    const int n = rows[dy][x], weight = (dy == 1 || !dx) ? 2 : 1;
                    if (abs(n - center) > thresh) continue;
                    sum += weight * n;
                    wt += weight;
                }
            }
            out[c] = (uint8_t)((sum * recip[wt] + 32768) >> 16);
        }
    }
}

static bool chroma_filters(const struct raw10_isp *isp, size_t w, size_t h, int smooth,
                           int max_passes, struct camera_plane c)
{
    if (!isp->denoise_uv) return true;
    for (int i = 0; i < smooth; ++i) smooth_plane_3x3(c, w, h);
    const int passes = isp->uv_thresh > 0 ? (isp->uv_passes < max_passes ? isp->uv_passes
                                                                         : max_passes) : 0;
    if (passes <= 0) return true;
    uint8_t *buf = malloc(h * c.stride);
    if (!buf) return false;
    uint8_t *from = c.data, *to = buf;
    for (int i = 0; i < passes; ++i) {
        sigma_plane(from, to, c.stride, (long)w, (long)h, 2L << i, isp->uv_thresh);
        uint8_t *t = from;
        from = to;
        to = t;
    }
    if (from != c.data)
        for (size_t r = 0; r < h; ++r) memcpy(c.data + r * c.stride, buf + r * c.stride, w);
    free(buf);
    return true;
}

bool raw10_full_chroma(const struct raw10_isp *isp, size_t width, size_t height,
                       struct camera_plane c)
{
    if (!isp || !c.data || (width | height) % 4 || !fits(c.size, c.stride, width / 2, height / 2))
        return false;
    /* Per-pixel demosaic leaves finer colour noise than the 2x2 preview
     * path; two passes make a 5-tap binomial. */
    return chroma_filters(isp, width / 2, height / 2, isp->video ? 1 : 2, isp->video ? 2 : 3, c);
}

bool raw10_preview_chroma(const struct raw10_isp *isp, size_t width, size_t height,
                          struct camera_plane c)
{
    if (!isp || !c.data || (width | height) % 4 || !fits(c.size, c.stride, width / 4, height / 4))
        return false;
    return chroma_filters(isp, width / 4, height / 4, 1, 2, c);
}

/* Reads only src, so row bands can run in parallel. Stages 0 and 2 are the
 * edge-preserving luma denoise (thresh in full-range codes) with neighbours 1
 * and 2 samples away, stage 1 the coring sharpen, stage 3 the stages 0 and 1
 * from the same samples. */
static bool luma_rows(int thresh, int gain, size_t width, size_t height, int stage,
                      struct camera_plane src, struct camera_plane dst, size_t row0, size_t row1)
{
    if (!src.data || !dst.data || src.data == dst.data || width < 5 || height < 5 ||
        row0 >= row1 || row1 > height || stage < 0 || stage > 3 ||
        !fits(src.size, src.stride, width, height) || !fits(dst.size, dst.stride, width, height))
        return false;
    static const int recip[7] = { 0, 65536, 32768, 21845, 16384, 13107, 10923 };
    const size_t step = stage == 2 ? 2 : 1;
    const bool off = stage == 1 ? gain <= 0 : thresh <= 0 && (stage != 3 || gain <= 0);
    for (size_t r = row0; r < row1; ++r) {
        const uint8_t *cur = src.data + r * src.stride;
        uint8_t *out = dst.data + r * dst.stride;
        if (r < step || r + step >= height || off) {
            memcpy(out, cur, width);
            continue;
        }
        const uint8_t *prev = cur - step * src.stride, *next = cur + step * src.stride;
        for (size_t c = 0; c < step; ++c) {
            out[c] = cur[c];
            out[width - 1 - c] = cur[width - 1 - c];
        }
        if (stage != 1) {
            const unsigned span = 2u * (unsigned)thresh; /* thresh >= 0 */
            for (size_t c = step; c + step < width; ++c) {
                const int center = cur[c];
                const int nb[4] = { cur[c - step], cur[c + step], prev[c], next[c] };
                int sum = center * 2, wt = 2;
                for (int k = 0; k < 4; ++k) {
                    const int in = (unsigned)(nb[k] - center + thresh) <= span;
                    sum += in ? nb[k] : 0;
                    wt += in;
                }
                int v = (sum * recip[wt] + 32768) >> 16;
                if (stage == 3 && gain > 0) {
                    const int diff = center - ((nb[0] + nb[1] + nb[2] + nb[3] + 2) >> 2);
                    if (diff > 10 || diff < -10) v = clamp8(v + ((diff * gain) >> 8));
                }
                out[c] = (uint8_t)v;
            }
        } else {
            for (size_t c = 1; c + 1 < width; ++c) {
                const int center = cur[c];
                const int blur = (cur[c - 1] + cur[c + 1] + prev[c] + next[c] + 2) >> 2;
                const int diff = center - blur;
                out[c] = (uint8_t)(diff > 10 || diff < -10 ? clamp8(center + ((diff * gain) >> 8))
                                                           : center);
            }
        }
    }
    return true;
}

bool raw10_full_luma_rows(const struct raw10_isp *isp, size_t width, size_t height, int stage,
                          struct camera_plane src, struct camera_plane dst,
                          size_t row0, size_t row1)
{
    int thresh = 0, gain = 0;
    if (isp && stage != 1 && isp->denoise_y_thresh > 0) {
        /* No 2x2 averaging here, so per-pixel grain is about 1.5x the preview's;
         * then the same limited-to-full range rescale as the preview filter. */
        thresh = isp->denoise_y_thresh * 3 / 2;
        thresh = (thresh * 255 + 109) / 219;
    }
    if (isp && (stage == 1 || stage == 3)) gain = isp->sharpen_q8;
    return luma_rows(thresh, gain, width, height, stage, src, dst, row0, row1);
}

bool raw10_preview_luma_rows(const struct raw10_isp *isp, size_t width, size_t height, int stage,
                             struct camera_plane src, struct camera_plane dst,
                             size_t row0, size_t row1)
{
    int thresh = 0, gain = 0;
    if (isp && stage != 1 && isp->denoise_y_thresh > 0)
        thresh = (isp->denoise_y_thresh * 255 + 109) / 219; /* tuned on limited range */
    if (isp && (stage == 1 || stage == 3)) gain = isp->sharpen_q8;
    return luma_rows(thresh, gain, width, height, stage, src, dst, row0, row1);
}

bool raw10_unpack_raw16(const uint8_t *raw, size_t raw_size, size_t stride,
                        size_t width, size_t height, enum raw10_bayer bayer,
                        uint16_t *dst, size_t dst_size_bytes,
                        size_t dst_stride_bytes)
{
    if (!raw || !dst || !width || !height || (width & 3u) ||
        width / 4 > SIZE_MAX / 5 || width > SIZE_MAX / 2 ||
        (dst_stride_bytes & 1u) ||
        !fits(raw_size, stride, width / 4 * 5, height) ||
        !fits(dst_size_bytes, dst_stride_bytes, width * 2, height))
        return false;

    const size_t groups = width / 4;
    const bool quad = raw10_is_quad(bayer);
    const size_t one = raw10_place(1, quad), two = raw10_place(2, quad);
    uint8_t *dst_bytes = (uint8_t *)dst;
    for (size_t row = 0; row < height; ++row) {
        const uint8_t *src = raw + raw10_place(row, quad) * stride;
        uint16_t *out = (uint16_t *)(dst_bytes + row * dst_stride_bytes);
        for (size_t g = 0; g < groups; ++g, src += 5, out += 4) {
            const uint8_t lo = src[4];
            out[0] = (uint16_t)(((unsigned)src[0] << 2) | (lo & 3u));
            out[one] = (uint16_t)(((unsigned)src[1] << 2) | ((lo >> 2) & 3u));
            out[two] = (uint16_t)(((unsigned)src[2] << 2) | ((lo >> 4) & 3u));
            out[3] = (uint16_t)(((unsigned)src[3] << 2) | ((lo >> 6) & 3u));
        }
    }
    return true;
}
