// SPDX-License-Identifier: Apache-2.0
#include "raw10_private.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

/* ---- Light sources ----
 *
 * The calibrated white points form a line in log(R/G), log(B/G) from 2300 K to
 * 7500 K. A light is a place on that line (in mired) and a signed distance
 * from it, positive on the green side, where fluorescent lamps lie. */

struct whites {
    float u[RAW10_WHITES], v[RAW10_WHITES], mired[RAW10_WHITES];
};

static struct whites load_whites(const struct raw10_cal *cal)
{
    struct whites w;
    for (int i = 0; i < RAW10_WHITES; ++i) {
        w.u[i] = logf(cal->white[i].rg);
        w.v[i] = logf(cal->white[i].bg);
        w.mired[i] = 1e6f / (float)cal->white[i].kelvin;
    }
    return w;
}

/* Nearest place on the line; beyond gets the distance past its ends. */
static struct raw10_white project(const struct whites *w, float u, float v, float *beyond)
{
    struct raw10_white best = { w->mired[0], 0.0f };
    float best_d2 = 1e9f;
    *beyond = 0.0f;
    for (int i = 0; i + 1 < RAW10_WHITES; ++i) {
        const float dx = w->u[i + 1] - w->u[i], dy = w->v[i + 1] - w->v[i];
        const float len = sqrtf(dx * dx + dy * dy);
        const float px = u - w->u[i], py = v - w->v[i];
        const float along = (px * dx + py * dy) / len, s = clampf(along, 0.0f, len);
        const float ex = px - dx / len * s, ey = py - dy / len * s;
        const float d2 = ex * ex + ey * ey;
        if (d2 < best_d2) {
            best_d2 = d2;
            best.mired = w->mired[i] + (w->mired[i + 1] - w->mired[i]) * s / len;
            best.tint = (dx * py - dy * px) / len;
            *beyond = fabsf(along - s);
        }
    }
    return best;
}

struct raw10_white raw10_kelvin(int kelvin)
{
    const float k = clampf((float)kelvin, RAW10_MIN_KELVIN, RAW10_MAX_KELVIN);
    return (struct raw10_white){ 1e6f / k, 0.0f };
}

struct raw10_white raw10_fluorescent(const struct raw10_cal *cal)
{
    const struct whites w = load_whites(cal);
    float beyond;
    return project(&w, logf(cal->fluorescent.rg), logf(cal->fluorescent.bg), &beyond);
}

void raw10_white_gains(const struct raw10_cal *cal, struct raw10_white white, float gain[3])
{
    const struct whites w = load_whites(cal);
    int i = 0;
    while (i + 2 < RAW10_WHITES && white.mired < w.mired[i + 1]) ++i;
    const float dx = w.u[i + 1] - w.u[i], dy = w.v[i + 1] - w.v[i];
    const float len = sqrtf(dx * dx + dy * dy);
    const float s = clampf((white.mired - w.mired[i]) / (w.mired[i + 1] - w.mired[i]), 0.0f, 1.0f);
    const float u = w.u[i] + dx * s - dy / len * white.tint;
    const float v = w.v[i] + dy * s + dx / len * white.tint;
    const float r = expf(-u), b = expf(-v);
    const float least = fminf(1.0f, fminf(r, b));
    gain[0] = r / least;
    gain[1] = 1.0f / least;
    gain[2] = b / least;
}

/* ---- Statistics ---- */

static float percentile(const unsigned *hist, unsigned n, float q)
{
    unsigned total = 0, i = 0;
    for (unsigned k = 0; k < n; ++k) total += hist[k];
    if (!total) return 0.0f;
    unsigned index = (unsigned)((float)(total - 1) * q);
    for (; i + 1 < n && index >= hist[i]; ++i) index -= hist[i];
    return (float)i;
}

/* The light source is the one that best explains the colours in view. A cell
 * looks like its light if it is grey, warmer if it is wood, skin or soil, which
 * is common, and only rarely cooler than its light: a scene that is mostly wood
 * still has its light at the cool end of its colours. The numbers were fitted to
 * simulated scenes under lights of 2850 to 6500 K and to frames of a wooden room
 * under a 6500 K lamp. */
#define LIGHT_STEPS 61
#define LIGHT_FIRST (1e6f / 7500)
#define LIGHT_LAST (1e6f / 2300)
#define WARMER 250.0f    /* mired */
#define COOLER 30.0f
#define OUTLIER 0.01f    /* objects of any colour */
#define EVIDENCE 25.0f   /* of all cells together, against the prior */

#define GREY_BINS 64
#define GREY_LO 0.15f /* R/G and B/G covered: 0.15 .. 1.85 */
#define GREY_STEP 0.0265f
/* White balance judges means of 64 x 64 RAW pixels: single samples are too
 * noisy in the dark to tell grey from colour. */
#define CELL 64
#define MAX_CELLS (8192 / CELL)

struct cell {
    float s[3];
    unsigned n;
    bool clipped;
};

/* The usable cells: their brightness and colour bin. */
#define MAX_USABLE 8192
struct colour { float g; uint16_t bin; };

static int by_brightness(const void *a, const void *b)
{
    const float x = ((const struct colour *)a)->g, y = ((const struct colour *)b)->g;
    return (x < y) - (x > y);
}

/* outdoor: 0 .. 1, how sure the brightness of the scene says daylight. */
static bool find_light(const struct whites *w, struct colour *cells, unsigned n, float outdoor,
                       struct raw10_white *light)
{
    if (n < 16) return false;
    qsort(cells, n, sizeof(*cells), by_brightness);
    const float top = fmaxf(cells[n * 3 / 100].g, 1.0f);
    float weight[GREY_BINS * GREY_BINS + 1] = {0.0f}, total = 0.0f;
    for (unsigned i = 0; i < n; ++i) {
        const float g = fminf(cells[i].g / top, 1.0f), wt = g * sqrtf(g);
        weight[cells[i].bin] += wt;
        total += wt;
    }
    /* The colours in view: place along the line, distance from it, weight. */
    static const unsigned kMost = 1024;
    struct { float mired, tint, beyond, off, share; } seen[1024];
    unsigned colours = 0;
    float near = 0.0f;
    for (int i = 0; i < GREY_BINS * GREY_BINS && colours < kMost; ++i) {
        if (weight[i] <= 0.0f) continue;
        const struct raw10_white p =
                project(w, logf(GREY_LO + GREY_STEP * ((float)(i / GREY_BINS) + 0.5f)),
                        logf(GREY_LO + GREY_STEP * ((float)(i % GREY_BINS) + 0.5f)),
                        &seen[colours].beyond);
        const float side = p.tint / (p.tint < 0.0f ? 0.09f : 0.12f), far = seen[colours].beyond / 0.12f;
        seen[colours].mired = p.mired;
        seen[colours].tint = p.tint;
        seen[colours].off = side * side + far * far;
        seen[colours].share = weight[i] / total;
        near += seen[colours].share * expf(-seen[colours].off);
        ++colours;
    }
    if (near < 0.02f) return false;

    /* Daylight is 4800 to 6300 K; blue sky and grass must not pull it away. */
    const float lo = LIGHT_FIRST + (1e6f / 6300 - LIGHT_FIRST) * outdoor;
    const float hi = LIGHT_LAST + (1e6f / 4800 - LIGHT_LAST) * outdoor;
    float best = -1e9f, mired = 1e6f / 5200;
    for (int k = 0; k < LIGHT_STEPS; ++k) {
        const float m = lo + (hi - lo) * (float)k / (LIGHT_STEPS - 1);
        const float prior = (m - 1e6f / 5200) / 90.0f;
        float score = -0.5f * prior * prior;
        for (unsigned i = 0; i < colours; ++i) {
            const float d = seen[i].mired - m;
            const float cost = d >= 0.0f ? d / WARMER : d * d / (COOLER * COOLER);
            score += EVIDENCE * seen[i].share * logf(OUTLIER + expf(-cost - seen[i].off));
        }
        if (score > best) {
            best = score;
            mired = m;
        }
    }
    float tint = 0.0f, share = 1e-6f;
    for (unsigned i = 0; i < colours; ++i) {
        if (fabsf(seen[i].mired - mired) > 40.0f || fabsf(seen[i].tint) > 0.2f || seen[i].beyond > 0.05f)
            continue;
        tint += seen[i].share * seen[i].tint;
        share += seen[i].share;
    }
    light->mired = mired;
    /* Lamps can be greenish, hardly ever magenta: that is a pink wall. */
    light->tint = clampf(tint / share, -0.02f, 0.22f * (1.0f - outdoor));
    return true;
}

bool raw10_measure(const uint8_t *raw, size_t raw_size, size_t stride,
                   size_t width, size_t height, enum raw10_bayer bayer, int black,
                   const struct raw10_cal *cal, const struct raw10_shading *lsc,
                   float outdoor, struct raw10_stats *out)
{
    if (!raw || !cal || !lsc || !out || (width | height) % 4 || width < 8 || height < 8 ||
        width > 8192 || black < 0 || black > 1023 ||
        (unsigned)bayer > RAW10_QUAD_GRBG ||
        !fits(raw_size, stride, width / 4 * 5, height))
        return false;

    const struct whites w = load_whites(cal);

    static const unsigned kTop = 1024;
    unsigned hist[3][1024] = {{0}}, noise[256] = {0};
    const bool quad = raw10_is_quad(bayer);
    bayer = raw10_order(bayer);
    const unsigned i0 = (bayer == RAW10_BGGR || bayer == RAW10_RGGB) ? 0 : 1, j0 = i0 ^ 1;
    const bool swap_rb = (bayer == RAW10_RGGB || bayer == RAW10_GRBG);
    struct cell cells[MAX_CELLS];
    struct colour seen[MAX_USABLE];
    double green = 0.0, level = 0.0;
    unsigned count = 0, usable = 0, quiet = 0;

    for (size_t y = 0; y < height; y += 16) {
        struct lsc_row row;
        lsc_load_row(lsc, (unsigned)(y / 4), (unsigned)(height / 4), &row);
        if (y % CELL == 0) memset(cells, 0, sizeof(cells));
        for (size_t x = 0; x < width; x += 16) {
            const uint8_t *a = raw + y * stride + x / 4 * 5;
            const uint8_t *b = a + raw10_place(1, quad) * stride, *c = a + raw10_place(2, quad) * stride;
            struct cell *cell = &cells[x / CELL];
            unsigned g[3];
            lsc_gain(&row, (unsigned)(x / 4), (unsigned)(width / 4), g);
            for (unsigned k = 0; k < 4; k += 2) {
                const unsigned i = (unsigned)raw10_place(i0 + k, quad);
                const unsigned j = (unsigned)raw10_place(j0 + k, quad);
                const unsigned c0 = sample(b, j), c1 = sample(a, i);
                const unsigned rgb[3] = { swap_rb ? c1 : c0,
                                          (sample(a, j) + sample(b, i) + 1) / 2,
                                          swap_rb ? c0 : c1 };
                for (int q = 0; q < 3; ++q) {
                    /* below black too, or noise would tint the dark */
                    const float v = (float)((int)rgb[q] - black) * (float)g[q] / 1024.0f;
                    const unsigned bin = v > 0.0f ? (unsigned)v : 0;
                    ++hist[q][bin < kTop ? bin : kTop - 1];
                    cell->s[q] += v;
                    cell->clipped |= rgb[q] > 980;
                    if (q == 1) green += v;
                }
                ++cell->n;
                ++count;
            }
            /* The mixed second difference of four greens of one phase is almost
             * all noise, with four times its variance. */
            const unsigned p0 = (unsigned)raw10_place(j0, quad), p1 = (unsigned)raw10_place(j0 + 2, quad);
            const int g00 = (int)sample(a, p0), g01 = (int)sample(a, p1);
            const int g10 = (int)sample(c, p0), g11 = (int)sample(c, p1);
            const int mean = (g00 + g01 + g10 + g11) / 4 - black;
            if (mean >= 8 && mean <= 800) {
                const int d = abs(g00 - g01 - g10 + g11);
                ++noise[d < 255 ? d : 255];
                level += mean;
                ++quiet;
            }
        }
        if (y % CELL != CELL - 16 && y + 16 < height) continue;
        for (size_t i = 0; i <= (width - 1) / CELL; ++i) {
            const struct cell *c = &cells[i];
            const float r = c->s[0], g = c->s[1], b = c->s[2];
            if (c->clipped || g < 6.0f * (float)c->n || r <= 0.0f || b <= 0.0f) continue;
            const int bu = (int)floorf((r / g - GREY_LO) / GREY_STEP);
            const int bv = (int)floorf((b / g - GREY_LO) / GREY_STEP);
            /* the last bin, off the line, holds colours beyond the grid */
            const bool in = bu >= 0 && bu < GREY_BINS && bv >= 0 && bv < GREY_BINS;
            if (usable < MAX_USABLE)
                seen[usable++] = (struct colour){ g / (float)c->n,
                                                  (uint16_t)(in ? bu * GREY_BINS + bv
                                                                : GREY_BINS * GREY_BINS) };
        }
    }

    memset(out, 0, sizeof(*out));
    for (int q = 0; q < 3; ++q) out->peak[q] = fmaxf(percentile(hist[q], kTop, 0.993f), 1.0f);
    out->mean_green = (float)(green / count);
    if (quiet > 32) {
        /* median |d| = 0.6745 * 2 sigma; half a code for the binning */
        out->noise = (percentile(noise, 256, 0.5f) + 0.5f) / 1.349f;
        out->noise_level = (float)(level / quiet);
    }
    out->white_found = find_light(&w, seen, usable, outdoor < 0.0f ? 0.0f : fminf(outdoor, 1.0f),
                                  &out->white);
    return true;
}

float raw10_white_level(const struct raw10_stats *s, const float gain[3], float scale)
{
    /* Bright colours get some headroom, as the matrix pushes them further out;
     * a scene without highlights is not stretched until it turns white; and
     * the dark gets at most 15x digital gain. */
    float white = s->peak[1] * gain[1];
    white = fmaxf(white, 0.8f * fmaxf(s->peak[0] * gain[0], s->peak[2] * gain[2]));
    white = fmaxf(white, 3.2f * s->mean_green * gain[1]);
    return clampf(white * scale, 64.0f, 959.0f);
}

float raw10_noise_codes(const struct raw10_stats *s, float white_level)
{
    if (s->noise_level <= 0.0f) return 2.0f;
    /* Photon noise grows with the square root of the level: rescale to 18% grey,
     * where the tone curve rises by about 400 codes per unit; the preview's 2x2
     * average and the weights of the channels leave about 0.8 of it. */
    const float grey = 0.18f * white_level;
    const float sigma = s->noise * clampf(sqrtf(grey / s->noise_level), 0.5f, 2.0f);
    return clampf(320.0f * sigma / white_level, 0.0f, 30.0f);
}

/* ---- Per-frame tables ---- */

static double tone(double x, double contrast)
{
    if (x <= 0.0) return 0.0;
    /* Soft highlight shoulder keeps detail in bright sky and lamps. */
    double mapped = x / (1.0 + 0.18 * x) * 1.18;
    if (mapped > 1.0) mapped = 1.0;
    double g = mapped <= 0.0031308 ? 12.92 * mapped : 1.055 * pow(mapped, 1.0 / 2.2) - 0.055;
    g += contrast * sin(2.0 * 3.141592653589793 * (g - 0.5));
    return g < 0.0 ? 0.0 : (g > 1.0 ? 1.0 : g);
}

void raw10_tone_curve(float contrast, uint8_t out[RAW10_TONE_N])
{
    for (unsigned i = 0; i < RAW10_TONE_N; ++i) {
        const double v = i < 512 ? (double)i : 512.0 + 4.0 * (i - 512) + 1.5;
        out[i] = (uint8_t)(255.0 * tone(v / 4094.0, contrast) + 0.5);
    }
    out[RAW10_TONE_N - 1] = 255;
}

void raw10_ccm(const struct raw10_cal *cal, float mired, float dim, int16_t ccm_q8[9])
{
    static const float node[RAW10_CCMS] = { 1e6f / 2300, 1e6f / 2850, 1e6f / 4000,
                                            1e6f / 5000, 1e6f / 6500, 1e6f / 7500 };
    int i = 0;
    while (i + 2 < RAW10_CCMS && mired < node[i + 1]) ++i;
    const float s = clampf((mired - node[i]) / (node[i + 1] - node[i]), 0.0f, 1.0f);
    dim = clampf(dim, 0.0f, 1.0f);
    for (int r = 0; r < 3; ++r) {
        int left = 256;
        for (int c = 0; c < 3; ++c) {
            const int k = 3 * r + c;
            const float good = (float)cal->ccm_q8[0][i][k] * (1.0f - s) +
                               (float)cal->ccm_q8[0][i + 1][k] * s;
            const float poor = (float)cal->ccm_q8[1][i][k] * (1.0f - s) +
                               (float)cal->ccm_q8[1][i + 1][k] * s;
            ccm_q8[k] = (int16_t)lroundf(good + (poor - good) * dim);
            left -= ccm_q8[k];
        }
        ccm_q8[4 * r] = (int16_t)(ccm_q8[4 * r] + left); /* rows sum to 256 */
    }
}

void raw10_make_shading(const struct raw10_cal *cal, float mired, float strength,
                        struct raw10_shading *out)
{
    const float warm = clampf((mired - 200.0f) / (1e6f / 2850 - 200.0f), 0.0f, 1.0f);
    strength = clampf(strength, 0.0f, 1.0f);
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < RAW10_LSC_N; ++i) {
            const float day = (float)cal->lsc_day->gain[c][i];
            const float g = day + ((float)cal->lsc_warm->gain[c][i] - day) * warm;
            out->gain[c][i] = (uint16_t)clampf(1024.5f + (g - 1024.0f) * strength, 1024.0f, 8191.0f);
        }
    }
}

void raw10_crop_shading(struct raw10_shading *s, unsigned top, unsigned rows, unsigned all)
{
    const struct raw10_shading full = *s;
    if (!all) return;
    for (unsigned y = 0; y < RAW10_LSC_H; ++y) {
        const float at = clampf(((float)top * (RAW10_LSC_H - 1) + (float)(y * rows)) / (float)all,
                                0.0f, RAW10_LSC_H - 1.001f);
        const unsigned n = (unsigned)at;
        const float f = at - (float)n;
        for (int c = 0; c < 3; ++c)
            for (unsigned x = 0; x < RAW10_LSC_W; ++x) {
                const uint16_t *g = full.gain[c] + n * RAW10_LSC_W + x;
                s->gain[c][y * RAW10_LSC_W + x] = (uint16_t)lroundf(
                        (float)g[0] * (1.0f - f) + (float)g[RAW10_LSC_W] * f);
            }
    }
}
