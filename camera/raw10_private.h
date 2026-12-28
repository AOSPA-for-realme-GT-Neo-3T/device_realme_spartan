// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "raw10.h"

static inline bool fits(size_t size, size_t stride, size_t used, size_t rows)
{
    return used && stride >= used && size >= used &&
           rows && rows - 1 <= (size - used) / stride;
}

static inline unsigned sample(const uint8_t *group, unsigned i)
{
    return (group[i] << 2) | ((group[4] >> (2 * i)) & 3);
}

/* Shading grid cell and Q8 position in it of block i of n along an axis with
 * the given number of cells; the same integers as in gpu_isp.comp. */
static inline void lsc_axis(unsigned i, unsigned n, unsigned cells, unsigned *node, unsigned *frac)
{
    const unsigned step = (cells << 16) / n, pos = i * step + step / 2;
    *node = pos >> 16;
    *frac = (pos >> 8) & 255;
}

/* The grid interpolated to one row of blocks, Q18. */
struct lsc_row {
    unsigned v[3][RAW10_LSC_W];
};

static inline void lsc_load_row(const struct raw10_shading *lsc, unsigned by, unsigned rows,
                                struct lsc_row *row)
{
    unsigned iy, fy;
    lsc_axis(by, rows, RAW10_LSC_H - 1, &iy, &fy);
    for (int c = 0; c < 3; ++c) {
        const uint16_t *g = lsc->gain[c] + iy * RAW10_LSC_W;
        for (unsigned x = 0; x < RAW10_LSC_W; ++x)
            row->v[c][x] = g[x] * (256 - fy) + g[x + RAW10_LSC_W] * fy;
    }
}

/* Shading gains (Q10) of block bx of cols. */
static inline void lsc_gain(const struct lsc_row *row, unsigned bx, unsigned cols, unsigned g[3])
{
    unsigned ix, fx;
    lsc_axis(bx, cols, RAW10_LSC_W - 1, &ix, &fx);
    for (int c = 0; c < 3; ++c)
        g[c] = (row->v[c][ix] * (256 - fx) + row->v[c][ix + 1] * fx + 32768) >> 16;
}
