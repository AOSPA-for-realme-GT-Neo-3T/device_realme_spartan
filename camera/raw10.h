// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* With RAW10_QUAD, 2x2 pixels of a colour lie in the given order (Quad Bayer).
 * Such a frame is read as a Bayer frame of the same size: exchanging the two
 * middle rows and columns of each 4x4 block moves a pixel by one at most. */
enum raw10_bayer {
    RAW10_BGGR, RAW10_GBRG, RAW10_RGGB, RAW10_GRBG,
    RAW10_QUAD, RAW10_QUAD_BGGR = RAW10_QUAD, RAW10_QUAD_GBRG, RAW10_QUAD_RGGB, RAW10_QUAD_GRBG
};
static inline enum raw10_bayer raw10_order(enum raw10_bayer bayer)
{
    return (enum raw10_bayer)(bayer & 3);
}
static inline bool raw10_is_quad(enum raw10_bayer bayer)
{
    return bayer & RAW10_QUAD;
}
/* Where the row or column i of the Bayer frame lies in the sensor's frame. */
static inline size_t raw10_place(size_t i, bool quad)
{
    return quad && (((i >> 1) ^ i) & 1) ? i ^ 3 : i;
}
enum yuv420_order { YUV420_NV12, YUV420_NV21 };

struct camera_plane {
    uint8_t *data;
    size_t size;
    size_t stride;
};

struct raw10_curve {
    uint8_t red[1024], green[1024], blue[1024];
};

/* Lens shading gains (Q10, 1024 = 1.0, at most 8191) for R, G and B on a
 * 17 x 13 grid whose outer nodes lie on the edges of the sensor mode. */
#define RAW10_LSC_W 17
#define RAW10_LSC_H 13
#define RAW10_LSC_N (RAW10_LSC_W * RAW10_LSC_H)
struct raw10_shading {
    uint16_t gain[3][RAW10_LSC_N];
};

/* Tone curve from 12-bit linear light to 8 bits: every code up to 511, where
 * the curve is steep, then every fourth. */
#define RAW10_TONE_N 1408
static inline unsigned raw10_tone_index(unsigned linear)
{
    return linear < 512 ? linear : 512 + ((linear - 512) >> 2);
}

/* Tuning parameters of one frame. In linear light: black level, shading and
 * white balance gains (gain_q8: RAW codes above black to 12-bit linear, Q8,
 * at most 131071), then the colour matrix (ccm_q8, row-major RGB, 256 == 1.0,
 * rows summing to 256 keep greys neutral); then the tone curve.
 * sat_q8 scales chroma U/V around neutral 128 (256 == 1.0).
 * sharpen_q8 adds thresholded luma unsharp masking (0 = off, 64 = 0.25x).
 * denoise_uv enables 3x3 spatial chroma smoothing to suppress color speckle;
 * uv_passes (0..3) adds wider edge-preserving passes 2, 4 and 8 chroma
 * samples apart (the preview, whose chroma is coarser, runs at most two)
 * that average |diff| <= uv_thresh.
 * denoise_y_thresh applies an edge-preserving 3x3 luma grain filter for
 * |diff| <= thresh, denoise_y_wide a second one with samples 2 apart.
 * video: a full-size frame gets fewer filter passes, for moving pictures. */
struct raw10_isp {
    const uint8_t *tone; /* RAW10_TONE_N entries */
    const struct raw10_shading *lsc;
    int black;
    int gain_q8[3];
    int16_t ccm_q8[9];
    int sat_q8;
    int sharpen_q8;
    bool denoise_uv;
    int uv_passes;
    int uv_thresh;
    int denoise_y_thresh;
    bool denoise_y_wide;
    bool video;
};

/* Colour calibration of one sensor, from the stock tuning (raw10_cal.c). */
#define RAW10_WHITES 5
#define RAW10_CCMS 6
struct raw10_cal {
    /* R/G and B/G of a grey card above black, by colour temperature. */
    struct { int kelvin; float rg, bg; } white[RAW10_WHITES];
    struct { float rg, bg; } fluorescent; /* CWF, about 4150 K */
    /* [0] good light, [1] dim light; at 2300, 2850, 4000, 5000, 6500, 7500 K. */
    int16_t ccm_q8[2][RAW10_CCMS][9];
    const struct raw10_shading *lsc_warm, *lsc_day; /* up to 2850 K, from 5000 K */
};
/* sensor: 0 hi846, 1 imx471, 2 ov64b, 3 ov02b10 */
const struct raw10_cal *raw10_calibration(int sensor);

/* A light source: its place along the calibrated white points and its
 * distance from them (positive: greener, in natural-log ratio units). */
struct raw10_white {
    float mired, tint;
};
#define RAW10_MIN_KELVIN 2300
#define RAW10_MAX_KELVIN 7500
struct raw10_white raw10_kelvin(int kelvin);
struct raw10_white raw10_fluorescent(const struct raw10_cal *cal);
/* White balance gains, the smallest 1.0: what clips in RAW stays white. */
void raw10_white_gains(const struct raw10_cal *cal, struct raw10_white white, float gain[3]);

/* Sparse statistics of a RAW frame, after black level and shading. */
struct raw10_stats {
    bool white_found;         /* enough near-grey samples for an estimate */
    struct raw10_white white; /* the estimate */
    float peak[3];            /* 99.3rd percentile */
    float mean_green;
    float noise, noise_level; /* RAW noise (std dev) and the green level it was measured at */
};
bool raw10_measure(const uint8_t *raw, size_t raw_size, size_t stride,
                   size_t width, size_t height, enum raw10_bayer bayer, int black,
                   const struct raw10_cal *cal, const struct raw10_shading *lsc,
                   float outdoor, struct raw10_stats *out);
/* The level above black that becomes white; a scale below 1 brightens the picture. */
float raw10_white_level(const struct raw10_stats *stats, const float gain[3], float scale);
/* Luma noise the preview would have at mid-grey, in 8-bit codes: about 2 in
 * good light, 5 at the highest analogue gain, 8 and more in the dark. */
float raw10_noise_codes(const struct raw10_stats *stats, float white_level);

void raw10_tone_curve(float contrast, uint8_t tone[RAW10_TONE_N]);
/* Interpolated between the calibration's nodes. dim: 0 good light, 1 dim. */
void raw10_ccm(const struct raw10_cal *cal, float mired, float dim, int16_t ccm_q8[9]);
/* strength scales the correction: 1 full, 0 none. */
void raw10_make_shading(const struct raw10_cal *cal, float mired, float strength,
                        struct raw10_shading *out);

/* From the grid of a frame with all rows to that of its rows from top on. */
void raw10_crop_shading(struct raw10_shading *s, unsigned top, unsigned rows, unsigned all);

bool raw10_to_yuv420(const uint8_t *raw, size_t raw_size, size_t stride,
                     size_t width, size_t height, enum raw10_bayer bayer,
                     const struct raw10_curve *curve, enum yuv420_order order,
                     struct camera_plane y, struct camera_plane uv);

/* Half-size preview: demosaics RAW rows [row0, row1), both multiples of 4, of
 * the frame. raw, y and uv are the whole frame's; no filters run here. Then
 * raw10_preview_chroma() on each planar chroma plane, and on the luma
 * raw10_preview_luma_rows() stage 0 (denoise), stage 2 if denoise_y_wide and
 * stage 1 (sharpen), each from one plane into another. Row bands of a stage
 * may run in parallel. */
bool raw10_to_yuv420_tuned(const uint8_t *raw, size_t raw_size, size_t stride,
                           size_t width, size_t height, enum raw10_bayer bayer,
                           const struct raw10_isp *isp, size_t row0, size_t row1,
                           enum yuv420_order order,
                           struct camera_plane y, struct camera_plane uv);

bool raw10_preview_chroma(const struct raw10_isp *isp, size_t width, size_t height,
                          struct camera_plane c);

bool raw10_preview_luma_rows(const struct raw10_isp *isp, size_t width, size_t height, int stage,
                             struct camera_plane src, struct camera_plane dst,
                             size_t row0, size_t row1);

/* Full-resolution still path. width x height is the RAW mode; y is
 * width x height and u, v are width/2 x height/2 planar, full range.
 * 1. raw10_to_i420_full_rows(): demosaic RAW rows [row0, row1), both even.
 * 2. raw10_full_chroma() on u and on v, and raw10_full_luma_rows() on y with
 *    the preview's stages; with isp->video instead stage 2 if denoise_y_wide
 *    and stage 3, which denoises and sharpens at once.
 * Within a step, row bands and planes may run in parallel. */
bool raw10_to_i420_full_rows(const uint8_t *raw, size_t raw_size, size_t stride,
                             size_t width, size_t height, enum raw10_bayer bayer,
                             const struct raw10_isp *isp, size_t row0, size_t row1,
                             struct camera_plane y, struct camera_plane u,
                             struct camera_plane v);

bool raw10_full_chroma(const struct raw10_isp *isp, size_t width, size_t height,
                       struct camera_plane c);

bool raw10_full_luma_rows(const struct raw10_isp *isp, size_t width, size_t height, int stage,
                          struct camera_plane src, struct camera_plane dst,
                          size_t row0, size_t row1);

/* Unpack MIPI CSI-2 packed RAW10 (4 pixels per 5 bytes) into 16-bit
 * little-endian RAW16 (values 0..1023 in the low 10 bits). dst_stride_bytes
 * must be even and >= width * 2. */
bool raw10_unpack_raw16(const uint8_t *raw, size_t raw_size, size_t stride,
                        size_t width, size_t height, enum raw10_bayer bayer,
                        uint16_t *dst, size_t dst_size_bytes,
                        size_t dst_stride_bytes);

#ifdef __cplusplus
}
#endif
