// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "raw10.h"

namespace camss {

// A cropped and scaled copy of the ISP's frame, made in the same GPU run.
struct GpuOutput {
    int cropX = 0, cropY = 0, cropW = 0, cropH = 0;  // in the ISP's frame; all even
    // The exact crop inside that one, in 1/65536 pixel (w16 0: it is the exact one). Steps of
    // whole even pixels make the picture shake and jump while zooming.
    int32_t x16 = 0, y16 = 0, w16 = 0, h16 = 0;
    int width = 0, height = 0;  // even; the crop may be up to 3 times as large, 2 for NV12
    bool limited = false;       // limited range instead of the ISP's full range
    bool nv12 = false;          // cb points to CbCr pairs, cr to cb + 1
    // Taken from this output instead of the frame (the crop is then in that
    // one): a small picture beside a large one, which may be more than twice
    // as small as the frame. Both planar or both NV12, and not from limited to
    // full range.
    int from = -1;
    // 4:2:0 result; null if the GPU did not make it. Valid until the next
    // convert() with outputs in the same slot.
    const uint8_t *y = nullptr, *cb = nullptr, *cr = nullptr;
    size_t yStride = 0, cStride = 0;
    int range = 0;  // of a picture not made here: 1 to be widened to full range, -1 to limited
};

// How gpu_scale.comp samples a plane along one axis: the crop's first and last
// sample, and the first output sample's position and the step, Q16.
struct ScaleAxis {
    int32_t lo, hi, start, step;
};
// crop, size: the even crop; at16, size16: the exact one or 0, 0; out: output
// samples in luma; half: 2 for chroma, else 1.
inline ScaleAxis scaleAxis(int crop, int size, int32_t at16, int32_t size16, int out, int half) {
    ScaleAxis a;
    a.lo = crop / half;
    a.hi = a.lo + size / half - 1;
    const int32_t from = (size16 ? at16 : crop << 16) / half;
    a.step = (size16 ? size16 / half : size / half << 16) / (out / half);
    a.start = from + a.step / 2 - 32768;
    return a;
}

// One frame: a packed RAW10 mode in, planar YUV 4:2:0 out, for
// GpuIsp::convert() half-size (the layout of Preview::convert()), for
// convertFull() of the mode's size.
struct GpuFrame {
    const uint8_t* raw = nullptr;
    size_t len = 0;
    int dmabuf = -1;  // the RAW buffer as a dma-buf (read in place), or -1 (copied)
    unsigned width = 0, height = 0, stride = 0;
    raw10_bayer bayer = RAW10_RGGB;
    const raw10_isp* isp = nullptr;
    uint8_t* y = nullptr;
    size_t yStride = 0;
    uint8_t* cb = nullptr;
    uint8_t* cr = nullptr;
    size_t cStride = 0;
    // Further sizes of this frame, and whether y, cb and cr are needed besides
    // them. If not, only the part of the frame that the outputs show is made.
    GpuOutput* outputs = nullptr;
    unsigned outputCount = 0;
    unsigned slot = 0;  // where the outputs go, 0 or 1: one can be read while the other is made
    bool copyOut = true;
};

// The conversions as Vulkan compute passes. Their output bytes equal the CPU
// path's (raw10_to_yuv420_tuned, raw10_preview_chroma() on each chroma plane,
// raw10_preview_luma_rows(); the full-size functions for convertFull()). One
// per process; thread-safe.
class GpuIsp {
  public:
    static GpuIsp& instance();
    // Sets up the device on first use; false if there is no usable GPU.
    bool available();
    // False if the GPU is unavailable or a step failed: the caller then runs
    // the CPU path. After a GPU error the instance stays off.
    bool convert(const GpuFrame& f);
    bool convertFull(const GpuFrame& f);
    // Forgets imported dma-bufs (call when the V4L2 buffers are freed).
    void releaseImports();
    // The same for one of them; other streams' buffers stay imported.
    void releaseImport(int dmabuf);
    // Turns the GPU path off for the rest of the process.
    void disable();
    // Per-pass GPU times in Timing::passMs (timestamp queries; self-test).
    void setProfiling(bool on);
    // For logs: device name, and whether frames are read in place.
    std::string describe();

    struct Timing {
        unsigned frames = 0;
        double gpuMs = 0.0, copyMs = 0.0, totalMs = 0.0;
        unsigned zeroCopy = 0;
        double passMs[5] = {0.0, 0.0, 0.0, 0.0, 0.0};  // demosaic, chroma, denoise, sharpen, scale
    };
    // Totals since the last call.
    Timing takeTiming();

  private:
    GpuIsp();
    ~GpuIsp();
    struct Impl;
    std::mutex lock;
    std::unique_ptr<Impl> impl;
};

}  // namespace camss
