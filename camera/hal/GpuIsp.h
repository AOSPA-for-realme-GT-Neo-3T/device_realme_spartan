// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "raw10.h"

namespace camss {

// A cropped and scaled copy of the preview frame, made in the same GPU run.
struct GpuOutput {
    int cropX = 0, cropY = 0, cropW = 0, cropH = 0;  // in the preview frame; all even
    int width = 0, height = 0;  // even; the crop may be up to twice as large
    bool limited = false;       // limited range instead of the ISP's full range
    // Planar 4:2:0 result; null if the GPU did not make it. Valid until the
    // next convert() with outputs.
    const uint8_t *y = nullptr, *cb = nullptr, *cr = nullptr;
    size_t yStride = 0, cStride = 0;
};

// One preview frame for GpuIsp::convert(): a packed RAW10 mode in, half-size
// planar YUV 4:2:0 out (the layout of Preview::convert()).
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
    // Further sizes of this frame (preview only), and whether y, cb and cr are
    // needed besides them.
    GpuOutput* outputs = nullptr;
    unsigned outputCount = 0;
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
