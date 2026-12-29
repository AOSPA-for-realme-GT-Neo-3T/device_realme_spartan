// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <linux/videodev2.h>
#include <sys/types.h>

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

#include "raw10.h"

namespace camss {

// The hardware ISP: the IFE of the Spectra 480 behind the camera driver's "pix" video nodes. Every
// buffer of such a node holds the sensor's RAW frame and up to two finished NV12 pictures of it.
// Without that driver nothing here is used and the GPU makes all pictures (GpuIsp).
//
// The look comes from the same tuning as the GPU's (raw10_isp), translated to the registers of the
// pixel pipeline. The noise reduction is the one on the Bayer pattern; it leaves more colour noise
// than the GPU's, which is why very dark scenes stay with that.
class HwIsp {
  public:
    // Planes of a buffer, as in the driver.
    static constexpr unsigned kRaw = 2, kPlanes = 4;

    struct Picture {
        int width = 0, height = 0;
        bool operator==(const Picture& o) const { return width == o.width && height == o.height; }
    };
    // What the stream needs.
    struct Plan {
        Picture picture[2];
        bool operator==(const Plan& o) const {
            return picture[0] == o.picture[0] && picture[1] == o.picture[1];
        }
        bool any() const { return picture[0].width > 0 || picture[1].width > 0; }
    };

    static bool isNode(int fd);

    HwIsp() = default;
    ~HwIsp() { release(); }
    HwIsp(const HwIsp&) = delete;
    HwIsp& operator=(const HwIsp&) = delete;

    // Before REQBUFS: format, geometry and first registers. width .. stride: the sensor mode's.
    // pictures: false if the hardware can't make them of this sensor's frames. 0 or -errno.
    int configure(int fd, unsigned width, unsigned height, unsigned stride, int black, bool pictures,
                  const Plan& plan);
    // After QUERYBUF for each buffer: maps the RAW frame and the pictures, for as long as the stream
    // or a frame of it lives.
    void map(int fd, const v4l2_buffer& buffer);
    const uint8_t* raw(unsigned index, std::shared_ptr<const void>* hold) const;
    // Before the buffers go.
    void release();

    const Plan& plan() const { return mPlan; }
    bool pictures() const { return mPictures; }

    // For the frames from the second after the next on: the part of the frame that is shown, 1 / zoom
    // of it, its middle beside the frame's by offX and offY of the frame's width. False if a picture
    // would have to be enlarged; it then shows the smallest part possible.
    bool setZoom(float zoom, float offX, float offY);
    // The RAW frames' noise in 10-bit codes, and the level above black it was measured at.
    struct Noise {
        float sigma = 1.0f, level = 100.0f;
    };
    // The look of the frames from then on. Tables change at most a few times a second.
    // exposureNs: the look makes up for it, see fits().
    void setLook(const raw10_isp& isp, const Noise& noise, double exposureNs);
    // Whether the frame that has just arrived was made with the exposure its look is for. A new look
    // comes a few frames after the exposure that asks for it.
    bool fits(double exposureNs) const;
    // Range of both pictures: limited as the encoder wants it, or full. While it changes, ready() is
    // false for some frames.
    void setRange(bool limited);
    bool limited() const;
    // Whether the frames come with a look already.
    bool ready() const;
    // One frame has arrived.
    void count();

    struct View {
        const uint8_t *y = nullptr, *uv = nullptr;
        size_t stride = 0;
    };
    // Row length of the pictures.
    static int stride(int width);
    struct Place {
        int fd = -1;  // dma-buf of an NV12 picture with that row length
        uint32_t y = 0, uv = 0;
    };
    // For a buffer that isn't queued: where the two pictures of its next frame go; fd -1: into the
    // buffer itself.
    bool place(unsigned index, const Place& first, const Place& second);
    // The picture of that size in a buffer.
    bool view(unsigned index, int width, int height, View* out) const;

  private:
    using Regs = std::vector<std::array<uint32_t, 2>>;
    static bool scaler(Regs* r, uint32_t base, int inW, int inH, const Picture& p, float zoom,
                       float offX, float offY);
    void colours(Regs* r, const raw10_isp& isp) const;
    void tone(Regs* r, const uint8_t* curve, unsigned bank) const;
    void blackLevel(Regs* r) const;
    void noiseTable(Regs* r, const Noise& noise, unsigned bank) const;
    void shading(Regs* r, const raw10_shading& s, unsigned bank) const;
    int write(const Regs& r, bool next) const;
    size_t pictureSize(int i) const;

    mutable std::mutex mLock;
    int mFd = -1;
    int mWidth = 0, mHeight = 0, mBlack = 64;
    size_t mRawSize = 0;
    bool mPictures = false, mStreaming = false;
    Plan mPlan;
    struct Mapping {
        uint8_t* data[kPlanes] = {};
        size_t size[kPlanes] = {};
        ~Mapping();
    };
    std::vector<std::shared_ptr<Mapping>> mMaps;
    std::vector<uint8_t> mPlaced;  // by buffer: pictures that went elsewhere
    Regs mZoomRegs, mColourRegs;
    std::array<uint8_t, 65> mCurve{};
    raw10_shading mShading{};
    Noise mNoise;
    unsigned mToneBank = 0, mShadingBank = 0, mNoiseBank = 0;
    unsigned mFrames = 0, mTablesAt = 0, mLookAt = 0;
    struct Exposure {
        unsigned from;  // frame
        double ns;
    };
    std::deque<Exposure> mExposures;
    bool mLook = false, mLimited = false;
    raw10_isp mLast{};  // the look's numbers; its tables may be gone
};

}  // namespace camss
