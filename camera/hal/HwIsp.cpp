// SPDX-License-Identifier: Apache-2.0
#define LOG_TAG "SpartanHwIsp"
#include "HwIsp.h"

#include <errno.h>
#include <log/log.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>

#include "camss-pix-480.h"

namespace camss {
namespace {
// Blocks of the pixel pipeline
constexpr uint32_t kLinear = 0x2e00, kNoise = 0x3400, kShading = 0x3600, kWhite = 0x3800, kMatrix = 0x3a00, kGamma = 0x3e00,
                   kYuv = 0x4000;
constexpr uint32_t kOutput[2] = {0x6400, 0x4c00};  // scalers and crops: video, display
constexpr unsigned long kSetup = _IOW('V', BASE_VIDIOC_PRIVATE + 19, struct pix480_setup);
constexpr unsigned long kPlace = _IOW('V', BASE_VIDIOC_PRIVATE + 22, struct pix480_place);
constexpr unsigned long kRegs = _IOW('V', BASE_VIDIOC_PRIVATE + 20, struct pix480_regs);

int align(int v, int a) { return (v + a - 1) / a * a; }
// As the video codec and gralloc lay out NV12, so that a picture can go straight into their buffers.
int strideOf(int width) { return align(width, 128); }
int uvOffset(int width, int height) { return strideOf(width) * height; }

// The grid of the shading unit, on the frame at half size: blocks of 2^shift sub-blocks.
struct Grid {
    int shift, xoff, yoff, sw, sh, nh, nv;
};
bool gridFor(int w, int h, Grid* g) {
    int nh = 16, nv = 12, s = 4;
    for (;;) {
        if (s) {
            --s;
        } else {
            if (nh < 9 || nv < 7) return false;
            nh -= 4;
            nv -= 3;
            s = 3;
        }
        const int bw0 = (w - 1 + nh) / nh, bh0 = (h - 1 + nv) / nv;
        const int sw = (bw0 + (1 << s) - 1) >> s, sh = (bh0 + (1 << s) - 1) >> s;
        const int bw = sw << s, bh = sh << s, ex = bw * nh - w, ey = bh * nv - h;
        if (ey >= bh || ex >= bw || sh < 9 || sw < 9 || bw < 0x12 || bh < 9) continue;
        const int xo = (ex + 1) >> 1;
        if (bw - xo < 0x12 || sw - xo % sw < 9) continue;
        *g = {s, xo, (ey + 1) >> 1, sw, sh, nh, nv};
        return true;
    }
}
// Registers of the grid, after the tables in what shading() makes.
constexpr size_t kGridRegs = 12;
uint32_t field(int v, unsigned bits) { return static_cast<uint32_t>(v) & ((1u << bits) - 1); }
}  // namespace

int HwIsp::stride(int width) { return strideOf(width); }

bool HwIsp::isNode(int fd) {
    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    return !ioctl(fd, VIDIOC_G_FMT, &f) && f.fmt.pix_mp.pixelformat == V4L2_PIX_FMT_ISP480;
}

size_t HwIsp::pictureSize(int i) const {
    const Picture& p = mPlan.picture[i];
    return p.width ? static_cast<size_t>(uvOffset(p.width, p.height)) * 3 / 2 : 0;
}

int HwIsp::write(const Regs& r, bool next) const {
    if (r.empty()) return 0;
    struct pix480_regs a{};
    a.flags = next ? PIX480_REGS_NEXT : 0;
    a.count = static_cast<uint32_t>(r.size());
    a.regs = reinterpret_cast<uintptr_t>(r.data());
    return ioctl(mFd, kRegs, &a) ? -errno : 0;
}

int HwIsp::configure(int fd, unsigned width, unsigned height, unsigned stride, int black,
                     bool pictures, const Plan& plan) {
    release();
    std::lock_guard<std::mutex> l(mLock);
    mFd = fd;
    mWidth = static_cast<int>(width);
    mHeight = static_cast<int>(height);
    mBlack = black;
    mRawSize = static_cast<size_t>(stride) * height;
    mPlan = plan;
    for (auto& p : mPlan.picture)
        if (!pictures || p.width > mWidth || p.height > mHeight || p.width % 2 || p.height % 2) p = {};
    mPictures = mPlan.any();
    mFrames = mTablesAt = mLookAt = 0;
    // The stream starts with the look as it was last.
    if (!mExposures.empty()) mExposures = {{0, mExposures.back().ns}};
    mToneBank = mShadingBank = mNoiseBank = 0;
    mZoomRegs.clear();

    struct pix480_setup s{};
    s.planes = 1u << PIX480_RAW;
    s.width = width & ~3u;
    s.height = height & ~1u;
    for (int i = 0; i < 2; ++i) {
        const Picture& p = mPlan.picture[i];
        if (!p.width) continue;
        s.planes |= 1u << i;
        s.picture[i] = {static_cast<uint32_t>(p.width), static_cast<uint32_t>(p.height),
                        static_cast<uint32_t>(strideOf(p.width)),
                        static_cast<uint32_t>(uvOffset(p.width, p.height))};
    }
    s.raw_stride = stride;
    s.raw_height = height;

    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    auto& mp = f.fmt.pix_mp;
    mp.width = width;
    mp.height = height;
    mp.pixelformat = V4L2_PIX_FMT_ISP480;
    mp.num_planes = kPlanes;
    for (int i = 0; i < 2; ++i) mp.plane_fmt[i].sizeimage = static_cast<uint32_t>(pictureSize(i));
    mp.plane_fmt[kRaw].sizeimage = stride * height;
    mp.plane_fmt[kRaw].bytesperline = stride;
    if (ioctl(fd, VIDIOC_S_FMT, &f)) return -errno;
    if (mp.pixelformat != V4L2_PIX_FMT_ISP480 || mp.plane_fmt[kRaw].sizeimage != stride * height)
        return -EINVAL;
    if (ioctl(fd, kSetup, &s)) return -errno;

    // Everything the pipeline needs, the look as it was last.
    Regs r;
    if (mPictures) {
        blackLevel(&r);
        // The noise filter's table scale, kernel and strength, for red and blue above green's.
        r.push_back({kNoise + 0x68, 0x00200020});
        r.push_back({kNoise + 0x6c, 0x00800080});
        for (const uint32_t o : {0x70u, 0x74u}) r.push_back({kNoise + o, 0x00555555});
        for (const uint32_t o : {0x7cu, 0x80u}) r.push_back({kNoise + o, 0x01400100});
        for (const uint32_t o : {0x94u, 0x98u, 0x9cu, 0xa0u}) r.push_back({kNoise + o, 0x08000800});
        noiseTable(&r, mNoise, 0);
        r.push_back({kNoise + 0x5c, 0});
        r.push_back({kNoise + 0x60, 0x101});
        for (int i = 0; i < 2; ++i)
            if (mPlan.picture[i].width)
                scaler(&r, kOutput[i], mWidth, mHeight, mPlan.picture[i], 1.0f, 0.0f, 0.0f);
        if (mLook) {
            r.insert(r.end(), mColourRegs.begin(), mColourRegs.end());
            uint8_t curve[RAW10_TONE_N];
            // Back to a curve that tone() can sample: only its nodes are read.
            memset(curve, 0, sizeof(curve));
            for (int i = 0; i <= 64; ++i)
                curve[raw10_tone_index(std::min(i * 64u, 4095u))] = mCurve[static_cast<size_t>(i)];
            tone(&r, curve, 0);
            r.push_back({kGamma + 0x5c, 0});
            r.push_back({kGamma + 0x60, 1});
            shading(&r, mShading, 0);
            r.push_back({kShading + 0x5c, 0});
        }
    }
    const int ret = write(r, false);
    mStreaming = ret == 0;
    if (ret)
        ALOGE("Settings refused: %s", strerror(-ret));
    else if (mPictures)
        ALOGI("Hardware pictures of %dx%d: %dx%d and %dx%d, %s range", mWidth, mHeight,
              mPlan.picture[0].width, mPlan.picture[0].height, mPlan.picture[1].width,
              mPlan.picture[1].height, mLimited ? "limited" : "full");
    return ret;
}

HwIsp::Mapping::~Mapping() {
    for (unsigned i = 0; i < kPlanes; ++i)
        if (data[i]) munmap(data[i], size[i]);
}

void HwIsp::map(int fd, const v4l2_buffer& b) {
    std::lock_guard<std::mutex> l(mLock);
    auto m = std::make_shared<Mapping>();
    for (unsigned i = 0; i <= kRaw; ++i) {
        const size_t size = i == kRaw ? mRawSize : mPictures ? pictureSize(static_cast<int>(i)) : 0;
        if (!size) continue;
        void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, b.m.planes[i].m.mem_offset);
        if (p == MAP_FAILED) {
            ALOGE("Mapping a frame failed: %s", strerror(errno));
            continue;
        }
        m->data[i] = static_cast<uint8_t*>(p);
        m->size[i] = size;
    }
    if (mMaps.size() <= b.index) mMaps.resize(b.index + 1);
    mMaps[b.index] = std::move(m);
}

const uint8_t* HwIsp::raw(unsigned index, std::shared_ptr<const void>* hold) const {
    std::lock_guard<std::mutex> l(mLock);
    if (index >= mMaps.size() || !mMaps[index]) return nullptr;
    *hold = mMaps[index];
    return mMaps[index]->data[kRaw];
}

void HwIsp::release() {
    std::lock_guard<std::mutex> l(mLock);
    mMaps.clear();
    mPlaced.clear();  // the driver forgets it with the end of the stream
    mPictures = mStreaming = false;
    mFd = -1;
}

bool HwIsp::place(unsigned index, const Place& first, const Place& second) {
    std::lock_guard<std::mutex> l(mLock);
    if (mPlaced.size() <= index) mPlaced.resize(index + 1);
    struct pix480_place a{};
    a.index = index;
    for (int i = 0; i < 2; ++i) {
        const Place& to = i ? second : first;
        if (to.fd < 0) continue;
        a.planes |= 1u << i;
        a.to[i].fd = to.fd;
        a.to[i].y = to.y;
        a.to[i].uv = to.uv;
    }
    if (!a.planes && !mPlaced[index]) return true;
    if (a.planes && !mPictures) return false;
    mPlaced[index] = 0;
    if (ioctl(mFd, kPlace, &a)) {
        ALOGW("A picture can't go into another buffer: %s", strerror(errno));
        return false;
    }
    mPlaced[index] = static_cast<uint8_t>(a.planes);
    return true;
}

bool HwIsp::view(unsigned index, int width, int height, View* out) const {
    std::lock_guard<std::mutex> l(mLock);
    if (index >= mMaps.size() || !mMaps[index]) return false;
    for (int i = 0; i < 2; ++i) {
        const Picture& p = mPlan.picture[i];
        const uint8_t* data = mMaps[index]->data[i];
        if (p.width != width || p.height != height || !data) continue;
        if (index < mPlaced.size() && (mPlaced[index] >> i & 1)) continue;
        *out = {data, data + uvOffset(width, height), static_cast<size_t>(strideOf(width))};
        return true;
    }
    return false;
}
void HwIsp::count() {
    std::lock_guard<std::mutex> l(mLock);
    ++mFrames;
}

void HwIsp::setRange(bool limited) {
    std::lock_guard<std::mutex> l(mLock);
    if (mLimited == limited) return;
    mLimited = limited;
    if (!mLook) return;
    mColourRegs.clear();
    colours(&mColourRegs, mLast);
    if (!mPictures) return;
    if (const int e = write(mColourRegs, true)) ALOGW("Range refused: %s", strerror(-e));
    mLookAt = std::max(mLookAt, mFrames + 3);
}

bool HwIsp::limited() const {
    std::lock_guard<std::mutex> l(mLock);
    return mLimited;
}

bool HwIsp::ready() const {
    std::lock_guard<std::mutex> l(mLock);
    return mPictures && mLook && mFrames >= mLookAt;
}

// M/N scaler, then a window out of its result. The step has 21 fraction bits.
bool HwIsp::scaler(Regs* r, uint32_t base, int inW, int inH, const Picture& p, float zoom, float offX,
                   float offY) {
    double k = std::min(static_cast<double>(inW) / p.width, static_cast<double>(inH) / p.height) /
               std::max(zoom, 1.0f);
    const bool fits = k >= 0.999;
    k = std::max(k, 1.0);
    const int sw = std::max(static_cast<int>(inW / k / 4) * 4, p.width);
    const int sh = std::max(static_cast<int>(inH / k / 4) * 4, p.height);
    const auto place = [](int room, double off) {
        return std::clamp(static_cast<int>((room / 2.0 + off) / 2) * 2, 0, room);
    };
    const int x = place(sw - p.width, offX * inW / k), y = place(sh - p.height, offY * inW / k);
    const auto step = [](int in, int out) {
        const uint32_t s = static_cast<uint32_t>((static_cast<int64_t>(in) << 21) / out);
        return (s <= 4u << 21 ? 3u : s <= 8u << 21 ? 2u : 1u) << 30 | s;
    };
    for (int c = 0; c < 2; ++c) {
        const uint32_t scale = base + 0x200u * c, crop = base + 0x400 + 0x200u * c;
        const int half = c + 1, w = sw / half, h = sh / half;
        const auto u = [](int v) { return static_cast<uint32_t>(v); };
        const Regs more = {
                {scale + 0x64, 0x600},
                {scale + 0x68, u(inW - 1) << 16 | u(inH - 1)},
                {scale + 0x6c, step(inW, w)},
                {scale + 0x70, 0},
                {scale + 0x74, step(inH, h)},
                {scale + 0x78, 0},
                {scale + 0x7c, u(h - 1) << 16},
                {scale + 0x80, u(w - 1) << 16},
                {scale + 0x60, 1},
                {crop + 0x68, u(y / half) << 16 | u((y + p.height) / half - 1)},
                {crop + 0x6c, u(x / half) << 16 | u((x + p.width) / half - 1)},
                {crop + 0x70, 0xff0000},
                {crop + 0x74, c ? 0x17u : 0x16u},
                {crop + 0x78, c ? 0xff0000u : 0u},
                {crop + 0x7c, c ? 0x17u : 0u},
                {crop + 0x60, c ? 0x3e01u : 0xe01u},
        };
        r->insert(r->end(), more.begin(), more.end());
    }
    return fits;
}

bool HwIsp::setZoom(float zoom, float offX, float offY) {
    std::lock_guard<std::mutex> l(mLock);
    if (!mPictures) return false;
    Regs r;
    bool fits = true;
    for (int i = 0; i < 2; ++i)
        if (mPlan.picture[i].width)
            fits &= scaler(&r, kOutput[i], mWidth, mHeight, mPlan.picture[i], zoom, offX, offY);
    if (r != mZoomRegs) {
        const int e = write(r, true);
        if (e)
            ALOGW("Zoom refused: %s", strerror(-e));
        else
            mZoomRegs = std::move(r);
    }
    return fits;
}

// The black level goes before the gains: nine straight pieces between eight points, 14 bits, slopes
// in Q12, each piece for red, the two greens and blue.
void HwIsp::blackLevel(Regs* r) const {
    const uint32_t black = static_cast<uint32_t>(mBlack) << 4;
    const auto point = [&](uint32_t i) { return black + (16383 - black) * i / 8; };
    r->push_back({kLinear + 0x58, 0});
    r->push_back({kLinear + 0x0c, 1});
    r->push_back({kLinear + 0x08, 0});
    for (uint32_t i = 0; i < 9; ++i)
        for (int c = 0; c < 4; ++c)
            r->push_back({kLinear + 0x14, i ? (point(i - 1) - black) | 4096u << 14 : 0});
    r->push_back({kLinear + 0x0c, 0});
    r->push_back({kLinear + 0x08, 0});
    for (uint32_t c = 0; c < 4; ++c)
        for (uint32_t i = 0; i < 4; ++i)
            r->push_back({kLinear + 0x68 + c * 16 + i * 4, point(2 * i) | point(2 * i + 1) << 16});
    r->push_back({kLinear + 0x5c, 0});
    r->push_back({kLinear + 0x60, 1});
}

// What the noise filter takes for noise, by brightness: 64 steps with their values at both ends.
// Found on the chip: with the scale set in configure(), ten times the noise's standard deviation
// removes most of it.
void HwIsp::noiseTable(Regs* r, const Noise& noise, unsigned bank) const {
    const auto at = [&](uint32_t i) {
        // Photon noise over a floor.
        constexpr float kFloor = 12.0f;
        const float s = noise.sigma * std::sqrt((static_cast<float>(i) * 16.0f + kFloor) /
                                                (std::max(noise.level, 1.0f) + kFloor));
        return static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround(10.0f * s)), 1, 0x3ff));
    };
    r->push_back({kNoise + 0x58, bank});
    r->push_back({kNoise + 0x0c, 1});
    r->push_back({kNoise + 0x08, 0});
    for (uint32_t i = 0; i < 64; ++i) r->push_back({kNoise + 0x14, at(i) | at(i + 1) << 12});
    r->push_back({kNoise + 0x0c, 0});
    r->push_back({kNoise + 0x08, 0});
}

// White balance (Q10; the black level is off before it), colour matrix (Q9), and
// BT.601. The hardware's order of colours is green, blue, red.
void HwIsp::colours(Regs* r, const raw10_isp& isp) const {
    const auto gain = [&](int c) { return static_cast<uint32_t>(std::clamp(isp.gain_q8[c], 0, 0x7fff)); };
    const int16_t* m = isp.ccm_q8;
    const auto pair = [&](int lo, int hi) { return field(hi * 2, 12) << 16 | field(lo * 2, 12); };
    const double range = mLimited ? 219.0 / 255 : 1.0,
                 chroma = (mLimited ? 224.0 / 255 : 1.0) * (isp.sat_q8 > 0 ? isp.sat_q8 : 256) / 256;
    const auto q = [](double v) { return field(static_cast<int>(std::lround(v * 1024)), 13); };
    const Regs more = {
            {kWhite + 0x68, gain(2) << 16 | gain(1)},
            {kWhite + 0x6c, gain(0)},
            {kWhite + 0x70, 0},
            {kWhite + 0x74, 0},
            {kWhite + 0x78, 0x00800080},
            {kWhite + 0x7c, 0x08000080},
            {kWhite + 0x60, 1},
            {kMatrix + 0x68, pair(m[4], m[7])},
            {kMatrix + 0x6c, pair(m[1], 0)},
            {kMatrix + 0x70, pair(m[5], m[8])},
            {kMatrix + 0x74, pair(m[2], 0)},
            {kMatrix + 0x78, pair(m[3], m[6])},
            {kMatrix + 0x7c, pair(m[0], 0)},
            {kMatrix + 0x80, 0},
            {kMatrix + 0x84, 0},
            {kMatrix + 0x88, 2},
            {kMatrix + 0x60, 1},
            {kYuv + 0x68, q(0.114 * range) << 16 | q(0.587 * range)},
            {kYuv + 0x6c, q(0.299 * range)},
            {kYuv + 0x70, (mLimited ? 64u : 0u) << 16},
            {kYuv + 0x74, 0x03ff0000},
            {kYuv + 0x78, q(0.5 * chroma) << 16 | q(-0.331264 * chroma)},
            {kYuv + 0x7c, q(-0.168736 * chroma)},
            {kYuv + 0x80, 0x02000000},
            {kYuv + 0x84, 0x03ff0000},
            {kYuv + 0x88, q(-0.081312 * chroma) << 16 | q(-0.418688 * chroma)},
            {kYuv + 0x8c, q(0.5 * chroma)},
            {kYuv + 0x90, 0x02000000},
            {kYuv + 0x94, 0x03ff0000},
            {kYuv + 0x60, 1},
    };
    r->insert(r->end(), more.begin(), more.end());
}

// 64 segments: start and rise in 10 bits, the same for all colours.
void HwIsp::tone(Regs* r, const uint8_t* curve, unsigned bank) const {
    const auto at = [&](unsigned i) {
        return static_cast<uint32_t>(std::lround(
                curve[raw10_tone_index(std::min(i * 64, 4095u))] * (1023.0 / 255)));
    };
    r->push_back({kGamma + 0x58, bank});
    for (uint32_t table = 1; table <= 3; ++table) {
        r->push_back({kGamma + 0x0c, table});
        r->push_back({kGamma + 0x08, 0});
        for (unsigned i = 0; i < 64; ++i)
            r->push_back({kGamma + 0x14, at(i) | field(static_cast<int>(at(i + 1) - at(i)), 10) << 10});
    }
    r->push_back({kGamma + 0x0c, 0});
    r->push_back({kGamma + 0x08, 0});
}

void HwIsp::shading(Regs* r, const raw10_shading& s, unsigned bank) const {
    Grid g;
    const int w = mWidth / 2, h = mHeight / 2;
    if (!gridFor(w, h, &g)) return;
    const int n = 1 << g.shift;
    const uint32_t subW = static_cast<uint32_t>(std::clamp(g.sw - 1, 8, 0x7ff)),
                   subH = static_cast<uint32_t>(std::clamp(g.sh - 1, 8, 0x3ff)),
                   blkW = static_cast<uint32_t>(std::clamp(g.sw * n - 1, 0x11, 0x7ff)),
                   blkH = static_cast<uint32_t>(std::clamp(g.sh * n - 1, 8, 0x3ff)),
                   invW = std::clamp(0x100000u / (subW + 1), 0x200u, 0x1c71cu),
                   invH = std::clamp(0x100000u / (subH + 1), 0x400u, 0x1c71cu);
    const int xs = g.xoff / static_cast<int>(subW + 1), ys = g.yoff / static_cast<int>(subH + 1);
    const uint32_t lx = static_cast<uint32_t>(xs / n), ly = static_cast<uint32_t>(ys / n),
                   bx = static_cast<uint32_t>(std::min(xs & (n - 1), 7)),
                   by = static_cast<uint32_t>(std::min(ys & (n - 1), 7)),
                   px = static_cast<uint32_t>(g.xoff - xs * static_cast<int>(subW + 1)),
                   py = static_cast<uint32_t>(g.yoff - ys * static_cast<int>(subH + 1));
    r->push_back({kShading + 0x58, bank});
    // Our grid has its first and last points at the frame's edges, the hardware's points lie beside.
    const auto gain = [&](int c, int i, int j) {
        const float x = static_cast<float>(i * g.sw * n - g.xoff) / static_cast<float>(w) * (RAW10_LSC_W - 1),
                    y = static_cast<float>(j * g.sh * n - g.yoff) / static_cast<float>(h) * (RAW10_LSC_H - 1);
        const int x0 = std::clamp(static_cast<int>(std::floor(x)), 0, RAW10_LSC_W - 2),
                  y0 = std::clamp(static_cast<int>(std::floor(y)), 0, RAW10_LSC_H - 2);
        const float fx = x - static_cast<float>(x0), fy = y - static_cast<float>(y0);
        const uint16_t* a = s.gain[c] + y0 * RAW10_LSC_W + x0;
        const float top = a[0] + (a[1] - a[0]) * fx,
                    bottom = a[RAW10_LSC_W] + (a[RAW10_LSC_W + 1] - a[RAW10_LSC_W]) * fx;
        return static_cast<uint32_t>(std::clamp(static_cast<int>(std::lround(top + (bottom - top) * fy)), 0, 0x1fff));
    };
    for (uint32_t table = 1; table <= 3; ++table) {
        r->push_back({kShading + 0x0c, table});
        r->push_back({kShading + 0x08, 0});
        for (int j = 0; j <= g.nv; ++j)
            for (int i = 0; i <= g.nh; ++i) {
                const uint32_t green = table < 3 ? gain(1, i, j) : 0;
                r->push_back({kShading + 0x14, table == 1   ? gain(0, i, j) | green << 13
                                               : table == 2 ? gain(2, i, j) | green << 13
                                                            : 0});
            }
    }
    const Regs more = {
            {kShading + 0x0c, 0},
            {kShading + 0x08, 0},
            {kShading + 0x68, static_cast<uint32_t>((g.nh - 1) | (g.nv - 1) << 4)},
            {kShading + 0x6c, blkW | blkH << 16},
            {kShading + 0x70, subW | invW << 12},
            {kShading + 0x74, subH | invH << 12},
            {kShading + 0x78, px | py << 16},
            {kShading + 0x7c, 0},
            {kShading + 0x80, std::min(py * invH, 0xfffffu)},
            {kShading + 0x84, 0},
            {kShading + 0x88, 0},
            {kShading + 0x8c, 0},
            {kShading + 0x90, 0},
            {kShading + 0x60, 1u | static_cast<uint32_t>(g.shift) << 12 | lx << 16 | ly << 20 | bx << 24 | by << 28},
    };
    r->insert(r->end(), more.begin(), more.end());
}

bool HwIsp::fits(double exposureNs) const {
    std::lock_guard<std::mutex> l(mLock);
    const auto same = [&](const Exposure& e) {
        return e.ns <= 0.0 || exposureNs <= 0.0 || std::fabs(std::log(exposureNs / e.ns)) < 0.03;
    };
    // The one in use, and one that may be since this frame.
    for (auto e = mExposures.rbegin(); e != mExposures.rend(); ++e) {
        if (e->from > mFrames + 1) continue;
        if (!same(*e)) return false;
        if (e->from <= mFrames) return true;
    }
    return true;
}

void HwIsp::setLook(const raw10_isp& isp, const Noise& noise, double exposureNs) {
    std::lock_guard<std::mutex> l(mLock);
    if (!mPictures) return;
    if (mExposures.empty() || mExposures.back().ns != exposureNs) {
        mExposures.push_back({mFrames + 3, exposureNs});
        if (mExposures.size() > 8) mExposures.pop_front();
    }
    Regs next;
    mLast = isp;
    colours(&next, isp);
    const bool first = !mLook;
    bool changed = first || next != mColourRegs;
    if (!changed) next.clear();
    else mColourRegs = next;

    // The tables go into the bank not in use, which must be free since the last change.
    if (first || mFrames >= mTablesAt + 6) {
        std::array<uint8_t, 65> curve;
        for (unsigned i = 0; i <= 64; ++i)
            curve[i] = isp.tone[raw10_tone_index(std::min(i * 64, 4095u))];
        int differs = 0;
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < RAW10_LSC_N; ++i)
                differs = std::max(differs, std::abs(isp.lsc->gain[c][i] - mShading.gain[c][i]));
        Regs tables;
        if (first || curve != mCurve) {
            mToneBank ^= 1;
            tone(&tables, isp.tone, mToneBank);
            next.push_back({kGamma + 0x5c, mToneBank});
            next.push_back({kGamma + 0x60, 1});
            mCurve = curve;
        }
        if (first || differs > 6) {
            Regs s;
            mShadingBank ^= 1;
            shading(&s, *isp.lsc, mShadingBank);
            // The registers of the grid belong to the switch, only the tables go ahead.
            const size_t split = s.size() - kGridRegs;
            tables.insert(tables.end(), s.begin(), s.begin() + static_cast<long>(split));
            next.insert(next.end(), s.begin() + static_cast<long>(split), s.end());
            next.push_back({kShading + 0x5c, mShadingBank});
            mShading = *isp.lsc;
        }
        const auto scale = [](const Noise& n) { return n.sigma / std::sqrt(std::max(n.level, 1.0f) + 12.0f); };
        if (first || std::abs(scale(noise) / scale(mNoise) - 1.0f) > 0.1f) {
            mNoiseBank ^= 1;
            noiseTable(&tables, noise, mNoiseBank);
            next.push_back({kNoise + 0x5c, mNoiseBank});
            mNoise = noise;
        }
        if (!tables.empty()) {
            const int e = write(tables, false);
            if (e) ALOGW("Tables refused: %s", strerror(-e));
            mTablesAt = mFrames;
        }
    }
    if (next.empty()) return;
    const int e = write(next, true);
    if (e) {
        ALOGW("Look refused: %s", strerror(-e));
        return;
    }
    if (first) mLookAt = mFrames + 3;
    mLook = true;
}

}  // namespace camss
