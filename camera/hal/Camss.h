// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <linux/media.h>
#include <linux/videodev2.h>
#include <android-base/unique_fd.h>
#include <algorithm>
#include <array>
#include <string>
#include <vector>
#include "raw10.h"
#include "OmniExposure.h"
#include "Autofocus.h"
#include "GpuIsp.h"
#include "HwIsp.h"

namespace camss {
struct Mode {
    const char *sensor, *phy;
    unsigned width, height, stride, code, fourcc;
    raw10_bayer pattern;
    int black;
};
// Internal sensor ids: 0 HI846, 1 IMX471, 2 OV64B, 3 OV02B10. The OV64B twice
// more: kFastMain gives 60 frames a second of its 16:9 middle, kHighMain 120 of
// the same view with 2x2 pixels put together.
constexpr int kMain = 2, kFastMain = 4, kHighMain = 5, kSensorModes = 6;
constexpr bool isMain(int id) { return id == kMain || id == kFastMain || id == kHighMain; }
constexpr bool isSensorMode(int id) { return id >= 0 && id < kSensorModes; }
constexpr double sensorFps(int id) { return id == kHighMain ? 120.0 : id == kFastMain ? 60.0 : 30.0; }
// The OV64B's mode for a frame rate.
constexpr int mainModeFor(int fps) { return fps > 90 ? kHighMain : fps > 45 ? kFastMain : kMain; }
const Mode& mode(int id);
// Nominal optics per internal sensor id, for the view angle apps derive from
// ANDROID_LENS_INFO_AVAILABLE_FOCAL_LENGTHS and ANDROID_SENSOR_INFO_PHYSICAL_SIZE
// (not calibrated). Physical size is the active array: width x pixel pitch of the
// sensor's full resolution. maxZoom is the digital zoom limit.
struct Optics {
    float focalMm, aperture, widthMm, heightMm, maxZoom;
};
inline Optics optics(int id) {
    switch (id) {
    case 1: return {3.33f, 2.45f, 4.656f, 3.496f, 4.0f};  // IMX471 front, 4656x3496 at 1.0 um
    case kFastMain:
    case kHighMain:
    case kMain: return {4.71f, 1.79f, 6.474f, 4.855f, 8.0f};  // OV64B main, 9248x6936 at 0.7 um
    case 3: return {1.81f, 2.40f, 2.800f, 2.100f, 4.0f};  // OV02B10 macro, 1600x1200 at 1.75 um
    default: return {1.35f, 2.25f, 3.656f, 2.742f, 4.0f};  // HI846 ultra wide (119 deg diagonal), 3264x2448 at 1.12 um
    }
}
// Largest JPEG: the full sensor mode, trimmed to exact 4:3 when it is a few
// rows taller (CameraX only takes exact 4:3 for sizes that are not mod 16, so
// IMX471's 2328x1748 left the front camera at 1024x768).
inline void fullJpegSize(const Mode& m, unsigned* w, unsigned* h) {
    const unsigned h43 = m.width / 4 * 3;
    *w = m.width;
    *h = (m.width % 4 == 0 && h43 <= m.height && m.height - h43 <= 8) ? h43 : m.height;
}
// The photo sizes made from the full-size frame: 4:3, and cut out of it 1:1,
// 16:9 and 20:9 (the phone's screen).
struct StillSize {
    int32_t width, height;
};
inline std::array<StillSize, 4> stillSizes(const Mode& m) {
    unsigned w, h;
    fullJpegSize(m, &w, &h);
    const auto wide = [w](unsigned a, unsigned b) {
        return StillSize{static_cast<int32_t>(w), static_cast<int32_t>((w * b / a + 8) & ~15u)};
    };
    const int32_t side = static_cast<int32_t>(h & ~3u);
    return {StillSize{static_cast<int32_t>(w), static_cast<int32_t>(h)}, StillSize{side, side},
            wide(16, 9), wide(20, 9)};
}
// The SM8250 has two full IFEs, each with its own CSID, clocks and power
// domain, and every sensor has its own CSIPHY: two sensors can stream at the
// same time, each through its own pipe (csidN -> vfeN).
constexpr int kPipes = 2;
struct Graph {
    std::string media, video;
    std::array<media_entity_desc,5> entities{};
    bool discover(int id, int pipe = 0);
    bool discover(int id, int pipe, bool pixels);
};
// One request's AF controls (ANDROID_CONTROL_AF_* values). The region is in
// active-array coordinates, which are the RAW frame's (the sensor mode).
struct AfControl {
    uint8_t mode = 0, trigger = 0;
    bool region = false;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    // The region as the request had it. It names the AF window, so that digital
    // zoom, which moves the region in the frame, does not look like a new one.
    int request[4] = {0, 0, 0, 0};
};
// AF result of one request: ANDROID_CONTROL_AF_STATE_*, ANDROID_LENS_STATE_*
// and the lens position in uncalibrated diopters.
struct AfReport {
    uint8_t state = 0, lensState = 0;
    float diopters = 0.0f;
};
// Manual / lock controls for one request (applied on the request thread).
struct SensorControl {
    bool manualExposure = false;
    int64_t exposureNs = 0;   // <= 0 keeps current exposure
    int32_t sensitivity = 0;  // <= 0 keeps current ISO
    bool aeLocked = false;
    bool manualFocus = false;
    float focusDiopters = -1.0f;  // < 0 keeps current lens position
    int evComp = 0;               // AE exposure compensation in 1/3 EV steps [-6, 6]
};
// White balance of one request; by default estimated from the frames.
struct WhiteControl {
    bool lock = false;         // keep the current white balance
    int kelvin = 0;            // > 0: this colour temperature (RAW10_MIN/MAX_KELVIN)
    bool fluorescent = false;  // the calibrated cool white fluorescent lamp
    float outdoor = 0.0f;      // 0 .. 1: the metered brightness says daylight
    int evComp = 0;            // AE compensation, in 1/3 EV steps
    double madeNs = -1.0;      // the frame's exposure at 1x gain; -1: not known
    bool manual = false;       // manual exposure: no automatic brightness
    bool hold = false;         // exposure locked: keep the brightness
    bool automatic() const { return kelvin <= 0 && !fluorescent; }
};
// ANDROID_LENS_INFO_MINIMUM_FOCUS_DISTANCE of the camera with a lens.
constexpr float kMinFocusDiopters = 10.0f;
// Only the main camera (OV64B, internal id 2) has a lens actuator (AK7375C).
constexpr bool hasFocusLens(int id) { return isMain(id); }
class Route {
  public:
    Route() = default;
    Route(const Route&) = delete;
    Route& operator=(const Route&) = delete;
    ~Route() { reset(); }
    bool start(int id, int video, int pipe = 0);
    void reset();
    // Trades places with another route, running or not.
    void swap(Route& other);
    bool meteringSettled() const {
        return !isSensorMode(sensorId) ||
               exposure.state() == OmniExposure::State::Stable;
    }
    // Request thread, in request order: applies the request's AF controls,
    // runs AE and AF on its RAW frame (null: no usable frame, e.g. muted) and
    // returns the AF result for that request.
    AfReport process(const AfControl& ctl, const uint8_t* data, size_t len, int64_t frameNs,
                     const SensorControl& sensorCtl = {});
    // For the flash: the exposure the scene needs (OmniExposure::need) and
    // the current exposure time (per-sensor line time).
    double exposureNeed() const { return exposure.need(); }
    // For a lens switch: the scene's exposure at 1x gain on this sensor (-1:
    // not metered yet), and the same as this sensor's start exposure. Call
    // seedExposure() between start() and STREAMON: the drivers cache the
    // controls and write them before the first frame.
    double sceneExposureNs() const { return exposure.needNs(); }
    // The exposure at 1x gain of the frame process() has just seen.
    double frameExposureNs() const { return exposure.frameNs(); }
    void seedExposure(double sceneNs, int evComp);
    // The exposure in use as time at 1x gain. follow() sets the one that is
    // nearest to totalNs and takes sceneNs for the scene's need: a sensor that
    // runs along unseen keeps the brightness of the one on the screen this way.
    // Small differences are left alone. True if something was written.
    double totalExposureNs() const;
    bool follow(double totalNs, double sceneNs, int evComp);
    int64_t exposureNs() const {
        return std::min<int64_t>(45000000, appliedExposureNs());
    }
    // The pixel layout of the frames of the sensor in use.
    raw10_bayer pattern() const {
        return mode(isSensorMode(sensorId) ? sensorId : activeSensorId).pattern;
    }
    int64_t appliedExposureNs() const {
        const int id = isSensorMode(sensorId) ? sensorId : activeSensorId;
        const int lines = exposure.exposureLines() > 0
                                  ? exposure.exposureLines()
                                  : OmniExposure::timingForSensor(id).startLines;
        return OmniExposure::linesToExposureNs(id, lines);
    }
    int32_t appliedSensitivity() const {
        const int id = isSensorMode(sensorId) ? sensorId : activeSensorId;
        const int gain = exposure.exposureLines() > 0
                                 ? exposure.analogGainCode()
                                 : OmniExposure::timingForSensor(id).startGain;
        return OmniExposure::gainCodeToIso(id, gain);
    }
    int64_t appliedFrameDurationNs() const {
        const int id = isSensorMode(sensorId) ? sensorId : activeSensorId;
        const int lines = exposure.exposureLines() > 0
                                  ? exposure.exposureLines()
                                  : OmniExposure::timingForSensor(id).startLines;
        return OmniExposure::frameDurationNs(id, lines);
    }
    int64_t rollingShutterSkewNs() const {
        const int id = isSensorMode(sensorId) ? sensorId : activeSensorId;
        return static_cast<int64_t>(mode(id).height) * OmniExposure::timingForSensor(id).lineNs;
    }
  private:
    void meter(const uint8_t* data, size_t len);
    int64_t settleNs(const Mode& m) const;
    int openLensSubdev();
    bool write(unsigned id, int& value);
    int fd = -1, pipe = 0;
    int sensor = -1, sensorId = -1, activeSensorId = 0;
    int lens = -1;
    OmniExposure exposure;
    bool gainChanged = false, linesChanged = false;
    int originalGain = 0, originalExposure = 0;
    unsigned enabled = 0;
    media_link_desc links[2]{};
    // Contrast AF (OV64B + AK7375C); fixed focus elsewhere. lensMemory keeps
    // the last focus over reset(), for the way back from another sensor.
    Autofocus af, lensMemory;
    int win[4]{};
    bool lensWriteFailed = false;
};
bool format(int fd, const Mode& m, v4l2_format *fmt);
// CAMSS uses the multi-planar API with one packed plane. Keep plane storage
// alive through QUERYBUF/DQBUF and the matching QBUF.
// hw: of a node with the hardware's pictures (HwIsp). plane is the RAW frame's.
struct Buffer : v4l2_buffer {
    v4l2_plane planes[HwIsp::kPlanes]{};
    v4l2_plane& plane;
    explicit Buffer(unsigned i=0, bool hw=false)
        : v4l2_buffer{}, plane(planes[hw ? HwIsp::kRaw : 0]) {
        index=i;
        type=V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        memory=V4L2_MEMORY_MMAP;
        length=hw ? HwIsp::kPlanes : 1;
        if (hw) flags = V4L2_BUF_FLAG_NO_CACHE_CLEAN;  // nobody writes there but the hardware
        m.planes=planes;
    }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};
int dequeue(int fd, v4l2_buffer *buf);
// Sets a video node's format and buffers for a routed sensor and starts it;
// the buffers' dma-bufs (-1: none) go to dmabufs. After a failure, as after
// stopQueue(), the node has no buffers. Both return 0 or -errno.
// hw makes the pictures of plan along with the frames, on a node that can.
int startQueue(int fd, int id, unsigned buffers, std::vector<android::base::unique_fd>* dmabufs,
               HwIsp* hw, const HwIsp::Plan& plan);
int stopQueue(int fd, std::vector<android::base::unique_fd>* dmabufs, HwIsp* hw);
// Mean green level above black in the centred part (0 .. 1 of each side) of a
// RAW frame; -1 if it is too dark or clipped to compare sensors with.
double centreLevel(int id, const uint8_t* raw, size_t len, double part);
class Preview {
  public:
    // The half-size preview of one RAW frame: on the GPU when it can (dmabuf:
    // the RAW buffer as a dma-buf, which the GPU then reads in place; -1: the
    // GPU gets a copy), else on the CPU. Both give the same bytes, which is
    // checked on the first GPU frame. outputs: further sizes of the frame for
    // the GPU to make along with it (left empty by the CPU path); copyOut:
    // whether y, cb and cr are needed besides them.
    int convert(unsigned fourcc, const uint8_t *raw, size_t len, unsigned width, unsigned height,
                void *y, size_t yStride, void *cb, void *cr, size_t cStride, int dmabuf = -1,
                int edgeMode = 1, int nrMode = 1, const WhiteControl& white = {},
                GpuOutput* outputs = nullptr, unsigned outputCount = 0, bool copyOut = true,
                unsigned slot = 0);
    // false: the CPU path only (the self-test's reference).
    void useGpu(bool on) { gpu = on; }
    // Another sensor's frames of the same scene follow: light and white level go
    // on from where they are, so that the picture doesn't jump with the lens.
    // brighter: how much more light the new frames got than the last ones, 1 if
    // the exposure could make up for the other lens.
    void changeSensor(double brighter) {
        if (!frame) return;
        newSensor = true;
        whiteLevel = std::clamp(whiteLevel * static_cast<float>(brighter), 64.0f, 959.0f);
        madeNs = -1.0;  // on the other sensor's scale
    }
    // Full-resolution I420 (width x height of the sensor mode) for still
    // captures, with the white balance and tables kept up to date by convert().
    // video: a frame of a recording larger than the preview, instead of
    // convert(): it keeps the white balance and tables up to date itself, and
    // has fewer filter passes. dmabuf, outputs, copyOut: as in convert(); the
    // outputs' crops are in the full-size frame. Without copyOut y, cb and cr
    // may be null, and it fails if the GPU does.
    int convertFull(unsigned fourcc, const uint8_t *raw, size_t len, unsigned width,
                    unsigned height, void *y, size_t yStride, void *cb, void *cr,
                    size_t cStride, int edgeMode = 1, int nrMode = 1,
                    const WhiteControl& white = {}, int dmabuf = -1, bool video = false,
                    GpuOutput* outputs = nullptr, unsigned outputCount = 0, bool copyOut = true,
                    unsigned slot = 0);
    // For pictures that the hardware makes: keeps the look up to date with this frame, given in the
    // sensor mode's size, and returns it. The tables in it are this object's.
    bool follow(unsigned fourcc, const uint8_t* raw, size_t len, unsigned width, unsigned height,
                int edgeMode, int nrMode, const WhiteControl& white, raw10_isp* isp);
    // The look as it is.
    raw10_isp lookNow(int id) const { return tuning(mode(id), id, 1, 1); }
    HwIsp::Noise noiseNow() const { return rawNoise; }
    float noiseCodes() const { return noise; }  // see setFilters()
    // The exposure that the look is for.
    double exposureNow() const { return madeNs; }
    // So little noise that the hardware's picture needs no smoothing of the colours.
    bool clean() {
        isClean = noise < (isClean ? 5.0f : 4.0f);
        return isClean;
    }
    // In a very dark scene the GPU's noise reduction is better than the hardware's.
    bool noisy() {
        inDark = noise > (inDark ? 7.5f : 9.0f);
        return inDark;
    }
    // The light's colour temperature as estimated, to 10 K.
    int kelvin() const { return static_cast<int>(1e5f / light.mired + 0.5f) * 10; }

  private:
    // The look, smoothed over frames, and the tables made from it.
    raw10_white light{200.0f, 0.0f};  // 5000 K until measured
    bool lightKnown = false;
    float whiteLevel = 959.0f;  // RAW level above black that becomes white
    float noise = 2.0f;         // see raw10_noise_codes()
    uint8_t tone[RAW10_TONE_N]{};
    raw10_shading shading{};
    HwIsp::Noise rawNoise;
    bool inDark = false, isClean = false;
    unsigned frame = 0;
    // The frame measured last, what it was made with, and whether the
    // brightness still moves.
    unsigned measured = 0;
    double madeNs = -1.0;
    int evComp = 0;
    bool manual = false, moving = false, newSensor = false;
    bool measureDue(int id, const WhiteControl& wc) const;
    // 0 good light .. 1 dim: which of the calibrated matrices to use.
    float dimness() const { return std::clamp((noise - 2.0f) / 3.0f, 0.0f, 1.0f); }
    bool measureNow(const WhiteControl& wc) const;
    bool measure(const Mode& m, int id, const uint8_t* raw, size_t len, const WhiteControl& wc);
    bool statistics(const Mode& m, int id, const uint8_t* raw, size_t len, const WhiteControl& wc,
                    raw10_stats* s) const;
    void look(const Mode& m, int id, const raw10_stats& s, const WhiteControl& wc, unsigned at);
    void makeShading(const Mode& m, int id, float strength);
    int convertFrame(const Mode& m, int id, const uint8_t* raw, size_t len, void* y, size_t yStride,
                     void* cb, void* cr, size_t cStride, int dmabuf, int edgeMode, int nrMode,
                     const WhiteControl& white, GpuOutput* outputs, unsigned outputCount,
                     bool copyOut, unsigned slot);
    void setLight(int id, const WhiteControl& wc);
    raw10_isp tuning(const Mode& m, int id, int edgeMode, int nrMode) const;
    std::vector<uint8_t> uv;
    std::vector<uint8_t> fullScratch;
    std::vector<uint8_t> yScratch;
    static constexpr unsigned kGpuLogEvery = 300;  // ~10 s at 30 fps
    int convertCpu(const Mode& m, const uint8_t *raw, const raw10_isp& isp, unsigned w,
                   unsigned h, uint8_t *y, size_t pitch, uint8_t *cb, uint8_t *cr, size_t cp);
    int checkAgainstCpu(const Mode& m, const uint8_t *raw, const raw10_isp& isp, unsigned w,
                        unsigned h, uint8_t *y, size_t pitch, uint8_t *cb, uint8_t *cr,
                        size_t cp);
    bool gpu = true;
    unsigned gpuFrames = 0, gpuChecks = 0;
    std::vector<uint8_t> check;
};
// --check-gpu: the GPU against the CPU path on synthetic frames of every mode,
// the RAW in a dma-buf as from the camera. 0: the same bytes everywhere,
// 2: no usable GPU (the preview runs on the CPU), 1: a difference.
int checkGpu();
}
