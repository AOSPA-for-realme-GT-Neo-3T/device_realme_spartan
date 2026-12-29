// SPDX-License-Identifier: Apache-2.0
#define LOG_TAG "SpartanCamss"
#include "Camss.h"
#include "GpuIsp.h"
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <time.h>
#include <android-base/unique_fd.h>
#include <linux/media-bus-format.h>
#include <linux/v4l2-subdev.h>
#include <log/log.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <poll.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <libyuv.h>
#include <functional>
#include <future>
#include <thread>

namespace camss {
using android::base::unique_fd;
static std::atomic_bool active[kPipes]{};
const Mode& mode(int id) {
    // Live-verified black level = 64 for all four sensors. V4L2 fourcc and mbus
    // code follow the kernel drivers, also where the real order differs. The
    // full-size IMX471 mode is Quad Bayer; the sensor can't sort it itself.
    static const Mode imx{"imx471 ", "msm_csiphy4", 4656,3496,5824,
        MEDIA_BUS_FMT_SBGGR10_1X10,V4L2_PIX_FMT_SBGGR10P,RAW10_QUAD_BGGR,64};
    static const Mode hi{"hi846 ", "msm_csiphy0", 3264,2448,4080,
        MEDIA_BUS_FMT_SGBRG10_1X10,V4L2_PIX_FMT_SGBRG10P,RAW10_GBRG,64};
    // These are internal sensor indices. The provider assigns public Android IDs.
    static const Mode main{"ov64b ", "msm_csiphy2", 4624,3468,5792,
        MEDIA_BUS_FMT_SBGGR10_1X10,V4L2_PIX_FMT_SBGGR10P,RAW10_RGGB,64};
    static const Mode macro{"ov02b10 ", "msm_csiphy3", 1600,1200,2000,
        MEDIA_BUS_FMT_SBGGR10_1X10,V4L2_PIX_FMT_SBGGR10P,RAW10_RGGB,64};
    // Rows 434 to 3033 of the main mode, over a faster link.
    static const Mode fast{"ov64b ", "msm_csiphy2", 4624,2600,5792,
        MEDIA_BUS_FMT_SBGGR10_1X10,V4L2_PIX_FMT_SBGGR10P,RAW10_RGGB,64};
    // The same rows and columns, 2x2 pixels of a colour in one.
    static const Mode high{"ov64b ", "msm_csiphy2", 2304,1296,2880,
        MEDIA_BUS_FMT_SBGGR10_1X10,V4L2_PIX_FMT_SBGGR10P,RAW10_RGGB,64};
    switch (id) {
    case 1: return imx;
    case kMain: return main;
    case kFastMain: return fast;
    case kHighMain: return high;
    case 3: return macro;
    default: return hi;
    }
}

static std::string node(const media_entity_desc& e, bool video) {
    for (int n=0; n<64; ++n) {
        std::string path = (video ? "/dev/video" : "/dev/v4l-subdev") + std::to_string(n);
        struct stat st{};
        if (!stat(path.c_str(), &st) && S_ISCHR(st.st_mode) &&
            st.st_rdev == makedev(e.dev.major, e.dev.minor)) return path;
    }
    return {};
}

static inline unsigned raw10_sample(const uint8_t* row, unsigned x) {
    const uint8_t* g = row + (x / 4) * 5;
    unsigned i = x & 3;
    return (static_cast<unsigned>(g[i]) << 2) | ((g[4] >> (2 * i)) & 3u);
}

// Mean of the 4 same-phase greens of a 4x4 block, and their mixed second
// difference a - b - c + d, which is almost all noise: E[n^2] = 4 sigma^2.
static inline int greenBox(const uint8_t* raw, unsigned stride, unsigned x, unsigned y,
                           unsigned gx, int& n) {
    const uint8_t* r0 = raw + y * stride;
    const uint8_t* r1 = raw + (y + 2) * stride;
    const int a = raw10_sample(r0, x + gx), b = raw10_sample(r0, x + gx + 2);
    const int c = raw10_sample(r1, x + gx), d = raw10_sample(r1, x + gx + 2);
    n = a - b - c + d;
    return (a + b + c + d) >> 2;
}

// Contrast score of a focus window (RAW coordinates): RMS difference of
// 4x4-block green means between neighbours 4 pixels apart, less what sensor
// noise adds to it, over the mean level above black. Each block mean carries
// sigma^2/4 of noise, so dx^2 + dy^2 carries sigma^2 = E[n^2]/4: without
// removing it a dim, grainy frame scores nearly as high out of focus as in
// focus. meanOut is the mean green level.
// coarse: fewer samples, enough to notice a change.
static void focusMetric(const uint8_t* raw, size_t len, const Mode& m, const int win[4], bool coarse,
                        double& scoreOut, double& meanOut) {
    scoreOut = 0.0;
    meanOut = m.black;
    if (!raw || len < static_cast<size_t>(m.stride) * m.height) return;
    const unsigned x0 = static_cast<unsigned>(std::max(win[0], 0)) & ~1u;  // keep Bayer phase
    const unsigned y0 = static_cast<unsigned>(std::max(win[1], 0)) & ~1u;
    const unsigned x1 = std::min(static_cast<unsigned>(std::max(win[2], 0)), m.width);
    const unsigned y1 = std::min(static_cast<unsigned>(std::max(win[3], 0)), m.height);
    // A tapped region is small: sample it more densely.
    const unsigned step = (x1 > x0 && x1 - x0 < 1200 ? 4u : 6u) + (coarse ? 2u : 0u);
    const raw10_bayer order = raw10_order(m.pattern);
    const unsigned gx = (order == RAW10_GBRG || order == RAW10_GRBG) ? 0u : 1u;
    double energy = 0.0, noise = 0.0, sum = 0.0;
    size_t cnt = 0;
    for (unsigned y = y0; y + 8 <= y1; y += step) {
        for (unsigned x = x0; x + 8 <= x1; x += step) {
            int n = 0, nr = 0, nd = 0;
            const int g  = greenBox(raw, m.stride, x, y, gx, n);
            const int gr = greenBox(raw, m.stride, x + 4, y, gx, nr);
            const int gd = greenBox(raw, m.stride, x, y + 4, gx, nd);
            const int dx = gr - g;
            const int dy = gd - g;
            energy += static_cast<double>(dx * dx + dy * dy);
            noise += static_cast<double>(n * n);
            sum += g;
            ++cnt;
        }
    }
    if (!cnt) return;
    const double mean = sum / static_cast<double>(cnt);
    const double contrast = std::max(8.0, mean - static_cast<double>(m.black));
    const double signal = std::max(0.0, (energy - noise / 4.0) / static_cast<double>(cnt));
    scoreOut = std::sqrt(signal) / contrast;
    meanOut = mean;
}

bool Graph::discover(int id, int pipe) {
    // With the driver's pixel path every buffer can hold the hardware's pictures too.
    return discover(id, pipe, true) || discover(id, pipe, false);
}

bool Graph::discover(int id, int pipe, bool pixels) {
    const Mode& m = mode(id);
    const std::string n = std::to_string(pipe);
    const std::string csid = "msm_csid" + n,
                      rdi = "msm_vfe" + n + (pixels ? "_pix" : "_rdi0"),
                      out = "msm_vfe" + n + (pixels ? "_video3" : "_video0");
    const char *names[] = {m.sensor, m.phy, csid.c_str(), rdi.c_str(), out.c_str()};
    for (int i=0; i<8; ++i) {
        media = "/dev/media" + std::to_string(i);
        unique_fd dev(open(media.c_str(), O_RDONLY | O_CLOEXEC));
        media_device_info info{};
        if (dev.get()<0 || ioctl(dev.get(), MEDIA_IOC_DEVICE_INFO, &info) ||
            strncmp(info.driver,"qcom-camss",10)) continue;
        entities = {};
        media_entity_desc e{};
        for (;;) {
            e.id |= MEDIA_ENT_ID_FLAG_NEXT;
            if (ioctl(dev.get(), MEDIA_IOC_ENUM_ENTITIES, &e)) break;
            e.name[sizeof(e.name)-1] = 0;
            for (unsigned j=0; j<entities.size(); ++j) {
                if (j ? !strcmp(e.name,names[j]) : !strncmp(e.name,names[j],strlen(names[j])))
                    entities[j]=e;
            }
        }
        bool found = true;
        for (const auto& ent : entities) found &= ent.id != 0;
        if (found && !(video = node(entities[4],true)).empty()) return true;
    }
    return false;
}

static bool control(int fd, unsigned id, int& value, bool write) {
    v4l2_control ctrl{};
    ctrl.id=id;
    ctrl.value=value;
    if (ioctl(fd,write ? VIDIOC_S_CTRL : VIDIOC_G_CTRL,&ctrl)) return false;
    value=ctrl.value;
    return true;
}

int Route::openLensSubdev() {
    if (fd < 0) return -1;
    media_entity_desc e{};
    for (;;) {
        e.id |= MEDIA_ENT_ID_FLAG_NEXT;
        if (ioctl(fd, MEDIA_IOC_ENUM_ENTITIES, &e)) break;
        e.name[sizeof(e.name) - 1] = 0;
        if (e.type == MEDIA_ENT_F_LENS || !strncmp(e.name, "ak7375", 6)) {
            std::string p = node(e, false);
            if (!p.empty()) {
                int lfd = open(p.c_str(), O_RDWR | O_CLOEXEC);
                if (lfd >= 0) {
                    ALOGI("Opened lens actuator %s at %s", e.name, p.c_str());
                    return lfd;
                }
            }
        }
    }
    return -1;
}

static int64_t monoNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

// The rear sensors share one CCI controller, which resets as a whole when a
// transfer to either times out (seen as a sensor powers up): try again.
bool Route::write(unsigned id, int& value) {
    const int want = value;
    for (int tries = 3; ; usleep(2000)) {
        value = want;
        if (control(sensor, id, value, true)) return true;
        if (--tries == 0) return false;
    }
}

void Route::meter(const uint8_t* data, size_t len) {
    if (sensor<0 || !isSensorMode(sensorId)) return;
    const auto& m=mode(sensorId);
    auto before=exposure.state();
    auto state=exposure.update(data,len,m.width,m.height,m.stride,
        m.pattern,
        [this](OmniExposure::Control item, int value) {
            const bool gain=item==OmniExposure::Control::Gain;
            const int id=gain ? V4L2_CID_ANALOGUE_GAIN : V4L2_CID_EXPOSURE;
            (gain ? gainChanged : linesChanged)=true;
            int applied=value;
            return write(id,applied) && applied==value;
        });
    if (state==OmniExposure::State::Failed && before!=state)
        ALOGW("Stopping %sexposure control after invalid input or failed write",m.sensor);
}

// The buffer timestamp marks the end of readout. The focus window's first
// row was read out (1 - y0/height) of a frame earlier and exposed for the
// exposure time before that; the VCM needs ~20 ms to settle before then.
int64_t Route::settleNs(const Mode& m) const {
    constexpr int64_t kVcmNs = 20000000;
    const int id = isSensorMode(sensorId) ? sensorId : activeSensorId;
    const int64_t lineNs = OmniExposure::timingForSensor(id).lineNs;
    const double fromTop = 1.0 - static_cast<double>(win[1]) / m.height;
    const int64_t expo = std::min<int64_t>(45000000, int64_t{exposure.exposureLines()} * lineNs);
    return kVcmNs + static_cast<int64_t>(1e9 / sensorFps(id) * fromTop) + expo;
}

// The AF window: the request's region (at least an eighth of each side,
// inside the frame), else the centre 40% of the frame.
static void focusWindow(const AfControl& c, const Mode& m, int w[4]) {
    const int W = static_cast<int>(m.width), H = static_cast<int>(m.height);
    int x0 = W * 3 / 10, y0 = H * 3 / 10, x1 = W * 7 / 10, y1 = H * 7 / 10;
    if (c.region) {
        const int ax = std::clamp(c.x0, 0, W), ay = std::clamp(c.y0, 0, H);
        const int bx = std::clamp(c.x1, 0, W), by = std::clamp(c.y1, 0, H);
        if (bx > ax && by > ay) {
            const int rw = std::max(bx - ax, W / 8), rh = std::max(by - ay, H / 8);
            x0 = std::clamp((ax + bx) / 2 - rw / 2, 0, W - rw);
            y0 = std::clamp((ay + by) / 2 - rh / 2, 0, H - rh);
            x1 = x0 + rw;
            y1 = y0 + rh;
        }
    }
    w[0] = x0 & ~1;
    w[1] = y0 & ~1;
    w[2] = x1;
    w[3] = y1;
}

AfReport Route::process(const AfControl& ctl, const uint8_t* data, size_t len, int64_t frameNs,
                        const SensorControl& sensorCtl) {
    const bool live = sensor >= 0 && isSensorMode(sensorId);
    const Mode& m = mode(live ? sensorId : activeSensorId);
    const bool usable = live && data && len == static_cast<size_t>(m.stride) * m.height;
    if (live && sensorCtl.manualExposure) {
        int curLines = exposure.exposureLines();
        int curGain = exposure.analogGainCode();
        int wantLines = sensorCtl.exposureNs > 0
                                ? OmniExposure::exposureNsToLines(sensorId, sensorCtl.exposureNs)
                                : curLines;
        int wantGain = sensorCtl.sensitivity > 0
                               ? OmniExposure::isoToGainCode(sensorId, sensorCtl.sensitivity)
                               : curGain;
        if (wantLines != curLines) {
            int applied = wantLines;
            linesChanged = true;
            if (control(sensor, V4L2_CID_EXPOSURE, applied, true)) curLines = applied;
            else ALOGW("Manual exposure write %d failed for %s: %s", wantLines, m.sensor, strerror(errno));
        }
        if (wantGain != curGain) {
            int applied = wantGain;
            gainChanged = true;
            if (control(sensor, V4L2_CID_ANALOGUE_GAIN, applied, true)) curGain = applied;
            else ALOGW("Manual gain write %d failed for %s: %s", wantGain, m.sensor, strerror(errno));
        }
        exposure.setManual(curLines, curGain);
    } else if (usable && !sensorCtl.aeLocked) {
        exposure.setEvComp(sensorCtl.evComp);
        meter(data, len);
    }
    focusWindow(ctl, m, win);
    uint64_t key = 0;
    for (int i = 0; i < 4; ++i)
        key |= uint64_t{static_cast<uint16_t>(ctl.region ? ctl.request[i] : win[i])} << (16 * i);
    af.setFrameRate(sensorFps(live ? sensorId : activeSensorId));
    const uint8_t mode0 = af.mode(), state0 = af.state();
    const int code = af.step(ctl.mode, ctl.trigger, key, usable ? frameNs : 0, monoNs(),
            settleNs(m), !sensorCtl.manualExposure && exposure.state() == OmniExposure::State::Searching,
            [&](double& score, double& level) {
                double mean = 0.0;
                focusMetric(data, len, m, win, !af.searching(), score, mean);
                level = std::max(0.0, mean - m.black);
            });
    if (sensorCtl.manualFocus && ctl.mode == Autofocus::kModeOff &&
        sensorCtl.focusDiopters >= 0.0f && lens >= 0) {
        const float d = std::clamp(sensorCtl.focusDiopters, 0.0f, kMinFocusDiopters);
        const int wantCode = std::clamp(
                static_cast<int>(std::lround(d / kMinFocusDiopters * Autofocus::kMaxCode)),
                0, Autofocus::kMaxCode);
        if (wantCode != af.code()) {
            int value = wantCode;
            if (control(lens, V4L2_CID_FOCUS_ABSOLUTE, value, true)) {
                af.setLensCode(value, monoNs());
            } else if (!lensWriteFailed) {
                lensWriteFailed = true;
                ALOGW("AK7375C manual focus write failed: %s", strerror(errno));
            }
        }
    } else if (code >= 0 && lens >= 0) {
        int value = code;
        if (!control(lens, V4L2_CID_FOCUS_ABSOLUTE, value, true) && !lensWriteFailed) {
            lensWriteFailed = true;
            ALOGW("AK7375C focus write failed: %s", strerror(errno));
        }
    }
    if (ctl.trigger != Autofocus::kTriggerIdle || af.mode() != mode0)
        ALOGI("AF mode %u trigger %u, %s window %d,%d-%d,%d: state %u -> %u",
              static_cast<unsigned>(af.mode()), static_cast<unsigned>(ctl.trigger),
              ctl.region ? "region" : "default", win[0], win[1], win[2], win[3],
              static_cast<unsigned>(state0), static_cast<unsigned>(af.state()));
    if (af.takeFinished()) {
        const auto& s = af.last();
        char trace[400];
        size_t n = 0;
        trace[0] = 0;
        for (unsigned i = 0; i < s.samples; ++i) {
            const int k = snprintf(trace + n, sizeof(trace) - n, " %d:%.4f", s.sampleCode[i],
                                   static_cast<double>(s.sampleScore[i]));
            if (k < 0 || static_cast<size_t>(k) >= sizeof(trace) - n) break;
            n += static_cast<size_t>(k);
        }
        ALOGI("AF %s search %s: code %d score %.4f floor %.4f, %u moves, %u frames, %lld ms;%s",
              s.kind == 'V' ? "verify" : "full", s.found ? "focused" : "found no peak", s.code, s.peak,
              s.floor, s.moves, s.frames, static_cast<long long>(s.ms), trace);
    }
    AfReport out;
    out.state = af.state();
    out.lensState = af.moving() ? 1 : 0;
    out.diopters = af.hasLens() ? kMinFocusDiopters * af.code() / Autofocus::kMaxCode : 0.0f;
    return out;
}

void Route::reset() {
    if (fd<0) return;
    if (lens>=0) {
        close(lens);
        lens=-1;
    }
    if (af.hasLens()) lensMemory=af;
    af=Autofocus{};
    memset(win,0,sizeof(win));
    lensWriteFailed=false;
    if (sensor>=0) {
        if (gainChanged) control(sensor,V4L2_CID_ANALOGUE_GAIN,originalGain,true);
        if (linesChanged) control(sensor,V4L2_CID_EXPOSURE,originalExposure,true);
        close(sensor);
        sensor=-1;
    }
    sensorId=-1;
    activeSensorId=0;
    exposure={};
    gainChanged=linesChanged=false;
    for (unsigned i=enabled; i-->0;) {
        links[i].flags=0;
        ioctl(fd, MEDIA_IOC_SETUP_LINK, &links[i]);
    }
    enabled=0;
    close(fd);
    fd=-1;
    active[pipe]=false;
}

void Route::swap(Route& o) {
    std::swap(fd, o.fd);
    std::swap(pipe, o.pipe);
    std::swap(sensor, o.sensor);
    std::swap(sensorId, o.sensorId);
    std::swap(activeSensorId, o.activeSensorId);
    std::swap(lens, o.lens);
    std::swap(exposure, o.exposure);
    std::swap(gainChanged, o.gainChanged);
    std::swap(linesChanged, o.linesChanged);
    std::swap(originalGain, o.originalGain);
    std::swap(originalExposure, o.originalExposure);
    std::swap(enabled, o.enabled);
    std::swap(links, o.links);
    std::swap(af, o.af);
    std::swap(lensMemory, o.lensMemory);
    std::swap(win, o.win);
    std::swap(lensWriteFailed, o.lensWriteFailed);
}

// A provider that died while streaming leaves its links enabled, and a CSIPHY or a CSID takes one
// link only. Those that keep ours from being made go; the kernel refuses to touch one in use.
static void dropStaleLinks(int fd, uint32_t phy, uint32_t csid) {
    media_entity_desc e{};
    for (;;) {
        e.id |= MEDIA_ENT_ID_FLAG_NEXT;
        if (ioctl(fd, MEDIA_IOC_ENUM_ENTITIES, &e)) break;
        if (strncmp(e.name, "msm_csiphy", 10) || e.links > 32 || e.pads > 16) continue;
        media_link_desc list[32]{};
        media_pad_desc pads[16]{};
        media_links_enum en{};
        en.entity = e.id;
        en.pads = pads;
        en.links = list;
        if (ioctl(fd, MEDIA_IOC_ENUM_LINKS, &en)) continue;
        for (unsigned i = 0; i < e.links; ++i) {
            media_link_desc& link = list[i];
            if (!(link.flags & MEDIA_LNK_FL_ENABLED) || (link.flags & MEDIA_LNK_FL_IMMUTABLE) ||
                (link.source.entity == phy) == (link.sink.entity == csid))
                continue;
            link.flags = 0;
            const int error = ioctl(fd, MEDIA_IOC_SETUP_LINK, &link) ? errno : 0;
            ALOGW("Stale link of %s dropped: %s", e.name, strerror(error));
        }
    }
}

bool Route::start(int id, int video, int usePipe) {
    if (usePipe<0 || usePipe>=kPipes || fd>=0 || active[usePipe].exchange(true)) return false;
    pipe=usePipe;
    auto fail=[this](const char* what) {
        ALOGE("CAMSS %s failed: %s", what, strerror(errno));
        if (fd>=0) reset();
        else active[pipe]=false;
        return false;
    };
    Graph g;
    if (!g.discover(id,pipe)) return fail("discover");
    struct stat wanted{}, actual{};
    if (fstat(video,&wanted) || stat(g.video.c_str(),&actual) || wanted.st_rdev!=actual.st_rdev)
        return fail("video device");
    fd=open(g.media.c_str(), O_RDWR | O_CLOEXEC);
    if (fd<0) return fail("open media");
    // Entity 0->1 (sensor->csiphy) is immutable; 1->2 (csiphy->csidN) and 2->3 (csidN->vfeN_rdi0) are mutable.
    for (unsigned i=1; i<=2; ++i) {
        media_link_desc list[32]{};
        media_pad_desc pads[16]{};
        media_links_enum e{};
        e.entity=g.entities[i].id;
        e.pads=pads;
        e.links=list;
        if (g.entities[i].links>32 || g.entities[i].pads>16 ||
            ioctl(fd, MEDIA_IOC_ENUM_LINKS, &e)) return fail("links");
        bool ok=false;
        for (unsigned j=0; j<g.entities[i].links; ++j) {
            const auto& link=list[j];
            if (link.source.entity==g.entities[i].id && link.sink.entity==g.entities[i+1].id &&
                !(link.flags & MEDIA_LNK_FL_IMMUTABLE)) {
                links[i-1]=link;
                ok=true;
            }
        }
        if (!ok) return fail("topology");
    }
    dropStaleLinks(fd, g.entities[1].id, g.entities[2].id);
    for (auto& link : links) {
        link.flags=MEDIA_LNK_FL_ENABLED;
        if (ioctl(fd, MEDIA_IOC_SETUP_LINK, &link)) return fail("enable");
        ++enabled;
    }
    activeSensorId = isSensorMode(id) ? id : 0;
    const auto& m=mode(id);
    for (unsigned i=0; i<4; ++i) {
        std::string p=node(g.entities[i],false);
        unique_fd sub(open(p.c_str(), O_RDWR | O_CLOEXEC));
        if (sub.get()<0) return fail("subdev open");
        v4l2_subdev_format f{};
        f.which=V4L2_SUBDEV_FORMAT_ACTIVE;
        f.format.width=m.width;
        f.format.height=m.height;
        f.format.code=m.code;
        f.format.field=V4L2_FIELD_NONE;
        if (ioctl(sub.get(),VIDIOC_SUBDEV_S_FMT,&f) ||
            f.format.width!=m.width || f.format.height!=m.height || f.format.code!=m.code)
            return fail("subdev format");
        if (i==0) {
            // The frame length first: it limits the exposure.
            const auto timing = OmniExposure::timingForSensor(id);
            int blank = timing.defaultVts - static_cast<int>(m.height);
            if (isMain(id) && !control(sub.get(), V4L2_CID_VBLANK, blank, true) && id != kMain)
                return fail("frame length");
            const auto limits = OmniExposure::limitsForSensor(id);
            int lines = limits.startLines, gain = limits.startGain;
            if (control(sub.get(),V4L2_CID_EXPOSURE,originalExposure,false) &&
                control(sub.get(),V4L2_CID_ANALOGUE_GAIN,originalGain,false) &&
                control(sub.get(),V4L2_CID_EXPOSURE,lines,true) &&
                control(sub.get(),V4L2_CID_ANALOGUE_GAIN,gain,true) &&
                exposure.startSensor(id, lines, gain)) {
                sensorId = id;
                gainChanged = gain != originalGain;
                linesChanged = lines != originalExposure;
                sensor = sub.release();
            } else {
                ALOGW("%sstarts without exposure control: %s", m.sensor, strerror(errno));
            }
        }
    }
    // Open AK7375C AF actuator for OV64B if linked via lens-focus.
    if (isMain(id)) {
        lens = openLensSubdev();
        if (lens >= 0) {
            int initPos = lensMemory.hasLens() ? lensMemory.bestCode() : 1024;
            if (control(lens, V4L2_CID_FOCUS_ABSOLUTE, initPos, true)) {
                af = lensMemory.hasLens() ? Autofocus::resumed(lensMemory, initPos)
                                          : Autofocus(true, initPos);
            } else {
                ALOGW("AK7375C V4L2_CID_FOCUS_ABSOLUTE failed: %s", strerror(errno));
                close(lens);
                lens = -1;
            }
        }
    }
    return true;
}

void Route::seedExposure(double sceneNs, int evComp) {
    int lines = 0, gain = 0;
    if (sensor < 0 || sensorId < 0 || !exposure.plan(sceneNs, evComp, lines, gain)) return;
    exposure.setEvComp(evComp);
    int curLines = exposure.exposureLines(), curGain = exposure.analogGainCode();
    linesChanged = true;
    if (control(sensor, V4L2_CID_EXPOSURE, lines, true)) curLines = lines;
    gainChanged = true;
    if (control(sensor, V4L2_CID_ANALOGUE_GAIN, gain, true)) curGain = gain;
    exposure.setManual(curLines, curGain, true);
    exposure.seedNeed(sceneNs);
}

double Route::totalExposureNs() const {
    if (sensorId < 0) return -1.0;
    return static_cast<double>(appliedExposureNs()) *
           OmniExposure::gainXForSensor(sensorId, exposure.analogGainCode());
}

bool Route::follow(double totalNs, double sceneNs, int evComp) {
    int lines = 0, gain = 0;
    if (sensor < 0 || sensorId < 0 || !exposure.plan(totalNs, 0, lines, gain)) return false;
    exposure.setEvComp(evComp);

    const double now = totalExposureNs();
    const double then = static_cast<double>(OmniExposure::linesToExposureNs(sensorId, lines)) *
                        OmniExposure::gainXForSensor(sensorId, gain);
    int curLines = exposure.exposureLines(), curGain = exposure.analogGainCode();
    const bool change = std::fabs(then - now) > 0.04 * now;
    if (change && lines != curLines) {
        linesChanged = true;
        if (write(V4L2_CID_EXPOSURE, lines)) curLines = lines;
    }
    if (change && gain != curGain) {
        gainChanged = true;
        if (write(V4L2_CID_ANALOGUE_GAIN, gain)) curGain = gain;
    }
    exposure.setManual(curLines, curGain, true);  // nobody meters it meanwhile
    exposure.seedNeed(sceneNs);
    return change;
}

bool format(int fd, const Mode& m, v4l2_format *fmt) {
    *fmt = {};
    fmt->type=V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    auto& p=fmt->fmt.pix_mp;
    p.num_planes=1;
    p.width=m.width;
    p.height=m.height;
    p.field=V4L2_FIELD_NONE;
    p.pixelformat=m.fourcc;
    return !ioctl(fd,VIDIOC_S_FMT,fmt) && p.width==m.width && p.height==m.height &&
        p.pixelformat==m.fourcc && p.num_planes==1 &&
        p.plane_fmt[0].bytesperline==m.stride && p.plane_fmt[0].sizeimage==m.height*m.stride;
}

int dequeue(int fd, v4l2_buffer *buf) {
    pollfd p{fd,POLLIN,0};
    int ret = TEMP_FAILURE_RETRY(poll(&p,1,1800));
    if (ret<=0 || !(p.revents & POLLIN)) {
        if (ret>=0) errno=ret ? EIO : ETIMEDOUT;
        return -1;
    }
    return TEMP_FAILURE_RETRY(ioctl(fd, VIDIOC_DQBUF, buf));
}

bool Preview::follow(unsigned fourcc, const uint8_t* raw, size_t len, unsigned w, unsigned h,
                     int edgeMode, int nrMode, const WhiteControl& white, raw10_isp* isp) {
    for (int id = 0; id < kSensorModes; ++id) {
        const Mode& m = mode(id);
        if (fourcc != m.fourcc || w != m.width || h != m.height || len != m.stride * m.height) continue;
        setLight(id, white);
        // At rest five times a second: no other work on the RAW frame hides it here.
        if ((measureNow(white) || frame - measured >= static_cast<unsigned>(sensorFps(id) / 5.0)) &&
            !measure(m, id, raw, len, white))
            return false;
        ++frame;
        *isp = tuning(m, id, edgeMode, nrMode);
        return true;
    }
    return false;
}

int stopQueue(int fd, std::vector<unique_fd>* dmabufs, HwIsp* hw) {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    int error = 0;
    if (TEMP_FAILURE_RETRY(ioctl(fd, VIDIOC_STREAMOFF, &type)) < 0) error = -errno;
    hw->release();
    // The GPU's imports and the dma-bufs go before the buffers are freed.
    for (const auto& b : *dmabufs)
        if (b.get() >= 0) GpuIsp::instance().releaseImport(b.get());
    dmabufs->clear();
    v4l2_requestbuffers req{};
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    if (TEMP_FAILURE_RETRY(ioctl(fd, VIDIOC_REQBUFS, &req)) < 0 && !error) error = -errno;
    return error;
}

int startQueue(int fd, int id, unsigned buffers, std::vector<unique_fd>* dmabufs, HwIsp* hw,
               const HwIsp::Plan& plan) {
    dmabufs->clear();
    const Mode& m = mode(id);
    const bool node = HwIsp::isNode(fd);
    v4l2_format fmt{};
    if (node ? hw->configure(fd, m.width, m.height, m.stride, m.black, isMain(id), plan) != 0
             : !format(fd, m, &fmt))
        return -EINVAL;
    const auto fail = [&](const char* what, int error) {
        ALOGE("%s%s failed: %s", m.sensor, what, strerror(error));
        stopQueue(fd, dmabufs, hw);
        return -error;
    };
    v4l2_requestbuffers req{};
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    req.count = buffers;
    if (TEMP_FAILURE_RETRY(ioctl(fd, VIDIOC_REQBUFS, &req)) < 0) return fail("REQBUFS", errno);
    if (req.count < buffers) return fail("REQBUFS", ENOMEM);
    for (unsigned i = 0; i < req.count; ++i) {
        Buffer buffer(i, node);
        if (TEMP_FAILURE_RETRY(ioctl(fd, VIDIOC_QUERYBUF, &buffer)) < 0) return fail("QUERYBUF", errno);
        if (node) hw->map(fd, buffer);
        v4l2_exportbuffer out{};
        out.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        out.index = i;
        out.plane = node ? HwIsp::kRaw : 0;
        out.flags = O_RDWR | O_CLOEXEC;
        dmabufs->emplace_back(TEMP_FAILURE_RETRY(ioctl(fd, VIDIOC_EXPBUF, &out)) < 0 ? -1 : out.fd);
        if (TEMP_FAILURE_RETRY(ioctl(fd, VIDIOC_QBUF, &buffer)) < 0) return fail("QBUF", errno);
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (ioctl(fd, VIDIOC_STREAMON, &type) < 0) return fail("STREAMON", errno);
    return 0;
}

double centreLevel(int id, const uint8_t* raw, size_t len, double part) {
    const Mode& m = mode(id);
    if (!raw || len != static_cast<size_t>(m.stride) * m.height) return -1.0;
    const bool quad = raw10_is_quad(m.pattern);
    const raw10_bayer order = raw10_order(m.pattern);
    const bool diagonal = order == RAW10_GBRG || order == RAW10_GRBG;
    const unsigned gx = raw10_place(diagonal ? 0 : 1, quad), hx = raw10_place(diagonal ? 1 : 0, quad);
    const unsigned down = raw10_place(1, quad);
    const unsigned w = static_cast<unsigned>(m.width * part), h = static_cast<unsigned>(m.height * part);
    const unsigned x0 = (m.width - w) / 2 & ~3u, y0 = (m.height - h) / 2 & ~3u;
    uint64_t sum = 0;
    unsigned count = 0, clipped = 0;
    for (unsigned y = y0; y + 4 <= y0 + h; y += 16) {
        const uint8_t* a = raw + static_cast<size_t>(y) * m.stride;
        const uint8_t* b = a + static_cast<size_t>(down) * m.stride;
        for (unsigned x = x0; x + 4 <= x0 + w; x += 16) {
            const unsigned g1 = raw10_sample(a, x + gx), g2 = raw10_sample(b, x + hx);
            sum += g1 + g2;
            clipped += (g1 >= 1004) + (g2 >= 1004);
            count += 2;
        }
    }
    if (!count || clipped * 50 > count) return -1.0;
    const double level = static_cast<double>(sum) / count - m.black;
    return level < 16.0 ? -1.0 : level;
}

// Runs tasks on up to 4 threads, this one included. Each thread takes the
// next task when it finishes one, so a thread on a little core does fewer of
// them. True if all succeed.
static bool parallel(const std::vector<std::function<bool()>>& tasks) {
    constexpr size_t kThreads = 4;
    std::atomic_bool ok{true};
    std::atomic_size_t next{0};
    auto work = [&ok, &next, &tasks] {
        for (size_t i = next++; i < tasks.size(); i = next++)
            if (!tasks[i]()) ok = false;
    };
    std::vector<std::thread> workers;
    for (size_t i=1; i<std::min(kThreads, tasks.size()); ++i) workers.emplace_back(work);
    work();
    for (auto& t : workers) t.join();
    return ok.load();
}

// Filter strengths per sensor, rising with the measured noise (8-bit codes of
// preview luma at mid-grey: about 2 in good light, 5 at the highest analogue
// gain, 8 and more in the dark). Up to 4 they are the sensor's base values.
static void setFilters(int id, float noise, int edgeMode, int nrMode, raw10_isp& isp) {
    int thresh = 8, sharpen = 0;
    switch (id) {
    case 1: sharpen = 24; break;               // IMX471 front
    case kFastMain:
    case kHighMain:
    case kMain: sharpen = 48; break;           // OV64B main
    case 3: thresh = 16; break;                // OV02B10 macro
    default: thresh = 14; break;               // HI846 ultrawide
    }
    // edgeMode / nrMode: 0=OFF, 1=FAST (default tuned), 2=HIGH_QUALITY
    if (edgeMode == 0) sharpen = 0;
    else if (edgeMode == 2) sharpen = id == 3 ? 32 : std::max(sharpen, 64);
    // Grain that passes the coring would be sharpened too.
    isp.sharpen_q8 = static_cast<int>(
            std::lround(sharpen * std::clamp((9.0f - noise) / 4.0f, 0.0f, 1.0f)));
    // The tone curve's contrast already adds about a tenth of saturation to what
    // the matrix gives. Less colour in the darkest scenes, where the chroma
    // noise left shows most.
    isp.sat_q8 = 232 - static_cast<int>(
            std::lround(std::clamp((noise - 6.0f) * 8.0f, 0.0f, 32.0f)));
    if (nrMode == 0) return;
    if (nrMode == 2) thresh = std::max(thresh + 4, 14);
    isp.denoise_uv = true;
    isp.uv_passes = (noise < 3.0f ? 0 : noise < 5.0f ? 1 : 2) + (nrMode == 2 ? 1 : 0);
    isp.uv_thresh = std::clamp(static_cast<int>(std::lround(2.0f * noise)), 4, 24);
    isp.denoise_y_thresh =
            std::max(thresh, std::min(26, static_cast<int>(std::lround(2.2f * noise))));
    isp.denoise_y_wide = noise >= 6.0f;
}

// A chosen light source applies at once; the estimate goes on from it later.
void Preview::setLight(int id, const WhiteControl& wc) {
    if (wc.automatic()) return;
    light = wc.kelvin > 0 ? raw10_kelvin(wc.kelvin) : raw10_fluorescent(raw10_calibration(id));
    lightKnown = true;
}

// Every frame while the brightness is on the move, else every other one.
bool Preview::measureDue(int id, const WhiteControl& wc) const {
    // At rest 15 times a second.
    return measureNow(wc) || frame - measured >= static_cast<unsigned>(sensorFps(id) / 15.0);
}

// Whether this frame itself needs its own statistics. At rest they may come a frame late.
bool Preview::measureNow(const WhiteControl& wc) const {
    return frame < 3 || moving || newSensor || wc.madeNs != madeNs || wc.evComp != evComp ||
           wc.manual != manual;
}

// Statistics of this frame into the smoothed look: white balance, white level,
// noise, and the tables that depend on them.
bool Preview::measure(const Mode& m, int id, const uint8_t* raw, size_t len,
                      const WhiteControl& wc) {
    if (!frame || newSensor) makeShading(m, id, 1.0f);
    raw10_stats s;
    if (!statistics(m, id, raw, len, wc, &s)) return false;
    look(m, id, s, wc, frame);
    return true;
}

bool Preview::statistics(const Mode& m, int id, const uint8_t* raw, size_t len,
                         const WhiteControl& wc, raw10_stats* s) const {
    return raw10_measure(raw, len, m.stride, m.width, m.height, m.pattern, m.black,
                         raw10_calibration(id), &shading, wc.outdoor, s);
}

// The calibration is for the whole height of the sensor.
void Preview::makeShading(const Mode& m, int id, float strength) {
    raw10_make_shading(raw10_calibration(id), light.mired, strength, &shading);
    const unsigned all = mode(kMain).height;
    const unsigned rows = id == kHighMain ? 2 * m.height : m.height;
    if (rows != all && isMain(id)) raw10_crop_shading(&shading, (all - rows) / 2, rows, all);
}

// at: the number of the frame that the statistics are of.
void Preview::look(const Mode& m, int id, const raw10_stats& s, const WhiteControl& wc, unsigned at) {
    const raw10_cal* cal = raw10_calibration(id);
    // After a rest a change starts gently: then every frame is measured until it is done.
    const float steps = std::clamp(static_cast<float>(at) - static_cast<float>(measured), 1.0f, 2.0f);
    // The share of a change that is taken on, for a time constant in frames.
    const auto share = [&](float frames) {
        return !frame ? 1.0f : 1.0f - std::exp(-steps / frames);
    };
    const float a = frame && frame < 3 ? 0.5f : share(10.0f);
    bool whiteMoves = false;
    // Without enough grey in view, or locked, the white balance stays.
    if (s.white_found && wc.automatic() && (!wc.lock || !lightKnown)) {
        const float dm = s.white.mired - light.mired, dt = s.white.tint - light.tint;
        if (!frame || std::fabs(dm) > 3.0f || std::fabs(dt) > 0.01f) {
            light.mired += a * dm;
            light.tint += a * dt;
            whiteMoves = (1.0f - a) * std::fabs(dm) > 8.0f || (1.0f - a) * std::fabs(dt) > 0.03f;
        }
        lightKnown = true;
    }
    float gain[3];
    raw10_white_gains(cal, light, gain);
    // The level follows the frame's own highlights, which would take exposure
    // compensation back again.
    const float level =
            raw10_white_level(&s, gain, std::exp2(-static_cast<float>(wc.evComp) / 3.0f));
    // With manual exposure the picture must follow the user's settings, and with
    // the exposure locked it stays as it is.
    constexpr float kManualWhite = 640.0f;
    const float want = wc.manual ? kManualWhite : wc.hold && frame ? whiteLevel : level;
    // The sensor's exposure jumps when AE corrects it. The level jumps along, so
    // that the picture only shows the scene's change, and that smoothly: a big
    // one within a few frames.
    const float jump = frame && !wc.manual && !wc.hold && wc.madeNs > 0.0 && madeNs > 0.0
                               ? static_cast<float>(std::clamp(wc.madeNs / madeNs, 1.0 / 64, 64.0))
                               : 1.0f;
    const float from = whiteLevel * jump, change = std::log(want / from);
    const float size = std::fabs(change);
    const float part = share(size > 0.7f ? 2.0f : size > 0.25f ? 3.0f : 4.0f);
    whiteLevel = std::clamp(from * std::exp(part * change), 64.0f, 959.0f);
    moving = size * (1.0f - part) > 0.03f || whiteMoves;
    madeNs = wc.madeNs;
    evComp = wc.evComp;
    manual = wc.manual;
    measured = at;
    if (s.noise_level > 0.0f) rawNoise = {std::max(s.noise, 0.2f), s.noise_level};
    // The noise is the sensor's own.
    noise += (newSensor ? 1.0f : share(6.0f)) * (raw10_noise_codes(&s, whiteLevel) - noise);
    newSensor = false;
    // The corners' gain would lift their noise: correct them less in the dark,
    // as the stock tuning does.
    const float dark = std::clamp((noise - 4.0f) / 6.0f, 0.0f, 1.0f);
    makeShading(m, id, 1.0f - 0.65f * dark);
    raw10_tone_curve(0.045f - 0.02f * dimness(), tone);
}

raw10_isp Preview::tuning(const Mode& m, int id, int edgeMode, int nrMode) const {
    const raw10_cal* cal = raw10_calibration(id);
    raw10_isp isp{};
    isp.tone = tone;
    isp.lsc = &shading;
    isp.black = m.black;
    float gain[3];
    raw10_white_gains(cal, light, gain);
    for (int c = 0; c < 3; ++c)
        isp.gain_q8[c] = static_cast<int>(std::min(131071.0f, 256.0f * 4095.0f * gain[c] / whiteLevel));
    raw10_ccm(cal, light.mired, dimness(), isp.ccm_q8);
    setFilters(id, noise, edgeMode, nrMode, isp);
    return isp;
}

int Preview::convert(unsigned fourcc, const uint8_t *raw, size_t len, unsigned w, unsigned h,
                     void *y, size_t pitch, void *cb, void *cr, size_t cp, int dmabuf,
                     int edgeMode, int nrMode, const WhiteControl& white, GpuOutput* outputs,
                     unsigned outputCount, bool copyOut, unsigned slot) {
    // RAW10 pixel order alone cannot identify the sensor. Reject ambiguous frames.
    const Mode *selected=nullptr;
    int selectedId = -1;
    for (int id=0; id<kSensorModes; ++id) {
        const Mode& entry=mode(id);
        if (fourcc==entry.fourcc && w==entry.width/2 && h==entry.height/2 &&
            len==entry.stride*entry.height) {
            if (selected) return -EINVAL;
            selected=&entry;
            selectedId = id;
        }
    }
    if (!selected) return -EINVAL;
    const auto& m=*selected;
    if (!raw || !y || !cb || !cr || fourcc!=m.fourcc || w!=m.width/2 || h!=m.height/2 ||
        len!=m.height*m.stride || pitch<w || cp<w/2 || pitch>65536 || cp>65536) return -EINVAL;
    setLight(selectedId, white);
    // At rest the statistics are made while the GPU works, for the next frame's look.
    std::future<bool> beside;
    raw10_stats stats;
    if (gpu && measureDue(selectedId, white) && !measureNow(white))
        beside = std::async(std::launch::async, [&] {
            return statistics(m, selectedId, raw, len, white, &stats);
        });
    else if (measureDue(selectedId, white) && !measure(m, selectedId, raw, len, white))
        return -EINVAL;
    const int result = convertFrame(m, selectedId, raw, len, y, pitch, cb, cr, cp, dmabuf, edgeMode,
                                    nrMode, white, outputs, outputCount, copyOut, slot);
    if (beside.valid() && beside.get()) look(m, selectedId, stats, white, frame - 1);
    return result;
}

int Preview::convertFrame(const Mode& m, int selectedId, const uint8_t* raw, size_t len, void* y,
                          size_t pitch, void* cb, void* cr, size_t cp, int dmabuf, int edgeMode,
                          int nrMode, const WhiteControl& white, GpuOutput* outputs,
                          unsigned outputCount, bool copyOut, unsigned slot) {
    const unsigned w = m.width / 2, h = m.height / 2;
    ++frame;
    const raw10_isp isp = tuning(m, selectedId, edgeMode, nrMode);
    uint8_t* const py = static_cast<uint8_t*>(y);
    uint8_t* const pcb = static_cast<uint8_t*>(cb);
    uint8_t* const pcr = static_cast<uint8_t*>(cr);
    if (gpu) {
        GpuFrame f;
        f.raw = raw;
        f.len = len;
        f.dmabuf = dmabuf;
        f.width = m.width;
        f.height = m.height;
        f.stride = m.stride;
        f.bayer = m.pattern;
        f.isp = &isp;
        f.y = py;
        f.yStride = pitch;
        f.cb = pcb;
        f.cr = pcr;
        f.cStride = cp;
        f.outputs = outputs;
        f.outputCount = outputCount;
        f.slot = slot;
        const bool check = gpuFrames == 0;
        f.copyOut = copyOut || check;
        GpuIsp& g = GpuIsp::instance();
        if (g.convert(f)) {
            if (check) {
                if (const int r = checkAgainstCpu(m, raw, isp, w, h, py, pitch, pcb, pcr, cp))
                    return r;
                if (!gpu)
                    for (unsigned i = 0; i < outputCount; ++i) outputs[i].y = nullptr;
            }
            if (++gpuFrames % kGpuLogEvery == 0) {
                const GpuIsp::Timing t = g.takeTiming();
                if (t.frames)
                    ALOGI("GPU preview %ux%u: %.1f ms a frame (GPU %.1f, copy-out %.1f), %u of %u "
                          "read in place, %u checks against the CPU path passed; light %.0f K "
                          "tint %+.2f%s, digital gain %.1f, noise %.1f", w, h,
                          t.totalMs / t.frames, t.gpuMs / t.frames, t.copyMs / t.frames,
                          t.zeroCopy, t.frames, gpuChecks, 1e6f / light.mired, light.tint,
                          !white.automatic() ? " (manual)" : white.lock ? " (locked)" : "",
                          959.0f / whiteLevel, noise);
            }
            return 0;
        }
    }
    return convertCpu(m, raw, isp, w, h, py, pitch, pcb, pcr, cp);
}

// The CPU path recomputes the frame into a scratch buffer and must give the
// same bytes; else the GPU is turned off and the frame becomes the CPU's.
int Preview::checkAgainstCpu(const Mode& m, const uint8_t *raw, const raw10_isp& isp,
                             unsigned w, unsigned h, uint8_t *py, size_t pitch, uint8_t *pcb,
                             uint8_t *pcr, size_t cp) {
    const size_t ys = static_cast<size_t>(w) * h, cs = static_cast<size_t>(w / 2) * (h / 2);
    check.resize(ys + 2 * cs);
    uint8_t* const ry = check.data();
    uint8_t* const rcb = ry + ys;
    uint8_t* const rcr = rcb + cs;
    if (convertCpu(m, raw, isp, w, h, ry, w, rcb, rcr, w / 2)) return -EINVAL;
    size_t rows = 0;
    for (unsigned r = 0; r < h; ++r)
        rows += memcmp(py + r * pitch, ry + static_cast<size_t>(r) * w, w) != 0;
    for (unsigned r = 0; r < h / 2; ++r) {
        rows += memcmp(pcb + r * cp, rcb + static_cast<size_t>(r) * (w / 2), w / 2) != 0;
        rows += memcmp(pcr + r * cp, rcr + static_cast<size_t>(r) * (w / 2), w / 2) != 0;
    }
    if (!rows) {
        if (++gpuChecks == 1)
            ALOGI("GPU preview %ux%u (%s) matches the CPU path byte for byte", w, h,
                  GpuIsp::instance().describe().c_str());
        return 0;
    }
    ALOGE("GPU preview differs from the CPU path in %zu rows: the preview stays on the CPU",
          rows);
    GpuIsp::instance().disable();
    gpu = false;
    for (unsigned r = 0; r < h; ++r) memcpy(py + r * pitch, ry + static_cast<size_t>(r) * w, w);
    for (unsigned r = 0; r < h / 2; ++r) {
        memcpy(pcb + r * cp, rcb + static_cast<size_t>(r) * (w / 2), w / 2);
        memcpy(pcr + r * cp, rcr + static_cast<size_t>(r) * (w / 2), w / 2);
    }
    return 0;
}

int Preview::convertCpu(const Mode& m, const uint8_t *raw, const raw10_isp& isp, unsigned w,
                        unsigned h, uint8_t *py, size_t pitch, uint8_t *pcb, uint8_t *pcr,
                        size_t cp) {
    uv.resize(w*h/2);
    // In parallel: demosaic bands of whole 4-row blocks, then the filters over
    // the whole frame (chroma per plane; luma through scratch planes and back),
    // each step split into bands.
    const size_t len = static_cast<size_t>(m.stride) * m.height;
    constexpr unsigned kBands = 12;  // more bands than threads: see parallel()
    std::vector<std::function<bool()>> demosaic, denoise, wide, sharpen;
    for (unsigned i=0; i<kBands; ++i) {
        const size_t r0 = (static_cast<size_t>(m.height) * i / kBands) & ~size_t{3};
        const size_t r1 = i + 1 == kBands ? m.height :
                (static_cast<size_t>(m.height) * (i + 1) / kBands) & ~size_t{3};
        demosaic.push_back([&, r0, r1] {
            return raw10_to_yuv420_tuned(raw, len, m.stride, m.width, m.height, m.pattern, &isp,
                    r0, r1, YUV420_NV12, {py, pitch*h, pitch}, {uv.data(), uv.size(), w});
        });
    }
    if (!parallel(demosaic)) return -EINVAL;
    libyuv::SplitUVPlane(uv.data(),w,pcb,cp,pcr,cp,w/2,h/2);
    denoise.push_back([&] { return raw10_preview_chroma(&isp, m.width, m.height, {pcb, cp*(h/2), cp}); });
    denoise.push_back([&] { return raw10_preview_chroma(&isp, m.width, m.height, {pcr, cp*(h/2), cp}); });
    if (isp.denoise_y_thresh > 0 || isp.sharpen_q8 > 0) {
        const size_t ys = static_cast<size_t>(w)*h;
        yScratch.resize(isp.denoise_y_wide ? 2*ys : ys);
        const camera_plane ly{py, pitch*h, pitch}, ls{yScratch.data(), ys, w};
        const camera_plane lt = isp.denoise_y_wide ? camera_plane{yScratch.data() + ys, ys, w} : ls;
        for (unsigned i=0; i<kBands; ++i) {
            const size_t r0 = static_cast<size_t>(h) * i / kBands;
            const size_t r1 = static_cast<size_t>(h) * (i + 1) / kBands;
            denoise.push_back([&, ly, ls, r0, r1] {
                return raw10_preview_luma_rows(&isp, w, h, 0, ly, ls, r0, r1);
            });
            if (isp.denoise_y_wide)
                wide.push_back([&, ls, lt, r0, r1] {
                    return raw10_preview_luma_rows(&isp, w, h, 2, ls, lt, r0, r1);
                });
            sharpen.push_back([&, ly, lt, r0, r1] {
                return raw10_preview_luma_rows(&isp, w, h, 1, lt, ly, r0, r1);
            });
        }
    }
    if (!parallel(denoise) || !parallel(wide) || !parallel(sharpen)) return -EINVAL;
    return 0;
}

static double msBetween(std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// The bytes gpu_scale.comp must give for one plane of an output (channel 0: Y,
// 1: Cb, 2: Cr), counted where they differ. src: the plane it is made from, with
// step bytes from sample to sample; mapped: already in limited range.
static size_t scaleDiffers(const GpuOutput& o, int channel, const uint8_t* src, size_t pitch,
                           int step = 1, bool mapped = false) {
    const int half = channel ? 2 : 1, gotStep = channel && o.nv12 ? 2 : 1;
    const uint8_t* got = channel == 0 ? o.y : channel == 1 ? o.cb : o.cr;
    const size_t gotPitch = channel ? o.cStride : o.yStride;
    const int w = o.width / half, h = o.height / half;
    const ScaleAxis ax = scaleAxis(o.cropX, o.cropW, o.x16, o.w16, o.width, half);
    const ScaleAxis ay = scaleAxis(o.cropY, o.cropH, o.y16, o.h16, o.height, half);
    const int loX = ax.lo, hiX = ax.hi, loY = ay.lo, hiY = ay.hi;
    size_t differ = 0;
    for (int r = 0; r < h; ++r) {
        const int fy = std::clamp(ay.start + r * ay.step, loY << 16, hiY << 16);
        const uint8_t* top = src + static_cast<size_t>(fy >> 16) * pitch;
        const uint8_t* bot = src + static_cast<size_t>(std::min((fy >> 16) + 1, hiY)) * pitch;
        const int wy = (fy >> 8) & 255;
        for (int c = 0; c < w; ++c) {
            const int fx = std::clamp(ax.start + c * ax.step, loX << 16, hiX << 16);
            const int a = (fx >> 16) * step, b = std::min((fx >> 16) + 1, hiX) * step;
            const int wx = (fx >> 8) & 255;
            int v = ((top[a] * (256 - wx) + top[b] * wx) * (256 - wy) +
                     (bot[a] * (256 - wx) + bot[b] * wx) * wy + 32768) >> 16;
            if (o.limited && !mapped && !channel) {
                v = 16 + (v * 219 + 127) / 255;
            } else if (o.limited && !mapped) {
                const int s = (v - 128) * 224;
                v = 128 + (s + (s >= 0 ? 127 : -127)) / 255;
            }
            differ += got[static_cast<size_t>(r) * gotPitch + static_cast<size_t>(c * gotStep)] != v;
        }
    }
    return differ;
}

int checkGpu() {
    GpuIsp& g = GpuIsp::instance();
    if (!g.available()) {
        puts("GPU unavailable: the preview runs on the CPU");
        return 2;
    }
    printf("GPU %s\n", g.describe().c_str());
    g.setProfiling(true);
    const unique_fd heap(open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC));
    int failed = 0;
    uint32_t seed = 1;
    for (int id = 0; id < kSensorModes; ++id) {
        const Mode& m = mode(id);
        const unsigned w = m.width / 2, h = m.height / 2;
        const size_t len = static_cast<size_t>(m.stride) * m.height;
        // The RAW frame in a dma-buf when the system heap allows, else in memory.
        unique_fd buf;
        uint8_t* raw = nullptr;
        std::vector<uint8_t> mem;
        if (heap.get() >= 0) {
            dma_heap_allocation_data alloc{};
            alloc.len = len;
            alloc.fd_flags = O_RDWR | O_CLOEXEC;
            if (ioctl(heap.get(), DMA_HEAP_IOCTL_ALLOC, &alloc) == 0) {
                buf.reset(static_cast<int>(alloc.fd));
                void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, buf.get(), 0);
                if (p != MAP_FAILED) raw = static_cast<uint8_t*>(p);
                else buf.reset();
            }
        }
        if (!raw) {
            mem.resize(len);
            raw = mem.data();
        }
        dma_buf_sync sync{DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW};
        if (buf.get() >= 0) ioctl(buf.get(), DMA_BUF_IOCTL_SYNC, &sync);
        // A gradient with blocks and noise; every fifth byte holds the low bits.
        for (unsigned yy = 0; yy < m.height; ++yy) {
            uint8_t* row = raw + static_cast<size_t>(yy) * m.stride;
            for (unsigned x = 0; x < m.stride; ++x) {
                seed = seed * 1664525u + 1013904223u;
                const unsigned px = x / 5 * 4 + x % 5;
                const unsigned v = 16 + yy * 120 / m.height + px * 60 / m.width +
                                   ((px / 37 + yy / 23) % 3 == 0 ? 50 : 0) +
                                   (seed >> (id & 1 ? 27 : 30));  // night and daylight filters
                row[x] = static_cast<uint8_t>(x % 5 == 4 ? seed >> 24 : std::min(v, 255u));
            }
        }
        if (buf.get() >= 0) {
            sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
            ioctl(buf.get(), DMA_BUF_IOCTL_SYNC, &sync);
        }
        const size_t ys = static_cast<size_t>(w) * h, cs = static_cast<size_t>(w / 2) * (h / 2);
        std::vector<uint8_t> a(ys + 2 * cs), b(ys + 2 * cs);
        Preview onGpu, onCpu;
        onCpu.useGpu(false);
        constexpr int kFrames = 12, kWarm = 3;  // the first frames also run the CPU check
        double gpuMs = 0, cpuMs = 0;
        size_t differ = 0;
        for (int i = 0; i < kFrames; ++i) {
            if (i == kWarm) g.takeTiming();
            const auto t0 = std::chrono::steady_clock::now();
            const int rg = onGpu.convert(m.fourcc, raw, len, w, h, a.data(), w, a.data() + ys,
                                         a.data() + ys + cs, w / 2, buf.get());
            const auto t1 = std::chrono::steady_clock::now();
            const int rc = onCpu.convert(m.fourcc, raw, len, w, h, b.data(), w, b.data() + ys,
                                         b.data() + ys + cs, w / 2);
            const auto t2 = std::chrono::steady_clock::now();
            if (rg || rc) {
                printf("FAIL %s: convert returned %d (GPU) %d (CPU)\n", m.sensor, rg, rc);
                return 1;
            }
            for (size_t k = 0; k < a.size(); ++k) differ += a[k] != b[k];
            if (i >= kWarm) {
                gpuMs += msBetween(t0, t1);
                cpuMs += msBetween(t1, t2);
            }
        }
        const GpuIsp::Timing t = g.takeTiming();
        const bool off = g.describe() == "off";
        const unsigned n = kFrames - kWarm;
        printf("%s %s%ux%u: GPU path %.1f ms a frame (GPU %.1f, copy-out %.1f, RAW %s), "
               "CPU path %.1f ms, %zu bytes differ\n",
               differ || off ? "FAIL" : "PASS", m.sensor, w, h, gpuMs / n,
               t.frames ? t.gpuMs / t.frames : 0.0, t.frames ? t.copyMs / t.frames : 0.0,
               !t.frames ? "-" : t.zeroCopy == t.frames ? "read in place" : "copied",
               cpuMs / n, differ);
        if (t.frames)
            printf("     GPU passes: demosaic %.2f, chroma %.2f, denoise %.2f, sharpen %.2f ms\n",
                   t.passMs[0] / t.frames, t.passMs[1] / t.frames, t.passMs[2] / t.frames,
                   t.passMs[3] / t.frames);
        {
            // A recording's two streams, a photo preview, and 4x zoom.
            const int iw = static_cast<int>(w), ih = static_cast<int>(h);
            const auto wide = [&](int zoom) {
                return std::array<int, 4>{(iw - iw / zoom / 2 * 2) / 4 * 2,
                                          (ih - iw * 9 / 16 / zoom / 2 * 2) / 4 * 2,
                                          iw / zoom / 2 * 2, iw * 9 / 16 / zoom / 2 * 2};
            };
            const std::array<int, 4> c1 = wide(1), c4 = wide(4);
            GpuOutput outs[4];
            const int size[4][2] = {{1920, 1080}, {1920, 1080}, {1440, 1080}, {1920, 1080}};
            for (int i = 0; i < 4; ++i) {
                const std::array<int, 4> c = i == 2 ? std::array<int, 4>{0, 0, iw, ih}
                                                    : i == 3 ? c4 : c1;
                outs[i].cropX = c[0];
                outs[i].cropY = c[1];
                outs[i].cropW = c[2];
                outs[i].cropH = c[3];
                outs[i].width = size[i][0];
                outs[i].height = size[i][1];
                outs[i].limited = i == 1;
            }
            // The 4x zoom at 4.1, to a fraction of a pixel.
            outs[3].w16 = static_cast<int32_t>(iw * 65536.0 / 4.1);
            outs[3].h16 = static_cast<int32_t>(iw * 65536.0 * 9 / 16 / 4.1);
            outs[3].x16 = static_cast<int32_t>((int64_t{iw} << 16) - outs[3].w16) / 2;
            outs[3].y16 = static_cast<int32_t>((int64_t{ih} << 16) - outs[3].h16) / 2;
            size_t bad = 0;
            double scaleMs = 0.0, pairMs = 0.0;
            for (int i = 0; i < 6; ++i) {
                const unsigned count = i < 3 ? 4 : 2;
                g.takeTiming();
                const auto t0 = std::chrono::steady_clock::now();
                if (onGpu.convert(m.fourcc, raw, len, w, h, a.data(), w, a.data() + ys,
                                  a.data() + ys + cs, w / 2, buf.get(), 1, 1, {}, outs, count,
                                  i < 3)) {
                    printf("FAIL %s: convert with outputs\n", m.sensor);
                    return 1;
                }
                if (i >= 3) {
                    pairMs += msBetween(t0, std::chrono::steady_clock::now());
                    scaleMs += g.takeTiming().passMs[4];
                    continue;
                }
                for (unsigned k = 0; k < count; ++k)
                    bad += outs[k].y ? scaleDiffers(outs[k], 0, a.data(), w) +
                                               scaleDiffers(outs[k], 1, a.data() + ys, w / 2) +
                                               scaleDiffers(outs[k], 2, a.data() + ys + cs, w / 2)
                                     : 1;
            }
            printf("%s %sscaled outputs: %zu bytes differ; a frame as two 1080p streams %.1f ms "
                   "(scaling %.2f)\n", bad ? "FAIL" : "PASS", m.sensor, bad, pairMs / 3,
                   scaleMs / 3);
            if (bad) failed = 1;
        }
        {
            const size_t fys = static_cast<size_t>(m.width) * m.height;
            const size_t fcs = static_cast<size_t>(m.width / 2) * (m.height / 2);
            std::vector<uint8_t> fa(fys + 2 * fcs), fb(fys + 2 * fcs);
            const auto tf0 = std::chrono::steady_clock::now();
            const int rfg = onGpu.convertFull(m.fourcc, raw, len, m.width, m.height, fa.data(),
                                              m.width, fa.data() + fys, fa.data() + fys + fcs,
                                              m.width / 2);
            const auto tf1 = std::chrono::steady_clock::now();
            const int rfc = onCpu.convertFull(m.fourcc, raw, len, m.width, m.height, fb.data(),
                                              m.width, fb.data() + fys, fb.data() + fys + fcs,
                                              m.width / 2);
            const auto tf2 = std::chrono::steady_clock::now();
            size_t fdiffer = 0;
            for (size_t k = 0; k < fa.size(); ++k) fdiffer += fa[k] != fb[k];
            printf("%s %s%ux%u FULL: GPU %.1f ms, CPU %.1f ms, %zu bytes differ\n",
                   rfg || rfc || fdiffer ? "FAIL" : "PASS", m.sensor, m.width, m.height,
                   msBetween(tf0, tf1), msBetween(tf1, tf2), fdiffer);
            if (rfg || rfc || fdiffer) failed = 1;

            // A 4K recording: the 16:9 part of the frame as NV12, the
            // viewfinder's picture made from that, a crop without scaling, the
            // viewfinder's picture straight from the frame, and the same in full
            // range with the limited one made from it.
            const int fw = static_cast<int>(m.width), fh = static_cast<int>(m.height);
            const int vh = fw * 9 / 32 * 2, sw = std::min(fw, 3840), sh = sw * 9 / 32 * 2;
            GpuOutput vo[6];
            vo[0].cropY = (fh - vh) / 4 * 2;
            vo[0].cropW = fw;
            vo[0].cropH = vh;
            vo[0].width = 3840;
            vo[0].height = 2160;
            vo[1].cropW = vo[0].width;
            vo[1].cropH = vo[0].height;
            vo[1].width = 1920;
            vo[1].height = 1080;
            vo[1].from = 0;
            for (int i = 0; i < 2; ++i) vo[i].limited = vo[i].nv12 = true;
            vo[2].cropX = (fw - sw) / 64 * 32;  // so that it is only copied
            vo[2].cropY = (fh - sh) / 4 * 2;
            vo[2].cropW = vo[2].width = sw;
            vo[2].cropH = vo[2].height = sh;
            vo[3] = vo[0];
            vo[3].nv12 = false;
            vo[3].width = 1920;
            vo[3].height = 1080;
            vo[4] = vo[3];
            vo[4].limited = false;
            vo[5].cropW = vo[5].width = 1920;
            vo[5].cropH = vo[5].height = 1080;
            vo[5].limited = true;
            vo[5].from = 4;
            size_t vdiffer = 0, vbad = 0;
            GpuIsp::Timing vt[3];
            for (int i = 0; i < 5; ++i) {
                // First the whole frame, then the parts; then the timing of a
                // scaled and of a cropped recording.
                g.takeTiming();
                GpuOutput* const first = i == 3 ? vo + 2 : vo;
                const int rg = onGpu.convertFull(
                        m.fourcc, raw, len, m.width, m.height, i ? nullptr : fa.data(), m.width,
                        i ? nullptr : fa.data() + fys, i ? nullptr : fa.data() + fys + fcs,
                        m.width / 2, 1, 1, {}, buf.get(), true, i ? first : nullptr,
                        !i ? 0 : i == 1 ? 6 : i == 3 ? 1 : 2, !i);
                vt[i > 2 ? i - 2 : 0] = g.takeTiming();
                for (int y = 0; i == 1 && !rg && y < 1080; ++y) {
                    vbad += memcmp(vo[3].y + y * vo[3].yStride, vo[5].y + y * vo[5].yStride, 1920) != 0;
                    if (y % 2) continue;
                    vbad += memcmp(vo[3].cb + y / 2 * vo[3].cStride, vo[5].cb + y / 2 * vo[5].cStride, 960) != 0;
                    vbad += memcmp(vo[3].cr + y / 2 * vo[3].cStride, vo[5].cr + y / 2 * vo[5].cStride, 960) != 0;
                }
                const int rc = i > 1 ? 0 : onCpu.convertFull(
                        m.fourcc, raw, len, m.width, m.height, fb.data(), m.width,
                        fb.data() + fys, fb.data() + fys + fcs, m.width / 2, 1, 1, {}, -1, true);
                if (rg || rc) {
                    printf("FAIL %s: video returned %d (GPU) %d (CPU)\n", m.sensor, rg, rc);
                    return 1;
                }
                if (!i)
                    for (size_t k = 0; k < fa.size(); ++k) vdiffer += fa[k] != fb[k];
                for (int c = 0; i == 1 && c < 3; ++c) {
                    const uint8_t* const src = fb.data() + (c ? fys : 0) + (c == 2 ? fcs : 0);
                    const size_t pitch = c ? m.width / 2 : m.width;
                    vbad += scaleDiffers(vo[0], c, src, pitch) + scaleDiffers(vo[2], c, src, pitch) +
                            scaleDiffers(vo[3], c, src, pitch) +
                            scaleDiffers(vo[1], c, c == 0 ? vo[0].y : c == 1 ? vo[0].cb : vo[0].cr,
                                         c ? vo[0].cStride : vo[0].yStride, c ? 2 : 1, true);
                }
            }
            printf("%s %svideo: %zu bytes of the frame and %zu of the outputs differ\n",
                   vdiffer || vbad ? "FAIL" : "PASS", m.sensor, vdiffer, vbad);
            for (int i = 1; i < 3; ++i)
                printf("     %s: GPU %.1f ms (demosaic %.2f, chroma %.2f, denoise %.2f, "
                       "sharpen %.2f, scale %.2f)\n",
                       i == 1 ? "cropped to 16:9 without scaling" : "scaled to 4K, with a 1080p viewfinder",
                       vt[i].gpuMs, vt[i].passMs[0], vt[i].passMs[1], vt[i].passMs[2],
                       vt[i].passMs[3], vt[i].passMs[4]);
            if (vdiffer || vbad) failed = 1;
        }
        if (buf.get() >= 0) munmap(raw, len);
        g.releaseImports();
        if (differ || off) failed = 1;
    }
    g.setProfiling(false);
    return failed;
}

int Preview::convertFull(unsigned fourcc, const uint8_t *raw, size_t len, unsigned w, unsigned h,
                         void *y, size_t pitch, void *cb, void *cr, size_t cp, int edgeMode,
                         int nrMode, const WhiteControl& white, int dmabuf, bool video,
                         GpuOutput* outputs, unsigned outputCount, bool copyOut, unsigned slot) {
    const Mode *selected=nullptr;
    int selectedId = -1;
    for (int id=0; id<kSensorModes; ++id) {
        const Mode& entry=mode(id);
        if (fourcc==entry.fourcc && w==entry.width && h==entry.height &&
            len==entry.stride*entry.height) {
            if (selected) return -EINVAL;
            selected=&entry;
            selectedId = id;
        }
    }
    const bool planes = y && cb && cr;
    if (!selected || !raw || (copyOut && !planes) ||
        (planes && (pitch<w || cp<w/2 || pitch>65536 || cp>65536)))
        return -EINVAL;
    const auto& m=*selected;
    setLight(selectedId, white);
    std::future<bool> beside;  // see convert()
    raw10_stats stats;
    if (video) {
        if (gpu && measureDue(selectedId, white) && !measureNow(white))
            beside = std::async(std::launch::async, [&] {
                return statistics(m, selectedId, raw, len, white, &stats);
            });
        else if (measureDue(selectedId, white) && !measure(m, selectedId, raw, len, white))
            return -EINVAL;
        ++frame;
    } else if (!frame) {
        // No preview frame yet: measure this one.
        if (!measure(m, selectedId, raw, len, white)) return -EINVAL;
        frame = 1;
    }
    raw10_isp isp = tuning(m, selectedId, edgeMode, nrMode);
    isp.video = video;
    if (gpu) {
        GpuFrame gf;
        gf.raw = raw;
        gf.len = len;
        gf.dmabuf = dmabuf;
        gf.width = m.width;
        gf.height = m.height;
        gf.stride = m.stride;
        gf.bayer = m.pattern;
        gf.isp = &isp;
        gf.y = static_cast<uint8_t*>(y);
        gf.yStride = pitch;
        gf.cb = static_cast<uint8_t*>(cb);
        gf.cr = static_cast<uint8_t*>(cr);
        gf.cStride = cp;
        gf.outputs = outputs;
        gf.outputCount = outputCount;
        gf.slot = slot;
        gf.copyOut = copyOut;
        const bool made = GpuIsp::instance().convertFull(gf);
        if (beside.valid() && beside.get()) look(m, selectedId, stats, white, frame - 1);
        if (made && video && frame % kGpuLogEvery == 0) {
            const GpuIsp::Timing t = GpuIsp::instance().takeTiming();
            if (t.frames)
                ALOGI("GPU video %ux%u: %.1f ms a frame (GPU %.1f), noise %.1f", w, h,
                      t.totalMs / t.frames, t.gpuMs / t.frames, noise);
        }
        if (made) return 0;
        isp = tuning(m, selectedId, edgeMode, nrMode);
        isp.video = video;
    }
    if (!planes) return -ENODEV;
    const camera_plane py{static_cast<uint8_t*>(y), pitch*h, pitch};
    const camera_plane pu{static_cast<uint8_t*>(cb), cp*(h/2), cp};
    const camera_plane pv{static_cast<uint8_t*>(cr), cp*(h/2), cp};
    const size_t ys = static_cast<size_t>(w)*h;
    // The luma goes py -> pt (-> ps) -> py; for video the last step does the
    // first one's work too.
    const bool wideY = isp.denoise_y_wide, three = wideY && !video;
    fullScratch.resize(three ? 2*ys : ys);
    const camera_plane pt{fullScratch.data(), ys, w};
    const camera_plane ps = three ? camera_plane{fullScratch.data() + ys, ys, w} : pt;
    const camera_plane luma = video && !wideY ? pt : py;
    // Each step runs as parallel tasks; steps are separated by a join.
    constexpr unsigned kBands = 4;
    auto rows = [&](unsigned i, size_t& r0, size_t& r1) {
        r0 = (static_cast<size_t>(h) * i / kBands) & ~size_t{1};
        r1 = i + 1 == kBands ? h : (static_cast<size_t>(h) * (i + 1) / kBands) & ~size_t{1};
    };
    std::vector<std::function<bool()>> demosaic, denoise, wide, sharpen;
    for (unsigned i=0; i<kBands; ++i) {
        demosaic.push_back([&, i] {
            size_t r0, r1;
            rows(i, r0, r1);
            return raw10_to_i420_full_rows(raw,len,m.stride,m.width,m.height,m.pattern,&isp,
                                           r0,r1,luma,pu,pv);
        });
        if (!video || wideY)
            denoise.push_back([&, i] {
                size_t r0, r1;
                rows(i, r0, r1);
                return raw10_full_luma_rows(&isp,w,h,video ? 2 : 0,py,pt,r0,r1);
            });
        if (three)
            wide.push_back([&, i] {
                size_t r0, r1;
                rows(i, r0, r1);
                return raw10_full_luma_rows(&isp,w,h,2,pt,ps,r0,r1);
            });
        sharpen.push_back([&, i] {
            size_t r0, r1;
            rows(i, r0, r1);
            return raw10_full_luma_rows(&isp,w,h,video ? 3 : 1,ps,py,r0,r1);
        });
    }
    denoise.push_back([&] { return raw10_full_chroma(&isp,w,h,pu); });
    denoise.push_back([&] { return raw10_full_chroma(&isp,w,h,pv); });
    if (!parallel(demosaic) || !parallel(denoise) || !parallel(wide) || !parallel(sharpen))
        return -EINVAL;
    return 0;
}
}
