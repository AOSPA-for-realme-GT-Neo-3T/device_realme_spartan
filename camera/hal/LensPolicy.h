// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace camss {
// Zoom of the main camera's picture on the logical rear camera, and of the
// ultrawide's whole picture. Nominal: 15.7 and 25.2 mm as on 35 mm film.
constexpr float kUltrawideZoom = 0.6f;
// Up to here the ultrawide stands in for the main camera, zoomed digitally.
constexpr float kUltrawideMaxZoom = 2.4f;

// The two rear lenses on each other, measured on a ceiling some metres away: the main camera's
// picture is this share of the ultrawide's, and its middle lies beside the ultrawide's by these
// shares of the frame's width.
constexpr float kMainInUltrawide = 0.614f, kMainOffX = -0.0090f, kMainOffY = -0.0225f;

// The part of a sensor's frame that shows a zoom ratio: 1 / zoom of it, beside the middle by
// offX and offY of the frame's width.
struct View {
    float zoom = 1.0f, offX = 0.0f, offY = 0.0f;
};
// The ultrawide shows all of its frame at 0.6x and at 1x what the main camera does, so that
// nothing jumps when the lens changes.
inline View ultrawideView(float ratio) {
    const float at1x = 1.0f / kMainInUltrawide;
    if (ratio >= 1.0f) return {std::min(at1x * ratio, at1x * kUltrawideMaxZoom), kMainOffX, kMainOffY};
    const float whole = std::log(kUltrawideZoom), z = std::log(std::max(ratio, kUltrawideZoom));
    View v;
    v.zoom = std::exp(std::log(at1x) * (1.0f - z / whole));
    const float share = (v.zoom - 1.0f) / (at1x - 1.0f);
    v.offX = share * kMainOffX;
    v.offY = share * kMainOffY;
    return v;
}

// Which rear sensor shows a request, and when the other one streams along
// unseen (stand-by). With it running, a lens change only changes which frames
// are shown; else the sensor in use goes on, zoomed, until the other delivers
// frames. Pure logic, so that a test can drive it.
class LensPolicy {
  public:
    static constexpr int kUltrawide = 0, kMain = 2;
    // The other sensor's stream. Starting and Stopping: a thread is at it.
    enum class Standby { Off, Starting, Ready, Stopping };

    struct Input {
        int64_t nowNs = 0;
        float zoom = 1.0f;
        int active = kMain;
        Standby standby = Standby::Off;
        bool exact = false;   // a photo or the start of a recording: needs its own lens
        bool locked = false;  // a recording runs: the lens stays
    };
    struct Output {
        int sensor = kMain;  // that this request asks for
        bool change = false;  // show it now: Ready, or wait for it (exact)
        bool start = false, stop = false;  // the stand-by stream
    };

    // holdNs: how long the other sensor streams along after the camera opens and
    // after the last zoom step or lens change; < 0: always, 0: only while needed.
    // use: false for no stand-by stream at all.
    explicit LensPolicy(int64_t holdNs = kHoldNs, bool use = true)
        : hold(holdNs), failures(use ? 0 : kMaxFailures) {}

    // The stand-by stream failed: leave it off for a while, for good after the
    // third time. usable(): lens changes should count on it.
    void failed(int64_t nowNs) {
        ++failures;
        retryNs = nowNs + 2000000000LL;
    }
    bool usable() const { return failures < kMaxFailures; }

    Output step(const Input& in) {
        if (!openNs) openNs = usedNs = in.nowNs;
        // Steps of a zoom animation are finer than this only near its end.
        if (std::fabs(in.zoom - lastZoom) > 0.002f * lastZoom || (wasLocked && !in.locked))
            usedNs = in.nowNs;
        lastZoom = in.zoom;
        wasLocked = in.locked;

        Output out;
        out.sensor = in.active;
        if (!in.locked) {
            // The main camera shows nothing below 1x; the ultrawide all of it.
            if (in.zoom < 0.97f) out.sensor = kUltrawide;
            else if (in.zoom >= 0.995f) out.sensor = kMain;
        }
        const bool wanted = out.sensor != in.active;
        out.change = wanted && (in.standby == Standby::Ready || in.exact);
        if (out.change) usedNs = in.nowNs;

        const bool recent = hold < 0 || in.nowNs - usedNs < hold;
        // Not in the camera's first moments: they belong to the first pictures.
        const bool early = in.nowNs - openNs < kFirstNs;
        if (in.standby == Standby::Off)
            out.start = !in.locked && !out.change && usable() && in.nowNs >= retryNs &&
                        (wanted || (recent && !early));
        else if (in.standby == Standby::Ready)
            out.stop = !wanted && (in.locked || !recent);
        return out;
    }

    static constexpr int64_t kHoldNs = 20000000000LL, kFirstNs = 700000000LL;

  private:
    static constexpr int kMaxFailures = 3;
    int64_t hold, openNs = 0, usedNs = 0, retryNs = 0;
    float lastZoom = 1.0f;
    bool wasLocked = false;
    int failures;
};

// A tap on a zoom button asks for the new zoom in one step. The picture glides
// there instead, like a critically damped spring: about a quarter of a second,
// and without a jerk when the goal changes on the way. The small steps of a
// finger on the zoom bar go straight through. Pure logic, as above.
class ZoomGlide {
  public:
    // The zoom to show in the next frame. frameNs: time from frame to frame.
    // exact: a photo or a new recording, which gets just what it asks for.
    float step(int64_t nowNs, int64_t frameNs, float goal, bool exact) {
        const double to = std::log(static_cast<double>(goal));
        // After a pause (the camera opens, another mode) nobody saw the old zoom.
        const bool fresh = !lastNs || nowNs - lastNs > kPauseNs;
        lastNs = nowNs;
        if (fresh || exact || (!moving && std::fabs(to - at) < kJump)) {
            at = to;
            speed = 0.0;
            moving = false;
            return goal;
        }
        moving = true;
        const double dt = std::min<int64_t>(std::max<int64_t>(frameNs, 8000000), 50000000) / 1e9;
        const double away = at - to, push = speed + kPull * away, fade = std::exp(-kPull * dt);
        at = to + (away + push * dt) * fade;
        speed = (speed - kPull * push * dt) * fade;
        if (std::fabs(at - to) < 0.002 && std::fabs(speed) < 0.1) {
            at = to;
            speed = 0.0;
            moving = false;
            return goal;
        }
        return static_cast<float>(std::exp(at));
    }

  private:
    static constexpr double kJump = 0.08, kPull = 20.0;
    static constexpr int64_t kPauseNs = 500000000LL;
    double at = 0.0, speed = 0.0;  // of the logarithm
    int64_t lastNs = 0;
    bool moving = false;
};
}  // namespace camss
