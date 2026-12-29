// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "raw10.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace camss {
// Software AE using V4L2 exposure lines and sensor analogue gain codes.
class OmniExposure {
  public:
    struct Limits {
        int maxLines, minGain, maxGain, startLines, startGain, gainStep;
    };
    struct SensorTiming {
        int64_t lineNs;
        int32_t defaultVts, vtsMargin;
        int32_t minLines, maxLines;
        int32_t drvMinGain, drvMaxGain, gainStep;
        int32_t startLines, startGain;
    };
    static constexpr SensorTiming timingForSensor(int id) {
        switch (id) {
        case 0: return SensorTiming{13194, 2526, 6, 6, 2524, 0, 240, 8, 2524, 0};     // hi846 UW (3800/288M)
        case 1: return SensorTiming{8856, 3762, 10, 4, 3752, 0, 960, 1, 1000, 0};     // imx471 front 16MP (5120/578.133M)
        case 2: return SensorTiming{8125, 4102, 38, 4, 4064, 256, 3840, 1, 4064, 512}; // ov64b main (936/115.2M)
        case 4: return SensorTiming{6042, 2758, 38, 4, 2720, 256, 3840, 1, 2720, 512}; // ov64b 60 fps (696/115.2M)
        case 5: return SensorTiming{4375, 1904, 38, 4, 1866, 256, 3840, 1, 1866, 512}; // ov64b 120 fps (504/115.2M)
        case 3: return SensorTiming{27000, 1222, 22, 4, 1200, 16, 240, 1, 538, 16};   // ov02b10 macro
        default: return SensorTiming{9500, 3508, 38, 4, 1200, 16, 240, 1, 538, 16};
        }
    }
    static double gainXForSensor(int id, int code) {
        switch (id) {
        case 0: return 1.0 + code / 16.0;
        case 1: return 1024.0 / std::max(1, 1024 - code);
        case 4:
        case 5:
        case 2: return code / 256.0;
        case 3: return code / 16.0;
        default: return 1.0;
        }
    }
    static int32_t gainCodeToIso(int id, int code) {
        return std::max<int32_t>(100, static_cast<int32_t>(std::lround(100.0 * gainXForSensor(id, code))));
    }
    static int isoToGainCode(int id, int32_t iso) {
        const SensorTiming t = timingForSensor(id);
        const double g = std::max(1.0, static_cast<double>(iso) / 100.0);
        int code = t.drvMinGain;
        switch (id) {
        case 0: code = static_cast<int>(((g - 1.0) * 16.0) + 4.0) / 8 * 8; break;
        case 1: code = static_cast<int>(std::lround(1024.0 - 1024.0 / g)); break;
        case 4:
        case 5:
        case 2: code = static_cast<int>(std::lround(g * 256.0)); break;
        case 3: code = static_cast<int>(std::lround(g * 16.0)); break;
        default: break;
        }
        return std::clamp(code, t.drvMinGain, t.drvMaxGain);
    }
    static int exposureNsToLines(int id, int64_t ns) {
        const SensorTiming t = timingForSensor(id);
        if (t.lineNs <= 0) return t.startLines;
        const int64_t v = (ns + t.lineNs / 2) / t.lineNs;
        return static_cast<int>(std::clamp<int64_t>(v, t.minLines, t.maxLines));
    }
    static int64_t linesToExposureNs(int id, int lines) {
        const SensorTiming t = timingForSensor(id);
        return static_cast<int64_t>(std::max(lines, t.minLines)) * t.lineNs;
    }
    static int64_t frameDurationNs(int id, int lines) {
        const SensorTiming t = timingForSensor(id);
        const int64_t vts = std::max<int64_t>(t.defaultVts, static_cast<int64_t>(lines) + t.vtsMargin);
        return vts * t.lineNs;
    }
    enum class State { Disabled, Searching, Stable, Failed };
    enum class Control { Lines, Gain };

    static constexpr Limits limits(bool main) {
        return main ? Limits{4064, 256, 3840, 4064, 2048, 1}
                    : Limits{1200, 16, 240, 538, 16, 1};
    }
    static constexpr Limits limitsForSensor(int id) {
        switch (id) {
        case 0: return Limits{2524, 0, 128, 2524, 0, 8};   // hi846 ultrawide (cap 9x gain to reduce noise)
        case 1: return Limits{3752, 0, 640, 1000, 0, 1};   // imx471 front 16MP (exact V4L2 max=3752)
        case 2: return Limits{4064, 256, 1536, 4064, 512, 1}; // ov64b main (start at 2x gain, cap 6x)
        case 4: return Limits{2720, 256, 3072, 2720, 512, 1}; // ov64b 60 fps (half the time, so 12x gain)
        case 5: return Limits{1866, 256, 3840, 1866, 512, 1}; // ov64b 120 fps (a quarter of it, all of its gain)
        case 3: return Limits{1200, 16, 112, 538, 16, 1};  // ov02b10 macro (cap 7x gain to reduce noise)
        default: return Limits{0, 0, 0, 0, 0, 1};
        }
    }
    bool start(bool main, int exposure, int gain) {
        return startSensor(main ? 2 : 3, exposure, gain);
    }
    bool startSensor(int id, int exposure, int gain) {
        *this = {};
        bounds = limitsForSensor(id);
        if (bounds.maxLines <= 0) return false;
        if (exposure != bounds.startLines || gain != bounds.startGain) return false;
        lines = exposure;
        gainCode = gain;
        sensorId = id;
        liveLines = lines;
        liveGain = gainCode;
        current = State::Searching;
        return true;
    }
    State state() const { return current; }
    int exposureLines() const { return lines; }
    int analogGainCode() const { return gainCode; }
    // fresh: the stream starts with them, else they show some frames later.
    void setManual(int newLines, int newGain, bool fresh = false) {
        if (newLines != lines || newGain != gainCode) {
            lines = newLines;
            gainCode = newGain;
            pending = true;
            age = 0;
        }
        if (fresh) {
            pending = false;
            liveLines = lines;
            liveGain = gainCode;
            skip = 1;
        }
        stable = 0;
    }
    void setEvComp(int steps) {
        const int clamped = std::clamp(steps, -6, 6);
        if (clamped != evSteps) {
            evSteps = clamped;
            if (current == State::Stable) current = State::Searching;
            stable = 0;
        }
    }
    int evComp() const { return evSteps; }
    // Exposure the scene needs to reach the target, in units of the longest
    // exposure at 1x gain, from the last metered frame; -1 before one.
    // Above ~4 the scene is dark enough for auto flash.
    double need() const { return needValue; }
    // The same as exposure time at 1x gain in ns; -1 before a metered frame.
    double needNs() const {
        return needValue > 0.0 && sensorId >= 0
                       ? needValue * bounds.maxLines * timingForSensor(sensorId).lineNs
                       : -1.0;
    }
    // What another sensor metered, until this one has.
    void seedNeed(double ns) {
        if (ns > 0.0 && sensorId >= 0 && bounds.maxLines > 0)
            needValue = ns / (static_cast<double>(bounds.maxLines) * timingForSensor(sensorId).lineNs);
    }
    // Exposure at 1x gain of the frame metered last, in ns; -1 before one.
    double frameNs() const {
        return sensorId >= 0 && liveLines > 0
                       ? totalOf(liveLines, liveGain) * timingForSensor(sensorId).lineNs
                       : -1.0;
    }
    // Lines and gain code that reach the target when the scene needs sceneNs of
    // exposure at 1x gain: time first, gain only past the longest exposure. From
    // 10 ms on the time is a whole number of half-waves of the 50 Hz mains, or
    // lamps would draw bands into the picture.
    bool plan(double sceneNs, int ev, int& outLines, int& outGain) const {
        if (sensorId < 0 || bounds.maxLines <= 0 || !(sceneNs > 0.0)) return false;
        constexpr double kHalfWaveNs = 1e7;
        const double lineNs = timingForSensor(sensorId).lineNs;
        const double total = std::clamp(sceneNs * std::pow(2.0, std::clamp(ev, -6, 6) / 3.0) / lineNs,
                                        4.0, 1e6);
        double time = std::min<double>(std::round(total), bounds.maxLines);
        const double waves = std::floor(time * lineNs / kHalfWaveNs + 0.02);
        if (waves >= 1.0) time = std::min(std::round(waves * kHalfWaveNs / lineNs), time);
        const double most = gainX(bounds.maxGain);
        if (total / time > most) time = std::min<double>(std::round(total / most), bounds.maxLines);
        outLines = static_cast<int>(time);
        const double gain = std::clamp(total / time, 1.0, 64.0);
        outGain = std::clamp(isoToGainCode(sensorId, static_cast<int32_t>(std::lround(100.0 * gain))),
                             bounds.minGain, bounds.maxGain);
        return true;
    }

    template<typename Write>
    State update(const uint8_t* raw, size_t len, unsigned w, unsigned h,
                 unsigned stride, raw10_bayer pattern, Write write) {
        if (current == State::Disabled || current == State::Failed) return current;
        if (!raw || !w || !h || w > 8192 || h > 8192 || (w & 3) || (h & 1) ||
            stride < w/4*5 || stride > 16384 || len != size_t(stride)*h)
            return current = State::Failed;
        if (skip) {
            --skip;
            return current;
        }

        // Sparse center-weighted 10-bit green-site average (subtracts ~64 pedestal).
        uint64_t sum = 0;
        unsigned weight = 0, clipped = 0;
        const bool quad = raw10_is_quad(pattern);
        const raw10_bayer order = raw10_order(pattern);
        const bool greenOnDiagonal = order == RAW10_GBRG || order == RAW10_GRBG;
        // Green sites: (0,1)/(1,0) for RGGB/BGGR, (0,0)/(1,1) for GBRG/GRBG.
        const size_t ia = raw10_place(greenOnDiagonal ? 0 : 1, quad);
        const size_t ib = raw10_place(greenOnDiagonal ? 1 : 0, quad);
        const size_t down = raw10_place(1, quad) * stride;
        for (unsigned y = 0; y < h; y += 16) {
            for (unsigned x = 0; x < w; x += 16) {
                const auto *a = raw + size_t(y)*stride + (x/4)*5;
                const auto *b = a + down;
                unsigned g1 = (unsigned(a[ia]) << 2) | ((a[4] >> (2 * ia)) & 3);
                unsigned g2 = (unsigned(b[ib]) << 2) | ((b[4] >> (2 * ib)) & 3);
                unsigned factor = x >= w/4 && x < 3*w/4 && y >= h/4 && y < 3*h/4 ? 2 : 1;
                sum += factor * (g1 + g2);
                weight += 2 * factor;
                clipped += factor * ((g1 >= 1004) + (g2 >= 1004));
            }
        }
        const double signal = std::max(0.5, static_cast<double>(sum) / weight - 64.0);
        const double share = static_cast<double>(clipped) / weight;

        // New settings show in a frame two to four later. Which one it is, its
        // brightness tells; without a clear change, time does. A clipped picture
        // shows less than the whole change, but it does get darker.
        if (pending) {
            ++age;
            const double change = std::log(totalOf(lines, gainCode) / totalOf(liveLines, liveGain));
            const double seen = std::log(signal / lastSignal);
            const bool arrived =
                    std::fabs(change) <= 0.2 ? age >= kUsualLatency
                    : lastShare >= 0.04 && change < 0.0
                            ? seen < std::max(-0.15, 0.35 * change)
                            : std::fabs(seen - change) < 0.35 * std::fabs(change);
            if (!arrived && age < kLongestLatency) {
                lastSignal = signal;
                lastShare = share;
                return current = State::Searching;
            }
            pending = false;
            liveLines = lines;
            liveGain = gainCode;
        }
        lastSignal = signal;
        lastShare = share;

        // One step to the target: what the scene needs is known from the frame and
        // its exposure. Of a clipped frame only that it is a lot too bright.
        const double live = totalOf(liveLines, liveGain);
        const double evScale = std::pow(2.0, evSteps / 3.0);
        const double target = std::min(kTarget * evScale, 536.0);
        double ratio = target / signal;
        if (share > 0.04 && signal > 0.92 * target)
            ratio = std::min(ratio, share > 0.5 ? 0.125 : share > 0.25 ? 0.25 : share > 0.1 ? 0.5 : 0.71);
        ratio = std::clamp(ratio, 1.0 / 16, 16.0);
        needValue = live * ratio / evScale / std::max(1, bounds.maxLines);

        // A settled exposure stays until the scene has clearly changed: the
        // digital gain takes up the small differences.
        const bool good = current == State::Stable ? ratio > 0.72 && ratio < 1.45
                                                   : ratio > 0.87 && ratio < 1.15;
        int newLines = lines, newGain = gainCode;
        if (!good) plan(live * ratio * timingForSensor(sensorId).lineNs, 0, newLines, newGain);
        if (good || (newLines == lines && newGain == gainCode)) {
            stable = std::min(2u, stable + 1);  // also at a limit: no more can be done
            return current = stable >= 2 || current == State::Stable ? State::Stable : State::Searching;
        }
        if (newLines != lines && !write(Control::Lines, newLines)) return current = State::Failed;
        lines = newLines;
        if (newGain != gainCode && !write(Control::Gain, newGain)) return current = State::Failed;
        gainCode = newGain;
        pending = true;
        age = 0;
        stable = 0;
        return current = State::Searching;
    }

  private:
    // Analogue gain of a code, as a multiple of 1x.
    double gainX(int code) const { return gainXForSensor(sensorId, code); }
    // Exposure in lines at 1x gain.
    double totalOf(int l, int code) const { return std::max(1, l) * gainX(code); }
    // The wanted mean of the green pixels, in RAW codes above black.
    static constexpr double kTarget = 201.0;
    // Frames from writing the sensor's controls to a frame made with them.
    static constexpr unsigned kUsualLatency = 3, kLongestLatency = 5;
    // What the frame metered last was made with, and whether newer settings are on their way.
    int liveLines = 0, liveGain = 0;
    bool pending = false;
    unsigned age = 0;
    double lastSignal = 1.0, lastShare = 0.0;
    double needValue = -1.0;
    int evSteps = 0;
    Limits bounds{};
    int lines = 0, gainCode = 0, sensorId = -1;
    unsigned skip = 0, stable = 0;
    State current = State::Disabled;
};
}
