// SPDX-License-Identifier: Apache-2.0
#pragma once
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
        case 1: return SensorTiming{7843, 2124, 10, 4, 2114, 0, 960, 1, 1000, 0};     // imx471 front (2560/326.4M)
        case 2: return SensorTiming{9500, 4102, 38, 4, 4064, 256, 3840, 1, 4064, 512}; // ov64b main
        case 3: return SensorTiming{27000, 1222, 22, 4, 1200, 16, 240, 1, 538, 16};   // ov02b10 macro
        default: return SensorTiming{9500, 3508, 38, 4, 1200, 16, 240, 1, 538, 16};
        }
    }
    static double gainXForSensor(int id, int code) {
        switch (id) {
        case 0: return 1.0 + code / 16.0;
        case 1: return 1024.0 / std::max(1, 1024 - code);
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
        case 1: return Limits{2114, 0, 640, 1000, 0, 1};   // imx471 front (exact V4L2 max=2114)
        case 2: return Limits{4064, 256, 1536, 4064, 512, 1}; // ov64b main (start at 2x gain, cap 6x)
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
        current = State::Searching;
        return true;
    }
    State state() const { return current; }
    int exposureLines() const { return lines; }
    int analogGainCode() const { return gainCode; }
    void setManual(int newLines, int newGain) {
        lines = newLines;
        gainCode = newGain;
        stable = 0;
        skip = 2;
    }
    // Exposure the scene needs to reach the target, in units of the longest
    // exposure at 1x gain, from the last metered frame; -1 before one.
    // Above ~4 the scene is dark enough for auto flash.
    double need() const { return needValue; }

    template<typename Write>
    State update(const uint8_t* raw, size_t len, unsigned w, unsigned h,
                 unsigned stride, bool greenOnDiagonal, Write write) {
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
        for (unsigned y = 0; y < h; y += 16) {
            for (unsigned x = 0; x < w; x += 16) {
                const auto *a = raw + size_t(y)*stride + (x/4)*5;
                const auto *b = a + stride;
                // Green sites: (0,1)/(1,0) for RGGB/BGGR, (0,0)/(1,1) for GBRG/GRBG.
                unsigned g1 = greenOnDiagonal ? (unsigned(a[0]) << 2) | (a[4] & 3)
                                              : (unsigned(a[1]) << 2) | ((a[4] >> 2) & 3);
                unsigned g2 = greenOnDiagonal ? (unsigned(b[1]) << 2) | ((b[4] >> 2) & 3)
                                              : (unsigned(b[0]) << 2) | (b[4] & 3);
                unsigned factor = x >= w/4 && x < 3*w/4 && y >= h/4 && y < 3*h/4 ? 2 : 1;
                sum += factor * (g1 + g2);
                weight += 2 * factor;
                clipped += factor * ((g1 >= 1004) + (g2 >= 1004));
            }
        }
        unsigned mean = unsigned((sum + weight/2)/weight);
        {
            const unsigned signal = mean > 68 ? mean - 64 : 4;
            needValue = double(lines) * gainX(gainCode) * 201.0 / signal /
                        std::max(1, bounds.maxLines);
        }
        // Slightly tighter natural target band around 270 (10-bit raw incl. black pedestal).
        bool bright = mean > 340 || (mean > 250 && clipped*25 > weight);
        bool dim = mean < 200 && clipped*25 <= weight;
        int target = 265;
        int value = 0;
        Control ctrl = Control::Lines;

        if (bright && gainCode > bounds.minGain) {
            ctrl = Control::Gain;
            if (sensorId == 1) {
                // IMX471: gain = 1024 / (1024 - code)
                double curG = 1024.0 / (1024.0 - gainCode);
                double nextG = std::max(1.0, curG * target / std::max(1, int(mean)));
                value = int(1024.0 - 1024.0 / nextG + 0.5);
            } else if (sensorId == 0) {
                // HI846: gain = 1 + code/16, step 8
                double curG = 1.0 + gainCode / 16.0;
                double nextG = std::max(1.0, curG * target / std::max(1, int(mean)));
                value = int(((nextG - 1.0) * 16.0) + 4.0) / 8 * 8;
            } else {
                value = gainCode * target / std::max(1, int(mean));
            }
            value = std::clamp(value, bounds.minGain, bounds.maxGain);
            if (value == gainCode && gainCode > bounds.minGain)
                value = std::max(bounds.minGain, gainCode - bounds.gainStep);
        } else if (bright && lines > 4) {
            value = std::clamp(lines * target / std::max(1, int(mean)), 4, bounds.maxLines);
            if (value == lines && lines > 4) value = std::max(4, lines - 8);
        } else if (dim && lines < bounds.maxLines) {
            value = std::clamp(lines * target / std::max(100, int(mean)), 4, bounds.maxLines);
            if (value == lines && lines < bounds.maxLines) value = bounds.maxLines;
        } else if (dim && gainCode < bounds.maxGain) {
            ctrl = Control::Gain;
            if (sensorId == 1) {
                double curG = 1024.0 / (1024.0 - gainCode);
                double nextG = std::min(16.0, curG * target / std::max(100, int(mean)));
                value = int(1024.0 - 1024.0 / nextG + 0.5);
            } else if (sensorId == 0) {
                double curG = 1.0 + gainCode / 16.0;
                double nextG = std::min(16.0, curG * target / std::max(100, int(mean)));
                value = int(((nextG - 1.0) * 16.0) + 4.0) / 8 * 8;
            } else {
                value = gainCode * target / std::max(100, int(mean));
            }
            value = std::clamp(value, bounds.minGain, bounds.maxGain);
            if (value == gainCode && gainCode < bounds.maxGain)
                value = std::min(bounds.maxGain, gainCode + bounds.gainStep);
        } else {
            // At a limit (a dark scene at the longest exposure and highest
            // gain, or a bright one at the shortest and lowest) AE can do no
            // more: that is settled too, else a dark scene never converges.
            const bool off = bright || dim || mean < 190;
            const bool pinned = bright ? lines <= 4 && gainCode <= bounds.minGain
                                       : lines >= bounds.maxLines && gainCode >= bounds.maxGain;
            if (off && !pinned) stable = 0;
            else stable = std::min(2u, stable + 1);
            skip = 2;
            return current = stable >= 2 ? State::Stable : State::Searching;
        }
        if (!write(ctrl, value)) return current = State::Failed;
        if (ctrl == Control::Gain) gainCode = value;
        else lines = value;
        stable = 0;
        skip = 3;
        return current = State::Searching;
    }

  private:
    // Analogue gain of a code, as a multiple of 1x.
    double gainX(int code) const { return gainXForSensor(sensorId, code); }
    double needValue = -1.0;
    Limits bounds{};
    int lines = 0, gainCode = 0, sensorId = -1;
    unsigned skip = 0, stable = 0;
    State current = State::Disabled;
};
}
