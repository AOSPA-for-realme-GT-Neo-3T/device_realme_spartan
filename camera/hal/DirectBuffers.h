// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstddef>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "ExternalCameraUtils.h"

namespace android::hardware::camera::device::implementation {

// The buffers of one stream, the encoder's or the viewfinder's, that the hardware ISP writes its
// picture straight into.
//
// The camera service hands out buffers on request, not tied to a frame. While requests for the stream
// come some are held here: each buffer of the driver's queue takes one along ("given") and its frame comes back
// with the picture in it. The request for that frame then uses this one, and the one received for the
// request takes its place. When there are no more requests, or the camera service wants its buffers, all of
// them go back.
class DirectBuffers {
  public:
    using Buffers = std::vector<HalStreamBuffer>;
    // back: gives buffers back to the camera service unused.
    explicit DirectBuffers(std::function<void(const Buffers&)> back) : mBack(std::move(back)) {}

    // stream -1: none. Nothing may be held any more.
    void configure(int stream) {
        std::lock_guard<std::mutex> l(mLock);
        mStream = stream;
        mOpen = false;
        mWant = 0;
    }
    int stream() const {
        std::lock_guard<std::mutex> l(mLock);
        return mStream;
    }

    // Hold up to want buffers, 0: give back the ones at rest now, the others as they come.
    void hold(size_t want) {
        Buffers out;
        {
            std::lock_guard<std::mutex> l(mLock);
            mWant = mStream >= 0 ? want : 0;
            mOpen = mWant > 0;
            while (!mSpare.empty() && !mOpen) {
                out.push_back(mSpare.front());
                mSpare.pop_front();
            }
        }
        if (!out.empty()) mBack(out);
    }

    // How many to ask for beside the one for a request: a few at a time.
    int more() const {
        std::lock_guard<std::mutex> l(mLock);
        const size_t held = mSpare.size() + mGiven.size();
        return mOpen && held < mWant ? static_cast<int>(std::min<size_t>(2, mWant - held)) : 0;
    }

    void add(const HalStreamBuffer& b) {
        {
            std::lock_guard<std::mutex> l(mLock);
            if (mOpen && b.streamId == mStream) {
                mSpare.push_back(b);
                mSpare.back().held = mSpare.back().direct = false;
                return;
            }
        }
        mBack({b});
    }

    bool next(HalStreamBuffer* b) {
        std::lock_guard<std::mutex> l(mLock);
        if (!mOpen || mSpare.empty()) return false;
        *b = mSpare.front();
        mSpare.pop_front();
        return true;
    }

    // queue: which driver queue, index: its buffer.
    void given(const void* queue, unsigned index, const HalStreamBuffer& b) {
        std::lock_guard<std::mutex> l(mLock);
        mGiven[{queue, index}] = b;
    }
    // The buffer has come back from the driver: what it took along.
    bool take(const void* queue, unsigned index, HalStreamBuffer* b) {
        std::lock_guard<std::mutex> l(mLock);
        const auto it = mGiven.find({queue, index});
        if (it == mGiven.end()) return false;
        *b = it->second;
        mGiven.erase(it);
        return true;
    }
    bool anyGiven(const void* queue) const {
        std::lock_guard<std::mutex> l(mLock);
        for (const auto& g : mGiven)
            if (g.first.first == queue) return true;
        return false;
    }
    // That queue has stopped.
    void recall(const void* queue) {
        Buffers all;
        {
            std::lock_guard<std::mutex> l(mLock);
            for (auto it = mGiven.begin(); it != mGiven.end();) {
                if (it->first.first != queue) {
                    ++it;
                    continue;
                }
                all.push_back(it->second);
                it = mGiven.erase(it);
            }
        }
        for (const auto& b : all) add(b);
    }

  private:
    const std::function<void(const Buffers&)> mBack;
    mutable std::mutex mLock;
    int mStream = -1;
    bool mOpen = false;
    size_t mWant = 0;
    std::deque<HalStreamBuffer> mSpare;
    std::map<std::pair<const void*, unsigned>, HalStreamBuffer> mGiven;
};

}  // namespace android::hardware::camera::device::implementation
