#include <arm_neon.h>
#include <algorithm>
/*
 * Copyright (C) 2022 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define LOG_TAG "ExtCamDevSsn"
// #define LOG_NDEBUG 0
#include <log/log.h>

#include "ExternalCameraDeviceSession.h"
#include "ExternalCameraDevice.h"

#include <array>
#include <chrono>
#include <thread>
#include <utility>

#include <Exif.h>
#include <ExternalCameraOfflineSession.h>
#include <aidl/android/hardware/camera/device/CameraBlob.h>
#include <aidl/android/hardware/camera/device/CameraBlobId.h>
#include <aidl/android/hardware/camera/device/ErrorMsg.h>
#include <aidl/android/hardware/camera/device/ShutterMsg.h>
#include <aidl/android/hardware/camera/device/StreamBufferRet.h>
#include <aidl/android/hardware/camera/device/StreamBuffersVal.h>
#include <aidl/android/hardware/camera/device/StreamConfigurationMode.h>
#include <aidl/android/hardware/camera/device/StreamRotation.h>
#include <aidl/android/hardware/camera/device/StreamType.h>
#include <aidl/android/hardware/graphics/common/Dataspace.h>
#include <aidlcommonsupport/NativeHandle.h>
#include <android-base/properties.h>
#include <convert.h>
#include <fcntl.h>
#include "GpuIsp.h"
#include <linux/dma-buf.h>
#include <sys/mman.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sync/sync.h>
#include <utils/Trace.h>
#include <deque>

#define HAVE_JPEG  // required for libyuv.h to export MJPEG decode APIs
#include <libyuv.h>
#include <libyuv/convert.h>

namespace android {
namespace hardware {
namespace camera {
namespace device {
namespace implementation {

namespace {

// Size of request/result metadata fast message queue. Change to 0 to always use hwbinder buffer.
static constexpr size_t kMetadataMsgQueueSize = 1 << 18 /* 256kB */;

const int kBadFramesAfterStreamOn = 1;  // drop x frames after streamOn to get rid of some initial
                                        // bad frames. TODO: develop a better bad frame detection
                                        // method
constexpr int MAX_RETRY = 15;  // Allow retry some ioctl failures a few times to account for some
                               // webcam showing temporarily ioctl failures.
constexpr int IOCTL_RETRY_SLEEP_US = 33000;  // 33ms * MAX_RETRY = 0.5 seconds

// Constants for tryLock during dumpstate
static constexpr int kDumpLockRetries = 50;
static constexpr int kDumpLockSleep = 60000;

bool tryLock(Mutex& mutex) {
    bool locked = false;
    for (int i = 0; i < kDumpLockRetries; ++i) {
        if (mutex.tryLock() == NO_ERROR) {
            locked = true;
            break;
        }
        usleep(kDumpLockSleep);
    }
    return locked;
}

bool tryLock(std::mutex& mutex) {
    bool locked = false;
    for (int i = 0; i < kDumpLockRetries; ++i) {
        if (mutex.try_lock()) {
            locked = true;
            break;
        }
        usleep(kDumpLockSleep);
    }
    return locked;
}

}  // anonymous namespace

using ::aidl::android::hardware::camera::device::BufferRequestStatus;
using ::aidl::android::hardware::camera::device::CameraBlob;
using ::aidl::android::hardware::camera::device::CameraBlobId;
using ::aidl::android::hardware::camera::device::ErrorMsg;
using ::aidl::android::hardware::camera::device::ShutterMsg;
using ::aidl::android::hardware::camera::device::StreamBuffer;
using ::aidl::android::hardware::camera::device::StreamBufferRet;
using ::aidl::android::hardware::camera::device::StreamBuffersVal;
using ::aidl::android::hardware::camera::device::StreamConfigurationMode;
using ::aidl::android::hardware::camera::device::StreamRotation;
using ::aidl::android::hardware::camera::device::StreamType;
using ::aidl::android::hardware::graphics::common::Dataspace;
using ::android::hardware::camera::common::V1_0::helper::ExifUtils;

// Static instances
const int ExternalCameraDeviceSession::kMaxRawStream;
const int ExternalCameraDeviceSession::kMaxProcessedStream;
const int ExternalCameraDeviceSession::kMaxStallStream;
HandleImporter ExternalCameraDeviceSession::sHandleImporter;

ExternalCameraDeviceSession::ExternalCameraDeviceSession(
        const std::shared_ptr<ICameraDeviceCallback>& callback, const ExternalCameraConfig& cfg,
        const std::vector<SupportedV4L2Format>& sortedFormats, const CroppingType& croppingType,
        const common::V1_0::helper::CameraMetadata& chars, const std::string& cameraId,
        unique_fd v4l2Fd)
    : mCallback(callback),
      mCfg(cfg),
      mCameraCharacteristics(chars),
      mSupportedFormats(sortedFormats),
      mCroppingType(croppingType),
      mCameraId(cameraId),
      mActiveSensor(cfg.cameraIdOffset),
      mV4l2Fd(std::move(v4l2Fd)),
      mMaxThumbResolution(getMaxThumbResolution()),
      mMaxJpegResolution(getMaxJpegResolution()) {}

Size ExternalCameraDeviceSession::getMaxThumbResolution() const {
    return getMaxThumbnailResolution(mCameraCharacteristics);
}

Size ExternalCameraDeviceSession::getMaxJpegResolution() const {
    // JPEG also offers the full sensor mode, demosaiced at capture time.
    unsigned fw, fh;
    camss::fullJpegSize(camss::mode(mCfg.cameraIdOffset), &fw, &fh);
    Size ret{static_cast<int32_t>(fw), static_cast<int32_t>(fh)};
    for (auto& fmt : mSupportedFormats) {
        if (fmt.width * fmt.height > ret.width * ret.height) {
            ret = Size{fmt.width, fmt.height};
        }
    }
    return ret;
}

bool ExternalCameraDeviceSession::initialize() {
    if (mV4l2Fd.get() < 0) {
        ALOGE("%s: invalid v4l2 device fd %d!", __FUNCTION__, mV4l2Fd.get());
        return true;
    }

    if (!mRoute.start(mCfg.cameraIdOffset, mV4l2Fd.get())) {
        ALOGE("CAMSS route unavailable for %s", mCameraId.c_str());
        return true;
    }
    // The rear cameras share the flash LED; the front camera has none.
    mFlash = camss::FlashControl(mCfg.cameraIdOffset != 1 &&
                                 camss::FlashLed::instance().available());
    if (mFlash.hasFlash()) {
        camss::TorchHub::instance().sessionOpened();
        mFlashSession = true;
    }
    mExifMake = "realme";
    mExifModel = "RMX3371";
    if (mCfg.isLogicalRear) {
        // Seconds that the other rear sensor streams along after the camera opens and after the
        // last zoom step: -1 always, 0 only for a lens change, -2 never (each lens change then
        // stops one sensor and starts the other).
        const int seconds = ::android::base::GetIntProperty(
                "persist.vendor.camera.standby_s",
                static_cast<int>(camss::LensPolicy::kHoldNs / 1000000000LL), -2, 3600);
        mLensPolicy = camss::LensPolicy(seconds * 1000000000LL, seconds != -2);
    }

    initOutputThread();
    if (mOutputThread == nullptr) {
        ALOGE("%s: init OutputThread failed!", __FUNCTION__);
        return true;
    }
    mOutputThread->setExifMakeModel(mExifMake, mExifModel);

    status_t status = initDefaultRequests();
    if (status != OK) {
        ALOGE("%s: init default requests failed!", __FUNCTION__);
        return true;
    }

    mRequestMetadataQueue =
            std::make_unique<RequestMetadataQueue>(kMetadataMsgQueueSize, false /* non blocking */);
    if (!mRequestMetadataQueue->isValid()) {
        ALOGE("%s: invalid request fmq", __FUNCTION__);
        return true;
    }

    mResultMetadataQueue =
            std::make_shared<ResultMetadataQueue>(kMetadataMsgQueueSize, false /* non blocking */);
    if (!mResultMetadataQueue->isValid()) {
        ALOGE("%s: invalid result fmq", __FUNCTION__);
        return true;
    }

    mOutputThread->run();
    return false;
}

bool ExternalCameraDeviceSession::isInitFailed() {
    Mutex::Autolock _l(mLock);
    if (!mInitialized) {
        mInitFail = initialize();
        mInitialized = true;
    }
    return mInitFail;
}

void ExternalCameraDeviceSession::initOutputThread() {
    // Grab a shared_ptr to 'this' from ndk::SharedRefBase::ref()
    std::shared_ptr<ExternalCameraDeviceSession> thiz = ref<ExternalCameraDeviceSession>();

    mBufferRequestThread = std::make_shared<BufferRequestThread>(/*parent=*/thiz, mCallback);
    mBufferRequestThread->run();
    mOutputThread = std::make_shared<OutputThread>(/*parent=*/thiz, mCroppingType,
                                                   mCameraCharacteristics, mBufferRequestThread);
    mOutputThread->direct = mDirect;
}

void ExternalCameraDeviceSession::closeOutputThread() {
    if (mOutputThread != nullptr) {
        mOutputThread->flush();
        mOutputThread->requestExitAndWait();
        mOutputThread.reset();
    }
}

void ExternalCameraDeviceSession::closeBufferRequestThread() {
    if (mBufferRequestThread != nullptr) {
        mBufferRequestThread->requestExitAndWait();
        mBufferRequestThread.reset();
    }
}

Status ExternalCameraDeviceSession::initStatus() const {
    Mutex::Autolock _l(mLock);
    Status status = Status::OK;
    if (mInitFail || mClosed) {
        ALOGI("%s: session initFailed %d closed %d", __FUNCTION__, mInitFail, mClosed);
        status = Status::INTERNAL_ERROR;
    }
    return status;
}

ExternalCameraDeviceSession::~ExternalCameraDeviceSession() {
    if (!isClosed()) {
        ALOGE("ExternalCameraDeviceSession deleted before close!");
        closeImpl();
    }
}

ScopedAStatus ExternalCameraDeviceSession::constructDefaultRequestSettings(
        RequestTemplate in_type, CameraMetadata* _aidl_return) {
    CameraMetadata emptyMetadata;
    Status status = initStatus();
    if (status != Status::OK) {
        return fromStatus(status);
    }
    switch (in_type) {
        case RequestTemplate::PREVIEW:
        case RequestTemplate::STILL_CAPTURE:
        case RequestTemplate::VIDEO_RECORD:
        case RequestTemplate::VIDEO_SNAPSHOT:
        case RequestTemplate::MANUAL: {
            *_aidl_return = mDefaultRequests[in_type];
            break;
        }
        case RequestTemplate::ZERO_SHUTTER_LAG:
            // Don't support ZSL template
            status = Status::ILLEGAL_ARGUMENT;
            break;
        default:
            ALOGE("%s: unknown request template type %d", __FUNCTION__, static_cast<int>(in_type));
            status = Status::ILLEGAL_ARGUMENT;
            break;
    }
    return fromStatus(status);
}

namespace {
bool isFullRangeOutput(const HalStreamBuffer& buf);
bool encodes(const Stream& s) {
    return (static_cast<uint64_t>(s.usage) & static_cast<uint64_t>(BufferUsage::VIDEO_ENCODER)) != 0;
}
}

// The ISP makes BT.601 YCbCr of BT.709 primaries, which are nearly those of BT.601 with 625
// lines. A video encoder asks for BT.709, or in 4K BT.2020: tell it what it gets, so that it
// labels the file right and players show the colours of the viewfinder.
static Dataspace madeDataspace(const Stream& stream) {
    constexpr int32_t kStandard = 63 << 16, kTransfer = 31 << 22, kRange = 7 << 27;
    const int32_t asked = static_cast<int32_t>(stream.dataSpace);
    const int32_t standard = asked & kStandard, transfer = asked & kTransfer;
    if (stream.format != PixelFormat::IMPLEMENTATION_DEFINED ||
        (standard != static_cast<int32_t>(Dataspace::STANDARD_BT709) &&
         standard != static_cast<int32_t>(Dataspace::STANDARD_BT2020)) ||
        transfer != static_cast<int32_t>(Dataspace::TRANSFER_SMPTE_170M))
        return stream.dataSpace;
    return static_cast<Dataspace>(static_cast<int32_t>(Dataspace::STANDARD_BT601_625) | transfer |
                                  (asked & kRange));
}

ScopedAStatus ExternalCameraDeviceSession::configureStreams(
        const StreamConfiguration& in_requestedConfiguration,
        std::vector<HalStream>* _aidl_return) {
    uint32_t blobBufferSize = 0;
    _aidl_return->clear();
    Mutex::Autolock _il(mInterfaceLock);

    Status status =
            isStreamCombinationSupported(in_requestedConfiguration, mSupportedFormats, mCfg);
    if (status != Status::OK) {
        return fromStatus(status);
    }

    status = initStatus();
    if (status != Status::OK) {
        return fromStatus(status);
    }

    {
        std::lock_guard<std::mutex> lk(mInflightFramesLock);
        if (!mInflightFrames.empty()) {
            ALOGE("%s: trying to configureStreams while there are still %zu inflight frames!",
                  __FUNCTION__, mInflightFrames.size());
            return fromStatus(Status::INTERNAL_ERROR);
        }
    }

    Mutex::Autolock _l(mLock);
    emptyDirectLocked();
    mDirectOff = false;
    mDirectUv[0] = mDirectUv[1] = 0;
    {
        Mutex::Autolock _cl(mCbsLock);
        // Add new streams
        for (const auto& stream : in_requestedConfiguration.streams) {
            if (mStreamMap.count(stream.id) == 0) {
                mStreamMap[stream.id] = stream;
                // Known from here on: the plan for the hardware's pictures needs it.
                if (stream.format == PixelFormat::IMPLEMENTATION_DEFINED)
                    mStreamMap[stream.id].format = PixelFormat::YCBCR_420_888;
                mCirculatingBuffers.emplace(stream.id, CirculatingBuffers{});
            }
        }

        // Cleanup removed streams
        for (auto it = mStreamMap.begin(); it != mStreamMap.end();) {
            int id = it->first;
            bool found = false;
            for (const auto& stream : in_requestedConfiguration.streams) {
                if (id == stream.id) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                // Unmap all buffers of deleted stream
                cleanupBuffersLocked(id);
                it = mStreamMap.erase(it);
            } else {
                ++it;
            }
        }
    }

    // One fixed RAW10 input per sensor. Scale and crop per output in I420.
    // The logical rear camera may be on the ultrawide when it is reconfigured.
    const SupportedV4L2Format v4l2Fmt = sensorFormat(mActiveSensor);
    if (configureV4l2StreamLocked(v4l2Fmt) != 0) {
        ALOGE("V4L configuration failed!, format:%c%c%c%c, w %d, h %d", v4l2Fmt.fourcc & 0xFF,
              (v4l2Fmt.fourcc >> 8) & 0xFF, (v4l2Fmt.fourcc >> 16) & 0xFF,
              (v4l2Fmt.fourcc >> 24) & 0xFF, v4l2Fmt.width, v4l2Fmt.height);
        return fromStatus(Status::INTERNAL_ERROR);
    }

    Size v4lSize = {v4l2Fmt.width, v4l2Fmt.height};
    Size thumbSize{0, 0};
    camera_metadata_ro_entry entry =
            mCameraCharacteristics.find(ANDROID_JPEG_AVAILABLE_THUMBNAIL_SIZES);
    for (uint32_t i = 0; i < entry.count; i += 2) {
        Size sz{entry.data.i32[i], entry.data.i32[i + 1]};
        if (sz.width * sz.height > thumbSize.width * thumbSize.height) {
            thumbSize = sz;
        }
    }

    if (thumbSize.width * thumbSize.height == 0) {
        ALOGE("%s: non-zero thumbnail size not available", __FUNCTION__);
        return fromStatus(Status::INTERNAL_ERROR);
    }

    mBlobBufferSize = blobBufferSize;
    const auto& sensorMode = camss::mode(mActiveSensor);
    mOutputThread->fullSize = {static_cast<int32_t>(sensorMode.width),
                               static_cast<int32_t>(sensorMode.height)};
    mOutputThread->minPreview = mOutputThread->maxPreview = v4lSize;
    if (mCfg.isLogicalRear) {
        for (int sensor : {0, 2}) {
            const SupportedV4L2Format f = sensorFormat(sensor);
            Size& lo = mOutputThread->minPreview;
            Size& hi = mOutputThread->maxPreview;
            lo = {std::min(lo.width, f.width), std::min(lo.height, f.height)};
            hi = {std::max(hi.width, f.width), std::max(hi.height, f.height)};
        }
    }
    mOutputThread->useSensor(mActiveSensor);
    status = mOutputThread->allocateIntermediateBuffers(
            v4lSize, mMaxThumbResolution, in_requestedConfiguration.streams, blobBufferSize);
    if (status != Status::OK) {
        ALOGE("%s: allocating intermediate buffers failed!", __FUNCTION__);
        return fromStatus(status);
    }
    if (mStandbyState != StandbyState::Off) mOutputThread->prepareSensor(mStandby.sensor);

    // Which stream alone takes a picture of the hardware's: that can go straight into its buffers,
    // while the hardware has the stream's range.
    const camss::HwIsp::Plan plan = hwPlanLocked();
    for (int i = 0; i < 2; ++i) {
        const camss::HwIsp::Picture& p = plan.picture[i];
        int only = -1;
        for (const auto& [id, s] : mStreamMap) {
            if (s.format != PixelFormat::YCBCR_420_888 || s.width != p.width || s.height != p.height ||
                (i == 1 && encodes(s) && plan.picture[0] == p))
                continue;
            // Of two pictures of one size the first is the encoder's.
            if (i == 0 && !encodes(s) && plan.picture[1] == p) continue;
            HalStreamBuffer made;
            made.dataSpace = s.dataSpace;
            mDirectLimited[i] = !isFullRangeOutput(made);
            only = only == -1 ? id : -2;
        }
        mDirect[i].configure(std::max(only, -1));
    }

    std::vector<HalStream>& out = *_aidl_return;
    out.resize(in_requestedConfiguration.streams.size());
    for (size_t i = 0; i < in_requestedConfiguration.streams.size(); i++) {
        out[i].overrideDataSpace = madeDataspace(in_requestedConfiguration.streams[i]);
        out[i].id = in_requestedConfiguration.streams[i].id;
        // TODO: double check should we add those CAMERA flags
        mStreamMap[in_requestedConfiguration.streams[i].id].usage = out[i].producerUsage =
                static_cast<BufferUsage>(((int64_t)in_requestedConfiguration.streams[i].usage) |
                                         ((int64_t)BufferUsage::CPU_WRITE_OFTEN) |
                                         ((int64_t)BufferUsage::CAMERA_OUTPUT));
        out[i].consumerUsage = static_cast<BufferUsage>(0);
        out[i].maxBuffers = static_cast<int32_t>(mV4L2BufferCount);
        if (in_requestedConfiguration.streams[i].id == mDirect[0].stream() ||
            in_requestedConfiguration.streams[i].id == mDirect[1].stream())
            out[i].maxBuffers += static_cast<int32_t>(kDirectBuffers) + 4;

        switch (in_requestedConfiguration.streams[i].format) {
            case PixelFormat::BLOB:
            case PixelFormat::YCBCR_420_888:
            case PixelFormat::YV12:  // Used by SurfaceTexture
            case PixelFormat::Y16:
            case PixelFormat::RAW16:
                // No override
                out[i].overrideFormat = in_requestedConfiguration.streams[i].format;
                break;
            case PixelFormat::IMPLEMENTATION_DEFINED:
                // Implementation Defined
                // This should look at the Stream's dataspace flag to determine the format or leave
                // it as is if the rest of the system knows how to handle a private format. To keep
                // this HAL generic, this is being overridden to YUV420
                out[i].overrideFormat = PixelFormat::YCBCR_420_888;
                // Save overridden format in mStreamMap
                mStreamMap[in_requestedConfiguration.streams[i].id].format = out[i].overrideFormat;
                break;
            default:
                ALOGE("%s: unsupported format 0x%x", __FUNCTION__,
                      in_requestedConfiguration.streams[i].format);
                return fromStatus(Status::ILLEGAL_ARGUMENT);
        }
    }

    mFirstRequest = true;
    mLastStreamConfigCounter = in_requestedConfiguration.streamConfigCounter;
    return fromStatus(Status::OK);
}

ScopedAStatus ExternalCameraDeviceSession::flush() {
    ATRACE_CALL();
    Mutex::Autolock _il(mInterfaceLock);
    Status status = initStatus();
    if (status != Status::OK) {
        return fromStatus(status);
    }
    mOutputThread->flush();
    if (mFlash.hasFlash()) {
        Mutex::Autolock _l(mLock);
        mFlash.off(systemTime(SYSTEM_TIME_MONOTONIC));
        camss::FlashLed::instance().set(0);
    }
    return fromStatus(Status::OK);
}

ScopedAStatus ExternalCameraDeviceSession::getCaptureRequestMetadataQueue(
        MQDescriptor<int8_t, SynchronizedReadWrite>* _aidl_return) {
    Mutex::Autolock _il(mInterfaceLock);
    *_aidl_return = mRequestMetadataQueue->dupeDesc();
    return fromStatus(Status::OK);
}

ScopedAStatus ExternalCameraDeviceSession::getCaptureResultMetadataQueue(
        MQDescriptor<int8_t, SynchronizedReadWrite>* _aidl_return) {
    Mutex::Autolock _il(mInterfaceLock);
    *_aidl_return = mResultMetadataQueue->dupeDesc();
    return fromStatus(Status::OK);
}

ScopedAStatus ExternalCameraDeviceSession::isReconfigurationRequired(
        const CameraMetadata& in_oldSessionParams, const CameraMetadata& in_newSessionParams,
        bool* _aidl_return) {
    // reconfiguration required if there is any change in the session params
    *_aidl_return = in_oldSessionParams != in_newSessionParams;
    return fromStatus(Status::OK);
}

ScopedAStatus ExternalCameraDeviceSession::processCaptureRequest(
        const std::vector<CaptureRequest>& in_requests,
        const std::vector<BufferCache>& in_cachesToRemove, int32_t* _aidl_return) {
    Mutex::Autolock _il(mInterfaceLock);
    updateBufferCaches(in_cachesToRemove);

    int32_t& numRequestProcessed = *_aidl_return;
    numRequestProcessed = 0;
    Status s = Status::OK;
    for (size_t i = 0; i < in_requests.size(); i++, numRequestProcessed++) {
        s = processOneCaptureRequest(in_requests[i]);
        if (s != Status::OK) {
            break;
        }
    }

    return fromStatus(s);
}

// Autofocus.h mirrors the Android AF enums.
static_assert(static_cast<int>(camss::Autofocus::kModeAuto) == ANDROID_CONTROL_AF_MODE_AUTO &&
              static_cast<int>(camss::Autofocus::kModeVideo) ==
                      ANDROID_CONTROL_AF_MODE_CONTINUOUS_VIDEO &&
              static_cast<int>(camss::Autofocus::kModePicture) ==
                      ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE &&
              static_cast<int>(camss::Autofocus::kTriggerStart) == ANDROID_CONTROL_AF_TRIGGER_START &&
              static_cast<int>(camss::Autofocus::kTriggerCancel) ==
                      ANDROID_CONTROL_AF_TRIGGER_CANCEL &&
              static_cast<int>(camss::Autofocus::kPassiveScan) ==
                      ANDROID_CONTROL_AF_STATE_PASSIVE_SCAN &&
              static_cast<int>(camss::Autofocus::kPassiveFocused) ==
                      ANDROID_CONTROL_AF_STATE_PASSIVE_FOCUSED &&
              static_cast<int>(camss::Autofocus::kActiveScan) == ANDROID_CONTROL_AF_STATE_ACTIVE_SCAN &&
              static_cast<int>(camss::Autofocus::kFocusedLocked) ==
                      ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED &&
              static_cast<int>(camss::Autofocus::kNotFocusedLocked) ==
                      ANDROID_CONTROL_AF_STATE_NOT_FOCUSED_LOCKED &&
              static_cast<int>(camss::Autofocus::kPassiveUnfocused) ==
                      ANDROID_CONTROL_AF_STATE_PASSIVE_UNFOCUSED &&
              ANDROID_LENS_STATE_MOVING == 1,
              "Autofocus enums must match Android's");
// Flash.h mirrors the Android AE and flash enums.
using FlashEnums = camss::FlashControl;
static_assert(FlashEnums::kAeOff == ANDROID_CONTROL_AE_MODE_OFF &&
              FlashEnums::kAeOn == ANDROID_CONTROL_AE_MODE_ON &&
              FlashEnums::kAeAutoFlash == ANDROID_CONTROL_AE_MODE_ON_AUTO_FLASH &&
              FlashEnums::kAeAlwaysFlash == ANDROID_CONTROL_AE_MODE_ON_ALWAYS_FLASH &&
              FlashEnums::kFlashOff == ANDROID_FLASH_MODE_OFF &&
              FlashEnums::kFlashSingle == ANDROID_FLASH_MODE_SINGLE &&
              FlashEnums::kFlashTorch == ANDROID_FLASH_MODE_TORCH &&
              FlashEnums::kPrecaptureIdle == ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER_IDLE &&
              FlashEnums::kPrecaptureStart == ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER_START &&
              FlashEnums::kPrecaptureCancel == ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER_CANCEL &&
              FlashEnums::kIntentPreview == ANDROID_CONTROL_CAPTURE_INTENT_PREVIEW &&
              FlashEnums::kIntentStill == ANDROID_CONTROL_CAPTURE_INTENT_STILL_CAPTURE &&
              FlashEnums::kAeInactive == ANDROID_CONTROL_AE_STATE_INACTIVE &&
              FlashEnums::kAeSearching == ANDROID_CONTROL_AE_STATE_SEARCHING &&
              FlashEnums::kAeConverged == ANDROID_CONTROL_AE_STATE_CONVERGED &&
              FlashEnums::kAeFlashRequired == ANDROID_CONTROL_AE_STATE_FLASH_REQUIRED &&
              FlashEnums::kAePrecapture == ANDROID_CONTROL_AE_STATE_PRECAPTURE &&
              FlashEnums::kFlashUnavailable == ANDROID_FLASH_STATE_UNAVAILABLE &&
              FlashEnums::kFlashReady == ANDROID_FLASH_STATE_READY &&
              FlashEnums::kFlashFired == ANDROID_FLASH_STATE_FIRED &&
              FlashEnums::kFlashPartial == ANDROID_FLASH_STATE_PARTIAL,
              "Flash enums must match Android's");

// The AE and flash controls in a request's settings.
static camss::FlashControl::Request flashRequest(const common::V1_0::helper::CameraMetadata& s) {
    camss::FlashControl::Request r;
    camera_metadata_ro_entry e = s.find(ANDROID_CONTROL_AE_MODE);
    if (e.count == 1) r.aeMode = e.data.u8[0];
    e = s.find(ANDROID_CONTROL_MODE);
    if (e.count == 1 && e.data.u8[0] == ANDROID_CONTROL_MODE_OFF) r.aeMode = ANDROID_CONTROL_AE_MODE_OFF;
    e = s.find(ANDROID_FLASH_MODE);
    if (e.count == 1) r.flashMode = e.data.u8[0];
    e = s.find(ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER);
    if (e.count == 1) r.precapture = e.data.u8[0];
    e = s.find(ANDROID_CONTROL_CAPTURE_INTENT);
    if (e.count == 1) r.intent = e.data.u8[0];
    return r;
}

// The AF controls in a request's settings.
static camss::AfControl afControl(const common::V1_0::helper::CameraMetadata& s) {
    camss::AfControl c;
    camera_metadata_ro_entry e = s.find(ANDROID_CONTROL_AF_MODE);
    c.mode = e.count == 1 ? e.data.u8[0] : static_cast<uint8_t>(ANDROID_CONTROL_AF_MODE_OFF);
    e = s.find(ANDROID_CONTROL_MODE);
    if (e.count == 1 && e.data.u8[0] == ANDROID_CONTROL_MODE_OFF) c.mode = ANDROID_CONTROL_AF_MODE_OFF;
    e = s.find(ANDROID_CONTROL_AF_TRIGGER);
    c.trigger = e.count == 1 ? e.data.u8[0] : static_cast<uint8_t>(ANDROID_CONTROL_AF_TRIGGER_IDLE);
    e = s.find(ANDROID_CONTROL_AF_REGIONS);
    if (e.count >= 5 && e.data.i32[4] > 0) {
        c.region = true;
        c.x0 = e.data.i32[0];
        c.y0 = e.data.i32[1];
        c.x1 = e.data.i32[2];
        c.y1 = e.data.i32[3];
        std::copy_n(e.data.i32, 4, c.request);
    }
    return c;
}

// At 60 and 120 frames a second there is only time for the sensor's middle 3840 x 2160 or
// 1920 x 1080 pixels when the recording is as large as that.
static Size middleOf(int sensor) {
    if (sensor == camss::kFastMain) return {3840, 2160};
    if (sensor == camss::kHighMain) return {1920, 1080};
    return {static_cast<int32_t>(camss::mode(sensor).width),
            static_cast<int32_t>(camss::mode(sensor).height)};
}

// With CONTROL_ZOOM_RATIO the active array covers the zoomed field of view:
// maps an AF region from it to the whole frame AF measures.
// The main camera's modes for more than 30 frames a second show its middle, maybe with fewer
// pixels.
static void regionToFullFrame(camss::AfControl& c, int sensor, float zoom) {
    if (!c.region) return;
    const camss::Mode& m = camss::mode(sensor);
    const camss::Mode& all = camss::mode(camss::isMain(sensor) ? camss::kMain : sensor);
    const float scale = sensor == camss::kHighMain ? 2.0f : 1.0f;
    const auto map = [&](int v, unsigned size, unsigned whole) {
        const float from = whole / 2.0f + (v - whole / 2.0f) / std::max(zoom, 1.0f);
        return static_cast<int>(std::lround(size / 2.0f + (from - whole / 2.0f) / scale));
    };
    c.x0 = map(c.x0, m.width, all.width);
    c.x1 = map(c.x1, m.width, all.width);
    c.y0 = map(c.y0, m.height, all.height);
    c.y1 = map(c.y1, m.height, all.height);
}

static camss::SensorControl sensorControl(const common::V1_0::helper::CameraMetadata& s) {
    camss::SensorControl sc;
    uint8_t controlMode = ANDROID_CONTROL_MODE_AUTO;
    uint8_t aeMode = ANDROID_CONTROL_AE_MODE_ON;
    uint8_t afMode = ANDROID_CONTROL_AF_MODE_OFF;
    camera_metadata_ro_entry e = s.find(ANDROID_CONTROL_MODE);
    if (e.count == 1) controlMode = e.data.u8[0];
    e = s.find(ANDROID_CONTROL_AE_MODE);
    if (e.count == 1) aeMode = e.data.u8[0];
    e = s.find(ANDROID_CONTROL_AE_LOCK);
    if (e.count == 1 && e.data.u8[0] == ANDROID_CONTROL_AE_LOCK_ON) sc.aeLocked = true;
    e = s.find(ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION);
    if (e.count == 1) sc.evComp = std::clamp<int>(e.data.i32[0], -6, 6);
    sc.manualExposure = (controlMode == ANDROID_CONTROL_MODE_OFF ||
                         aeMode == ANDROID_CONTROL_AE_MODE_OFF);
    if (sc.manualExposure) {
        e = s.find(ANDROID_SENSOR_EXPOSURE_TIME);
        if (e.count == 1 && e.data.i64[0] > 0) sc.exposureNs = e.data.i64[0];
        e = s.find(ANDROID_SENSOR_SENSITIVITY);
        if (e.count == 1 && e.data.i32[0] > 0) sc.sensitivity = e.data.i32[0];
    }
    e = s.find(ANDROID_CONTROL_AF_MODE);
    if (e.count == 1) afMode = e.data.u8[0];
    if (controlMode == ANDROID_CONTROL_MODE_OFF) afMode = ANDROID_CONTROL_AF_MODE_OFF;
    if (afMode == ANDROID_CONTROL_AF_MODE_OFF) {
        e = s.find(ANDROID_LENS_FOCUS_DISTANCE);
        if (e.count == 1 && std::isfinite(e.data.f[0]) && e.data.f[0] >= 0.0f) {
            sc.manualFocus = true;
            sc.focusDiopters = e.data.f[0];
        }
    }
    return sc;
}

// White balance: the PRO mode's colour temperature, else the AWB mode's light
// source, else the estimate, which AWB_LOCK holds.
// sceneNs: the exposure the scene needs at 1x gain, on the main camera's scale.
// madeNs: the frame's own exposure at 1x gain.
static camss::WhiteControl whiteControl(const common::V1_0::helper::CameraMetadata& s,
                                        double sceneNs = -1.0, double madeNs = -1.0) {
    camss::WhiteControl wc;
    const camss::SensorControl sc = sensorControl(s);
    wc.manual = sc.manualExposure;
    wc.hold = sc.aeLocked;
    wc.madeNs = madeNs;
    // Below 1 ms it is outdoors by day (about EV 12), above 4 ms indoors.
    if (sceneNs > 0.0)
        wc.outdoor = std::clamp(1.0f - static_cast<float>(std::log2(sceneNs / 1e6)) / 2.0f, 0.0f, 1.0f);
    camera_metadata_ro_entry e = s.find(ANDROID_CONTROL_AE_MODE);
    if (e.count != 1 || e.data.u8[0] != ANDROID_CONTROL_AE_MODE_OFF) {
        e = s.find(ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION);
        if (e.count == 1) wc.evComp = std::clamp<int>(e.data.i32[0], -6, 6);
    }
    e = s.find(ANDROID_CONTROL_AWB_LOCK);
    wc.lock = e.count == 1 && e.data.u8[0] == ANDROID_CONTROL_AWB_LOCK_ON;
    e = s.find(ExternalCameraDevice::kTagManualWbMode);
    if (e.count >= 1 && e.data.i32[0] == 1) {
        e = s.find(ExternalCameraDevice::kTagManualWbKelvin);
        if (e.count >= 1 && e.data.i32[0] > 0) {
            wc.kelvin = std::clamp<int>(e.data.i32[0], RAW10_MIN_KELVIN, RAW10_MAX_KELVIN);
            return wc;
        }
    }
    e = s.find(ANDROID_CONTROL_AWB_MODE);
    switch (e.count == 1 ? e.data.u8[0] : ANDROID_CONTROL_AWB_MODE_AUTO) {
    case ANDROID_CONTROL_AWB_MODE_OFF:
        e = s.find(ExternalCameraDevice::kTagAwbCct);
        if (e.count >= 1 && e.data.i32[0] > 0)
            wc.kelvin = std::clamp<int>(e.data.i32[0], RAW10_MIN_KELVIN, RAW10_MAX_KELVIN);
        else
            wc.lock = true;
        break;
    case ANDROID_CONTROL_AWB_MODE_INCANDESCENT: wc.kelvin = 2850; break;
    case ANDROID_CONTROL_AWB_MODE_FLUORESCENT: wc.fluorescent = true; break;
    case ANDROID_CONTROL_AWB_MODE_DAYLIGHT: wc.kelvin = 5500; break;
    case ANDROID_CONTROL_AWB_MODE_CLOUDY_DAYLIGHT: wc.kelvin = 6500; break;
    case ANDROID_CONTROL_AWB_MODE_SHADE: wc.kelvin = 7500; break;
    default: break;
    }
    return wc;
}

// The part of a rear sensor's picture that shows the middle half of the main camera's.
static double comparedPart(int sensor) {
    return sensor == 0 ? 0.5 * camss::kMainInUltrawide : 0.5;
}

Status ExternalCameraDeviceSession::processOneCaptureRequest(const CaptureRequest& request) {
    ATRACE_CALL();
    Status status = initStatus();
    if (status != Status::OK) {
        return status;
    }

    if (request.inputBuffer.streamId != -1) {
        ALOGE("%s: external camera does not support reprocessing!", __FUNCTION__);
        return Status::ILLEGAL_ARGUMENT;
    }

    Mutex::Autolock _l(mLock);
    if (!mV4l2Streaming) {
        ALOGE("%s: cannot process request in streamOff state!", __FUNCTION__);
        return Status::INTERNAL_ERROR;
    }

    if (request.outputBuffers.empty()) {
        ALOGE("%s: No output buffers provided.", __FUNCTION__);
        return Status::ILLEGAL_ARGUMENT;
    }

    for (auto& outputBuf : request.outputBuffers) {
        if (outputBuf.streamId == -1 || mStreamMap.find(outputBuf.streamId) == mStreamMap.end()) {
            ALOGE("%s: Invalid streamId in CaptureRequest.outputBuffers: %d", __FUNCTION__,
                  outputBuf.streamId);
            return Status::ILLEGAL_ARGUMENT;
        }
    }

    const camera_metadata_t* rawSettings = nullptr;
    bool converted;
    CameraMetadata settingsFmq;  // settings from FMQ

    if (request.fmqSettingsSize > 0) {
        // non-blocking read; client must write metadata before calling
        // processOneCaptureRequest
        settingsFmq.metadata.resize(request.fmqSettingsSize);
        bool read = mRequestMetadataQueue->read(
                reinterpret_cast<int8_t*>(settingsFmq.metadata.data()), request.fmqSettingsSize);
        if (read) {
            converted = convertFromAidl(settingsFmq, &rawSettings);
        } else {
            ALOGE("%s: capture request settings metadata couldn't be read from fmq!", __FUNCTION__);
            converted = false;
        }
    } else {
        converted = convertFromAidl(request.settings, &rawSettings);
    }

    if (converted && rawSettings != nullptr) {
        mLatestReqSetting = rawSettings;
    }

    if (!converted) {
        ALOGE("%s: capture request settings metadata is corrupt!", __FUNCTION__);
        return Status::ILLEGAL_ARGUMENT;
    }

    if (mFirstRequest && rawSettings == nullptr) {
        ALOGE("%s: capture request settings must not be null for first request!", __FUNCTION__);
        return Status::ILLEGAL_ARGUMENT;
    }

    size_t numOutputBufs = request.outputBuffers.size();

    if (numOutputBufs == 0) {
        ALOGE("%s: capture request must have at least one output buffer!", __FUNCTION__);
        return Status::ILLEGAL_ARGUMENT;
    }

    const camera_metadata_entry fpsRange =
            mLatestReqSetting.find(ANDROID_CONTROL_AE_TARGET_FPS_RANGE);
    // The camera app's time-lapse asks for [0, 0], which means nothing to a sensor.
    int32_t wantFps = fpsRange.count == 2 && fpsRange.data.i32[1] > 0 ? fpsRange.data.i32[1] : 0;
    // The binned mode for 120 frames a second has too few pixels for more than 1080p.
    if (wantFps > 60 && std::any_of(mStreamMap.begin(), mStreamMap.end(), [](const auto& s) {
            return s.second.format != PixelFormat::BLOB && s.second.width > 1920;
        })) {
        wantFps = 60;
    }
    // Above 30 frames a second only the main sensor's fast modes will do.
    const int mainMode = static_cast<int>(mCfg.cameraIdOffset) == camss::kMain
                                 ? camss::mainModeFor(wantFps)
                                 : camss::kMain;
    const bool fast = mainMode != camss::kMain;
    const bool wasFast = mActiveSensor != camss::kMain && camss::isMain(mActiveSensor);
    if ((fast || wasFast) && mActiveSensor != mainMode &&
        systemTime(SYSTEM_TIME_MONOTONIC) >= mNextSwitchNs && !switchLogicalSensorLocked(mainMode)) {
        mNextSwitchNs = systemTime(SYSTEM_TIME_MONOTONIC) + 1000000000LL;
        ALOGW("%s: no %.0f fps, staying on sensor %d", __FUNCTION__, camss::sensorFps(mainMode),
              mActiveSensor);
        if (!mV4l2Streaming) return Status::INTERNAL_ERROR;
    }
    if (wantFps > 0) {
        double requestFpsMax = wantFps;
        double closestFps = 0.0;
        double fpsError = 1000.0;
        bool fpsSupported = false;
        for (const auto& fr : mV4l2StreamingFmt.frameRates) {
            double f = fr.getFramesPerSecond();
            if (std::fabs(requestFpsMax - f) < 1.0) {
                fpsSupported = true;
                break;
            }
            if (std::fabs(requestFpsMax - f) < fpsError) {
                fpsError = std::fabs(requestFpsMax - f);
                closestFps = f;
            }
        }
        if (!fpsSupported) {
            /* This can happen in a few scenarios:
             * 1. The application is sending an FPS range not supported by the configured outputs.
             * 2. The application is sending a valid FPS range for all configured outputs, but
             *    the selected V4L2 size can only run at slower speed. This should be very rare
             *    though: for this to happen a sensor needs to support at least 3 different aspect
             *    ratio outputs, and when (at least) two outputs are both not the main aspect ratio
             *    of the webcam, a third size that's larger might be picked and runs into this
             *    issue.
             */
            ALOGW("%s: cannot reach fps %d! Will do %f instead", __FUNCTION__, wantFps,
                  closestFps);
            requestFpsMax = closestFps;
        }

        if (requestFpsMax != mV4l2StreamingFps) {
            {
                std::unique_lock<std::mutex> lk(mV4l2BufferLock);
                while (mNumDequeuedV4l2Buffers != 0) {
                    // Wait until pipeline is idle before reconfigure stream
                    int waitRet = waitForV4L2BufferReturnLocked(lk);
                    if (waitRet != 0) {
                        ALOGE("%s: wait for pipeline idle failed!", __FUNCTION__);
                        return Status::INTERNAL_ERROR;
                    }
                }
            }
            const SupportedV4L2Format fmt = mV4l2StreamingFmt;
            if (configureV4l2StreamLocked(fmt, requestFpsMax) != 0) return Status::INTERNAL_ERROR;
        }
    }

    float reqZoom = 1.0f;
    bool reqFromZoomRatio = false;
    {
        camera_metadata_ro_entry maxZoomEntry =
                mCameraCharacteristics.find(ANDROID_SCALER_AVAILABLE_MAX_DIGITAL_ZOOM);
        reqZoom = requestZoom(mLatestReqSetting,
                              mCameraCharacteristics.find(ANDROID_SENSOR_INFO_ACTIVE_ARRAY_SIZE),
                              maxZoomEntry.count ? maxZoomEntry.data.f[0] : 1.0f,
                              &reqFromZoomRatio, mCfg.minZoom);
    }
    bool toEncoder = false;
    for (const auto& buffer : request.outputBuffers) {
        const auto stream = mStreamMap.find(buffer.streamId);
        toEncoder |= stream != mStreamMap.end() &&
                     (static_cast<uint64_t>(stream->second.usage) &
                      static_cast<uint64_t>(BufferUsage::VIDEO_ENCODER)) != 0;
    }
    // A sensor switch stops the frames for a moment, which a recording keeps as a frozen
    // picture. The first recorded frame may still switch, later ones only zoom digitally. A
    // few requests without the encoder's buffer (a photo) don't end the recording.
    const bool lensLocked = mRecordingFrames > 0 && !mFirstRequest;
    mRecordingFrames = toEncoder ? kRecordingHoldFrames : std::max(0, mRecordingFrames - 1);
    const bool photo = std::any_of(
            request.outputBuffers.begin(), request.outputBuffers.end(), [&](const auto& buffer) {
                const auto stream = mStreamMap.find(buffer.streamId);
                return stream != mStreamMap.end() && stream->second.format == PixelFormat::BLOB;
            });
    // Through the change of the lens too: the main camera's picture shrinks to 1x, the ultrawide
    // goes on from there.
    reqZoom = mZoomGlide.step(systemTime(SYSTEM_TIME_MONOTONIC), mGlideStepNs, reqZoom,
                              photo || (toEncoder && !lensLocked));
    if (mCfg.isLogicalRear) {
        // A photo and the start of a recording always get their own lens. At 60 frames a
        // second there is only the main one.
        if (!chooseLensLocked(reqZoom, photo || toEncoder, lensLocked || fast))
            return Status::INTERNAL_ERROR;
        // What this lens can show: hi846 0.6x to 2.4x, ov64b from 1x.
        reqZoom = mActiveSensor == 0
                          ? std::clamp(reqZoom, camss::kUltrawideZoom, camss::kUltrawideMaxZoom)
                          : std::max(reqZoom, 1.0f);
    }

    nsecs_t shutterTs = 0;
    std::unique_ptr<V4L2Frame> frameIn = dequeueV4l2FrameLocked(&shutterTs);
    if (frameIn == nullptr) {
        ALOGE("%s: V4L2 deque frame failed!", __FUNCTION__);
        return Status::INTERNAL_ERROR;
    }
    if (shutterTs > mGlideFrameNs && shutterTs - mGlideFrameNs < 100000000LL)
        mGlideStepNs = shutterTs - mGlideFrameNs;
    mGlideFrameNs = shutterTs;

    double standbyLevel = -1.0;
    std::shared_ptr<HalRequest> halReq = std::make_shared<HalRequest>();
    halReq->frameNumber = request.frameNumber;
    halReq->setting = mLatestReqSetting;
    halReq->frameIn = std::move(frameIn);
    halReq->shutterTs = shutterTs;
    {
        // 3A runs here, on the frame just dequeued: the output thread may still
        // be converting older frames, and AF must judge a frame taken after its
        // last lens move.
        auto pattern = mLatestReqSetting.find(ANDROID_SENSOR_TEST_PATTERN_MODE);
        const bool muted = pattern.count == 1 &&
                           pattern.data.i32[0] != ANDROID_SENSOR_TEST_PATTERN_MODE_OFF;
        uint8_t* raw = nullptr;
        size_t rawSize = 0;
        if (muted || halReq->frameIn->getData(&raw, &rawSize) != 0) raw = nullptr;
        // From the viewfinder on, or the picture would jump when the recording starts.
        // The hardware has time for the whole width.
        halReq->middle = !mHw->pictures() &&
                         (mActiveSensor == camss::kHighMain ||
                          (mActiveSensor == camss::kFastMain &&
                          std::any_of(mStreamMap.begin(), mStreamMap.end(), [](const auto& s) {
                              return s.second.format != PixelFormat::BLOB && s.second.width > 1920;
                          })));
        const camss::SensorControl sc = sensorControl(mLatestReqSetting);
        camss::AfControl afc = afControl(mLatestReqSetting);
        if (camss::isMain(mActiveSensor) == camss::isMain(mCfg.cameraIdOffset)) {
            regionToFullFrame(afc, mActiveSensor,
                              (reqFromZoomRatio ? std::max(reqZoom, 1.0f) : 1.0f) *
                                      (halReq->middle ? static_cast<float>(camss::mode(mActiveSensor).width) /
                                                                middleOf(mActiveSensor).width
                                                      : 1.0f));
        }
        const camss::AfReport af = mRoute.process(afc, raw, rawSize, shutterTs, sc);
        // Now and then, with the exposure at rest, compare the two rear sensors.
        if (mStandbyState == StandbyState::Ready && ++mStandbyChecks % 15 == 0 && raw &&
            !sc.manualExposure && mRoute.meteringSettled() &&
            systemTime(SYSTEM_TIME_MONOTONIC) - mSwitchNs > 500000000LL)
            standbyLevel = camss::centreLevel(mActiveSensor, raw, rawSize, comparedPart(mActiveSensor));
        if (sc.manualExposure || systemTime(SYSTEM_TIME_MONOTONIC) - mSwitchNs > 2000000000LL)
            mSwitchSceneNs = -1.0;
        if (mSwitchSceneNs > 0.0 && raw && mRoute.meteringSettled()) {
            // Both rear sensors have now metered this scene: learn how much more
            // exposure the ultrawide needs, for the start value of the next switch. The views
            // differ, a lamp may be in one only: stay near what the optics say.
            const double here = mRoute.sceneExposureNs();
            if (here > 0.0)
                mUltrawidePerMain = std::clamp(mActiveSensor == 0 ? here / mSwitchSceneNs
                                                                  : mSwitchSceneNs / here,
                                               1.25, 5.0);
            mSwitchSceneNs = -1.0;
        }
        // Flash and AE state for this frame (the LED change applies to later frames).
        camss::FlashControl::Frame ff;
        ff.endNs = raw ? shutterTs : 0;
        ff.exposureNs = mRoute.exposureNs();
        ff.nowNs = systemTime(SYSTEM_TIME_MONOTONIC);
        ff.aeStable = mRoute.meteringSettled();
        ff.need = mRoute.exposureNeed();
        const camss::FlashControl::Request fr = flashRequest(mLatestReqSetting);
        const int ledBefore = mFlash.led();
        const camss::FlashControl::Decision fl = mFlash.step(fr, ff);
        if (fl.led != ledBefore && !camss::FlashLed::instance().set(fl.led))
            ALOGW("Flash LED write %d failed: %s", fl.led, strerror(errno));
        if (fl.event)
            ALOGI("Flash: %s (frame %d, AE mode %u, AE state %u, flash state %u, %u lit frames, "
                  "need %.2f, dark %d)", fl.event, request.frameNumber,
                  static_cast<unsigned>(fr.aeMode), static_cast<unsigned>(fl.aeState),
                  static_cast<unsigned>(fl.flashState), fl.litFrames, ff.need,
                  mFlash.dark() ? 1 : 0);
        halReq->ae.state = fl.aeState;
        halReq->ae.flashState = fl.flashState;
        halReq->ae.lock = sc.aeLocked ? ANDROID_CONTROL_AE_LOCK_ON : ANDROID_CONTROL_AE_LOCK_OFF;
        const camss::WhiteControl wc = whiteControl(mLatestReqSetting);
        halReq->ae.awbLock = wc.lock ? ANDROID_CONTROL_AWB_LOCK_ON : ANDROID_CONTROL_AWB_LOCK_OFF;
        halReq->ae.awbState = !wc.automatic() ? ANDROID_CONTROL_AWB_STATE_INACTIVE
                              : wc.lock       ? ANDROID_CONTROL_AWB_STATE_LOCKED
                                              : ANDROID_CONTROL_AWB_STATE_CONVERGED;
        halReq->ae.exposureNs = mRoute.appliedExposureNs();
        halReq->ae.sensitivity = mRoute.appliedSensitivity();
        halReq->ae.frameDurationNs = mRoute.appliedFrameDurationNs();
        halReq->ae.rollingShutterSkewNs = mRoute.rollingShutterSkewNs();
        halReq->ae.blackLevel = camss::mode(mActiveSensor).black;
        halReq->ae.zoomRatio = reqZoom;
        if (mHw->pictures()) {
            halReq->hw = mHw;
            halReq->hwFits = mHw->setZoom(std::max(reqZoom, 1.0f), 0.0f, 0.0f);
            mHw->setRange(toEncoder);
            mHw->count();
            halReq->hwReady = mHw->ready() && mHw->fits(mRoute.frameExposureNs());
            halReq->hwLimited = mHw->limited();
        }
        // On the main camera's scale: the ultrawide needs more light.
        halReq->ae.madeNs = mRoute.frameExposureNs();
        halReq->ae.sceneNs = mRoute.sceneExposureNs() / (mActiveSensor == 0 ? mUltrawidePerMain : 1.0);
        halReq->ae.lightNs = halReq->ae.madeNs / (mActiveSensor == 0 ? mUltrawidePerMain : 1.0);
        halReq->ae.fromZoomRatio = reqFromZoomRatio;
        if (mCfg.isLogicalRear) {
            halReq->ae.activePhysicalId = (mActiveSensor == 0) ? "2" :
                                          (mActiveSensor == 3) ? "3" : "0";
        }
        halReq->isLogicalRear = mCfg.isLogicalRear;
        halReq->activeSensor = mActiveSensor;
        halReq->af.state = af.state;
        halReq->af.lensState = af.lensState;
        halReq->af.focusDistance = af.diopters;
    }
    halReq->buffers.resize(numOutputBufs);
    for (size_t i = 0; i < numOutputBufs; i++) {
        HalStreamBuffer& halBuf = halReq->buffers[i];
        int streamId = halBuf.streamId = request.outputBuffers[i].streamId;
        halBuf.bufferId = request.outputBuffers[i].bufferId;
        const Stream& stream = mStreamMap[streamId];
        halBuf.width = stream.width;
        halBuf.height = stream.height;
        halBuf.format = stream.format;
        halBuf.usage = stream.usage;
        halBuf.dataSpace = stream.dataSpace;
        halBuf.bufPtr = nullptr;  // threadloop will request buffer from cameraservice
        halBuf.acquireFence = 0;  // threadloop will request fence from cameraservice
        halBuf.fenceTimeout = false;
    }
    {
        // The hardware's pictures may be in the streams' buffers already.
        const auto index = static_cast<unsigned>(static_cast<V4L2Frame*>(halReq->frameIn.get())->mBufferIndex);
        const bool good = !mDirectOff && mHw->pictures() && mOutputThread->bright();
        for (int i = 0; i < 2; ++i) {
            DirectBuffers& d = mDirect[i];
            const int stream = d.stream();
            if (stream < 0) continue;
            const auto it = std::find_if(halReq->buffers.begin(), halReq->buffers.end(),
                                         [&](const auto& b) { return b.streamId == stream; });
            const bool wanted = it != halReq->buffers.end();
            const bool fits = good && mDirectLimited[i] == halReq->hwLimited;
            d.hold(wanted && fits ? std::min<size_t>(mV4L2BufferCount, kDirectBuffers) : 0);
            HalStreamBuffer b;
            if (!d.take(mHw.get(), index, &b)) continue;
            if (wanted) {
                *it = b;
                it->held = true;
                // Else it is filled like any other: the range has changed since.
                it->direct = mDirectLimited[i] == halReq->hwLimited;
            } else {
                d.add(b);
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(mInflightFramesLock);
        mInflightFrames.insert(halReq->frameNumber);
    }
    // Send request to OutputThread for the rest of processing
    mOutputThread->submitRequest(halReq);
    mFirstRequest = false;
    tendStandbyLocked(standbyLevel);
    return Status::OK;
}

ScopedAStatus ExternalCameraDeviceSession::signalStreamFlush(
        const std::vector<int32_t>& in_streamIds, int32_t in_streamConfigCounter) {
    {
        Mutex::Autolock _l(mLock);
        if (in_streamConfigCounter < mLastStreamConfigCounter) {
            // stale call. new streams have been configured since this call was issued.
            // Do nothing.
            return fromStatus(Status::OK);
        }
        // Between requests the only buffers held are these.
        for (const auto& d : mDirect) {
            if (std::find(in_streamIds.begin(), in_streamIds.end(), d.stream()) == in_streamIds.end())
                continue;
            emptyDirectLocked();
            break;
        }
    }

    return fromStatus(Status::OK);
}

ScopedAStatus ExternalCameraDeviceSession::switchToOffline(
        const std::vector<int32_t>& in_streamsToKeep,
        CameraOfflineSessionInfo* out_offlineSessionInfo,
        std::shared_ptr<ICameraOfflineSession>* _aidl_return) {
    std::vector<NotifyMsg> msgs;
    std::vector<CaptureResult> results;
    CameraOfflineSessionInfo info;
    std::shared_ptr<ICameraOfflineSession> session;
    Status st = switchToOffline(in_streamsToKeep, &msgs, &results, &info, &session);

    mCallback->notify(msgs);
    invokeProcessCaptureResultCallback(results, /* tryWriteFmq= */ true);
    freeReleaseFences(results);

    // setup return values
    *out_offlineSessionInfo = info;
    *_aidl_return = session;
    return fromStatus(st);
}

Status ExternalCameraDeviceSession::switchToOffline(
        const std::vector<int32_t>& offlineStreams, std::vector<NotifyMsg>* msgs,
        std::vector<CaptureResult>* results, CameraOfflineSessionInfo* info,
        std::shared_ptr<ICameraOfflineSession>* session) {
    ATRACE_CALL();
    if (offlineStreams.size() > 1) {
        ALOGE("%s: more than one offline stream is not supported", __FUNCTION__);
        return Status::ILLEGAL_ARGUMENT;
    }

    if (msgs == nullptr || results == nullptr || info == nullptr || session == nullptr) {
        ALOGE("%s, output arguments (%p, %p, %p, %p) must not be null", __FUNCTION__, msgs, results,
              info, session);
    }

    Mutex::Autolock _il(mInterfaceLock);
    Status status = initStatus();
    if (status != Status::OK) {
        return status;
    }

    Mutex::Autolock _l(mLock);
    for (auto streamId : offlineStreams) {
        if (!supportOfflineLocked(streamId)) {
            return Status::ILLEGAL_ARGUMENT;
        }
    }

    // pause output thread and get all remaining inflight requests
    auto remainingReqs = mOutputThread->switchToOffline();
    std::vector<std::shared_ptr<HalRequest>> halReqs;

    // Send out buffer/request error for remaining requests and filter requests
    // to be handled in offline mode
    for (auto& halReq : remainingReqs) {
        bool dropReq = canDropRequest(offlineStreams, halReq);
        if (dropReq) {
            // Request is dropped completely. Just send request error and
            // there is no need to send the request to offline session
            processCaptureRequestError(halReq, msgs, results);
            continue;
        }

        // All requests reach here must have at least one offline stream output
        NotifyMsg shutter;
        aidl::android::hardware::camera::device::ShutterMsg shutterMsg = {
                .frameNumber = static_cast<int32_t>(halReq->frameNumber),
                .timestamp = halReq->shutterTs};
        shutter.set<NotifyMsg::Tag::shutter>(shutterMsg);
        msgs->push_back(shutter);

        std::vector<HalStreamBuffer> offlineBuffers;
        for (const auto& buffer : halReq->buffers) {
            bool dropBuffer = true;
            for (auto offlineStreamId : offlineStreams) {
                if (buffer.streamId == offlineStreamId) {
                    dropBuffer = false;
                    break;
                }
            }
            if (dropBuffer) {
                aidl::android::hardware::camera::device::ErrorMsg errorMsg = {
                        .frameNumber = static_cast<int32_t>(halReq->frameNumber),
                        .errorStreamId = buffer.streamId,
                        .errorCode = ErrorCode::ERROR_BUFFER};

                NotifyMsg error;
                error.set<NotifyMsg::Tag::error>(errorMsg);
                msgs->push_back(error);

                results->push_back({
                        .frameNumber = static_cast<int32_t>(halReq->frameNumber),
                        .outputBuffers = {},
                        .inputBuffer = {.streamId = -1},
                        .partialResult = 0,  // buffer only result
                });

                CaptureResult& result = results->back();
                result.outputBuffers.resize(1);
                StreamBuffer& outputBuffer = result.outputBuffers[0];
                outputBuffer.streamId = buffer.streamId;
                outputBuffer.bufferId = buffer.bufferId;
                outputBuffer.status = BufferStatus::ERROR;
                if (buffer.acquireFence >= 0) {
                    native_handle_t* handle = native_handle_create(/*numFds*/ 1, /*numInts*/ 0);
                    handle->data[0] = buffer.acquireFence;
                    outputBuffer.releaseFence = android::dupToAidl(handle);
                    native_handle_delete(handle);
                }
            } else {
                offlineBuffers.push_back(buffer);
            }
        }
        halReq->buffers = offlineBuffers;
        halReqs.push_back(halReq);
    }

    // convert hal requests to offline request
    std::deque<std::shared_ptr<HalRequest>> offlineReqs(halReqs.size());
    size_t i = 0;
    for (auto& v4lReq : halReqs) {
        offlineReqs[i] = std::make_shared<HalRequest>();
        offlineReqs[i]->frameNumber = v4lReq->frameNumber;
        offlineReqs[i]->setting = v4lReq->setting;
        offlineReqs[i]->ae = v4lReq->ae;
        offlineReqs[i]->shutterTs = v4lReq->shutterTs;
        offlineReqs[i]->buffers = v4lReq->buffers;
        std::shared_ptr<V4L2Frame> v4l2Frame(static_cast<V4L2Frame*>(v4lReq->frameIn.get()));
        offlineReqs[i]->frameIn = std::make_shared<AllocatedV4L2Frame>(v4l2Frame);
        i++;
        // enqueue V4L2 frame
        enqueueV4l2Frame(v4l2Frame);
    }

    // Collect buffer caches/streams
    std::vector<Stream> streamInfos(offlineStreams.size());
    std::map<int, CirculatingBuffers> circulatingBuffers;
    {
        Mutex::Autolock _cbsl(mCbsLock);
        for (auto streamId : offlineStreams) {
            circulatingBuffers[streamId] = mCirculatingBuffers.at(streamId);
            mCirculatingBuffers.erase(streamId);
            streamInfos.push_back(mStreamMap.at(streamId));
            mStreamMap.erase(streamId);
        }
    }

    fillOfflineSessionInfo(offlineStreams, offlineReqs, circulatingBuffers, info);
    // create the offline session object
    std::shared_ptr<ExternalCameraOfflineSession> sessionImpl =
            ndk::SharedRefBase::make<ExternalCameraOfflineSession>(
                    mCroppingType, mCameraCharacteristics, mCameraId, mExifMake, mExifModel,
                    mBlobBufferSize, streamInfos, offlineReqs, circulatingBuffers);

    bool initFailed = sessionImpl->initialize();
    if (initFailed) {
        ALOGE("%s: offline session initialize failed!", __FUNCTION__);
        return Status::INTERNAL_ERROR;
    }

    // cleanup stream and buffer caches
    {
        Mutex::Autolock _cbsl(mCbsLock);
        for (auto pair : mStreamMap) {
            cleanupBuffersLocked(/*Stream ID*/ pair.first);
        }
        mCirculatingBuffers.clear();
    }
    mStreamMap.clear();

    // update inflight records
    {
        std::lock_guard<std::mutex> _lk(mInflightFramesLock);
        mInflightFrames.clear();
    }

    // stop v4l2 streaming
    if (v4l2StreamOffLocked() != 0) {
        ALOGE("%s: stop V4L2 streaming failed!", __FUNCTION__);
        return Status::INTERNAL_ERROR;
    }

    // No need to return session if there is no offline requests left
    if (!offlineReqs.empty()) {
        *session = sessionImpl;
    } else {
        *session = nullptr;
    }

    return Status::OK;
}

#define ARRAY_SIZE(a) (sizeof(a) / sizeof(a[0]))
#define UPDATE(md, tag, data, size)               \
    do {                                          \
        if ((md).update((tag), (data), (size))) { \
            ALOGE("Update " #tag " failed!");     \
            return BAD_VALUE;                     \
        }                                         \
    } while (0)

status_t ExternalCameraDeviceSession::initDefaultRequests() {
    common::V1_0::helper::CameraMetadata md;

    const uint8_t aberrationMode = ANDROID_COLOR_CORRECTION_ABERRATION_MODE_OFF;
    UPDATE(md, ANDROID_COLOR_CORRECTION_ABERRATION_MODE, &aberrationMode, 1);

    const int32_t exposureCompensation = 0;
    UPDATE(md, ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION, &exposureCompensation, 1);

    const uint8_t videoStabilizationMode = ANDROID_CONTROL_VIDEO_STABILIZATION_MODE_OFF;
    UPDATE(md, ANDROID_CONTROL_VIDEO_STABILIZATION_MODE, &videoStabilizationMode, 1);

    const uint8_t awbMode = ANDROID_CONTROL_AWB_MODE_AUTO;
    UPDATE(md, ANDROID_CONTROL_AWB_MODE, &awbMode, 1);
    const uint8_t awbLock = ANDROID_CONTROL_AWB_LOCK_OFF;
    UPDATE(md, ANDROID_CONTROL_AWB_LOCK, &awbLock, 1);

    const uint8_t aeMode = ANDROID_CONTROL_AE_MODE_ON;
    UPDATE(md, ANDROID_CONTROL_AE_MODE, &aeMode, 1);

    const uint8_t aePrecaptureTrigger = ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER_IDLE;
    UPDATE(md, ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER, &aePrecaptureTrigger, 1);


    const uint8_t afTrigger = ANDROID_CONTROL_AF_TRIGGER_IDLE;
    UPDATE(md, ANDROID_CONTROL_AF_TRIGGER, &afTrigger, 1);

    const uint8_t sceneMode = ANDROID_CONTROL_SCENE_MODE_DISABLED;
    UPDATE(md, ANDROID_CONTROL_SCENE_MODE, &sceneMode, 1);

    const uint8_t effectMode = ANDROID_CONTROL_EFFECT_MODE_OFF;
    UPDATE(md, ANDROID_CONTROL_EFFECT_MODE, &effectMode, 1);

    const uint8_t flashMode = ANDROID_FLASH_MODE_OFF;
    UPDATE(md, ANDROID_FLASH_MODE, &flashMode, 1);

    const int32_t thumbnailSize[] = {240, 180};
    UPDATE(md, ANDROID_JPEG_THUMBNAIL_SIZE, thumbnailSize, 2);

    const uint8_t jpegQuality = 90;
    UPDATE(md, ANDROID_JPEG_QUALITY, &jpegQuality, 1);
    UPDATE(md, ANDROID_JPEG_THUMBNAIL_QUALITY, &jpegQuality, 1);

    const int32_t jpegOrientation = 0;
    UPDATE(md, ANDROID_JPEG_ORIENTATION, &jpegOrientation, 1);

    const uint8_t oisMode = ANDROID_LENS_OPTICAL_STABILIZATION_MODE_OFF;
    UPDATE(md, ANDROID_LENS_OPTICAL_STABILIZATION_MODE, &oisMode, 1);

    const uint8_t nrMode = ANDROID_NOISE_REDUCTION_MODE_FAST;
    UPDATE(md, ANDROID_NOISE_REDUCTION_MODE, &nrMode, 1);
    const uint8_t edgeMode = ANDROID_EDGE_MODE_FAST;
    UPDATE(md, ANDROID_EDGE_MODE, &edgeMode, 1);

    const int32_t testPatternModes = ANDROID_SENSOR_TEST_PATTERN_MODE_OFF;
    UPDATE(md, ANDROID_SENSOR_TEST_PATTERN_MODE, &testPatternModes, 1);

    const uint8_t fdMode = ANDROID_STATISTICS_FACE_DETECT_MODE_OFF;
    UPDATE(md, ANDROID_STATISTICS_FACE_DETECT_MODE, &fdMode, 1);

    const uint8_t hotpixelMode = ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE_OFF;
    UPDATE(md, ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE, &hotpixelMode, 1);

    const float zoomRatio = 1.0f;
    UPDATE(md, ANDROID_CONTROL_ZOOM_RATIO, &zoomRatio, 1);

    bool support30Fps = false;
    int32_t maxFps = std::numeric_limits<int32_t>::min();
    for (const auto& supportedFormat : mSupportedFormats) {
        for (const auto& fr : supportedFormat.frameRates) {
            int32_t framerateInt = static_cast<int32_t>(fr.getFramesPerSecond());
            if (maxFps < framerateInt) {
                maxFps = framerateInt;
            }
            if (framerateInt == 30) {
                support30Fps = true;
                break;
            }
        }
        if (support30Fps) {
            break;
        }
    }

    int32_t defaultFramerate = support30Fps ? 30 : maxFps;
    int32_t defaultFpsRange[] = {defaultFramerate / 2, defaultFramerate};
    UPDATE(md, ANDROID_CONTROL_AE_TARGET_FPS_RANGE, defaultFpsRange, ARRAY_SIZE(defaultFpsRange));

    uint8_t antibandingMode = ANDROID_CONTROL_AE_ANTIBANDING_MODE_AUTO;
    UPDATE(md, ANDROID_CONTROL_AE_ANTIBANDING_MODE, &antibandingMode, 1);

    const uint8_t controlMode = ANDROID_CONTROL_MODE_AUTO;
    UPDATE(md, ANDROID_CONTROL_MODE, &controlMode, 1);

    for (const auto& type : ndk::enum_range<RequestTemplate>()) {
        common::V1_0::helper::CameraMetadata mdCopy = md;
        uint8_t intent = ANDROID_CONTROL_CAPTURE_INTENT_PREVIEW;
        switch (type) {
            case RequestTemplate::PREVIEW:
                intent = ANDROID_CONTROL_CAPTURE_INTENT_PREVIEW;
                break;
            case RequestTemplate::STILL_CAPTURE:
                intent = ANDROID_CONTROL_CAPTURE_INTENT_STILL_CAPTURE;
                break;
            case RequestTemplate::VIDEO_RECORD:
                intent = ANDROID_CONTROL_CAPTURE_INTENT_VIDEO_RECORD;
                break;
            case RequestTemplate::VIDEO_SNAPSHOT:
                intent = ANDROID_CONTROL_CAPTURE_INTENT_VIDEO_SNAPSHOT;
                break;
            case RequestTemplate::MANUAL:
                intent = ANDROID_CONTROL_CAPTURE_INTENT_MANUAL;
                break;
            default:
                ALOGV("%s: unsupported RequestTemplate type %d", __FUNCTION__, type);
                continue;
        }
        UPDATE(mdCopy, ANDROID_CONTROL_CAPTURE_INTENT, &intent, 1);
        // With a lens: continuous picture AF, or video AF for recording; OFF for MANUAL.
        uint8_t afMode = ANDROID_CONTROL_AF_MODE_OFF;
        if (type == RequestTemplate::MANUAL) {
            const uint8_t manualMode = ANDROID_CONTROL_MODE_OFF;
            const uint8_t aeOff = ANDROID_CONTROL_AE_MODE_OFF;
            const auto timing = camss::OmniExposure::timingForSensor(mCfg.cameraIdOffset);
            const int64_t defExpNs = camss::OmniExposure::linesToExposureNs(
                    mCfg.cameraIdOffset, timing.startLines);
            const int32_t defIso = camss::OmniExposure::gainCodeToIso(
                    mCfg.cameraIdOffset, timing.startGain);
            const int64_t defFrameNs = camss::OmniExposure::frameDurationNs(
                    mCfg.cameraIdOffset, timing.startLines);
            const float defFocus = 0.0f;
            UPDATE(mdCopy, ANDROID_CONTROL_MODE, &manualMode, 1);
            UPDATE(mdCopy, ANDROID_CONTROL_AE_MODE, &aeOff, 1);
            UPDATE(mdCopy, ANDROID_SENSOR_EXPOSURE_TIME, &defExpNs, 1);
            UPDATE(mdCopy, ANDROID_SENSOR_SENSITIVITY, &defIso, 1);
            UPDATE(mdCopy, ANDROID_SENSOR_FRAME_DURATION, &defFrameNs, 1);
            if (camss::hasFocusLens(mCfg.cameraIdOffset)) {
                UPDATE(mdCopy, ANDROID_LENS_FOCUS_DISTANCE, &defFocus, 1);
            }
        } else if (camss::hasFocusLens(mCfg.cameraIdOffset)) {
            afMode = (type == RequestTemplate::VIDEO_RECORD ||
                      type == RequestTemplate::VIDEO_SNAPSHOT)
                             ? ANDROID_CONTROL_AF_MODE_CONTINUOUS_VIDEO
                             : ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE;
        }
        UPDATE(mdCopy, ANDROID_CONTROL_AF_MODE, &afMode, 1);
        camera_metadata_t* mdPtr = mdCopy.release();
        uint8_t* rawMd = reinterpret_cast<uint8_t*>(mdPtr);
        CameraMetadata aidlMd;
        aidlMd.metadata.assign(rawMd, rawMd + get_camera_metadata_size(mdPtr));
        mDefaultRequests[type] = aidlMd;
        free_camera_metadata(mdPtr);
    }
    return OK;
}

status_t ExternalCameraDeviceSession::fillCaptureResult(common::V1_0::helper::CameraMetadata& md,
        nsecs_t timestamp, const AeResult& ae, const AfResult& af, int activeSensor) {
    camera_metadata_ro_entry activeArraySize =
            mCameraCharacteristics.find(ANDROID_SENSOR_INFO_ACTIVE_ARRAY_SIZE);
    camera_metadata_ro_entry focal =
            mCameraCharacteristics.find(ANDROID_LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
    if (activeSensor >= 0) {
        // The logical camera has two focal lengths: report the one in use.
        const float used = camss::optics(activeSensor).focalMm;
        md.update(ANDROID_LENS_FOCAL_LENGTH, &used, 1);
    } else if (focal.count) {
        md.update(ANDROID_LENS_FOCAL_LENGTH, focal.data.f, 1);
    }
    camera_metadata_ro_entry aperture =
            mCameraCharacteristics.find(ANDROID_LENS_INFO_AVAILABLE_APERTURES);
    if (aperture.count) md.update(ANDROID_LENS_APERTURE, aperture.data.f, 1);

    return fillCaptureResultCommon(md, timestamp, activeArraySize, ae, af);
}

int ExternalCameraDeviceSession::configureV4l2StreamLocked(const SupportedV4L2Format& v4l2Fmt,
                                                           double requestFps) {
    ATRACE_CALL();
    const double kDefaultFps = 30.0;
    double fps = std::numeric_limits<double>::max();
    if (requestFps != 0.0) {
        fps = requestFps;
    } else {
        double maxFps = -1.0;
        // Try to pick the slowest fps that is at least 30
        for (const auto& fr : v4l2Fmt.frameRates) {
            double f = fr.getFramesPerSecond();
            if (maxFps < f) {
                maxFps = f;
            }
            if (f >= kDefaultFps && f < fps) {
                fps = f;
            }
        }
        // No fps > 30 found, use the highest fps available within supported formats.
        if (fps == std::numeric_limits<double>::max()) {
            fps = maxFps;
        }
    }

    // Avoid tearing down and restarting the exact same sensor stream when
    // cameraservice calls configureStreams() twice during a mode switch.
    if (mV4l2Streaming && mV4l2StreamingSensor == mActiveSensor &&
        mV4l2StreamingFmt.width == v4l2Fmt.width &&
        mV4l2StreamingFmt.height == v4l2Fmt.height &&
        mV4l2StreamingFmt.fourcc == v4l2Fmt.fourcc && mHwPlan == hwPlanLocked() &&
        std::fabs(mV4l2StreamingFps - fps) < 0.1) {
        std::lock_guard<std::mutex> lk(mV4l2BufferLock);
        if (mNumDequeuedV4l2Buffers == 0) {
            ALOGI("%s: reuse active V4L2 stream sensor=%d %dx%d@%ffps", __FUNCTION__,
                  mActiveSensor, v4l2Fmt.width, v4l2Fmt.height, fps);
            return OK;
        }
    }

    int ret = v4l2StreamOffLocked();
    if (ret != OK) {
        ALOGE("%s: stop v4l2 streaming failed: ret %d", __FUNCTION__, ret);
        return ret;
    }

    const auto& m = camss::mode(mActiveSensor);
    v4l2_format fmt{};
    const bool node = camss::HwIsp::isNode(mV4l2Fd.get());
    mHwPlan = hwPlanLocked();
    if (v4l2Fmt.fourcc != m.fourcc ||
        (node ? mHw->configure(mV4l2Fd.get(), m.width, m.height, m.stride, m.black,
                               camss::isMain(mActiveSensor), mHwPlan) != 0
              : !camss::format(mV4l2Fd.get(), m, &fmt))) {
        ALOGE("CAMSS packed format or stride mismatch for %s", mCameraId.c_str());
        return -EINVAL;
    }
    mMaxV4L2BufferSize = m.stride * m.height;

    // CAMSS has no UVC S_PARM interface. Pace output using sensor timestamps.
    mV4l2StreamingFps = fps;
    uint32_t v4lBufferCount = (fps >= kDefaultFps) ? mCfg.numVideoBuffers : mCfg.numStillBuffers;
    // The same time in the pipeline is more frames.
    if (fps > 45.0) v4lBufferCount += fps > 90.0 ? 6 : 2;

    // Double the max lag in theory.
    mMaxLagNs = v4lBufferCount * 1000000000LL * 2 / fps;
    ALOGI("%s: set mMaxLagNs to %" PRIu64 " ns, v4lBufferCount %u", __FUNCTION__, mMaxLagNs,
          v4lBufferCount);

    // VIDIOC_REQBUFS: create buffers
    v4l2_requestbuffers req_buffers{};
    req_buffers.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req_buffers.memory = V4L2_MEMORY_MMAP;
    req_buffers.count = v4lBufferCount;
    if (TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_REQBUFS, &req_buffers)) < 0) {
        ALOGE("%s: VIDIOC_REQBUFS failed: %s", __FUNCTION__, strerror(errno));
        return -errno;
    }

    // Driver can indeed return more buffer if it needs more to operate
    // From here on a failure must free the buffers: with them allocated the
    // driver refuses every later S_FMT, and the camera stays dead until closed.
    const auto fail = [this](int error) {
        abandonV4l2StreamLocked();
        return error;
    };
    if (req_buffers.count < v4lBufferCount) {
        ALOGE("%s: VIDIOC_REQBUFS expected %d buffers, got %d instead", __FUNCTION__,
              v4lBufferCount, req_buffers.count);
        return fail(NO_MEMORY);
    }

    // VIDIOC_QUERYBUF:  get buffer offset in the V4L2 fd
    // VIDIOC_QBUF: send buffer to driver
    mV4L2BufferCount = req_buffers.count;
    mV4l2Dmabufs.clear();
    for (uint32_t i = 0; i < req_buffers.count; i++) {
        camss::Buffer buffer(i, node);

        if (TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_QUERYBUF, &buffer)) < 0) {
            const int error = errno;
            ALOGE("%s: QUERYBUF %d failed: %s", __FUNCTION__, i, strerror(error));
            return fail(-error);
        }
        if (node) mHw->map(mV4l2Fd.get(), buffer);

        // The buffer as a dma-buf, so that the GPU preview reads frames in place.
        v4l2_exportbuffer expbuf{};
        expbuf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        expbuf.index = i;
        expbuf.plane = node ? camss::HwIsp::kRaw : 0;
        expbuf.flags = O_RDWR | O_CLOEXEC;
        if (TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_EXPBUF, &expbuf)) < 0) {
            if (i == 0) ALOGW("%s: EXPBUF failed: %s", __FUNCTION__, strerror(errno));
            expbuf.fd = -1;
        }
        mV4l2Dmabufs.emplace_back(expbuf.fd);

        if (TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_QBUF, &buffer)) < 0) {
            const int error = errno;
            ALOGE("%s: QBUF %d failed: %s", __FUNCTION__, i, strerror(error));
            return fail(-error);
        }
    }

    {
        // VIDIOC_STREAMON: start streaming
        v4l2_buf_type capture_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        // The OV drivers already retry timed-out identity reads. Another
        // STREAMON would also replay power sequencing and register writes.
        const bool omni = camss::isMain(mActiveSensor) || mActiveSensor == 3;
        for (int attempt = 0; ; ++attempt) {
            if (omni) {
                ret = ioctl(mV4l2Fd.get(), VIDIOC_STREAMON, &capture_type);
            } else {
                ret = TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_STREAMON, &capture_type));
            }
            if (ret >= 0) break;
            const int error = errno;
            if (omni || attempt == MAX_RETRY) {
                ALOGE("%s: VIDIOC_STREAMON ioctl failed for %serrno=%d",
                      __FUNCTION__, m.sensor, error);
                return fail(-error);
            }
            ALOGW("%s: VIDIOC_STREAMON failed, retrying after 33 ms", __FUNCTION__);
            usleep(IOCTL_RETRY_SLEEP_US);
        }
    }

    mV4l2Streaming = true;
    mV4l2StreamingSensor = mActiveSensor;
    // Swallow first few frames after streamOn to account for bad frames from some devices
    for (int i = 0; i < kBadFramesAfterStreamOn; i++) {
        camss::Buffer buffer(0, node);
        if (camss::dequeue(mV4l2Fd.get(), &buffer) < 0) {
            const int error = errno;
            ALOGE("%s: DQBUF fails: %s", __FUNCTION__, strerror(error));
            return fail(-error);
        }

        if (TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_QBUF, &buffer)) < 0) {
            const int error = errno;
            ALOGE("%s: QBUF index %d fails: %s", __FUNCTION__, buffer.index, strerror(error));
            return fail(-error);
        }
    }

    ALOGI("%s: start V4L2 streaming %dx%d@%ffps", __FUNCTION__, v4l2Fmt.width, v4l2Fmt.height, fps);
    mV4l2StreamingFmt = v4l2Fmt;
    return OK;
}

std::unique_ptr<V4L2Frame> ExternalCameraDeviceSession::dequeueV4l2FrameLocked(nsecs_t* shutterTs) {
    ATRACE_CALL();
    std::unique_ptr<V4L2Frame> ret = nullptr;
    if (shutterTs == nullptr) {
        ALOGE("%s: shutterTs must not be null!", __FUNCTION__);
        return ret;
    }

    {
        std::unique_lock<std::mutex> lk(mV4l2BufferLock);
        while (mNumDequeuedV4l2Buffers == mV4L2BufferCount) {
            int waitRet = waitForV4L2BufferReturnLocked(lk);
            if (waitRet != 0) {
                return ret;
            }
        }
    }

    uint64_t lagNs = 0;
    const bool node = camss::HwIsp::isNode(mV4l2Fd.get());
    camss::Buffer buffer(0, node);
    bool again;
    do {
        again = false;
        ATRACE_BEGIN("VIDIOC_DQBUF");
        buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        buffer.memory = V4L2_MEMORY_MMAP;
        if (camss::dequeue(mV4l2Fd.get(), &buffer) < 0) {
            ALOGE("%s: DQBUF fails: %s", __FUNCTION__, strerror(errno));
            return ret;
        }
        ATRACE_END();

        if (buffer.index >= mV4L2BufferCount) {
            ALOGE("%s: Invalid buffer id: %d", __FUNCTION__, buffer.index);
            return ret;
        }

        if ((buffer.flags & V4L2_BUF_FLAG_ERROR) || buffer.length != (node ? camss::HwIsp::kPlanes : 1) ||
            buffer.plane.data_offset || buffer.plane.bytesused != mMaxV4L2BufferSize ||
            buffer.plane.bytesused > buffer.plane.length) {
            ALOGE("Invalid CAMSS frame index=%u bytes=%u", buffer.index, buffer.plane.bytesused);
            ioctl(mV4l2Fd.get(), VIDIOC_QBUF, &buffer);
            return ret;
        }

        nsecs_t curTimeNs = systemTime(SYSTEM_TIME_MONOTONIC);

        if (buffer.flags & V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) {
            // Ideally we should also check for V4L2_BUF_FLAG_TSTAMP_SRC_SOE, but
            // even V4L2_BUF_FLAG_TSTAMP_SRC_EOF is better than capture a timestamp now
            *shutterTs = static_cast<nsecs_t>(buffer.timestamp.tv_sec) * 1000000000LL +
                         buffer.timestamp.tv_usec * 1000LL;
        } else {
            *shutterTs = curTimeNs;
        }

        // The tactic only takes effect on v4l2 buffers with flag V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC.
        // Most USB cameras should have the feature.
        if (curTimeNs < *shutterTs) {
            lagNs = 0;
            ALOGW("%s: should not happen, the monotonic clock has issue, shutterTs is in the "
                  "future, curTimeNs %" PRId64 "  < "
                  "shutterTs %" PRId64 "",
                  __func__, curTimeNs, *shutterTs);
        } else {
            lagNs = curTimeNs - *shutterTs;
        }

        if (lagNs > mMaxLagNs) {
            ALOGI("%s: drop too old buffer, index %d, lag %" PRIu64 " ns > max %" PRIu64 " ns", __FUNCTION__,
                  buffer.index, lagNs, mMaxLagNs);
            again = true;
        } else if (*shutterTs <= mLastShutterNs) {
            again = true;  // from before the last frame shown, which was the other lens's
        } else if (mRecordingFrames == 0) {
            // Frames that wait here stay behind for good: each one shows the scene, and what
            // exposure and focus did to it, 33 ms later. Take the newest; only a recording
            // needs every one.
            pollfd newer{mV4l2Fd.get(), POLLIN, 0};
            again = poll(&newer, 1, 0) == 1 && (newer.revents & POLLIN);
        }
        if (again && ioctl(mV4l2Fd.get(), VIDIOC_QBUF, &buffer)) {
            ALOGE("%s: unexpected VIDIOC_QBUF failed: %s", __FUNCTION__, strerror(errno));
            return ret;
        }
    } while (again);
    mLastShutterNs = *shutterTs;

    // Report one accepted RAW buffer per configuration, without saving pixels.
    if (mFirstRequest) {
        ALOGI("spartan first RAW buffer camera=%s sensor=%sbytes=%u",
              mCameraId.c_str(), camss::mode(mActiveSensor).sensor,
              buffer.plane.bytesused);
    }

    {
        std::lock_guard<std::mutex> lk(mV4l2BufferLock);
        mNumDequeuedV4l2Buffers++;
    }

    auto frame = std::make_unique<V4L2Frame>(mV4l2StreamingFmt.width, mV4l2StreamingFmt.height,
                                             mV4l2StreamingFmt.fourcc, buffer.index,
                                             mV4l2Fd.get(), buffer.plane.bytesused,
                                             buffer.plane.m.mem_offset);
    if (buffer.index < mV4l2Dmabufs.size()) frame->mDmabuf = mV4l2Dmabufs[buffer.index].get();
    if (node) {
        std::shared_ptr<const void> hold;
        if (const uint8_t* data = mHw->raw(buffer.index, &hold)) frame->useMapping(data, std::move(hold));
    }
    return frame;
}

void ExternalCameraDeviceSession::enqueueV4l2Frame(const std::shared_ptr<V4L2Frame>& frame) {
    ATRACE_CALL();
    frame->unmap();
    {
        std::shared_ptr<camss::HwIsp> hw;
        bool shown;
        {
            std::lock_guard<std::mutex> lk(mV4l2BufferLock);
            shown = frame->fd() == mV4l2Fd.get();
            hw = shown ? mHw : mStandby.hw;
        }
        placeNext(hw.get(), static_cast<unsigned>(frame->mBufferIndex), shown);
    }
    ATRACE_BEGIN("VIDIOC_QBUF");
    camss::Buffer buffer(static_cast<unsigned>(frame->mBufferIndex),
                         camss::HwIsp::isNode(frame->fd()));
    // Its own video node: the lens may have changed since.
    if (TEMP_FAILURE_RETRY(ioctl(frame->fd(), VIDIOC_QBUF, &buffer)) < 0) {
        ALOGE("%s: QBUF index %d fails: %s", __FUNCTION__, frame->mBufferIndex, strerror(errno));
        return;
    }
    ATRACE_END();

    {
        std::lock_guard<std::mutex> lk(mV4l2BufferLock);
        --(frame->fd() == mV4l2Fd.get() ? mNumDequeuedV4l2Buffers : mStandby.dequeued);
    }
    mV4L2BufferReturned.notify_one();
}

bool ExternalCameraDeviceSession::isSupported(
        const Stream& stream, const std::vector<SupportedV4L2Format>& supportedFormats,
        const ExternalCameraConfig& devCfg) {
    Dataspace ds = stream.dataSpace;
    PixelFormat fmt = stream.format;
    uint32_t width = stream.width;
    uint32_t height = stream.height;
    // TODO: check usage flags

    if (stream.streamType != StreamType::OUTPUT) {
        ALOGE("%s: does not support non-output stream type", __FUNCTION__);
        return false;
    }

    if (stream.rotation != StreamRotation::ROTATION_0) {
        ALOGE("%s: does not support stream rotation", __FUNCTION__);
        return false;
    }

    switch (fmt) {
        case PixelFormat::BLOB:
            if (ds != Dataspace::JFIF) {
                ALOGI("%s: BLOB format does not support dataSpace %x", __FUNCTION__, ds);
                return false;
            }
            break;
        case PixelFormat::IMPLEMENTATION_DEFINED:
        case PixelFormat::YCBCR_420_888:
        case PixelFormat::YV12:
            // TODO: check what dataspace we can support here.
            // intentional no-ops.
            break;
        case PixelFormat::Y16:
            if (!devCfg.depthEnabled) {
                ALOGI("%s: Depth is not Enabled", __FUNCTION__);
                return false;
            }
            if (!(static_cast<int32_t>(ds) & static_cast<int32_t>(Dataspace::DEPTH))) {
                ALOGI("%s: Y16 supports only dataSpace DEPTH", __FUNCTION__);
                return false;
            }
            break;
        case PixelFormat::RAW16:
            if (ds != Dataspace::ARBITRARY && ds != Dataspace::UNKNOWN) {
                ALOGI("%s: RAW16 does not support dataSpace %x", __FUNCTION__, ds);
                return false;
            }
            break;
        default:
            ALOGI("%s: does not support format %x", __FUNCTION__, fmt);
            return false;
    }

    if (fmt == PixelFormat::RAW16) {
        const auto& m = camss::mode(devCfg.cameraIdOffset);
        return width == m.width && height == m.height;
    }

    if (fmt == PixelFormat::BLOB) {
        // Still captures may use the full sensor mode (see createJpegLocked).
        for (const auto& s : camss::stillSizes(camss::mode(devCfg.cameraIdOffset)))
            if (width == static_cast<uint32_t>(s.width) && height == static_cast<uint32_t>(s.height))
                return true;
    }

    // Assume we can convert any V4L2 format to any of supported output format for now, i.e.
    // ignoring v4l2Fmt.fourcc for now. Might need more subtle check if we support more v4l format
    // in the futrue.
    for (const auto& v4l2Fmt : supportedFormats) {
        if (width == v4l2Fmt.width && height == v4l2Fmt.height) {
            return true;
        }
    }
    ALOGI("%s: resolution %dx%d is not supported", __FUNCTION__, width, height);
    return false;
}

Status ExternalCameraDeviceSession::importBuffer(int32_t streamId, uint64_t bufId,
                                                 buffer_handle_t buf,
                                                 /*out*/ buffer_handle_t** outBufPtr) {
    Mutex::Autolock _l(mCbsLock);
    return importBufferLocked(streamId, bufId, buf, outBufPtr);
}

Status ExternalCameraDeviceSession::importBufferLocked(int32_t streamId, uint64_t bufId,
                                                       buffer_handle_t buf,
                                                       buffer_handle_t** outBufPtr) {
    return importBufferImpl(mCirculatingBuffers, sHandleImporter, streamId, bufId, buf, outBufPtr);
}

ScopedAStatus ExternalCameraDeviceSession::close() {
    closeImpl();
    return fromStatus(Status::OK);
}

void ExternalCameraDeviceSession::closeImpl() {
    Mutex::Autolock _il(mInterfaceLock);
    bool closed = isClosed();
    if (!closed) {
        joinStandby();  // it uses the output thread
        closeOutputThread();
        closeBufferRequestThread();

        Mutex::Autolock _l(mLock);
        emptyDirectLocked();
        // free all buffers
        {
            Mutex::Autolock _cbsl(mCbsLock);
            for (auto pair : mStreamMap) {
                cleanupBuffersLocked(/*Stream ID*/ pair.first);
            }
        }
        if (mStandbyState == StandbyState::Ready) stopStandbyLocked(/*force=*/true);
        v4l2StreamOffLocked();
        ALOGV("%s: closing V4L2 camera FD %d", __FUNCTION__, mV4l2Fd.get());
        mV4l2Fd.reset();
        mRoute.reset();
        joinStandby();
        mStandby.fd.reset();
        if (mFlashSession) {
            camss::TorchHub::instance().sessionClosed();  // LED off
            mFlashSession = false;
        }
        mClosed = true;
    }
}

bool ExternalCameraDeviceSession::isClosed() {
    Mutex::Autolock _l(mLock);
    return mClosed;
}

ScopedAStatus ExternalCameraDeviceSession::repeatingRequestEnd(
        int32_t /*in_frameNumber*/, const std::vector<int32_t>& /*in_streamIds*/) {
    // TODO: Figure this one out.
    return fromStatus(Status::OK);
}

SupportedV4L2Format ExternalCameraDeviceSession::sensorFormat(int sensor) const {
    if (sensor == static_cast<int>(mCfg.cameraIdOffset)) return mSupportedFormats.back();
    const auto& m = camss::mode(sensor);
    return {static_cast<int32_t>(m.width / 2), static_cast<int32_t>(m.height / 2), m.fourcc,
            {{1, static_cast<uint32_t>(camss::sensorFps(sensor))}}};
}

// Routes and starts a sensor of the logical rear camera. No stream may be on.
bool ExternalCameraDeviceSession::startSensorLocked(int sensor, double fps, double sceneNs,
                                                    int evComp) {
    // Every sensor is routed to the same video node, so the open one is reused.
    if (!mRoute.start(sensor, mV4l2Fd.get(), mPipe)) {
        ALOGE("%s: route start failed for sensor %d", __FUNCTION__, sensor);
        return false;
    }
    mActiveSensor = sensor;
    mRoute.seedExposure(sceneNs, evComp);
    // Allocate the output thread's frames for this sensor (up to 40 MB, 41 to 81 ms) while the
    // sensor starts.
    std::thread frames([this, sensor] { mOutputThread->prepareSensor(sensor); });
    const int ret = configureV4l2StreamLocked(sensorFormat(sensor), fps);
    frames.join();
    if (ret != 0) {
        ALOGE("%s: stream start failed for sensor %d: %d", __FUNCTION__, sensor, ret);
        mRoute.reset();
        return false;
    }
    return true;
}

bool ExternalCameraDeviceSession::switchLogicalSensorLocked(int wantSensor) {
    const nsecs_t t0 = systemTime(SYSTEM_TIME_MONOTONIC);
    {
        std::unique_lock<std::mutex> lk(mV4l2BufferLock);
        while (mNumDequeuedV4l2Buffers != 0) {
            if (waitForV4L2BufferReturnLocked(lk) != 0) {
                ALOGE("%s: timed out waiting for V4L2 buffers before switch", __FUNCTION__);
                return false;
            }
        }
    }
    if (!mV4l2Streaming) return false;
    if (mActiveSensor == wantSensor) return true;
    const nsecs_t t1 = systemTime(SYSTEM_TIME_MONOTONIC);
    const int oldSensor = mActiveSensor;
    const double fps = camss::sensorFps(wantSensor), oldFps = mV4l2StreamingFps;
    // Start the other sensor at the exposure this scene needs on it.
    const double sceneNs = mRoute.sceneExposureNs();
    const double wantNs = wantSensor == 0  ? sceneNs * mUltrawidePerMain
                          : oldSensor == 0 ? sceneNs / mUltrawidePerMain
                                           : sceneNs;
    const int evComp = sensorControl(mLatestReqSetting).evComp;
    if (v4l2StreamOffLocked() != OK) {
        ALOGE("%s: stream off failed for sensor %d", __FUNCTION__, oldSensor);
        return false;
    }
    mRoute.reset();
    const nsecs_t t2 = systemTime(SYSTEM_TIME_MONOTONIC);
    if (!startSensorLocked(wantSensor, fps, wantNs, evComp)) {
        ALOGE("%s: sensor %d did not start, restoring %d", __FUNCTION__, wantSensor, oldSensor);
        if (!startSensorLocked(oldSensor, oldFps, sceneNs, evComp))
            ALOGE("%s: sensor %d did not come back", __FUNCTION__, oldSensor);
        mActiveSensor = oldSensor;
        return false;
    }
    if (wantSensor == 0 || oldSensor == 0) mSwitchSceneNs = sceneNs;
    mSwitchNs = systemTime(SYSTEM_TIME_MONOTONIC);
    const auto& nm = camss::mode(wantSensor);
    ALOGI("Spartan logical rear camera %s switched sensor %d -> %d (%s%ux%u) in %lld ms: "
          "last frames %lld, stop %lld, start %lld; exposure %.1f ms ISO %d, ultrawide needs %.2fx",
          mCameraId.c_str(), oldSensor, wantSensor, nm.sensor, nm.width, nm.height,
          static_cast<long long>((mSwitchNs - t0) / 1000000),
          static_cast<long long>((t1 - t0) / 1000000), static_cast<long long>((t2 - t1) / 1000000),
          static_cast<long long>((mSwitchNs - t2) / 1000000), mRoute.appliedExposureNs() / 1e6,
          mRoute.appliedSensitivity(), mUltrawidePerMain);
    return true;
}

bool ExternalCameraDeviceSession::chooseLensLocked(float zoom, bool exact, bool locked) {
    const nsecs_t now = systemTime(SYSTEM_TIME_MONOTONIC);
    if (mStandbyFailed.exchange(false)) mLensPolicy.failed(now);
    if (mLensPolicy.usable()) {
        const auto want = mLensPolicy.step({now, zoom, mActiveSensor, mStandbyState, exact, locked});
        if (want.start) startStandbyLocked(2 - mActiveSensor);
        if (want.stop) stopStandbyLocked();
        if (!want.change) return true;
        if (mStandbyState != StandbyState::Ready) {
            if (mStandbyState != StandbyState::Starting) startStandbyLocked(want.sensor);
            joinStandby();
        }
        if (mStandbyState == StandbyState::Ready) {
            useStandbyLocked();
            return true;
        }
    } else if (locked) {
        return true;
    }

    // Without the stand-by stream.
    int wantSensor = mActiveSensor;
    if (zoom < 0.92f) {
        wantSensor = 0;  // HI846 ultrawide (0.6x)
    } else if (zoom >= 0.98f) {
        wantSensor = 2;  // OV64B main (1x..8x)
    }
    // Zoom steps queue up while a sensor starts. Soon after a switch, don't follow each of
    // them back and forth: wait until some requests in a row want the same other sensor.
    // Until then this sensor's frames are zoomed.
    mWantFrames = wantSensor == mActiveSensor ? 0 : mWantFrames + 1;
    if (!exact && mWantFrames < kWantFramesAfterSwitch && now - mSwitchNs < 700000000LL) return true;
    // After a failed switch, wait a second instead of trying on every frame.
    if (wantSensor == mActiveSensor || now < mNextSwitchNs) return true;
    mWantFrames = 0;
    joinStandby();
    if (switchLogicalSensorLocked(wantSensor)) return true;
    mNextSwitchNs = systemTime(SYSTEM_TIME_MONOTONIC) + 1000000000LL;
    ALOGW("%s: logical switch to sensor %d failed, staying on %d", __FUNCTION__, wantSensor,
          mActiveSensor);
    return mV4l2Streaming;
}

void ExternalCameraDeviceSession::joinStandby() {
    if (mStandbyThread.joinable()) mStandbyThread.join();
}

void ExternalCameraDeviceSession::startStandbyLocked(int sensor) {
    joinStandby();
    mStandby.sensor = sensor;
    mStandby.buffers = mCfg.numVideoBuffers;
    mStandby.steady = 0;
    mStandbyState = StandbyState::Starting;
    const double totalNs = otherExposure(mRoute.totalExposureNs(), sensor);
    const double sceneNs = otherExposure(mRoute.sceneExposureNs(), sensor);
    const int evComp = sensorControl(mLatestReqSetting).evComp, pipe = 1 - mPipe;
    mStandbyThread = std::thread([this, sensor, totalNs, sceneNs, evComp, pipe, plan = hwPlanLocked()] {
        Standby& s = mStandby;
        const nsecs_t t0 = systemTime(SYSTEM_TIME_MONOTONIC);
        mOutputThread->prepareSensor(sensor);
        const nsecs_t t1 = systemTime(SYSTEM_TIME_MONOTONIC);
        bool ok = false;
        if (s.fd.get() < 0) {
            camss::Graph graph;
            if (graph.discover(sensor, pipe))
                s.fd.reset(::open(graph.video.c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK));
        }
        if (s.fd.get() >= 0 && s.route.start(sensor, s.fd.get(), pipe)) {
            s.route.follow(totalNs, sceneNs, evComp);
            if (camss::startQueue(s.fd.get(), sensor, static_cast<unsigned>(s.buffers), &s.dmabufs,
                                  s.hw.get(), plan) == 0) {
                // Ready with the first frame, which may be a bad one and is not shown.
                camss::Buffer buffer(0, camss::HwIsp::isNode(s.fd.get()));
                ok = camss::dequeue(s.fd.get(), &buffer) == 0 &&
                     ioctl(s.fd.get(), VIDIOC_QBUF, &buffer) == 0;
                if (!ok) camss::stopQueue(s.fd.get(), &s.dmabufs, s.hw.get());
            }
            if (!ok) s.route.reset();
        }
        const nsecs_t t2 = systemTime(SYSTEM_TIME_MONOTONIC);
        s.frameNs = t2;
        if (ok) {
            ALOGI("Stand-by sensor %d streams through pipe %d after %lld ms (frames %lld)", sensor,
                  pipe, static_cast<long long>((t2 - t0) / 1000000),
                  static_cast<long long>((t1 - t0) / 1000000));
        } else {
            ALOGW("Stand-by sensor %d did not start on pipe %d: %s", sensor, pipe, strerror(errno));
            mStandbyFailed = true;
        }
        mStandbyState = ok ? StandbyState::Ready : StandbyState::Off;
    });
}

bool ExternalCameraDeviceSession::stopStandbyLocked(bool force) {
    {
        std::lock_guard<std::mutex> lk(mV4l2BufferLock);
        if (mStandby.dequeued && !force) return false;
        mStandby.dequeued = 0;
    }
    joinStandby();
    mStandbyState = StandbyState::Stopping;
    mStandbyThread = std::thread([this] {
        const nsecs_t t0 = systemTime(SYSTEM_TIME_MONOTONIC);
        const int error = camss::stopQueue(mStandby.fd.get(), &mStandby.dmabufs, mStandby.hw.get());
        for (auto& d : mDirect) d.recall(mStandby.hw.get());
        mStandby.route.reset();
        ALOGI("Stand-by sensor %d stopped in %lld ms: %s", mStandby.sensor,
              static_cast<long long>((systemTime(SYSTEM_TIME_MONOTONIC) - t0) / 1000000),
              strerror(-error));
        mStandbyState = StandbyState::Off;
    });
    return true;
}

// Shows the stand-by sensor's frames from now on; the one in use becomes the stand-by. Its last
// frames may still be on the output thread: they go back to their own video node.
void ExternalCameraDeviceSession::useStandbyLocked() {
    Standby& s = mStandby;
    const int from = mActiveSensor, to = s.sensor;
    s.route.follow(otherExposure(mRoute.totalExposureNs(), to),
                   otherExposure(mRoute.sceneExposureNs(), to),
                   sensorControl(mLatestReqSetting).evComp);
    {
        std::lock_guard<std::mutex> lk(mV4l2BufferLock);
        std::swap(mV4l2Fd, s.fd);
        std::swap(mNumDequeuedV4l2Buffers, s.dequeued);
        std::swap(mV4L2BufferCount, s.buffers);
        std::swap(mHw, s.hw);
    }
    mRoute.swap(s.route);
    std::swap(mV4l2Dmabufs, s.dmabufs);
    const auto& m = camss::mode(to);
    mMaxV4L2BufferSize = m.stride * m.height;
    mV4l2StreamingFmt = sensorFormat(to);
    mV4l2StreamingSensor = mActiveSensor = to;
    mPipe = 1 - mPipe;
    mSwitchNs = s.frameNs = systemTime(SYSTEM_TIME_MONOTONIC);
    mSwitchSceneNs = -1.0;
    s.sensor = from;
    s.steady = 0;
    ALOGI("Spartan logical rear camera %s shows sensor %d instead of %d (%s%ux%u): exposure "
          "%.1f ms ISO %d, ultrawide needs %.2fx", mCameraId.c_str(), to, from, m.sensor, m.width,
          m.height, mRoute.appliedExposureNs() / 1e6, mRoute.appliedSensitivity(),
          mUltrawidePerMain);
}

// With every request, after it is on its way: keeps the stand-by stream's buffers going round and
// its exposure at what gives the brightness of the picture shown. level: the centreLevel() of the
// sensor in use if the two are to be compared, else -1.
void ExternalCameraDeviceSession::tendStandbyLocked(double level) {
    if (mStandbyState != StandbyState::Ready) return;
    Standby& s = mStandby;
    const nsecs_t now = systemTime(SYSTEM_TIME_MONOTONIC);
    const auto& m = camss::mode(s.sensor);
    double there = -1.0;
    for (size_t i = 0; i < s.buffers; ++i) {
        pollfd ready{s.fd.get(), POLLIN, 0};
        if (poll(&ready, 1, 0) != 1 || !(ready.revents & POLLIN)) break;
        camss::Buffer buffer(0, camss::HwIsp::isNode(s.fd.get()));
        if (ioctl(s.fd.get(), VIDIOC_DQBUF, &buffer) < 0) break;
        takeBack(s.hw.get(), buffer.index);
        s.frameNs = now;
        // The new exposure is in the frames from the third on.
        if (++s.steady > 4 && level > 0.0 && there < 0.0 && !(buffer.flags & V4L2_BUF_FLAG_ERROR)) {
            V4L2Frame frame(m.width, m.height, m.fourcc, buffer.index, s.fd.get(),
                            m.stride * m.height, buffer.plane.m.mem_offset);
            uint8_t* data = nullptr;
            size_t size = 0;
            if (frame.getData(&data, &size) == 0)
                there = camss::centreLevel(s.sensor, data, size, comparedPart(s.sensor));
        }
        if (ioctl(s.fd.get(), VIDIOC_QBUF, &buffer) < 0) break;
    }
    if (there > 0.0) {
        const double mine = level / mRoute.totalExposureNs();
        const double other = there / s.route.totalExposureNs();
        const double ratio = mActiveSensor == 0 ? other / mine : mine / other;
        mUltrawidePerMain += 0.3 * (std::clamp(ratio, 1.25, 5.0) - mUltrawidePerMain);
    }
    if (now - s.frameNs > 1000000000LL) {
        ALOGW("Stand-by sensor %d gives no frames", s.sensor);
        if (stopStandbyLocked()) mLensPolicy.failed(now);
        return;
    }
    if (s.route.follow(otherExposure(mRoute.totalExposureNs(), s.sensor),
                       otherExposure(mRoute.sceneExposureNs(), s.sensor),
                       sensorControl(mLatestReqSetting).evComp))
        s.steady = 0;
}

void ExternalCameraDeviceSession::abandonV4l2StreamLocked() {
    v4l2_buf_type capture_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    ioctl(mV4l2Fd.get(), VIDIOC_STREAMOFF, &capture_type);
    camss::GpuIsp::instance().releaseImports();
    mHw->release();
    for (auto& d : mDirect) d.recall(mHw.get());
    mV4l2Dmabufs.clear();
    v4l2_requestbuffers req_buffers{};
    req_buffers.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req_buffers.memory = V4L2_MEMORY_MMAP;
    if (ioctl(mV4l2Fd.get(), VIDIOC_REQBUFS, &req_buffers) < 0)
        ALOGE("%s: REQBUFS failed: %s", __FUNCTION__, strerror(errno));
    mV4L2BufferCount = 0;
    mV4l2Streaming = false;
    mV4l2StreamingSensor = -1;
}
int ExternalCameraDeviceSession::v4l2StreamOffLocked() {
    if (!mV4l2Streaming) {
        return OK;
    }

    {
        std::lock_guard<std::mutex> lk(mV4l2BufferLock);
        if (mNumDequeuedV4l2Buffers != 0) {
            ALOGE("%s: there are %zu inflight V4L buffers", __FUNCTION__, mNumDequeuedV4l2Buffers);
            return -1;
        }
    }
    mV4L2BufferCount = 0;

    // VIDIOC_STREAMOFF
    v4l2_buf_type capture_type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_STREAMOFF, &capture_type)) < 0) {
        ALOGE("%s: STREAMOFF failed: %s", __FUNCTION__, strerror(errno));
        return -errno;
    }

    // The GPU's imports and the dma-bufs go before the buffers are freed.
    camss::GpuIsp::instance().releaseImports();
    mHw->release();
    for (auto& d : mDirect) d.recall(mHw.get());
    mV4l2Dmabufs.clear();

    // VIDIOC_REQBUFS: clear buffers
    v4l2_requestbuffers req_buffers{};
    req_buffers.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req_buffers.memory = V4L2_MEMORY_MMAP;
    req_buffers.count = 0;
    if (TEMP_FAILURE_RETRY(ioctl(mV4l2Fd.get(), VIDIOC_REQBUFS, &req_buffers)) < 0) {
        ALOGE("%s: REQBUFS failed: %s", __FUNCTION__, strerror(errno));
        return -errno;
    }

    mV4l2Streaming = false;
    mV4l2StreamingSensor = -1;
    return OK;
}

void ExternalCameraDeviceSession::cleanupInflightFences(std::vector<int>& allFences,
                                                        size_t numFences) {
    for (size_t j = 0; j < numFences; j++) {
        sHandleImporter.closeFence(allFences[j]);
    }
}

void ExternalCameraDeviceSession::cleanupBuffersLocked(int id) {
    for (auto& pair : mCirculatingBuffers.at(id)) {
        sHandleImporter.freeBuffer(pair.second);
    }
    mCirculatingBuffers[id].clear();
    mCirculatingBuffers.erase(id);
}

void ExternalCameraDeviceSession::notifyShutter(int32_t frameNumber, nsecs_t shutterTs) {
    NotifyMsg msg;
    msg.set<NotifyMsg::Tag::shutter>(ShutterMsg{
            .frameNumber = frameNumber,
            .timestamp = shutterTs,
    });
    mCallback->notify({msg});
}
void ExternalCameraDeviceSession::notifyError(int32_t frameNumber, int32_t streamId, ErrorCode ec) {
    NotifyMsg msg;
    msg.set<NotifyMsg::Tag::error>(ErrorMsg{
            .frameNumber = frameNumber,
            .errorStreamId = streamId,
            .errorCode = ec,
    });
    mCallback->notify({msg});
}

void ExternalCameraDeviceSession::invokeProcessCaptureResultCallback(
        std::vector<CaptureResult>& results, bool tryWriteFmq) {
    if (mProcessCaptureResultLock.tryLock() != OK) {
        const nsecs_t NS_TO_SECOND = 1000000000;
        ALOGV("%s: previous call is not finished! waiting 1s...", __FUNCTION__);
        if (mProcessCaptureResultLock.timedLock(/* 1s */ NS_TO_SECOND) != OK) {
            ALOGE("%s: cannot acquire lock in 1s, cannot proceed", __FUNCTION__);
            return;
        }
    }
    if (tryWriteFmq && mResultMetadataQueue->availableToWrite() > 0) {
        for (CaptureResult& result : results) {
            CameraMetadata& md = result.result;
            if (!md.metadata.empty()) {
                if (mResultMetadataQueue->write(reinterpret_cast<int8_t*>(md.metadata.data()),
                                                md.metadata.size())) {
                    result.fmqResultSize = md.metadata.size();
                    md.metadata.resize(0);
                } else {
                    ALOGW("%s: couldn't utilize fmq, fall back to hwbinder", __FUNCTION__);
                    result.fmqResultSize = 0;
                }
            } else {
                result.fmqResultSize = 0;
            }
        }
    }
    auto status = mCallback->processCaptureResult(results);
    if (!status.isOk()) {
        ALOGE("%s: processCaptureResult ERROR : %d:%d", __FUNCTION__, status.getExceptionCode(),
              status.getServiceSpecificError());
    }

    mProcessCaptureResultLock.unlock();
}

int ExternalCameraDeviceSession::waitForV4L2BufferReturnLocked(std::unique_lock<std::mutex>& lk) {
    ATRACE_CALL();
    auto timeout = std::chrono::seconds(kBufferWaitTimeoutSec);
    mLock.unlock();
    auto st = mV4L2BufferReturned.wait_for(lk, timeout);
    // Here we introduce an order where mV4l2BufferLock is acquired before mLock, while
    // the normal lock acquisition order is reversed. This is fine because in most of
    // cases we are protected by mInterfaceLock. The only thread that can cause deadlock
    // is the OutputThread, where we do need to make sure we don't acquire mLock then
    // mV4l2BufferLock
    mLock.lock();
    if (st == std::cv_status::timeout) {
        ALOGE("%s: wait for V4L2 buffer return timeout!", __FUNCTION__);
        return -1;
    }
    return 0;
}

bool ExternalCameraDeviceSession::supportOfflineLocked(int32_t) {
    return false;
}

bool ExternalCameraDeviceSession::canDropRequest(const std::vector<int32_t>& offlineStreams,
                                                 std::shared_ptr<HalRequest> halReq) {
    for (const auto& buffer : halReq->buffers) {
        for (auto offlineStreamId : offlineStreams) {
            if (buffer.streamId == offlineStreamId) {
                return false;
            }
        }
    }
    // Only drop a request completely if it has no offline output
    return true;
}

void ExternalCameraDeviceSession::fillOfflineSessionInfo(
        const std::vector<int32_t>& offlineStreams,
        std::deque<std::shared_ptr<HalRequest>>& offlineReqs,
        const std::map<int, CirculatingBuffers>& circulatingBuffers,
        CameraOfflineSessionInfo* info) {
    if (info == nullptr) {
        ALOGE("%s: output info must not be null!", __FUNCTION__);
        return;
    }

    info->offlineStreams.resize(offlineStreams.size());
    info->offlineRequests.resize(offlineReqs.size());

    // Fill in offline reqs and count outstanding buffers
    for (size_t i = 0; i < offlineReqs.size(); i++) {
        info->offlineRequests[i].frameNumber = offlineReqs[i]->frameNumber;
        info->offlineRequests[i].pendingStreams.resize(offlineReqs[i]->buffers.size());
        for (size_t bIdx = 0; bIdx < offlineReqs[i]->buffers.size(); bIdx++) {
            int32_t streamId = offlineReqs[i]->buffers[bIdx].streamId;
            info->offlineRequests[i].pendingStreams[bIdx] = streamId;
        }
    }

    for (size_t i = 0; i < offlineStreams.size(); i++) {
        int32_t streamId = offlineStreams[i];
        info->offlineStreams[i].id = streamId;
        // outstanding buffers are 0 since we are doing hal buffer management and
        // offline session will ask for those buffers later
        info->offlineStreams[i].numOutstandingBuffers = 0;
        const CirculatingBuffers& bufIdMap = circulatingBuffers.at(streamId);
        info->offlineStreams[i].circulatingBufferIds.resize(bufIdMap.size());
        size_t bIdx = 0;
        for (const auto& pair : bufIdMap) {
            // Fill in bufferId
            info->offlineStreams[i].circulatingBufferIds[bIdx++] = pair.first;
        }
    }
}

Status ExternalCameraDeviceSession::isStreamCombinationSupported(
        const StreamConfiguration& config, const std::vector<SupportedV4L2Format>& supportedFormats,
        const ExternalCameraConfig& devCfg) {
    if (config.operationMode != StreamConfigurationMode::NORMAL_MODE) {
        ALOGE("%s: unsupported operation mode: %d", __FUNCTION__, config.operationMode);
        return Status::ILLEGAL_ARGUMENT;
    }

    if (config.streams.size() == 0) {
        ALOGE("%s: cannot configure zero stream", __FUNCTION__);
        return Status::ILLEGAL_ARGUMENT;
    }

    int numRawStream = 0;
    int numProcessedStream = 0;
    int numStallStream = 0;
    for (const auto& stream : config.streams) {
        // Check if the format/width/height combo is supported
        if (!isSupported(stream, supportedFormats, devCfg)) {
            return Status::ILLEGAL_ARGUMENT;
        }
        if (stream.format == PixelFormat::RAW16) {
            numRawStream++;
        } else if (stream.format == PixelFormat::BLOB) {
            numStallStream++;
        } else {
            numProcessedStream++;
        }
    }

    if (numRawStream > kMaxRawStream) {
        ALOGE("%s: too many raw streams (expect <= %d, got %d)", __FUNCTION__,
              kMaxRawStream, numRawStream);
        return Status::ILLEGAL_ARGUMENT;
    }

    if (numProcessedStream > kMaxProcessedStream) {
        ALOGE("%s: too many processed streams (expect <= %d, got %d)", __FUNCTION__,
              kMaxProcessedStream, numProcessedStream);
        return Status::ILLEGAL_ARGUMENT;
    }

    if (numStallStream > kMaxStallStream) {
        ALOGE("%s: too many stall streams (expect <= %d, got %d)", __FUNCTION__, kMaxStallStream,
              numStallStream);
        return Status::ILLEGAL_ARGUMENT;
    }

    return Status::OK;
}
void ExternalCameraDeviceSession::updateBufferCaches(
        const std::vector<BufferCache>& cachesToRemove) {
    Mutex::Autolock _l(mCbsLock);
    for (auto& cache : cachesToRemove) {
        auto cbsIt = mCirculatingBuffers.find(cache.streamId);
        if (cbsIt == mCirculatingBuffers.end()) {
            // The stream could have been removed
            continue;
        }
        CirculatingBuffers& cbs = cbsIt->second;
        auto it = cbs.find(cache.bufferId);
        if (it != cbs.end()) {
            sHandleImporter.freeBuffer(it->second);
            cbs.erase(it);
        } else {
            ALOGE("%s: stream %d buffer %" PRIu64 " is not cached", __FUNCTION__, cache.streamId,
                  cache.bufferId);
        }
    }
}

Status ExternalCameraDeviceSession::processCaptureRequestError(
        const std::shared_ptr<HalRequest>& req, std::vector<NotifyMsg>* outMsgs,
        std::vector<CaptureResult>* outResults) {
    ATRACE_CALL();
    returnFrame(req);

    if (outMsgs == nullptr) {
        notifyShutter(req->frameNumber, req->shutterTs);
        notifyError(/*frameNum*/ req->frameNumber, /*stream*/ -1, ErrorCode::ERROR_REQUEST);
    } else {
        NotifyMsg shutter;
        shutter.set<NotifyMsg::Tag::shutter>(
                ShutterMsg{.frameNumber = req->frameNumber, .timestamp = req->shutterTs});

        NotifyMsg error;
        error.set<NotifyMsg::Tag::error>(ErrorMsg{.frameNumber = req->frameNumber,
                                                  .errorStreamId = -1,
                                                  .errorCode = ErrorCode::ERROR_REQUEST});
        outMsgs->push_back(shutter);
        outMsgs->push_back(error);
    }

    // Fill output buffers
    CaptureResult result;
    result.frameNumber = req->frameNumber;
    result.partialResult = 1;
    result.inputBuffer.streamId = -1;
    result.outputBuffers.resize(req->buffers.size());
    for (size_t i = 0; i < req->buffers.size(); i++) {
        result.outputBuffers[i].streamId = req->buffers[i].streamId;
        result.outputBuffers[i].bufferId = req->buffers[i].bufferId;
        result.outputBuffers[i].status = BufferStatus::ERROR;
        if (req->buffers[i].acquireFence >= 0) {
            // numFds = 0 for error
            native_handle_t* handle = native_handle_create(/*numFds*/ 0, /*numInts*/ 0);
            result.outputBuffers[i].releaseFence = android::dupToAidl(handle);
            native_handle_delete(handle);
        }
    }

    // update inflight records
    {
        std::lock_guard<std::mutex> lk(mInflightFramesLock);
        mInflightFrames.erase(req->frameNumber);
    }

    if (outResults == nullptr) {
        // Callback into framework
        std::vector<CaptureResult> results(1);
        results[0] = std::move(result);
        invokeProcessCaptureResultCallback(results, /* tryWriteFmq */ true);
        freeReleaseFences(results);
    } else {
        outResults->push_back(std::move(result));
    }
    return Status::OK;
}

void ExternalCameraDeviceSession::returnFrame(const std::shared_ptr<HalRequest>& req) {
    if (!req->frameIn) return;
    enqueueV4l2Frame(std::static_pointer_cast<V4L2Frame>(req->frameIn));
    req->frameIn.reset();
}

Status ExternalCameraDeviceSession::processCaptureResult(std::shared_ptr<HalRequest>& req) {
    ATRACE_CALL();
    returnFrame(req);

    // NotifyShutter
    notifyShutter(req->frameNumber, req->shutterTs);

    // Fill output buffers;
    std::vector<CaptureResult> results(1);
    CaptureResult& result = results[0];
    result.frameNumber = req->frameNumber;
    result.partialResult = 1;
    result.inputBuffer.streamId = -1;
    result.outputBuffers.resize(req->buffers.size());
    for (size_t i = 0; i < req->buffers.size(); i++) {
        result.outputBuffers[i].streamId = req->buffers[i].streamId;
        result.outputBuffers[i].bufferId = req->buffers[i].bufferId;
        if (req->buffers[i].fenceTimeout) {
            result.outputBuffers[i].status = BufferStatus::ERROR;
            if (req->buffers[i].acquireFence >= 0) {
                native_handle_t* handle = native_handle_create(/*numFds*/ 1, /*numInts*/ 0);
                handle->data[0] = req->buffers[i].acquireFence;
                result.outputBuffers[i].releaseFence = android::dupToAidl(handle);
                native_handle_delete(handle);
            }
            notifyError(req->frameNumber, req->buffers[i].streamId, ErrorCode::ERROR_BUFFER);
        } else {
            result.outputBuffers[i].status = BufferStatus::OK;
            // TODO: refactor
            if (req->buffers[i].acquireFence >= 0) {
                native_handle_t* handle = native_handle_create(/*numFds*/ 1, /*numInts*/ 0);
                handle->data[0] = req->buffers[i].acquireFence;
                result.outputBuffers[i].releaseFence = android::dupToAidl(handle);
                native_handle_delete(handle);
            }
        }
    }

    // Fill capture result metadata
    fillCaptureResult(req->setting, req->shutterTs, req->ae, req->af,
                      req->isLogicalRear ? req->activeSensor : -1);
    const camera_metadata_t* rawResult = req->setting.getAndLock();
    convertToAidl(rawResult, &result.result);
    req->setting.unlock(rawResult);

    // update inflight records
    {
        std::lock_guard<std::mutex> lk(mInflightFramesLock);
        mInflightFrames.erase(req->frameNumber);
    }

    // Callback into framework
    invokeProcessCaptureResultCallback(results, /* tryWriteFmq */ true);
    freeReleaseFences(results);
    return Status::OK;
}

ssize_t ExternalCameraDeviceSession::getJpegBufferSize(int32_t width, int32_t height) const {
    // Constant from camera3.h
    const ssize_t kMinJpegBufferSize = 256 * 1024 + sizeof(CameraBlob);
    // Get max jpeg size (area-wise).
    if (mMaxJpegResolution.width == 0) {
        ALOGE("%s: No supported JPEG stream", __FUNCTION__);
        return BAD_VALUE;
    }

    // Get max jpeg buffer size
    ssize_t maxJpegBufferSize = 0;
    camera_metadata_ro_entry jpegBufMaxSize = mCameraCharacteristics.find(ANDROID_JPEG_MAX_SIZE);
    if (jpegBufMaxSize.count == 0) {
        ALOGE("%s: Can't find maximum JPEG size in static metadata!", __FUNCTION__);
        return BAD_VALUE;
    }
    maxJpegBufferSize = jpegBufMaxSize.data.i32[0];

    if (maxJpegBufferSize <= kMinJpegBufferSize) {
        ALOGE("%s: ANDROID_JPEG_MAX_SIZE (%zd) <= kMinJpegBufferSize (%zd)", __FUNCTION__,
              maxJpegBufferSize, kMinJpegBufferSize);
        return BAD_VALUE;
    }

    // Calculate final jpeg buffer size for the given resolution.
    float scaleFactor =
            ((float)(width * height)) / (mMaxJpegResolution.width * mMaxJpegResolution.height);
    ssize_t jpegBufferSize =
            scaleFactor * (maxJpegBufferSize - kMinJpegBufferSize) + kMinJpegBufferSize;
    if (jpegBufferSize > maxJpegBufferSize) {
        jpegBufferSize = maxJpegBufferSize;
    }

    return jpegBufferSize;
}
binder_status_t ExternalCameraDeviceSession::dump(int fd, const char** /*args*/,
                                                  uint32_t /*numArgs*/) {
    bool intfLocked = tryLock(mInterfaceLock);
    if (!intfLocked) {
        dprintf(fd, "!! ExternalCameraDeviceSession interface may be deadlocked !!\n");
    }

    if (isClosed()) {
        dprintf(fd, "External camera %s is closed\n", mCameraId.c_str());
        if (intfLocked) mInterfaceLock.unlock();
        return STATUS_OK;
    }

    bool streaming = false;
    size_t v4L2BufferCount = 0;
    SupportedV4L2Format streamingFmt;
    {
        bool sessionLocked = tryLock(mLock);
        if (!sessionLocked) {
            dprintf(fd, "!! ExternalCameraDeviceSession mLock may be deadlocked !!\n");
        }
        streaming = mV4l2Streaming;
        streamingFmt = mV4l2StreamingFmt;
        v4L2BufferCount = mV4L2BufferCount;

        if (sessionLocked) {
            mLock.unlock();
        }
    }

    std::unordered_set<uint32_t> inflightFrames;
    {
        bool iffLocked = tryLock(mInflightFramesLock);
        if (!iffLocked) {
            dprintf(fd,
                    "!! ExternalCameraDeviceSession mInflightFramesLock may be deadlocked !!\n");
        }
        inflightFrames = mInflightFrames;
        if (iffLocked) {
            mInflightFramesLock.unlock();
        }
    }

    dprintf(fd, "External camera %s V4L2 FD %d, cropping type %s, %s\n", mCameraId.c_str(),
            mV4l2Fd.get(), (mCroppingType == VERTICAL) ? "vertical" : "horizontal",
            streaming ? "streaming" : "not streaming");

    if (streaming) {
        // TODO: dump fps later
        dprintf(fd, "Current V4L2 format %c%c%c%c %dx%d @ %ffps\n", streamingFmt.fourcc & 0xFF,
                (streamingFmt.fourcc >> 8) & 0xFF, (streamingFmt.fourcc >> 16) & 0xFF,
                (streamingFmt.fourcc >> 24) & 0xFF, streamingFmt.width, streamingFmt.height,
                mV4l2StreamingFps);

        size_t numDequeuedV4l2Buffers = 0;
        {
            std::lock_guard<std::mutex> lk(mV4l2BufferLock);
            numDequeuedV4l2Buffers = mNumDequeuedV4l2Buffers;
        }
        dprintf(fd, "V4L2 buffer queue size %zu, dequeued %zu\n", v4L2BufferCount,
                numDequeuedV4l2Buffers);
    }
    if (mCfg.isLogicalRear) {
        static const char* const kStates[] = {"off", "starting", "streaming", "stopping"};
        dprintf(fd, "Rear sensor %d shown, stand-by sensor %s, ultrawide needs %.2fx\n",
                mActiveSensor, kStates[static_cast<int>(mStandbyState.load())], mUltrawidePerMain);
    }

    dprintf(fd, "In-flight frames (not sorted):");
    for (const auto& frameNumber : inflightFrames) {
        dprintf(fd, "%d, ", frameNumber);
    }
    dprintf(fd, "\n");
    mOutputThread->dump(fd);
    dprintf(fd, "\n");

    if (intfLocked) {
        mInterfaceLock.unlock();
    }

    return STATUS_OK;
}

// Start ExternalCameraDeviceSession::BufferRequestThread functions
ExternalCameraDeviceSession::BufferRequestThread::BufferRequestThread(
        std::weak_ptr<OutputThreadInterface> parent,
        std::shared_ptr<ICameraDeviceCallback> callbacks)
    : mParent(parent), mCallbacks(callbacks) {}

int ExternalCameraDeviceSession::BufferRequestThread::requestBufferStart(
        const std::vector<HalStreamBuffer>& bufReqs, std::map<int, int> more) {
    if (bufReqs.empty()) {
        ALOGE("%s: bufReqs is empty!", __FUNCTION__);
        return -1;
    }

    {
        std::lock_guard<std::mutex> lk(mLock);
        if (mRequestingBuffer) {
            ALOGE("%s: BufferRequestThread does not support more than one concurrent request!",
                  __FUNCTION__);
            return -1;
        }

        mBufferReqs = bufReqs;
        mMoreBuffers.clear();
        mMore = std::move(more);
        mRequestingBuffer = true;
    }
    mRequestCond.notify_one();
    return 0;
}

int ExternalCameraDeviceSession::BufferRequestThread::waitForBufferRequestDone(
        std::vector<HalStreamBuffer>* outBufReqs, std::vector<HalStreamBuffer>* more) {
    std::unique_lock<std::mutex> lk(mLock);
    if (!mRequestingBuffer) {
        ALOGE("%s: no pending buffer request!", __FUNCTION__);
        return -1;
    }

    if (mPendingReturnBufferReqs.empty()) {
        std::chrono::milliseconds timeout = std::chrono::milliseconds(kReqProcTimeoutMs);
        auto st = mRequestDoneCond.wait_for(lk, timeout);
        if (st == std::cv_status::timeout) {
            mRequestingBuffer = false;
            ALOGE("%s: wait for buffer request finish timeout!", __FUNCTION__);
            return -1;
        }

        if (mPendingReturnBufferReqs.empty()) {
            mRequestingBuffer = false;
            ALOGE("%s: cameraservice did not return any buffers!", __FUNCTION__);
            return -1;
        }
    }
    mRequestingBuffer = false;
    *outBufReqs = std::move(mPendingReturnBufferReqs);
    mPendingReturnBufferReqs.clear();
    *more = std::move(mMoreBuffers);
    mMoreBuffers.clear();
    return 0;
}

void ExternalCameraDeviceSession::BufferRequestThread::waitForNextRequest() {
    ATRACE_CALL();
    std::unique_lock<std::mutex> lk(mLock);
    int waitTimes = 0;
    while (mBufferReqs.empty()) {
        if (exitPending()) {
            return;
        }
        auto timeout = std::chrono::milliseconds(kReqWaitTimeoutMs);
        auto st = mRequestCond.wait_for(lk, timeout);
        if (st == std::cv_status::timeout) {
            waitTimes++;
            if (waitTimes == kReqWaitTimesWarn) {
                // BufferRequestThread just wait forever for new buffer request
                // But it will print some periodic warning indicating it's waiting
                ALOGV("%s: still waiting for new buffer request", __FUNCTION__);
                waitTimes = 0;
            }
        }
    }

    // Fill in BufferRequest
    mHalBufferReqs.resize(mBufferReqs.size());
    for (size_t i = 0; i < mHalBufferReqs.size(); i++) {
        mHalBufferReqs[i].streamId = mBufferReqs[i].streamId;
        const auto more = mMore.find(mBufferReqs[i].streamId);
        mHalBufferReqs[i].numBuffersRequested = 1 + (more == mMore.end() ? 0 : more->second);
    }
}

// 0, or -EINVAL if the buffer can't be used.
int ExternalCameraDeviceSession::BufferRequestThread::importOne(
        const std::shared_ptr<OutputThreadInterface>& parent, const StreamBuffer& from,
        HalStreamBuffer* to) {
    to->bufferId = from.bufferId;
    native_handle_t* h = makeFromAidl(from.buffer);
    const Status s = parent->importBuffer(to->streamId, from.bufferId, h, /*out*/ &to->bufPtr);
    native_handle_delete(h);
    if (s != Status::OK) {
        ALOGE("%s: stream %d import buffer failed!", __FUNCTION__, to->streamId);
        return -EINVAL;
    }
    h = makeFromAidl(from.acquireFence);
    const bool ok = sHandleImporter.importFence(h, to->acquireFence);
    native_handle_delete(h);
    if (!ok) ALOGE("%s: stream %d import fence failed!", __FUNCTION__, to->streamId);
    return ok ? 0 : -EINVAL;
}

bool ExternalCameraDeviceSession::BufferRequestThread::threadLoop() {
    waitForNextRequest();
    if (exitPending()) {
        mBufferReqs.clear();
        mRequestDoneCond.notify_one();
        return false;
    }

    ATRACE_BEGIN("AIDL requestStreamBuffers");
    BufferRequestStatus status;
    std::vector<StreamBufferRet> bufRets;
    ScopedAStatus ret = mCallbacks->requestStreamBuffers(mHalBufferReqs, &bufRets, &status);
    if (!ret.isOk()) {
        ALOGE("%s: Transaction error: %d:%d", __FUNCTION__, ret.getExceptionCode(),
              ret.getServiceSpecificError());
        mBufferReqs.clear();
        mRequestDoneCond.notify_one();
        return false;
    }

    std::unique_lock<std::mutex> lk(mLock);
    if (status == BufferRequestStatus::OK || status == BufferRequestStatus::FAILED_PARTIAL) {
        if (bufRets.size() != mHalBufferReqs.size()) {
            ALOGE("%s: expect %zu buffer requests returned, only got %zu", __FUNCTION__,
                  mHalBufferReqs.size(), bufRets.size());
            mBufferReqs.clear();
            lk.unlock();
            mRequestDoneCond.notify_one();
            return false;
        }

        auto parent = mParent.lock();
        if (parent == nullptr) {
            ALOGE("%s: session has been disconnected!", __FUNCTION__);
            mBufferReqs.clear();
            lk.unlock();
            mRequestDoneCond.notify_one();
            return false;
        }

        std::vector<int> importedFences;
        importedFences.resize(bufRets.size());
        bool hasError = false;
        for (size_t i = 0; i < bufRets.size(); i++) {
            int streamId = bufRets[i].streamId;
            switch (bufRets[i].val.getTag()) {
                case StreamBuffersVal::Tag::error:
                    continue;
                case StreamBuffersVal::Tag::buffers: {
                    const std::vector<StreamBuffer>& hBufs =
                            bufRets[i].val.get<StreamBuffersVal::Tag::buffers>();
                    if (hBufs.size() != static_cast<size_t>(mHalBufferReqs[i].numBuffersRequested)) {
                        ALOGE("%s: expect %d buffers returned, got %zu!", __FUNCTION__,
                              mHalBufferReqs[i].numBuffersRequested, hBufs.size());
                        hasError = true;
                        break;
                    }
                    for (size_t b = 0; b < hBufs.size() && !hasError; ++b) {
                        HalStreamBuffer buffer = mBufferReqs[i];
                        lk.unlock();
                        const int fence = importOne(parent, hBufs[b], &buffer);
                        lk.lock();
                        if (fence == -EINVAL) {
                            cleanupInflightFences(importedFences, i);
                            hasError = true;
                        } else if (b == 0) {
                            mBufferReqs[i] = buffer;
                            importedFences[i] = buffer.acquireFence;
                        } else {
                            mMoreBuffers.push_back(buffer);
                        }
                    }
                } break;
                default:
                    ALOGE("%s: Unknown StreamBuffersVal!", __FUNCTION__);
                    hasError = true;
                    break;
            }
            if (hasError) {
                mBufferReqs.clear();
                lk.unlock();
                mRequestDoneCond.notify_one();
                return true;
            }
        }
    } else {
        ALOGE("%s: requestStreamBuffers call failed!", __FUNCTION__);
        mBufferReqs.clear();
        lk.unlock();
        mRequestDoneCond.notify_one();
        return true;
    }

    mPendingReturnBufferReqs = std::move(mBufferReqs);
    mBufferReqs.clear();

    lk.unlock();
    mRequestDoneCond.notify_one();
    return true;
}

// End ExternalCameraDeviceSession::BufferRequestThread functions

// Start ExternalCameraDeviceSession::OutputThread functions

ExternalCameraDeviceSession::OutputThread::OutputThread(
        std::weak_ptr<OutputThreadInterface> parent, CroppingType ct,
        const common::V1_0::helper::CameraMetadata& chars,
        std::shared_ptr<BufferRequestThread> bufReqThread)
    : mParent(parent),
      mCroppingType(ct),
      mCameraCharacteristics(chars),
      mBufferRequestThread(bufReqThread) {}

ExternalCameraDeviceSession::OutputThread::~OutputThread() {
    {
        std::lock_guard<std::mutex> lk(mFinishLock);
        mFinishExit = true;
    }
    mFinishCond.notify_all();
    if (mFinisher.joinable()) mFinisher.join();
    unmapOutputs();
}

Status ExternalCameraDeviceSession::OutputThread::allocateIntermediateBuffers(
        const Size& v4lSize, const Size& thumbSize, const std::vector<Stream>& streams,
        uint32_t blobBufferSize) {
    unmapOutputs();  // the streams have changed
    std::lock_guard<std::mutex> lk(mBufferLock);
    if (!mScaledYu12Frames.empty()) {
        ALOGE("%s: intermediate buffer pool has %zu inflight buffers! (expect 0)", __FUNCTION__,
              mScaledYu12Frames.size());
        return Status::INTERNAL_ERROR;
    }

    // Allocating intermediate YU12 frame
    if (mYu12Frame == nullptr || mYu12Frame->mWidth != v4lSize.width ||
        mYu12Frame->mHeight != v4lSize.height) {
        mYu12Frame.reset();
        mYu12Frame = std::make_shared<AllocatedFrame>(v4lSize.width, v4lSize.height);
        int ret = mYu12Frame->allocate(&mYu12FrameLayout);
        if (ret != 0) {
            ALOGE("%s: allocating YU12 frame failed!", __FUNCTION__);
            return Status::INTERNAL_ERROR;
        }
    }

    // Allocating intermediate YU12 thumbnail frame
    if (mYu12ThumbFrame == nullptr || mYu12ThumbFrame->mWidth != thumbSize.width ||
        mYu12ThumbFrame->mHeight != thumbSize.height) {
        mYu12ThumbFrame.reset();
        mYu12ThumbFrame = std::make_shared<AllocatedFrame>(thumbSize.width, thumbSize.height);
        int ret = mYu12ThumbFrame->allocate(&mYu12ThumbFrameLayout);
        if (ret != 0) {
            ALOGE("%s: allocating YU12 thumb frame failed!", __FUNCTION__);
            return Status::INTERNAL_ERROR;
        }
    }

    // Allocating scaled buffers
    for (const auto& stream : streams) {
        if (stream.format == PixelFormat::RAW16) {
            continue;  // RAW16 unpacks directly from the V4L2 RAW10 buffer
        }
        Size sz = {stream.width, stream.height};
        // Also at the frame's own size: with digital zoom that output is scaled too.
        if (stream.format == PixelFormat::BLOB &&
            (sz.width > std::max(v4lSize.width, maxPreview.width) ||
             sz.height > std::max(v4lSize.height, maxPreview.height))) {
            continue;  // Full-size JPEG on every sensor: taken from mFullFrame
        }
        if (mIntermediateBuffers.count(sz) == 0) {
            // Create new intermediate buffer
            std::shared_ptr<AllocatedFrame> buf =
                    std::make_shared<AllocatedFrame>(stream.width, stream.height);
            int ret = buf->allocate();
            if (ret != 0) {
                ALOGE("%s: allocating intermediate YU12 frame %dx%d failed!", __FUNCTION__,
                      stream.width, stream.height);
                return Status::INTERNAL_ERROR;
            }
            mIntermediateBuffers[sz] = buf;
        }
    }

    // Remove unconfigured buffers
    auto it = mIntermediateBuffers.begin();
    while (it != mIntermediateBuffers.end()) {
        bool configured = false;
        auto sz = it->first;
        for (const auto& stream : streams) {
            if (stream.width == sz.width && stream.height == sz.height) {
                configured = true;
                break;
            }
        }
        if (configured) {
            it++;
        } else {
            it = mIntermediateBuffers.erase(it);
        }
    }

    // Sensor-size frame for full-size JPEGs, only while such a stream is configured.
    // On the logical camera a JPEG can fit the main sensor's preview frame but
    // not the ultrawide's.
    bool needFull = false;
    for (const auto& stream : streams) {
        needFull |= stream.format == PixelFormat::BLOB &&
                    (stream.width > std::min(v4lSize.width, minPreview.width) ||
                     stream.height > std::min(v4lSize.height, minPreview.height));
    }
    mNeedFull = needFull;
    if (!needFull) {
        for (auto& other : mOtherFrames) other.second.full.reset();
    }
    if (!needFull || fullSize.width <= 0 || fullSize.height <= 0) {
        mFullFrame.reset();
    } else if (mFullFrame == nullptr || mFullFrame->mWidth != fullSize.width ||
               mFullFrame->mHeight != fullSize.height) {
        mFullFrame = std::make_shared<AllocatedFrame>(fullSize.width, fullSize.height);
        if (mFullFrame->allocate() != 0) {
            ALOGE("%s: allocating full-size frame %dx%d failed!", __FUNCTION__, fullSize.width,
                  fullSize.height);
            mFullFrame.reset();
            return Status::INTERNAL_ERROR;
        }
    }

    // Allocate mute test pattern frame
    mMuteTestPatternFrame.resize(mYu12Frame->mWidth * mYu12Frame->mHeight * 3);

    mBlobBufferSize = blobBufferSize;
    return Status::OK;
}

Status ExternalCameraDeviceSession::OutputThread::submitRequest(
        const std::shared_ptr<HalRequest>& req) {
    std::unique_lock<std::mutex> lk(mRequestListLock);
    mRequestList.push_back(req);
    lk.unlock();
    mRequestCond.notify_one();
    return Status::OK;
}

void ExternalCameraDeviceSession::OutputThread::SensorFrames::allocate(int sensor, bool withFull) {
    const auto& m = camss::mode(sensor);
    if (preview == nullptr) {
        preview = std::make_shared<AllocatedFrame>(m.width / 2, m.height / 2);
        if (preview->allocate(&layout) != 0)
            ALOGE("%s: allocating %ux%u YU12 frame failed", __FUNCTION__, m.width / 2, m.height / 2);
    }
    if (withFull && full == nullptr) {
        full = std::make_shared<AllocatedFrame>(m.width, m.height);
        if (full->allocate() != 0) {
            ALOGE("%s: allocating %ux%u full frame failed", __FUNCTION__, m.width, m.height);
            full.reset();
        }
    }
}

void ExternalCameraDeviceSession::OutputThread::prepareSensor(int sensor) {
    SensorFrames frames;
    bool withFull;
    {
        std::lock_guard<std::mutex> lk(mBufferLock);
        if (sensor == mFrameSensor) return;
        frames = mOtherFrames[sensor];
        withFull = mNeedFull;
    }
    frames.allocate(sensor, withFull);  // slow, so without the lock
    std::lock_guard<std::mutex> lk(mBufferLock);
    if (sensor != mFrameSensor) mOtherFrames[sensor] = frames;
}

void ExternalCameraDeviceSession::OutputThread::useSensor(int sensor) {
    std::lock_guard<std::mutex> lk(mBufferLock);
    useSensorLocked(sensor);
}

void ExternalCameraDeviceSession::OutputThread::useSensorLocked(int sensor, double lightNs) {
    const double before = std::exchange(mLightNs, lightNs);
    if (sensor == mFrameSensor) return;
    if (mFrameSensor >= 0) {
        mPreview.changeSensor(before > 0.0 && lightNs > 0.0 ? lightNs / before : 1.0);
        mOtherFrames[mFrameSensor] = SensorFrames{mYu12Frame, mFullFrame, mYu12FrameLayout};
    }
    // Keep mIntermediateBuffers: it holds per-stream output scratch buffers
    // populated in configureStreams(), which remain valid across sensor switches.
    mScaledYu12Frames.clear();
    SensorFrames frames = mOtherFrames[sensor];
    mOtherFrames.erase(sensor);
    frames.allocate(sensor, mNeedFull);
    mYu12Frame = frames.preview;
    mYu12FrameLayout = frames.layout;
    mFullFrame = frames.full;
    const auto& m = camss::mode(sensor);
    fullSize = {static_cast<int32_t>(m.width), static_cast<int32_t>(m.height)};
    mFrameSensor = sensor;
}

void ExternalCameraDeviceSession::OutputThread::flush() {
    ATRACE_CALL();
    auto parent = mParent.lock();
    if (parent == nullptr) {
        ALOGE("%s: session has been disconnected!", __FUNCTION__);
        return;
    }

    std::unique_lock<std::mutex> lk(mRequestListLock);
    std::list<std::shared_ptr<HalRequest>> reqs = std::move(mRequestList);
    mRequestList.clear();
    if (!mRequestDoneCond.wait_for(lk, std::chrono::seconds(kFlushWaitTimeoutSec),
                                   [this] { return mProcessingRequests == 0; }))
        ALOGE("%s: wait for inflight request finish timeout!", __FUNCTION__);

    ALOGV("%s: flushing inflight requests", __FUNCTION__);
    lk.unlock();
    for (const auto& req : reqs) {
        parent->processCaptureRequestError(req);
    }
}

void ExternalCameraDeviceSession::OutputThread::dump(int fd) {
    std::lock_guard<std::mutex> lk(mRequestListLock);
    if (mProcessingRequests) {
        dprintf(fd, "OutputThread processing %d frames, the last is %d\n", mProcessingRequests,
                mProcessingFrameNumber);
    } else {
        dprintf(fd, "OutputThread not processing any frames\n");
    }
    dprintf(fd, "OutputThread request list contains frame: ");
    for (const auto& req : mRequestList) {
        dprintf(fd, "%d, ", req->frameNumber);
    }
    dprintf(fd, "\n");
}

void ExternalCameraDeviceSession::OutputThread::setExifMakeModel(const std::string& make,
                                                                 const std::string& model) {
    mExifMake = make;
    mExifModel = model;
}

std::list<std::shared_ptr<HalRequest>>
ExternalCameraDeviceSession::OutputThread::switchToOffline() {
    ATRACE_CALL();
    auto parent = mParent.lock();
    if (parent == nullptr) {
        ALOGE("%s: session has been disconnected!", __FUNCTION__);
        return {};
    }

    std::unique_lock<std::mutex> lk(mRequestListLock);
    std::list<std::shared_ptr<HalRequest>> reqs = std::move(mRequestList);
    mRequestList.clear();
    if (!mRequestDoneCond.wait_for(lk, std::chrono::seconds(kFlushWaitTimeoutSec),
                                   [this] { return mProcessingRequests == 0; }))
        ALOGE("%s: wait for inflight request finish timeout!", __FUNCTION__);
    lk.unlock();
    clearIntermediateBuffers();
    ALOGV("%s: returning %zu request for offline processing", __FUNCTION__, reqs.size());
    return reqs;
}

int ExternalCameraDeviceSession::OutputThread::requestBufferStart(
        const std::vector<HalStreamBuffer>& bufs) {
    if (mBufferRequestThread == nullptr) {
        return 0;
    }
    std::map<int, int> more;
    for (int i = 0; direct && i < 2; ++i)
        if (const int n = direct[i].more()) more[direct[i].stream()] = n;
    return mBufferRequestThread->requestBufferStart(bufs, std::move(more));
}

int ExternalCameraDeviceSession::OutputThread::waitForBufferRequestDone(
        std::vector<HalStreamBuffer>* outBufs) {
    if (mBufferRequestThread == nullptr) {
        return 0;
    }
    std::vector<HalStreamBuffer> got, more;
    const int res = mBufferRequestThread->waitForBufferRequestDone(&got, &more);
    if (res != 0) return res;
    const auto keep = [this](const HalStreamBuffer& b) { direct[b.streamId == direct[1].stream()].add(b); };
    // A buffer that came with the frame stays; the one received is for a frame to come.
    for (size_t i = 0; i < got.size() && i < outBufs->size(); ++i) {
        if (!(*outBufs)[i].held)
            (*outBufs)[i] = got[i];
        else if (got[i].bufPtr)
            keep(got[i]);
    }
    for (const auto& b : more) keep(b);
    return 0;
}

void ExternalCameraDeviceSession::OutputThread::waitForNextRequest(
        std::shared_ptr<HalRequest>* out) {
    ATRACE_CALL();
    if (out == nullptr) {
        ALOGE("%s: out is null", __FUNCTION__);
        return;
    }

    std::unique_lock<std::mutex> lk(mRequestListLock);
    int waitTimes = 0;
    while (mRequestList.empty()) {
        if (exitPending()) {
            return;
        }
        auto timeout = std::chrono::milliseconds(kReqWaitTimeoutMs);
        auto st = mRequestCond.wait_for(lk, timeout);
        if (st == std::cv_status::timeout) {
            waitTimes++;
            if (waitTimes == 4) {
                lk.unlock();
                if (auto parent = mParent.lock()) parent->idle();
                lk.lock();
            }
            if (waitTimes == kReqWaitTimesMax) {
                // no new request, return
                return;
            }
        }
    }
    *out = mRequestList.front();
    mRequestList.pop_front();
    ++mProcessingRequests;
    mProcessingFrameNumber = (*out)->frameNumber;
}

void ExternalCameraDeviceSession::OutputThread::signalRequestDone() {
    std::unique_lock<std::mutex> lk(mRequestListLock);
    --mProcessingRequests;
    lk.unlock();
    mRequestDoneCond.notify_all();
}

namespace {
// The camera pipeline produces full-range (JFIF) YUV, which is what JPEG and
// YUV_420_888 readers expect. Outputs with no full-range dataspace (preview and
// encoder surfaces use UNKNOWN) are given the limited range the display and
// video encoders assume, as before.
bool isFullRangeOutput(const HalStreamBuffer& buf) {
    const int32_t ds = static_cast<int32_t>(buf.dataSpace);
    constexpr int32_t kRangeMask = 7 << 27, kRangeFull = 1 << 27, kLegacyJfif = 0x101;
    return ds == kLegacyJfif || (ds & kRangeMask) == kRangeFull;
}

// Builds a limited-range I420 copy in cached scratch memory. Reading the
// gralloc output back (it is mapped uncached) made a pass over it ~4x slower
// than the whole preview pipeline, so the conversion happens before it.
YCbCrLayout limitedRangeCopy(const YCbCrLayout& in, int width, int height) {
    static const auto kLut = [] {
        std::array<std::array<uint8_t, 256>, 2> t{};
        for (int v = 0; v < 256; ++v) {
            t[0][v] = static_cast<uint8_t>(16 + (v * 219 + 127) / 255);
            const int c = (v - 128) * 224;
            t[1][v] = static_cast<uint8_t>(128 + (c + (c >= 0 ? 127 : -127)) / 255);
        }
        return t;
    }();
    thread_local std::vector<uint8_t> buf;
    const size_t w = static_cast<size_t>(width), h = static_cast<size_t>(height);
    const size_t cw = (w + 1) / 2, ch = (h + 1) / 2;
    buf.resize(w * h + 2 * cw * ch);
    uint8_t* y = buf.data();
    uint8_t* u = y + w * h;
    uint8_t* v = u + cw * ch;
    const auto* sy = static_cast<const uint8_t*>(in.y);
    for (size_t r = 0; r < h; ++r) {
        const uint8_t* src = sy + r * in.yStride;
        uint8_t* dst = y + r * w;
        for (size_t c = 0; c < w; ++c) dst[c] = kLut[0][src[c]];
    }
    const size_t step = in.chromaStep ? in.chromaStep : 1;
    const auto* scb = static_cast<const uint8_t*>(in.cb);
    const auto* scr = static_cast<const uint8_t*>(in.cr);
    for (size_t r = 0; r < ch; ++r) {
        for (size_t c = 0; c < cw; ++c) {
            u[r * cw + c] = kLut[1][scb[r * in.cStride + c * step]];
            v[r * cw + c] = kLut[1][scr[r * in.cStride + c * step]];
        }
    }
    YCbCrLayout out{};
    out.y = y;
    out.cb = u;
    out.cr = v;
    out.yStride = static_cast<uint32_t>(w);
    out.cStride = static_cast<uint32_t>(cw);
    out.chromaStep = 1;
    return out;
}
}  // namespace

namespace {
// The w/zoom x h/zoom part of a w x h image, even-aligned (zoom <= 1: all of it), its middle
// beside the image's by offX and offY pixels as far as there is room. For single pictures: from
// one zoom step to the next its middle moves by a pixel, see exactCrop().
IMapper::Rect zoomRect(int32_t w, int32_t h, float zoom, float offX, float offY) {
    if (!(zoom > 1.0f)) return IMapper::Rect{.left = 0, .top = 0, .width = w, .height = h};
    const int32_t zw = std::max(2, 2 * static_cast<int32_t>(w / zoom / 2.0f));
    const int32_t zh = std::max(2, 2 * static_cast<int32_t>(h / zoom / 2.0f));
    const auto at = [](int32_t room, float off) {
        return std::clamp(static_cast<int32_t>((room / 2.0f + off) / 2.0f), 0, room / 2) * 2;
    };
    return IMapper::Rect{.left = at(w - zw, offX), .top = at(h - zh, offY), .width = zw,
                         .height = zh};
}
// The same along one axis to 1/65536 pixel, for a smooth zoom: size of the crop is what the
// output's shape leaves of the frame. at, len: the even crop around it.
void exactCrop(int32_t frame, int32_t size, float zoom, float off, int* at, int* len,
               int32_t* at16, int32_t* len16) {
    const int64_t whole = int64_t{frame} << 16;
    const int64_t part = std::clamp<int64_t>(
            std::llround(size * 65536.0 / std::max(1.0f, zoom)), int64_t{2} << 16, whole);
    const int64_t from = std::clamp<int64_t>((whole - part) / 2 + std::llround(off * 65536.0), 0,
                                             whole - part);
    *at16 = static_cast<int32_t>(from);
    *len16 = static_cast<int32_t>(part);
    *at = static_cast<int>(from >> 17) * 2;
    *len = std::min(frame, static_cast<int>((from + part + 131071) >> 17) * 2) - *at;
}
}  // namespace

bool ExternalCameraDeviceSession::OutputThread::planGpuOutputLocked(const Size& outSz,
                                                                    bool limited, bool full) {
    const int32_t times = full ? 2 : 1;
    const Size inSz = {static_cast<int32_t>(mYu12Frame->mWidth) * times,
                       static_cast<int32_t>(mYu12Frame->mHeight) * times};
    if (!full && inSz == outSz && !(mZoom > 1.0f) && !limited) return false;  // the frame as it is
    for (const auto& o : mGpuOutputs)
        if (o.width == outSz.width && o.height == outSz.height && o.limited == limited) return true;
    IMapper::Rect crop;
    if (getCropRect(mCroppingType, inSz, outSz, &crop) != 0) return false;
    // The middle pixels start at a multiple of 32, which the GPU then only copies.
    int32_t width = inSz.width;
    const Size middle{middleOf(mFrameSensor).width * times / 2, middleOf(mFrameSensor).height * times / 2};
    if (mMiddle && crop.width > middle.width) {
        crop = {(inSz.width - middle.width) / 2, (inSz.height - middle.height) / 2, middle.width,
                middle.height};
        width = crop.left / 32 * 64 + crop.width;
    }
    camss::GpuOutput o;
    exactCrop(width, crop.width, mZoom, mOffX * inSz.width, &o.cropX, &o.cropW, &o.x16, &o.w16);
    exactCrop(inSz.height, crop.height, mZoom, mOffY * inSz.width, &o.cropY, &o.cropH, &o.y16,
              &o.h16);
    o.width = outSz.width;
    o.height = outSz.height;
    o.limited = limited;
    // The GPU scales down by at most 3; smaller pictures cost the CPU little.
    if ((o.cropX | o.cropY | o.cropW | o.cropH | o.width | o.height) % 2 ||
        o.w16 > int64_t{o.width} * 3 << 16 || o.h16 > int64_t{o.height} * 3 << 16)
        return false;
    mGpuOutputs.push_back(o);
    return true;
}

bool ExternalCameraDeviceSession::OutputThread::gpuOutput(
        const std::vector<camss::GpuOutput>& outputs, const Size& outSz, bool limited,
        YCbCrLayout* out) {
    for (const auto& o : outputs) {
        if (o.width != outSz.width || o.height != outSz.height || o.limited != limited || !o.y)
            continue;
        *out = YCbCrLayout{.y = const_cast<uint8_t*>(o.y),
                           .cb = const_cast<uint8_t*>(o.cb),
                           .cr = const_cast<uint8_t*>(o.cr),
                           .yStride = static_cast<uint32_t>(o.yStride),
                           .cStride = static_cast<uint32_t>(o.cStride),
                           .chromaStep = 1};
        return true;
    }
    return false;
}

int ExternalCameraDeviceSession::OutputThread::cropAndScaleLocked(
        std::shared_ptr<AllocatedFrame>& in, const Size& outSz, YCbCrLayout* out) {
    Size inSz = {in->mWidth, in->mHeight};

    int ret;
    if (inSz == outSz && !(mZoom > 1.0f)) {
        ret = in->getLayout(out);
        if (ret != 0) {
            ALOGE("%s: failed to get input image layout", __FUNCTION__);
            return ret;
        }
        return ret;
    }

    // Cropping to output aspect ratio
    IMapper::Rect inputCrop;
    ret = getCropRect(mCroppingType, inSz, outSz, &inputCrop);
    if (ret != 0) {
        ALOGE("%s: failed to compute crop rect for output size %dx%d", __FUNCTION__, outSz.width,
              outSz.height);
        return ret;
    }

    if (mZoom > 1.0f) {
        const IMapper::Rect z = zoomRect(inputCrop.width, inputCrop.height, mZoom,
                                         mOffX * in->mWidth, mOffY * in->mWidth);
        inputCrop.left += z.left;
        inputCrop.top += z.top;
        inputCrop.width = z.width;
        inputCrop.height = z.height;
    }

    YCbCrLayout croppedLayout;
    ret = in->getCroppedLayout(inputCrop, &croppedLayout);
    if (ret != 0) {
        ALOGE("%s: failed to crop input image %dx%d to output size %dx%d", __FUNCTION__, inSz.width,
              inSz.height, outSz.width, outSz.height);
        return ret;
    }

    if (inputCrop.width == outSz.width && inputCrop.height == outSz.height) {
        // No scale is needed
        *out = croppedLayout;
        return 0;
    }

    auto it = mScaledYu12Frames.find(outSz);
    std::shared_ptr<AllocatedFrame> scaledYu12Buf;
    if (it != mScaledYu12Frames.end()) {
        scaledYu12Buf = it->second;
    } else {
        it = mIntermediateBuffers.find(outSz);
        if (it == mIntermediateBuffers.end()) {
            ALOGE("%s: failed to find intermediate buffer size %dx%d", __FUNCTION__, outSz.width,
                  outSz.height);
            return -1;
        }
        scaledYu12Buf = it->second;
    }
    // Scale
    YCbCrLayout outLayout;
    ret = scaledYu12Buf->getLayout(&outLayout);
    if (ret != 0) {
        ALOGE("%s: failed to get output buffer layout", __FUNCTION__);
        return ret;
    }

    ret = libyuv::I420Scale(
            static_cast<uint8_t*>(croppedLayout.y), croppedLayout.yStride,
            static_cast<uint8_t*>(croppedLayout.cb), croppedLayout.cStride,
            static_cast<uint8_t*>(croppedLayout.cr), croppedLayout.cStride, inputCrop.width,
            inputCrop.height, static_cast<uint8_t*>(outLayout.y), outLayout.yStride,
            static_cast<uint8_t*>(outLayout.cb), outLayout.cStride,
            static_cast<uint8_t*>(outLayout.cr), outLayout.cStride, outSz.width, outSz.height,
            // Bilinear: nearest-neighbour left visible jaggies in preview and video.
            libyuv::FilterMode::kFilterBilinear);

    if (ret != 0) {
        ALOGE("%s: failed to scale buffer from %dx%d to %dx%d. Ret %d", __FUNCTION__,
              inputCrop.width, inputCrop.height, outSz.width, outSz.height, ret);
        return ret;
    }

    *out = outLayout;
    mScaledYu12Frames.insert({outSz, scaledYu12Buf});
    return 0;
}

int ExternalCameraDeviceSession::OutputThread::cropAndScaleThumbLocked(
        std::shared_ptr<AllocatedFrame>& in, const Size& outSz, YCbCrLayout* out) {
    const IMapper::Rect zoomed =
            zoomRect(static_cast<int32_t>(in->mWidth), static_cast<int32_t>(in->mHeight), mZoom,
                     mOffX * in->mWidth, mOffY * in->mWidth);
    Size inSz{zoomed.width, zoomed.height};

    if ((outSz.width * outSz.height) > (mYu12ThumbFrame->mWidth * mYu12ThumbFrame->mHeight)) {
        ALOGE("%s: Requested thumbnail size too big (%d,%d) > (%d,%d)", __FUNCTION__, outSz.width,
              outSz.height, mYu12ThumbFrame->mWidth, mYu12ThumbFrame->mHeight);
        return -1;
    }

    int ret;

    /* This will crop-and-zoom the input YUV frame to the thumbnail size
     * Based on the following logic:
     *  1) Square pixels come in, square pixels come out, therefore single
     *  scale factor is computed to either make input bigger or smaller
     *  depending on if we are upscaling or downscaling
     *  2) That single scale factor would either make height too tall or width
     *  too wide so we need to crop the input either horizontally or vertically
     *  but not both
     */

    /* Convert the input and output dimensions into floats for ease of math */
    float fWin = static_cast<float>(inSz.width);
    float fHin = static_cast<float>(inSz.height);
    float fWout = static_cast<float>(outSz.width);
    float fHout = static_cast<float>(outSz.height);

    /* Compute the one scale factor from (1) above, it will be the smaller of
     * the two possibilities. */
    float scaleFactor = std::min(fHin / fHout, fWin / fWout);

    /* Since we are crop-and-zooming (as opposed to letter/pillar boxing) we can
     * simply multiply the output by our scaleFactor to get the cropped input
     * size. Note that at least one of {fWcrop, fHcrop} is going to wind up
     * being {fWin, fHin} respectively because fHout or fWout cancels out the
     * scaleFactor calculation above.
     *
     * Specifically:
     *  if ( fHin / fHout ) < ( fWin / fWout ) we crop the sides off
     * input, in which case
     *    scaleFactor = fHin / fHout
     *    fWcrop = fHin / fHout * fWout
     *    fHcrop = fHin
     *
     * Note that fWcrop <= fWin ( because ( fHin / fHout ) * fWout < fWin, which
     * is just the inequality above with both sides multiplied by fWout
     *
     * on the other hand if ( fWin / fWout ) < ( fHin / fHout) we crop the top
     * and the bottom off of input, and
     *    scaleFactor = fWin / fWout
     *    fWcrop = fWin
     *    fHCrop = fWin / fWout * fHout
     */
    float fWcrop = scaleFactor * fWout;
    float fHcrop = scaleFactor * fHout;

    /* Convert to integer and truncate to an even number */
    Size cropSz = {.width = 2 * static_cast<int32_t>(fWcrop / 2.0f),
                   .height = 2 * static_cast<int32_t>(fHcrop / 2.0f)};

    /* Convert to a centered rectange with even top/left */
    IMapper::Rect inputCrop{.left = 2 * static_cast<int32_t>((inSz.width - cropSz.width) / 4),
                            .top = 2 * static_cast<int32_t>((inSz.height - cropSz.height) / 4),
                            .width = static_cast<int32_t>(cropSz.width),
                            .height = static_cast<int32_t>(cropSz.height)};

    if ((inputCrop.top < 0) || (inputCrop.top >= static_cast<int32_t>(inSz.height)) ||
        (inputCrop.left < 0) || (inputCrop.left >= static_cast<int32_t>(inSz.width)) ||
        (inputCrop.width <= 0) ||
        (inputCrop.width + inputCrop.left > static_cast<int32_t>(inSz.width)) ||
        (inputCrop.height <= 0) ||
        (inputCrop.height + inputCrop.top > static_cast<int32_t>(inSz.height))) {
        ALOGE("%s: came up with really wrong crop rectangle", __FUNCTION__);
        ALOGE("%s: input layout %dx%d to for output size %dx%d", __FUNCTION__, inSz.width,
              inSz.height, outSz.width, outSz.height);
        ALOGE("%s: computed input crop +%d,+%d %dx%d", __FUNCTION__, inputCrop.left, inputCrop.top,
              inputCrop.width, inputCrop.height);
        return -1;
    }

    inputCrop.left += zoomed.left;
    inputCrop.top += zoomed.top;

    YCbCrLayout inputLayout;
    ret = in->getCroppedLayout(inputCrop, &inputLayout);
    if (ret != 0) {
        ALOGE("%s: failed to crop input layout %dx%d to for output size %dx%d", __FUNCTION__,
              inSz.width, inSz.height, outSz.width, outSz.height);
        ALOGE("%s: computed input crop +%d,+%d %dx%d", __FUNCTION__, inputCrop.left, inputCrop.top,
              inputCrop.width, inputCrop.height);
        return ret;
    }
    ALOGV("%s: crop input layout %dx%d to for output size %dx%d", __FUNCTION__, inSz.width,
          inSz.height, outSz.width, outSz.height);
    ALOGV("%s: computed input crop +%d,+%d %dx%d", __FUNCTION__, inputCrop.left, inputCrop.top,
          inputCrop.width, inputCrop.height);

    // Scale
    YCbCrLayout outFullLayout;

    ret = mYu12ThumbFrame->getLayout(&outFullLayout);
    if (ret != 0) {
        ALOGE("%s: failed to get output buffer layout", __FUNCTION__);
        return ret;
    }

    ret = libyuv::I420Scale(static_cast<uint8_t*>(inputLayout.y), inputLayout.yStride,
                            static_cast<uint8_t*>(inputLayout.cb), inputLayout.cStride,
                            static_cast<uint8_t*>(inputLayout.cr), inputLayout.cStride,
                            inputCrop.width, inputCrop.height,
                            static_cast<uint8_t*>(outFullLayout.y), outFullLayout.yStride,
                            static_cast<uint8_t*>(outFullLayout.cb), outFullLayout.cStride,
                            static_cast<uint8_t*>(outFullLayout.cr), outFullLayout.cStride,
                            outSz.width, outSz.height, libyuv::FilterMode::kFilterBox);

    if (ret != 0) {
        ALOGE("%s: failed to scale buffer from %dx%d to %dx%d. Ret %d", __FUNCTION__,
              inputCrop.width, inputCrop.height, outSz.width, outSz.height, ret);
        return ret;
    }

    *out = outFullLayout;
    return 0;
}

int ExternalCameraDeviceSession::OutputThread::createJpegLocked(
        HalStreamBuffer& halBuf, const common::V1_0::helper::CameraMetadata& setting) {
    ATRACE_CALL();
    int ret;
    auto lfail = [&](auto... args) {
        ALOGE(args...);

        return 1;
    };
    auto parent = mParent.lock();
    if (parent == nullptr) {
        ALOGE("%s: session has been disconnected!", __FUNCTION__);
        return 1;
    }

    ALOGV("%s: HAL buffer sid: %d bid: %" PRIu64 " w: %u h: %u", __FUNCTION__, halBuf.streamId,
          static_cast<uint64_t>(halBuf.bufferId), halBuf.width, halBuf.height);
    ALOGV("%s: HAL buffer fmt: %x usage: %" PRIx64 " ptr: %p", __FUNCTION__, halBuf.format,
          static_cast<uint64_t>(halBuf.usage), halBuf.bufPtr);
    ALOGV("%s: YV12 buffer %d x %d", __FUNCTION__, mYu12Frame->mWidth, mYu12Frame->mHeight);

    int jpegQuality, thumbQuality;
    Size thumbSize;
    bool outputThumbnail = true;

    if (setting.exists(ANDROID_JPEG_QUALITY)) {
        camera_metadata_ro_entry entry = setting.find(ANDROID_JPEG_QUALITY);
        jpegQuality = entry.data.u8[0];
    } else {
        return lfail("%s: ANDROID_JPEG_QUALITY not set", __FUNCTION__);
    }

    if (setting.exists(ANDROID_JPEG_THUMBNAIL_QUALITY)) {
        camera_metadata_ro_entry entry = setting.find(ANDROID_JPEG_THUMBNAIL_QUALITY);
        thumbQuality = entry.data.u8[0];
    } else {
        return lfail("%s: ANDROID_JPEG_THUMBNAIL_QUALITY not set", __FUNCTION__);
    }

    if (setting.exists(ANDROID_JPEG_THUMBNAIL_SIZE)) {
        camera_metadata_ro_entry entry = setting.find(ANDROID_JPEG_THUMBNAIL_SIZE);
        thumbSize = Size{.width = entry.data.i32[0], .height = entry.data.i32[1]};
        if (thumbSize.width == 0 && thumbSize.height == 0) {
            outputThumbnail = false;
        }
    } else {
        return lfail("%s: ANDROID_JPEG_THUMBNAIL_SIZE not set", __FUNCTION__);
    }

    /* Cropped and scaled YU12 buffer for main and thumbnail */
    YCbCrLayout yu12Main;
    Size jpegSize{halBuf.width, halBuf.height};

    /* Compute temporary buffer sizes accounting for the following:
     * thumbnail can't exceed APP1 size of 64K
     * main image needs to hold APP1, headers, and at most a poorly
     * compressed image */
    const ssize_t maxThumbCodeSize = 64 * 1024;
    const ssize_t maxJpegCodeSize =
            mBlobBufferSize == 0 ? parent->getJpegBufferSize(jpegSize.width, jpegSize.height)
                                 : mBlobBufferSize;

    /* Check that getJpegBufferSize did not return an error */
    if (maxJpegCodeSize < 0) {
        return lfail("%s: getJpegBufferSize returned %zd", __FUNCTION__, maxJpegCodeSize);
    }

    /* Hold actual thumbnail and main image code sizes */
    size_t thumbCodeSize = 0, jpegCodeSize = 0;
    /* Temporary thumbnail code buffer */
    std::vector<uint8_t> thumbCode(outputThumbnail ? maxThumbCodeSize : 0);

    YCbCrLayout yu12Thumb;
    if (outputThumbnail) {
        ret = cropAndScaleThumbLocked(mYu12Frame, thumbSize, &yu12Thumb);

        if (ret != 0) {
            return lfail("%s: crop and scale thumbnail failed!", __FUNCTION__);
        }
    }

    /* Scale and crop main jpeg. Sizes beyond the 2x2-binned preview frame are
     * demosaiced from the full RAW frame of this request into mFullFrame, then
     * used whole or centre-cropped (never scaled: that would soften them). */
    if (jpegSize.width > mYu12Frame->mWidth || jpegSize.height > mYu12Frame->mHeight) {
        YCbCrLayout fl;
        if (mFullFrame == nullptr || mRawData == nullptr || mFullFrame->getLayout(&fl) != 0) {
            return lfail("%s: no full-size source for %dx%d", __FUNCTION__, jpegSize.width,
                         jpegSize.height);
        }
        const auto t0 = std::chrono::steady_clock::now();
        int edgeMode = ANDROID_EDGE_MODE_FAST;
        int nrMode = ANDROID_NOISE_REDUCTION_MODE_FAST;
        if (auto e = setting.find(ANDROID_EDGE_MODE); e.count == 1) edgeMode = e.data.u8[0];
        if (auto e = setting.find(ANDROID_NOISE_REDUCTION_MODE); e.count == 1) nrMode = e.data.u8[0];
        if (mPreview.convertFull(mRawFourcc, mRawData, mRawSize, mFullFrame->mWidth,
                                 mFullFrame->mHeight, fl.y, fl.yStride, fl.cb, fl.cr,
                                 fl.cStride, edgeMode, nrMode, whiteControl(setting)) != 0) {
            return lfail("%s: full-size demosaic failed", __FUNCTION__);
        }
        ALOGI("%s: full-size %dx%d demosaic %lld ms", __FUNCTION__, mFullFrame->mWidth,
              mFullFrame->mHeight,
              static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count()));
        // Scale unless the sizes only differ by a trimmed edge: a centre crop of
        // a much smaller JPEG would narrow the view.
        const bool needScale = jpegSize.width > mFullFrame->mWidth ||
                               jpegSize.height > mFullFrame->mHeight ||
                               mFullFrame->mWidth - jpegSize.width > 8;
        IMapper::Rect crop{};
        if (needScale) {
            if (getCropRect(mCroppingType,
                            Size{static_cast<int32_t>(mFullFrame->mWidth),
                                 static_cast<int32_t>(mFullFrame->mHeight)},
                            jpegSize, &crop) != 0) {
                crop = {.left = 0, .top = 0,
                        .width = static_cast<int32_t>(mFullFrame->mWidth),
                        .height = static_cast<int32_t>(mFullFrame->mHeight)};
            }
        } else {
            crop = {.left = ((mFullFrame->mWidth - jpegSize.width) / 2) & ~1,
                    .top = ((mFullFrame->mHeight - jpegSize.height) / 2) & ~1,
                    .width = jpegSize.width,
                    .height = jpegSize.height};
        }
        if (needScale || mZoom > 1.0f) {
            // Digital zoom: the centred crop scaled back up to the requested size.
            const IMapper::Rect z = zoomRect(crop.width, crop.height, mZoom,
                                             mOffX * mFullFrame->mWidth, mOffY * mFullFrame->mWidth);
            crop.left += z.left;
            crop.top += z.top;
            crop.width = z.width;
            crop.height = z.height;
            YCbCrLayout src, dst;
            if (mFullFrame->getCroppedLayout(crop, &src) != 0) {
                return lfail("%s: zoom crop of the full-size frame failed", __FUNCTION__);
            }
            if (mZoomFrame == nullptr ||
                static_cast<int32_t>(mZoomFrame->mWidth) != jpegSize.width ||
                static_cast<int32_t>(mZoomFrame->mHeight) != jpegSize.height) {
                mZoomFrame = std::make_shared<AllocatedFrame>(jpegSize.width, jpegSize.height);
                if (mZoomFrame->allocate() != 0) {
                    mZoomFrame.reset();
                    return lfail("%s: allocating the %dx%d zoom frame failed", __FUNCTION__,
                                 jpegSize.width, jpegSize.height);
                }
            }
            if (mZoomFrame->getLayout(&dst) != 0) {
                return lfail("%s: zoom frame layout failed", __FUNCTION__);
            }
            ret = libyuv::I420Scale(
                    static_cast<uint8_t*>(src.y), src.yStride, static_cast<uint8_t*>(src.cb),
                    src.cStride, static_cast<uint8_t*>(src.cr), src.cStride, crop.width,
                    crop.height, static_cast<uint8_t*>(dst.y), dst.yStride,
                    static_cast<uint8_t*>(dst.cb), dst.cStride, static_cast<uint8_t*>(dst.cr),
                    dst.cStride, jpegSize.width, jpegSize.height,
                    libyuv::FilterMode::kFilterBilinear);
            yu12Main = dst;
        } else {
            ret = mFullFrame->getCroppedLayout(crop, &yu12Main);
        }
    } else {
        ret = cropAndScaleLocked(mYu12Frame, jpegSize, &yu12Main);
    }

    if (ret != 0) {
        return lfail("%s: crop and scale main failed!", __FUNCTION__);
    }

    /* Encode the thumbnail image */
    if (outputThumbnail) {
        ret = encodeJpegYU12(thumbSize, yu12Thumb, thumbQuality, 0, 0, &thumbCode[0],
                             maxThumbCodeSize, thumbCodeSize);

        if (ret != 0) {
            return lfail("%s: thumbnail encodeJpegYU12 failed with %d", __FUNCTION__, ret);
        }
    }

    /* Combine camera characteristics with request settings to form EXIF
     * metadata */
    common::V1_0::helper::CameraMetadata meta(mCameraCharacteristics);
    meta.append(setting);

    /* Generate EXIF object */
    std::unique_ptr<ExifUtils> utils(ExifUtils::create());
    /* Make sure it's initialized */
    utils->initialize();

    utils->setFromMetadata(meta, jpegSize.width, jpegSize.height);
    utils->setMake(mExifMake);
    utils->setModel(mExifModel);

    ret = utils->generateApp1(outputThumbnail ? &thumbCode[0] : nullptr, thumbCodeSize);

    if (!ret) {
        return lfail("%s: generating APP1 failed", __FUNCTION__);
    }

    /* Get internal buffer */
    size_t exifDataSize = utils->getApp1Length();
    const uint8_t* exifData = utils->getApp1Buffer();

    /* Lock the HAL jpeg code buffer */
    void* bufPtr = sHandleImporter.lock(*(halBuf.bufPtr), static_cast<uint64_t>(halBuf.usage),
                                        maxJpegCodeSize);

    if (!bufPtr) {
        return lfail("%s: could not lock %zu bytes", __FUNCTION__, maxJpegCodeSize);
    }

    /* Encode the main jpeg image, leaving room for the CameraBlob trailer. If a
     * noisy full-size frame at a high quality outgrows the buffer, retry once
     * at quality 92 rather than fail the capture. */
    const auto encodeStart = std::chrono::steady_clock::now();
    const size_t jpegRoom = static_cast<size_t>(maxJpegCodeSize) - sizeof(CameraBlob);
    ret = encodeJpegYU12(jpegSize, yu12Main, jpegQuality, exifData, exifDataSize, bufPtr,
                         jpegRoom, jpegCodeSize);
    if (ret != 0 && jpegQuality > 92) {
        ALOGW("%s: JPEG at quality %d did not fit in %zu bytes, retrying at 92", __FUNCTION__,
              jpegQuality, jpegRoom);
        ret = encodeJpegYU12(jpegSize, yu12Main, 92, exifData, exifDataSize, bufPtr, jpegRoom,
                             jpegCodeSize);
    }
    ALOGI("%s: %dx%d JPEG q%d %zu bytes, encode %lld ms", __FUNCTION__, jpegSize.width,
          jpegSize.height, jpegQuality, jpegCodeSize,
          static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - encodeStart).count()));

    /* TODO: Not sure this belongs here, maybe better to pass jpegCodeSize out
     * and do this when returning buffer to parent */
    CameraBlob blob{CameraBlobId::JPEG, static_cast<int32_t>(jpegCodeSize)};
    void* blobDst = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(bufPtr) + maxJpegCodeSize -
                                            sizeof(CameraBlob));
    memcpy(blobDst, &blob, sizeof(CameraBlob));

    /* Unlock the HAL jpeg code buffer */
    int relFence = sHandleImporter.unlock(*(halBuf.bufPtr));
    if (relFence >= 0) {
        halBuf.acquireFence = relFence;
    }

    /* Check if our JPEG actually succeeded */
    if (ret != 0) {
        return lfail("%s: encodeJpegYU12 failed with %d", __FUNCTION__, ret);
    }

    ALOGV("%s: encoded JPEG (ret:%d) with Q:%d max size: %zu", __FUNCTION__, ret, jpegQuality,
          maxJpegCodeSize);

    return 0;
}

void ExternalCameraDeviceSession::OutputThread::clearIntermediateBuffers() {
    std::lock_guard<std::mutex> lk(mBufferLock);
    mYu12Frame.reset();
    mYu12ThumbFrame.reset();
    mFullFrame.reset();
    mZoomFrame.reset();
    mIntermediateBuffers.clear();
    mMuteTestPatternFrame.clear();
    mOtherFrames.clear();
    mFrameSensor = -1;
    mBlobBufferSize = 0;
}

bool ExternalCameraDeviceSession::OutputThread::waitForBuffer(HalStreamBuffer& halBuf) {
    const int kSyncWaitTimeoutMs = 500;
    if (halBuf.bufPtr == nullptr) {
        // This can happen if mBufferRequestThread is closed before bufPtr is filled,
        // typically when the session is closing. Treat it as a import failure and move on.
        ALOGW("%s: Could not import buffer for stream %d", __FUNCTION__, halBuf.streamId);
        halBuf.fenceTimeout = true;
    } else if (*(halBuf.bufPtr) == nullptr) {
        ALOGW("%s: buffer for stream %d missing", __FUNCTION__, halBuf.streamId);
        halBuf.fenceTimeout = true;
    } else if (halBuf.acquireFence >= 0) {
        int ret = sync_wait(halBuf.acquireFence, kSyncWaitTimeoutMs);
        if (ret) {
            halBuf.fenceTimeout = true;
        } else {
            ::close(halBuf.acquireFence);
            halBuf.acquireFence = -1;
        }
    }
    return !halBuf.fenceTimeout;
}

void ExternalCameraDeviceSession::returnUnused(const DirectBuffers::Buffers& buffers) {
    std::vector<StreamBuffer> out(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        out[i].streamId = buffers[i].streamId;
        out[i].bufferId = buffers[i].bufferId;
        out[i].status = BufferStatus::ERROR;  // no picture in it
        if (buffers[i].acquireFence < 0) continue;
        native_handle_t* handle = native_handle_create(/*numFds*/ 1, /*numInts*/ 0);
        handle->data[0] = buffers[i].acquireFence;
        out[i].releaseFence = android::dupToAidl(handle);
        native_handle_delete(handle);
        ::close(buffers[i].acquireFence);
    }
    if (!mCallback->returnStreamBuffers(out).isOk())
        ALOGW("%s: %zu buffers were not taken back", __FUNCTION__, out.size());
}

// The hardware needs NV12 with its own row length, from the start of the dma-buf on.
uint32_t ExternalCameraDeviceSession::directUv(int picture, const HalStreamBuffer& b) {
    std::lock_guard<std::mutex> l(mDirectLock);
    if (mDirectUv[picture]) return mDirectUv[picture];
    buffer_handle_t handle = *b.bufPtr;
    if (!handle || handle->numFds < 1) return 0;
    const android_ycbcr at = sHandleImporter.lockYCbCr(handle, static_cast<uint64_t>(b.usage),
                                                       android::Rect{0, 0, b.width, b.height});
    if (!at.y) return 0;
    const auto *y = static_cast<const uint8_t*>(at.y), *cb = static_cast<const uint8_t*>(at.cb),
               *cr = static_cast<const uint8_t*>(at.cr);
    const auto stride = static_cast<size_t>(camss::HwIsp::stride(b.width));
    const bool fits = at.ystride == stride && at.cstride == stride && at.chroma_step == 2 &&
                      cr == cb + 1 && cb >= y + stride * static_cast<size_t>(b.height);
    const auto uv = fits ? static_cast<uint32_t>(cb - y) : 0;
    ALOGI("Buffers of stream %d: %dx%d, rows of %zu, colours at %td in steps of %zu: %s", b.streamId, b.width,
          b.height, at.ystride, cb - y, at.chroma_step, fits ? "the hardware can write them" : "copy");
    const int fence = sHandleImporter.unlock(handle);
    if (fence >= 0) {
        sync_wait(fence, 500);
        ::close(fence);
    }
    return mDirectUv[picture] = uv;
}

void ExternalCameraDeviceSession::takeBack(camss::HwIsp* hw, unsigned index) {
    hw->place(index, {}, {});  // first of all nothing is written there any more
    HalStreamBuffer b;
    for (auto& d : mDirect)
        if (d.take(hw, index, &b)) d.add(b);
}

void ExternalCameraDeviceSession::placeNext(camss::HwIsp* hw, unsigned index, bool shown) {
    HalStreamBuffer b[2];
    camss::HwIsp::Place to[2];
    for (int i = 0; shown && i < 2; ++i) {
        if (!mDirect[i].next(&b[i])) continue;
        if (b[i].acquireFence >= 0) {
            if (sync_wait(b[i].acquireFence, 20)) {  // still being read
                mDirect[i].add(b[i]);
                continue;
            }
            ::close(b[i].acquireFence);
            b[i].acquireFence = -1;
        }
        to[i] = {(*b[i].bufPtr)->data[0], 0, directUv(i, b[i])};
        if (!to[i].uv) mDirectOff = true;
    }
    if (!mDirectOff && hw->place(index, to[0], to[1])) {
        for (int i = 0; i < 2; ++i)
            if (to[i].fd >= 0) mDirect[i].given(hw, index, b[i]);
        return;
    }
    if (to[0].fd >= 0 || to[1].fd >= 0) {
        ALOGW("The hardware's pictures are copied");
        mDirectOff = true;
        for (int i = 0; i < 2; ++i) {
            mDirect[i].hold(0);
            if (to[i].fd >= 0) mDirect[i].add(b[i]);
        }
    }
    hw->place(index, {}, {});
}

void ExternalCameraDeviceSession::emptyDirectLocked() {
    for (auto& d : mDirect) d.hold(0);
    // The others are with frames on their way: let these come.
    const auto wait = [this](int fd, camss::HwIsp* hw) {
        const auto any = [&] { return mDirect[0].anyGiven(hw) || mDirect[1].anyGiven(hw); };
        const nsecs_t end = systemTime(SYSTEM_TIME_MONOTONIC) + 600000000LL;
        while (any() && systemTime(SYSTEM_TIME_MONOTONIC) < end) {
            pollfd ready{fd, POLLIN, 0};
            if (poll(&ready, 1, 100) != 1) continue;
            camss::Buffer buffer(0, true);
            if (!(ready.revents & POLLIN) || ioctl(fd, VIDIOC_DQBUF, &buffer) < 0) {
                usleep(2000);
                continue;
            }
            takeBack(hw, buffer.index);
            camss::Buffer again(buffer.index, true);
            if (ioctl(fd, VIDIOC_QBUF, &again) < 0)
                ALOGE("%s: QBUF %u failed: %s", __FUNCTION__, buffer.index, strerror(errno));
        }
        return !any();
    };
    if (!wait(mV4l2Fd.get(), mHw.get())) {
        ALOGW("%s: no frames, stopping the stream", __FUNCTION__);
        v4l2StreamOffLocked();
    }
    if (mStandbyState == StandbyState::Ready) wait(mStandby.fd.get(), mStandby.hw.get());
}

void ExternalCameraDeviceSession::idle() {
    if (!mDirect[0].anyGiven(mHw.get()) && !mDirect[1].anyGiven(mHw.get())) return;
    // Taken: a request is on its way after all.
    if (mLock.tryLock() != 0) return;
    emptyDirectLocked();
    mLock.unlock();
}

camss::HwIsp::Plan ExternalCameraDeviceSession::hwPlanLocked() const {
    // 0: off, 1: with the GPU in very dark scenes, 2: always.
    const bool on = android::base::GetIntProperty("persist.vendor.camera.hwisp", 1) > 0;
    camss::HwIsp::Plan plan;
    if (!on) return plan;
    std::vector<camss::HwIsp::Picture> sizes, encoder;
    for (const auto& [id, s] : mStreamMap) {
        if (s.format != PixelFormat::YCBCR_420_888 && s.format != PixelFormat::YV12) continue;
        const camss::HwIsp::Picture p{s.width, s.height};
        auto& in = encodes(s) ? encoder : sizes;
        if (std::find(in.begin(), in.end(), p) == in.end()) in.push_back(p);
    }
    std::sort(sizes.begin(), sizes.end(), [](const auto& a, const auto& b) {
        return a.width * a.height > b.width * b.height;
    });
    // The encoder's comes first and is its alone: it can go straight into the encoder's buffer.
    sizes.insert(sizes.begin(), encoder.begin(), encoder.end());
    for (size_t i = 0; i < 2 && i < sizes.size(); ++i) plan.picture[i] = sizes[i];
    return plan;
}

bool ExternalCameraDeviceSession::OutputThread::hardwareOutputs(
        const HalRequest& req, std::vector<camss::GpuOutput>* out) {
    out->clear();
    for (const auto& halBuf : req.buffers) {
        if (halBuf.skipped || halBuf.direct) continue;
        camss::HwIsp::View v;
        if ((halBuf.format != PixelFormat::YCBCR_420_888 && halBuf.format != PixelFormat::YV12) ||
            !req.hw->view(static_cast<unsigned>(
                                  std::static_pointer_cast<V4L2Frame>(req.frameIn)->mBufferIndex),
                          halBuf.width, halBuf.height, &v))
            return false;
        camss::GpuOutput o;
        o.width = halBuf.width;
        o.height = halBuf.height;
        o.nv12 = true;
        o.limited = !isFullRangeOutput(halBuf);
        o.range = o.limited == req.hwLimited ? 0 : o.limited ? -1 : 1;
        o.y = v.y;
        o.cb = v.uv;
        o.cr = v.uv + 1;
        o.yStride = o.cStride = v.stride;
        out->push_back(o);
    }
    return true;
}

namespace {
// Samples of limited range to full range, to within one step; the little cores do this for every
// frame. (y - 16) * 1.164 and (c - 128) * 1.141 + 128, as sums of shifts.
uint8x16_t widenLuma(uint8x16_t v) {
    const uint8x16_t x = vminq_u8(vqsubq_u8(v, vdupq_n_u8(16)), vdupq_n_u8(219));
    return vrsraq_n_u8(vrsraq_n_u8(vrsraq_n_u8(x, x, 3), x, 5), x, 7);
}
uint8x16_t widenChroma(uint8x16_t v) {
    const uint8x16_t sign = vdupq_n_u8(128);
    const int8x16_t x = vmaxq_s8(vminq_s8(vreinterpretq_s8_u8(veorq_u8(v, sign)), vdupq_n_s8(111)),
                                 vdupq_n_s8(-112));
    return veorq_u8(vreinterpretq_u8_s8(vrsraq_n_s8(vrsraq_n_s8(x, x, 3), x, 6)), sign);
}

// One row of samples to another range (see GpuOutput::range).
void rangeRow(const uint8_t* __restrict from, uint8_t* __restrict to, int n, int range, bool chroma) {
    if (!range) {
        memcpy(to, from, static_cast<size_t>(n));
        return;
    }
    int i = 0;
    if (range > 0) {
        const auto rows = [&](auto widen) {
            for (; i + 64 <= n; i += 64) {
                const uint8x16x4_t v = vld1q_u8_x4(from + i);
                vst1q_u8_x4(to + i, (uint8x16x4_t{{widen(v.val[0]), widen(v.val[1]), widen(v.val[2]),
                                                   widen(v.val[3])}}));
            }
            for (; i + 16 <= n; i += 16) vst1q_u8(to + i, widen(vld1q_u8(from + i)));
        };
        if (chroma) rows(widenChroma); else rows(widenLuma);
        const int zero = chroma ? 128 : 16, scale = chroma ? 292 : 298, add = chroma ? 128 : 0;
        for (; i < n; ++i)
            to[i] = static_cast<uint8_t>(std::clamp((((from[i] - zero) * scale + 128) >> 8) + add, 0, 255));
    } else {
        const int scale = chroma ? 57569 : 56284, add = chroma ? 1052543 : 1081325;
        for (; i < n; ++i) to[i] = static_cast<uint8_t>((from[i] * scale + add) >> 16);
    }
}
}  // namespace

namespace {
// A row of interleaved chroma, smoothed over 3x3 samples (1 2 1): the noise filter works on the Bayer
// pattern and leaves colour noise. The averages round up and down in turn.
void smoothChroma(const uint8_t* up, const uint8_t* mid, const uint8_t* down, uint8_t* out, int n,
                  std::vector<uint8_t>* scratch) {
    scratch->resize(static_cast<size_t>(n) + 36);
    uint8_t* const t = scratch->data() + 2;
    int i = 0;
    for (; i + 16 <= n; i += 16)
        vst1q_u8(t + i, vrhaddq_u8(vhaddq_u8(vld1q_u8(up + i), vld1q_u8(down + i)), vld1q_u8(mid + i)));
    for (; i < n; ++i) t[i] = static_cast<uint8_t>((up[i] + down[i] + 2 * mid[i] + 2) >> 2);
    t[-2] = t[0], t[-1] = t[1];
    t[n] = t[n - 2], t[n + 1] = t[n - 1];
    i = 0;
    for (; i + 16 <= n; i += 16)
        vst1q_u8(out + i, vhaddq_u8(vrhaddq_u8(vld1q_u8(t + i - 2), vld1q_u8(t + i + 2)), vld1q_u8(t + i)));
    for (; i < n; ++i) out[i] = static_cast<uint8_t>((t[i - 2] + t[i + 2] + 2 * t[i] + 1) >> 2);
}
}  // namespace

// The buffer's dma-buf and where its samples are, in a mapping that stays until the streams change;
// or -1 and gralloc's own, to be unlocked.
std::pair<int, android_ycbcr> ExternalCameraDeviceSession::OutputThread::mapOutput(
        const HalStreamBuffer& b) {
    buffer_handle_t& handle = *b.bufPtr;
    const auto at = [](uint8_t* base, const OutputLayout& l) {
        android_ycbcr v{};
        v.y = base;
        v.cb = base + l.cb;
        v.cr = base + l.cr;
        v.ystride = l.yStride;
        v.cstride = l.cStride;
        v.chroma_step = l.step;
        return v;
    };
    const auto layout = mOutputLayouts.find(b.streamId);
    if (layout != mOutputLayouts.end() && layout->second.size) {
        Mapped& m = mOutputMaps[{b.streamId, b.bufferId}];
        const int fd = handle->data[0];
        if (!m.data) {
            const off_t size = lseek(fd, 0, SEEK_END);
            void* p = size < static_cast<off_t>(layout->second.size)
                              ? MAP_FAILED
                              : mmap(nullptr, static_cast<size_t>(size), PROT_READ | PROT_WRITE,
                                     MAP_SHARED | MAP_POPULATE, fd, 0);
            if (p == MAP_FAILED) {
                ALOGW("Buffer of stream %d can't stay mapped: %s", b.streamId, strerror(errno));
                layout->second.size = 0;
            } else {
                m.data = static_cast<uint8_t*>(p);
                m.size = static_cast<size_t>(size);
            }
        }
        if (m.data) return {fd, at(m.data, layout->second)};
    }
    const android_ycbcr v = sHandleImporter.lockYCbCr(handle, static_cast<uint64_t>(b.usage),
                                                      android::Rect{0, 0, b.width, b.height});
    if (v.y && v.cb && v.cr && layout == mOutputLayouts.end() && handle->numFds > 0) {
        OutputLayout l;
        const auto* y = static_cast<const uint8_t*>(v.y);
        const auto cb = static_cast<const uint8_t*>(v.cb) - y, cr = static_cast<const uint8_t*>(v.cr) - y;
        l.yStride = v.ystride;
        l.cStride = v.cstride;
        l.step = v.chroma_step;
        if (cb > 0 && cr > 0) {
            l.cb = static_cast<size_t>(cb);
            l.cr = static_cast<size_t>(cr);
            l.size = std::max(l.cb, l.cr) + l.cStride * static_cast<size_t>(b.height / 2 - 1) +
                     l.step * static_cast<size_t>(b.width / 2 - 1) + 1;
        }
        mOutputLayouts[b.streamId] = l;
    }
    return {-1, v};
}

void ExternalCameraDeviceSession::OutputThread::unmapOutputs() {
    for (const auto& [id, m] : mOutputMaps)
        if (m.data) munmap(m.data, m.size);
    mOutputMaps.clear();
    mOutputLayouts.clear();
}

// From NV12 in the frame's buffer into the stream's.
bool ExternalCameraDeviceSession::OutputThread::copyPicture(HalStreamBuffer& halBuf,
                                                            const camss::GpuOutput& from) {
    const bool smoothed = !mBright;
    ATRACE_CALL();
    // Locking maps the buffer anew every time, which costs as much as filling it.
    const auto [mapping, to] = mapOutput(halBuf);
    if (!to.y || !to.cb || !to.cr) return false;
    dma_buf_sync sync{DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE};
    if (mapping >= 0) ioctl(mapping, DMA_BUF_IOCTL_SYNC, &sync);
    for (int y = 0; y < halBuf.height; ++y)
        rangeRow(from.y + static_cast<size_t>(y) * from.yStride,
                 static_cast<uint8_t*>(to.y) + static_cast<size_t>(y) * to.ystride, halBuf.width,
                 from.range, false);
    auto* const cb = static_cast<uint8_t*>(to.cb);
    auto* const cr = static_cast<uint8_t*>(to.cr);
    std::vector<uint8_t> row(static_cast<size_t>(halBuf.width)), smooth(row.size()), scratch;
    const int rows = halBuf.height / 2;
    const auto line = [&](int y) {
        return from.cb + static_cast<size_t>(std::clamp(y, 0, rows - 1)) * from.cStride;
    };
    for (int y = 0; y < rows; ++y) {
        const uint8_t* s = line(y);
        if (smoothed) {
            smoothChroma(line(y - 1), s, line(y + 1), smooth.data(), halBuf.width, &scratch);
            s = smooth.data();
        }
        const size_t at = static_cast<size_t>(y) * to.cstride;
        if (to.chroma_step == 2 && cr == cb + 1) {
            rangeRow(s, cb + at, halBuf.width, from.range, true);
            continue;
        }
        rangeRow(s, row.data(), halBuf.width, from.range, true);
        int x = 0;
        for (; x + 16 <= halBuf.width / 2; x += 16) {
            const uint8x16x2_t uv = vld2q_u8(row.data() + 2 * x);
            if (to.chroma_step == 2 && cb == cr + 1) {
                vst2q_u8(cr + at + 2 * x, (uint8x16x2_t{{uv.val[1], uv.val[0]}}));
            } else if (to.chroma_step == 1) {
                vst1q_u8(cb + at + x, uv.val[0]);
                vst1q_u8(cr + at + x, uv.val[1]);
            } else {
                break;
            }
        }
        for (; x < halBuf.width / 2; ++x) {
            cb[at + static_cast<size_t>(x) * to.chroma_step] = row[static_cast<size_t>(2 * x)];
            cr[at + static_cast<size_t>(x) * to.chroma_step] = row[static_cast<size_t>(2 * x + 1)];
        }
    }
    if (mapping >= 0) {
        sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        ioctl(mapping, DMA_BUF_IOCTL_SYNC, &sync);
        return true;
    }
    const int relFence = sHandleImporter.unlock(*(halBuf.bufPtr));
    if (relFence >= 0) halBuf.acquireFence = relFence;
    return true;
}

bool ExternalCameraDeviceSession::OutputThread::copyToBuffer(HalStreamBuffer& halBuf,
                                                             const YCbCrLayout& src) {
    android::Rect outRect{0, 0, static_cast<int32_t>(halBuf.width),
                          static_cast<int32_t>(halBuf.height)};
    android_ycbcr result = sHandleImporter.lockYCbCr(
            *(halBuf.bufPtr), static_cast<uint64_t>(halBuf.usage), outRect);
    ALOGV("%s: outLayout y %p cb %p cr %p y_str %zu c_str %zu c_step %zu", __FUNCTION__,
          result.y, result.cb, result.cr, result.ystride, result.cstride,
          result.chroma_step);
    if (result.ystride > UINT32_MAX || result.cstride > UINT32_MAX ||
        result.chroma_step > UINT32_MAX) {
        ALOGE("%s: lockYCbCr failed. Unexpected values!", __FUNCTION__);
        return false;
    }
    YCbCrLayout outLayout = {.y = result.y,
                             .cb = result.cb,
                             .cr = result.cr,
                             .yStride = static_cast<uint32_t>(result.ystride),
                             .cStride = static_cast<uint32_t>(result.cstride),
                             .chromaStep = static_cast<uint32_t>(result.chroma_step)};

    // Convert to output buffer size/format
    uint32_t outputFourcc = getFourCcFromLayout(outLayout);
    ALOGV("%s: converting to format %c%c%c%c", __FUNCTION__, outputFourcc & 0xFF,
          (outputFourcc >> 8) & 0xFF, (outputFourcc >> 16) & 0xFF,
          (outputFourcc >> 24) & 0xFF);
    ATRACE_BEGIN("formatConvert");
    const int ret = formatConvert(src, outLayout, Size{halBuf.width, halBuf.height}, outputFourcc);
    ATRACE_END();
    const int relFence = sHandleImporter.unlock(*(halBuf.bufPtr));
    if (relFence >= 0) halBuf.acquireFence = relFence;
    return ret == 0;
}

void ExternalCameraDeviceSession::OutputThread::waitForFinisher(size_t left) {
    std::unique_lock<std::mutex> lk(mFinishLock);
    mFinishCond.wait(lk, [&] { return mFinishList.size() <= left; });
}

void ExternalCameraDeviceSession::OutputThread::finishLoop() {
    std::unique_lock<std::mutex> lk(mFinishLock);
    for (;;) {
        mFinishCond.wait(lk, [this] { return mFinishExit || !mFinishList.empty(); });
        if (mFinishList.empty()) return;
        Finished& f = mFinishList.front();
        lk.unlock();
        finish(f);
        lk.lock();
        mFinishList.pop_front();
        mFinishCond.notify_all();
        lk.unlock();
        signalRequestDone();
        lk.lock();
    }
}

void ExternalCameraDeviceSession::OutputThread::finish(Finished& f) {
    auto parent = mParent.lock();
    if (parent == nullptr) return;
    for (auto& halBuf : f.req->buffers) {
        YCbCrLayout made;
        if (!waitForBuffer(halBuf)) continue;
        if (halBuf.skipped) {
            halBuf.fenceTimeout = true;
            continue;
        }
        if (f.hardware && halBuf.direct) continue;
        bool done = false;
        if (f.hardware) {
            for (const auto& o : f.outputs)
                if (o.width == halBuf.width && o.height == halBuf.height &&
                    o.limited == !isFullRangeOutput(halBuf)) {
                    done = copyPicture(halBuf, o);
                    break;
                }
        } else {
            done = gpuOutput(f.outputs, Size{halBuf.width, halBuf.height}, !isFullRangeOutput(halBuf),
                             &made) &&
                   copyToBuffer(halBuf, made);
        }
        if (!done) {
            ALOGE("%s: no picture for stream %d", __FUNCTION__, halBuf.streamId);
            halBuf.fenceTimeout = true;
        }
    }
    parent->processCaptureResult(f.req);
}

bool ExternalCameraDeviceSession::OutputThread::threadLoop() {
    std::shared_ptr<HalRequest> req;
    auto parent = mParent.lock();
    if (parent == nullptr) {
        ALOGE("%s: session has been disconnected!", __FUNCTION__);
        return false;
    }

    // TODO: maybe we need to setup a sensor thread to dq/enq v4l frames
    //       regularly to prevent v4l buffer queue filled with stale buffers
    //       when app doesn't program a preview request
    waitForNextRequest(&req);
    if (req == nullptr) {
        // No new request, wait again
        return true;
    }
    {
        if (req->isLogicalRear && req->activeSensor == 0) {
            const camss::View view = camss::ultrawideView(req->ae.zoomRatio);
            mZoom = view.zoom;
            mOffX = view.offX;
            mOffY = view.offY;
        } else {
            mZoom = std::max(1.0f, req->ae.zoomRatio);
            mOffX = mOffY = 0.0f;
        }
    }

    auto onDeviceError = [&](auto... args) {
        ALOGE(args...);
        parent->notifyError(req->frameNumber, /*stream*/ -1, ErrorCode::ERROR_DEVICE);
        signalRequestDone();
        return false;
    };

    if (req->frameIn->mFourcc != V4L2_PIX_FMT_SBGGR10P && req->frameIn->mFourcc != V4L2_PIX_FMT_SGBRG10P) {
        return onDeviceError("%s: do not support V4L2 format %c%c%c%c", __FUNCTION__,
                             req->frameIn->mFourcc & 0xFF, (req->frameIn->mFourcc >> 8) & 0xFF,
                             (req->frameIn->mFourcc >> 16) & 0xFF,
                             (req->frameIn->mFourcc >> 24) & 0xFF);
    }

    // Of 120 frames a second the viewfinder gets every other one: more can't be seen, and the app
    // draws each of them with the GPU that makes the recording.
    mSkipViewfinder = req->activeSensor == camss::kHighMain && !mSkipViewfinder;
    mMiddle = req->middle;
    if (mSkipViewfinder) {
        for (auto& halBuf : req->buffers) {
            halBuf.skipped = halBuf.format == PixelFormat::YCBCR_420_888 &&
                             (static_cast<uint64_t>(halBuf.usage) &
                              static_cast<uint64_t>(BufferUsage::VIDEO_ENCODER)) == 0;
        }
    }

    int res = requestBufferStart(req->buffers);
    if (res != 0) {
        ALOGE("%s: send BufferRequest failed! res %d", __FUNCTION__, res);
        return onDeviceError("%s: failed to send buffer request!", __FUNCTION__);
    }

    std::unique_lock<std::mutex> lk(mBufferLock);
    useSensorLocked(req->activeSensor, req->ae.lightNs);
    // Convert input V4L2 frame to YU12 of the same size
    // TODO: see if we can save some computation by converting to YV12 here
    uint8_t* inData;
    size_t inDataSize;
    if (req->frameIn->getData(&inData, &inDataSize) != 0) {
        lk.unlock();
        return onDeviceError("%s: V4L2 buffer map failed", __FUNCTION__);
    }

    // Process camera mute state
    auto testPatternMode = req->setting.find(ANDROID_SENSOR_TEST_PATTERN_MODE);
    if (testPatternMode.count == 1) {
        if (mCameraMuted != (testPatternMode.data.u8[0] != ANDROID_SENSOR_TEST_PATTERN_MODE_OFF)) {
            mCameraMuted = !mCameraMuted;
            // Get solid color for test pattern, if any was set
            if (testPatternMode.data.u8[0] == ANDROID_SENSOR_TEST_PATTERN_MODE_SOLID_COLOR) {
                auto entry = req->setting.find(ANDROID_SENSOR_TEST_PATTERN_DATA);
                if (entry.count == 4) {
                    // Update the mute frame if the pattern color has changed
                    if (memcmp(entry.data.i32, mTestPatternData, sizeof(mTestPatternData)) != 0) {
                        memcpy(mTestPatternData, entry.data.i32, sizeof(mTestPatternData));
                        // Fill the mute frame with the solid color, use only 8 MSB of RGGB as RGB
                        for (int i = 0; i < mMuteTestPatternFrame.size(); i += 3) {
                            mMuteTestPatternFrame[i] = entry.data.i32[0] >> 24;
                            mMuteTestPatternFrame[i + 1] = entry.data.i32[1] >> 24;
                            mMuteTestPatternFrame[i + 2] = entry.data.i32[3] >> 24;
                        }
                    }
                }
            }
        }
    }

    // The YUV outputs that the GPU can crop, scale and range-convert along with the frame. The
    // frame itself is only needed for the others and for JPEGs.
    bool needFrame = mCameraMuted, photo = false, large = false, nothing = true;
    const auto isYuv = [](const HalStreamBuffer& halBuf) {
        return halBuf.format == PixelFormat::YCBCR_420_888 || halBuf.format == PixelFormat::YV12;
    };
    for (const auto& halBuf : req->buffers) {
        if (halBuf.skipped) continue;
        nothing = false;
        photo |= halBuf.format == PixelFormat::BLOB;
        large |= isYuv(halBuf) && (halBuf.width > static_cast<int32_t>(mYu12Frame->mWidth) ||
                                   halBuf.height > static_cast<int32_t>(mYu12Frame->mHeight));
    }
    // False: a picture can't be the GPU's.
    const auto planOutputs = [&](bool full) {
        bool all = true;
        mGpuOutputs.clear();
        for (const auto& halBuf : req->buffers)
            if (isYuv(halBuf) && !halBuf.skipped)
                all &= planGpuOutputLocked(Size{halBuf.width, halBuf.height},
                                           !isFullRangeOutput(halBuf), full);
        // Two of one size differ in the range only: the limited one is made from the other.
        for (auto& to : mGpuOutputs) {
            for (size_t i = 0; to.limited && i < mGpuOutputs.size(); ++i) {
                const auto& from = mGpuOutputs[i];
                if (from.limited || from.width != to.width || from.height != to.height) continue;
                to = {.cropW = to.width, .cropH = to.height, .width = to.width,
                      .height = to.height, .limited = true, .from = static_cast<int>(i)};
            }
        }
        return all;
    };
    // The hardware's own pictures, if it made all that are asked for.
    std::vector<camss::GpuOutput> pictures;
    // Where the GPU has the time: at 30 frames a second, up to 1080p.
    const bool relaxed = camss::sensorFps(req->activeSensor) < 31.0 &&
                         std::all_of(req->buffers.begin(), req->buffers.end(), [](const auto& b) {
                             return b.format == PixelFormat::BLOB || b.width <= 1920;
                         });
    const bool dark = req->hw && mPreview.noisy() && relaxed &&
                      android::base::GetIntProperty("persist.vendor.camera.hwisp", 1) < 2;
    const bool hardware = req->hw && req->hwFits && !dark && !nothing && !photo && !mCameraMuted &&
                          req->hwReady && hardwareOutputs(*req, &pictures);
    if (!hardware && !nothing && req->hw) {
        // Why not, for the log.
        ++mGpuReasons[!req->hwFits ? 0 : dark ? 1 : photo || mCameraMuted ? 2 : !req->hwReady ? 3 : 4];
    }
    large &= !hardware;
    if (!nothing) ++(hardware ? mHardwareFrames : mGpuFrames);
    mBright = mPreview.clean() || android::base::GetIntProperty("persist.vendor.camera.hwisp", 1) > 1;
    for (const auto& b : req->buffers) mDirectFrames += hardware && b.direct;
    if (!nothing && (mHardwareFrames + mGpuFrames) % 300 == 0) {
        const auto& why = mGpuReasons;
        ALOGI("Pictures by the hardware: %u of the last %u; by the GPU for the zoom %u, darkness %u, "
              "photos %u, a new exposure %u, other sizes %u; %u pictures without a copy; "
              "noise %.1f",
              mHardwareFrames, mHardwareFrames + mGpuFrames, why[0], why[1], why[2], why[3], why[4],
              mDirectFrames, mPreview.noiseCodes());
        mDirectFrames = 0;
        mHardwareFrames = mGpuFrames = 0;
        mGpuReasons = {};
    }
    // 4K video: with all of the sensor's pixels. Without a GPU from the preview frame, scaled up.
    large = large && !mCameraMuted && planOutputs(true);
    if (!large && !nothing && !hardware) needFrame |= !planOutputs(false);
    if (hardware) mGpuOutputs = std::move(pictures);
    if (nothing) mGpuOutputs.clear();
    needFrame |= photo;

    // TODO: in some special case maybe we can decode jpg directly to gralloc output?
    {
        ATRACE_BEGIN("RAW10toI420");
        res = 0;
        if (mCameraMuted) {
            const size_t size = static_cast<size_t>(mYu12Frame->mWidth) * mYu12Frame->mHeight * 3;
            if (mMuteTestPatternFrame.size() < size) mMuteTestPatternFrame.resize(size);
            res = libyuv::ConvertToI420(
                    mMuteTestPatternFrame.data(), mMuteTestPatternFrame.size(),
                    static_cast<uint8_t*>(mYu12FrameLayout.y), mYu12FrameLayout.yStride,
                    static_cast<uint8_t*>(mYu12FrameLayout.cb), mYu12FrameLayout.cStride,
                    static_cast<uint8_t*>(mYu12FrameLayout.cr), mYu12FrameLayout.cStride, 0, 0,
                    mYu12Frame->mWidth, mYu12Frame->mHeight, mYu12Frame->mWidth,
                    mYu12Frame->mHeight, libyuv::kRotate0, libyuv::FOURCC_RAW);
        } else if (hardware) {
            waitForFinisher(1);
            // The look for the frames to come.
            raw10_isp look;
            if (mPreview.follow(req->frameIn->mFourcc, inData, inDataSize, mYu12Frame->mWidth * 2,
                                mYu12Frame->mHeight * 2, 1, 1,
                                whiteControl(req->setting, req->ae.sceneNs, req->ae.madeNs), &look))
                req->hw->setLook(look, mPreview.noiseNow(), mPreview.exposureNow());
        } else if (!nothing) {
            waitForFinisher(1);  // the slot is free then
            // AE and AF ran on this frame when it was dequeued.
            int edgeMode = ANDROID_EDGE_MODE_FAST;
            int nrMode = ANDROID_NOISE_REDUCTION_MODE_FAST;
            if (auto e = req->setting.find(ANDROID_EDGE_MODE); e.count == 1) edgeMode = e.data.u8[0];
            if (auto e = req->setting.find(ANDROID_NOISE_REDUCTION_MODE); e.count == 1) nrMode = e.data.u8[0];
            const camss::WhiteControl white =
                    whiteControl(req->setting, req->ae.sceneNs, req->ae.madeNs);
            const int dmabuf = static_cast<V4L2Frame*>(req->frameIn.get())->mDmabuf;
            if (large && mPreview.convertFull(req->frameIn->mFourcc, inData, inDataSize,
                                              mYu12Frame->mWidth * 2, mYu12Frame->mHeight * 2, nullptr, 0,
                                              nullptr, nullptr, 0, edgeMode, nrMode, white, dmabuf,
                                              /*video=*/true, mGpuOutputs.data(),
                                              static_cast<unsigned>(mGpuOutputs.size()),
                                              /*copyOut=*/false, mSlot) != 0) {
                large = false;
                needFrame |= !planOutputs(false);
            }
            // With 4K outputs only a photo needs the preview frame as well.
            if (!large || needFrame) res = mPreview.convert(req->frameIn->mFourcc, inData, inDataSize,
                    mYu12Frame->mWidth, mYu12Frame->mHeight, mYu12FrameLayout.y,
                    mYu12FrameLayout.yStride, mYu12FrameLayout.cb,
                    mYu12FrameLayout.cr, mYu12FrameLayout.cStride,
                    dmabuf, edgeMode, nrMode, white, large ? nullptr : mGpuOutputs.data(),
                    large ? 0 : static_cast<unsigned>(mGpuOutputs.size()), needFrame, mSlot);
        }
        ATRACE_END();
        if (req->hw && !hardware && !nothing && !mCameraMuted && res == 0)
            req->hw->setLook(mPreview.lookNow(req->activeSensor), mPreview.noiseNow(),
                             mPreview.exposureNow());
        if (!mCameraMuted) {
            const auto manual = req->setting.find(ExternalCameraDevice::kTagManualWbMode);
            if (manual.count < 1 || manual.data.i32[0] != 1) {
                const int32_t kelvin = mPreview.kelvin();
                req->setting.update(ExternalCameraDevice::kTagManualWbKelvin, &kelvin, 1);
            }
        }

        if (res != 0) {
            // For some webcam, the first few V4L2 frames might be malformed...
            ALOGE("%s: Convert V4L2 frame to YU12 failed! res %d", __FUNCTION__, res);
            waitForFinisher(0);

            ATRACE_BEGIN("Wait for BufferRequest done");
            res = waitForBufferRequestDone(&req->buffers);
            ATRACE_END();

            lk.unlock();
            Status st = parent->processCaptureRequestError(req);
            if (st != Status::OK) {
                return onDeviceError("%s: failed to process capture request error!", __FUNCTION__);
            }
            signalRequestDone();
            return true;
        }
    }

    // All pictures are the GPU's: the second thread does the rest.
    const bool complete = !mCameraMuted &&
            std::all_of(req->buffers.begin(), req->buffers.end(), [this, hardware](const auto& halBuf) {
                YCbCrLayout made;
                if (halBuf.skipped || (hardware && halBuf.direct)) return true;
                return (halBuf.format == PixelFormat::YCBCR_420_888 ||
                        halBuf.format == PixelFormat::YV12) &&
                       gpuOutput(mGpuOutputs, Size{halBuf.width, halBuf.height},
                                 !isFullRangeOutput(halBuf), &made);
            });
    ATRACE_BEGIN("Wait for BufferRequest done");
    res = waitForBufferRequestDone(&req->buffers);
    ATRACE_END();

    if (res != 0) {
        // HAL buffer management buffer request can fail
        ALOGE("%s: wait for BufferRequest done failed! res %d", __FUNCTION__, res);
        lk.unlock();
        Status st = parent->processCaptureRequestError(req);
        if (st != Status::OK) {
            return onDeviceError("%s: failed to process capture request error!", __FUNCTION__);
        }
        signalRequestDone();
        return true;
    }

    if (complete) {
        // To the sensor, which needs it soonest. The hardware's pictures are in it: after the copy.
        if (!hardware) parent->returnFrame(req);
        if (!mFinisher.joinable()) mFinisher = std::thread([this] { finishLoop(); });
        {
            std::lock_guard<std::mutex> fl(mFinishLock);
            mFinishList.push_back({std::move(req), std::move(mGpuOutputs), hardware});
        }
        mFinishCond.notify_all();
        mGpuOutputs.clear();
        mSlot ^= 1;
        return true;
    }
    ALOGV("%s processing new request", __FUNCTION__);
    waitForFinisher(0);  // results go out in order
    // createJpegLocked() demosaics this RAW frame for a full-size JPEG.
    mRawData = mCameraMuted ? nullptr : inData;
    mRawSize = inDataSize;
    mRawFourcc = req->frameIn->mFourcc;
    for (auto& halBuf : req->buffers) {
        if (!waitForBuffer(halBuf)) continue;
        if (halBuf.skipped) {
            halBuf.fenceTimeout = true;
            continue;
        }

        // Gralloc lockYCbCr the buffer
        switch (halBuf.format) {
            case PixelFormat::BLOB: {
                int ret = createJpegLocked(halBuf, req->setting);

                if (ret != 0) {
                    // One lost photo, not a dead camera: the buffer goes back as an error.
                    ALOGE("%s: createJpegLocked failed with %d", __FUNCTION__, ret);
                    halBuf.fenceTimeout = true;
                }
            } break;
            case PixelFormat::RAW16: {
                uint32_t rowStrideBytes = 0;
                if (sHandleImporter.getMonoPlanarStrideBytes(*(halBuf.bufPtr), &rowStrideBytes) != OK ||
                    rowStrideBytes < static_cast<uint32_t>(halBuf.width) * 2u ||
                    (rowStrideBytes & 1u) != 0) {
                    rowStrideBytes = static_cast<uint32_t>(halBuf.width) * 2u;
                    ALOGW("%s: RAW16 using packed stride %u bytes for %dx%d",
                          __FUNCTION__, rowStrideBytes, halBuf.width, halBuf.height);
                }
                android::Rect outRect{0, 0, halBuf.width, halBuf.height};
                void* outPtr = sHandleImporter.lock(
                        *(halBuf.bufPtr), static_cast<uint64_t>(halBuf.usage), outRect);
                if (!outPtr) {
                    ALOGE("%s: failed to lock RAW16 buffer %dx%d", __FUNCTION__,
                          halBuf.width, halBuf.height);
                    halBuf.fenceTimeout = true;
                    break;
                }
                const size_t dstSize = static_cast<size_t>(rowStrideBytes) * halBuf.height;
                bool ok = false;
                if (mRawData == nullptr) {
                    uint16_t black = 64;
                    camera_metadata_ro_entry bl =
                            mCameraCharacteristics.find(ANDROID_SENSOR_BLACK_LEVEL_PATTERN);
                    if (bl.count >= 1) black = static_cast<uint16_t>(bl.data.i32[0]);
                    uint8_t* dstBytes = static_cast<uint8_t*>(outPtr);
                    for (int32_t row = 0; row < halBuf.height; ++row) {
                        uint16_t* line = reinterpret_cast<uint16_t*>(dstBytes + row * rowStrideBytes);
                        std::fill_n(line, halBuf.width, black);
                    }
                    ok = true;
                } else if (halBuf.height > 0 && (mRawSize % static_cast<size_t>(halBuf.height)) == 0) {
                    const size_t rawStride = mRawSize / static_cast<size_t>(halBuf.height);
                    ok = raw10_unpack_raw16(mRawData, mRawSize, rawStride,
                                            static_cast<size_t>(halBuf.width),
                                            static_cast<size_t>(halBuf.height),
                                            camss::mode(req->activeSensor).pattern,
                                            static_cast<uint16_t*>(outPtr), dstSize,
                                            rowStrideBytes);
                }
                int relFence = sHandleImporter.unlock(*(halBuf.bufPtr));
                if (relFence >= 0) {
                    halBuf.acquireFence = relFence;
                }
                if (!ok) {
                    ALOGE("%s: raw10_unpack_raw16 failed (%dx%d rawSize=%zu dstStride=%u)",
                          __FUNCTION__, halBuf.width, halBuf.height, mRawSize, rowStrideBytes);
                    halBuf.fenceTimeout = true;
                }
            } break;
            case PixelFormat::Y16: {
                void* outLayout = sHandleImporter.lock(
                        *(halBuf.bufPtr), static_cast<uint64_t>(halBuf.usage), inDataSize);

                std::memcpy(outLayout, inData, inDataSize);

                int relFence = sHandleImporter.unlock(*(halBuf.bufPtr));
                if (relFence >= 0) {
                    halBuf.acquireFence = relFence;
                }
            } break;
            case PixelFormat::YCBCR_420_888:
            case PixelFormat::YV12: {
                YCbCrLayout cropAndScaled;
                const Size sz{halBuf.width, halBuf.height};
                const bool limited = !isFullRangeOutput(halBuf);
                const bool fromGpu = gpuOutput(mGpuOutputs, sz, limited, &cropAndScaled);
                ATRACE_BEGIN("cropAndScaleLocked");
                int ret = fromGpu ? 0 : cropAndScaleLocked(mYu12Frame, sz, &cropAndScaled);
                ATRACE_END();
                if (ret != 0) {
                    ALOGE("%s: crop and scale to %dx%d failed!", __FUNCTION__, halBuf.width,
                          halBuf.height);
                    halBuf.fenceTimeout = true;
                    break;
                }
                if (!copyToBuffer(halBuf, fromGpu || !limited ? cropAndScaled
                                          : limitedRangeCopy(cropAndScaled, halBuf.width, halBuf.height))) {
                    lk.unlock();
                    return onDeviceError("%s: format conversion failed!", __FUNCTION__);
                }
            } break;
            default:
                lk.unlock();
                return onDeviceError("%s: unknown output format %x", __FUNCTION__, halBuf.format);
        }
    }  // for each buffer
    mScaledYu12Frames.clear();

    // Don't hold the lock while calling back to parent
    lk.unlock();
    Status st = parent->processCaptureResult(req);
    if (st != Status::OK) {
        return onDeviceError("%s: failed to process capture result!", __FUNCTION__);
    }
    signalRequestDone();
    return true;
}

// End ExternalCameraDeviceSession::OutputThread functions

}  // namespace implementation
}  // namespace device
}  // namespace camera
}  // namespace hardware
}  // namespace android
