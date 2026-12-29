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

#ifndef HARDWARE_INTERFACES_CAMERA_DEVICE_DEFAULT_EXTERNALCAMERADEVICESESSION_H_
#define HARDWARE_INTERFACES_CAMERA_DEVICE_DEFAULT_EXTERNALCAMERADEVICESESSION_H_

#include <array>
#include "DirectBuffers.h"
#include <ExternalCameraUtils.h>
#include <SimpleThread.h>
#include <aidl/android/hardware/camera/common/Status.h>
#include <aidl/android/hardware/camera/device/BnCameraDeviceSession.h>
#include <aidl/android/hardware/camera/device/BufferRequest.h>
#include <aidl/android/hardware/camera/device/Stream.h>
#include <android-base/unique_fd.h>
#include <android/hardware/graphics/mapper/2.0/IMapper.h>
#include <android/hardware/graphics/mapper/3.0/IMapper.h>
#include <android/hardware/graphics/mapper/4.0/IMapper.h>
#include <fmq/AidlMessageQueue.h>
#include <utils/Thread.h>
#include <atomic>
#include <deque>
#include "Camss.h"
#include "Flash.h"
#include "LensPolicy.h"
#include <list>
#include <thread>

namespace android {
namespace hardware {
namespace camera {
namespace device {
namespace implementation {

using ::aidl::android::hardware::camera::common::Status;
using ::aidl::android::hardware::camera::device::BnCameraDeviceSession;
using ::aidl::android::hardware::camera::device::BufferCache;
using ::aidl::android::hardware::camera::device::BufferRequest;
using ::aidl::android::hardware::camera::device::CameraMetadata;
using ::aidl::android::hardware::camera::device::CameraOfflineSessionInfo;
using ::aidl::android::hardware::camera::device::CaptureRequest;
using ::aidl::android::hardware::camera::device::HalStream;
using ::aidl::android::hardware::camera::device::ICameraDeviceCallback;
using ::aidl::android::hardware::camera::device::ICameraOfflineSession;
using ::aidl::android::hardware::camera::device::RequestTemplate;
using ::aidl::android::hardware::camera::device::Stream;
using ::aidl::android::hardware::camera::device::StreamConfiguration;
using ::aidl::android::hardware::common::fmq::MQDescriptor;
using ::aidl::android::hardware::common::fmq::SynchronizedReadWrite;
using ::android::AidlMessageQueue;
using ::android::base::unique_fd;
using ::android::hardware::camera::common::helper::SimpleThread;
using ::android::hardware::camera::external::common::ExternalCameraConfig;
using ::android::hardware::camera::external::common::SizeHasher;
using ::android::hardware::graphics::mapper::V2_0::YCbCrLayout;
using ::ndk::ScopedAStatus;

class ExternalCameraDeviceSession : public BnCameraDeviceSession, public OutputThreadInterface {
  public:
    ExternalCameraDeviceSession(const std::shared_ptr<ICameraDeviceCallback>&,
                                const ExternalCameraConfig& cfg,
                                const std::vector<SupportedV4L2Format>& sortedFormats,
                                const CroppingType& croppingType,
                                const common::V1_0::helper::CameraMetadata& chars,
                                const std::string& cameraId, unique_fd v4l2Fd);
    ~ExternalCameraDeviceSession() override;

    // Caller must use this method to check if CameraDeviceSession ctor failed
    bool isInitFailed();
    bool isClosed();

    ScopedAStatus close() override;

    ScopedAStatus configureStreams(const StreamConfiguration& in_requestedConfiguration,
                                   std::vector<HalStream>* _aidl_return) override;
    ScopedAStatus constructDefaultRequestSettings(RequestTemplate in_type,
                                                  CameraMetadata* _aidl_return) override;
    ScopedAStatus flush() override;
    ScopedAStatus getCaptureRequestMetadataQueue(
            MQDescriptor<int8_t, SynchronizedReadWrite>* _aidl_return) override;
    ScopedAStatus getCaptureResultMetadataQueue(
            MQDescriptor<int8_t, SynchronizedReadWrite>* _aidl_return) override;
    ScopedAStatus isReconfigurationRequired(const CameraMetadata& in_oldSessionParams,
                                            const CameraMetadata& in_newSessionParams,
                                            bool* _aidl_return) override;
    ScopedAStatus processCaptureRequest(const std::vector<CaptureRequest>& in_requests,
                                        const std::vector<BufferCache>& in_cachesToRemove,
                                        int32_t* _aidl_return) override;
    ScopedAStatus signalStreamFlush(const std::vector<int32_t>& in_streamIds,
                                    int32_t in_streamConfigCounter) override;
    ScopedAStatus switchToOffline(const std::vector<int32_t>& in_streamsToKeep,
                                  CameraOfflineSessionInfo* out_offlineSessionInfo,
                                  std::shared_ptr<ICameraOfflineSession>* _aidl_return) override;
    ScopedAStatus repeatingRequestEnd(int32_t in_frameNumber,
                                      const std::vector<int32_t>& in_streamIds) override;

    Status importBuffer(int32_t streamId, uint64_t bufId, buffer_handle_t buf,
                        buffer_handle_t** outBufPtr) override;

    void notifyError(int32_t frameNumber, int32_t streamId, ErrorCode ec) override;

    Status processCaptureRequestError(const std::shared_ptr<HalRequest>& ptr,
                                      std::vector<NotifyMsg>* msgs,
                                      std::vector<CaptureResult>* results) override;

    Status processCaptureResult(std::shared_ptr<HalRequest>& ptr) override;
    void returnFrame(const std::shared_ptr<HalRequest>& req) override;
    ssize_t getJpegBufferSize(int32_t width, int32_t height) const override;

    // Called by CameraDevice to dump active device states
    binder_status_t dump(int fd, const char** args, uint32_t numArgs) override;

    static Status isStreamCombinationSupported(
            const StreamConfiguration& config,
            const std::vector<SupportedV4L2Format>& supportedFormats,
            const ExternalCameraConfig& devCfg);

    static const int kMaxRawStream = 1;
    static const int kMaxProcessedStream = 2;
    static const int kMaxStallStream = 1;
    static const uint32_t kMaxBytesPerPixel = 3;

    class BufferRequestThread : public SimpleThread {
      public:
        BufferRequestThread(std::weak_ptr<OutputThreadInterface> parent,
                            std::shared_ptr<ICameraDeviceCallback> callbacks);

        // more: so many buffers beside the one for the request, by stream.
        int requestBufferStart(const std::vector<HalStreamBuffer>&, std::map<int, int> more = {});
        int waitForBufferRequestDone(
                /*out*/ std::vector<HalStreamBuffer>*, /*out*/ std::vector<HalStreamBuffer>* more);

        bool threadLoop() override;

      private:
        void waitForNextRequest();
        int importOne(const std::shared_ptr<OutputThreadInterface>& parent,
                      const ::aidl::android::hardware::camera::device::StreamBuffer& from,
                      HalStreamBuffer* to);

        const std::weak_ptr<OutputThreadInterface> mParent;
        const std::shared_ptr<ICameraDeviceCallback> mCallbacks;

        std::mutex mLock;
        bool mRequestingBuffer = false;

        std::vector<HalStreamBuffer> mBufferReqs;
        std::vector<HalStreamBuffer> mPendingReturnBufferReqs, mMoreBuffers;
        std::map<int, int> mMore;
        // mHalBufferReqs is not under mLock protection during the HIDL transaction
        std::vector<BufferRequest> mHalBufferReqs;

        // request buffers takes much less time in steady state, but can take much longer
        // when requesting 1st buffer from a stream.
        // TODO: consider a separate timeout for new vs. steady state?
        // TODO: or make sure framework is warming up the pipeline during configure new stream?
        static const int kReqProcTimeoutMs = 1000;

        static const int kReqWaitTimeoutMs = 33;
        static const int kReqWaitTimesWarn = 90;   // 33ms * 90 ~= 3 sec
        std::condition_variable mRequestCond;      // signaled when a new buffer request incoming
        std::condition_variable mRequestDoneCond;  // signaled when a request is done
    };

    class OutputThread : public SimpleThread {
      public:
        OutputThread(std::weak_ptr<OutputThreadInterface> parent, CroppingType,
                     const common::V1_0::helper::CameraMetadata&,
                     std::shared_ptr<BufferRequestThread> bufReqThread);
        ~OutputThread();
        // Sensor mode size; set before allocateIntermediateBuffers().
        Size fullSize{0, 0};
        // Smallest and largest preview frame of the sensors the camera switches
        // between; set before allocateIntermediateBuffers() too.
        Size minPreview{0, 0}, maxPreview{0, 0};
        // Set before the first request: the session's.
        DirectBuffers* direct = nullptr;  // two
        // The hardware's pictures are good enough without a pass over them.
        bool bright() const { return mBright; }

        Status allocateIntermediateBuffers(const Size& v4lSize, const Size& thumbSize,
                                           const std::vector<Stream>& streams,
                                           uint32_t blobBufferSize);
        Status submitRequest(const std::shared_ptr<HalRequest>&);
        void flush();
        // The intermediate frames have the size of a sensor's. The thread changes them with the
        // first request that another sensor's frame comes with; prepareSensor() allocates them
        // ahead of that (tens of ms), from any thread.
        void prepareSensor(int sensor);
        void useSensor(int sensor);
        void dump(int fd);
        bool threadLoop() override;

        void setExifMakeModel(const std::string& make, const std::string& model);

        // The remaining request list is returned for offline processing
        std::list<std::shared_ptr<HalRequest>> switchToOffline();

      protected:
        static const int kFlushWaitTimeoutSec = 3;  // 3 sec
        static const int kReqWaitTimeoutMs = 33;    // 33ms
        static const int kReqWaitTimesMax = 90;     // 33ms * 90 ~= 3 sec

        // Methods to request output buffer in parallel
        int requestBufferStart(const std::vector<HalStreamBuffer>&);
        int waitForBufferRequestDone(
                /*out*/ std::vector<HalStreamBuffer>*);

        void waitForNextRequest(std::shared_ptr<HalRequest>* out);
        void signalRequestDone();

        // Requests whose pictures the GPU has made completely are copied out and delivered by a
        // second thread, in order, while this one is at the next frame.
        struct Finished {
            std::shared_ptr<HalRequest> req;
            std::vector<camss::GpuOutput> outputs;
            bool hardware = false;  // the outputs are in the frame's buffer
        };
        void finishLoop();
        void finish(Finished& f);
        // All pictures of the request are among the hardware's.
        static bool hardwareOutputs(const HalRequest& req, std::vector<camss::GpuOutput>* out);
        bool copyPicture(HalStreamBuffer& halBuf, const camss::GpuOutput& from);
        // For the finisher's thread only.
        struct OutputLayout {
            size_t yStride = 0, cStride = 0, cb = 0, cr = 0, step = 0;
            size_t size = 0;  // 0: use gralloc
        };
        struct Mapped {
            uint8_t* data = nullptr;
            size_t size = 0;
        };
        std::map<int, OutputLayout> mOutputLayouts;
        std::map<std::pair<int, int64_t>, Mapped> mOutputMaps;
        std::pair<int, android_ycbcr> mapOutput(const HalStreamBuffer& b);
        void unmapOutputs();
        // Until at most this many requests are at the second thread.
        void waitForFinisher(size_t left);
        std::thread mFinisher;
        std::mutex mFinishLock;
        std::condition_variable mFinishCond;
        std::list<Finished> mFinishList;  // the first one is being worked on
        bool mFinishExit = false;
        unsigned mSlot = 0;  // GpuFrame::slot of the next frame

        // Waits until the buffer may be written; false: it can't be (then marked as lost).
        static bool waitForBuffer(HalStreamBuffer& halBuf);
        // A finished picture of the buffer's size into it; false: the format is unknown.
        static bool copyToBuffer(HalStreamBuffer& halBuf, const YCbCrLayout& src);

        // Lets the GPU make this output along with the preview frame, or with the full-size one;
        // false: it can't.
        bool planGpuOutputLocked(const Size& outSize, bool limited, bool full);
        // The output the GPU made for the frame at hand; false: there is none.
        static bool gpuOutput(const std::vector<camss::GpuOutput>& outputs, const Size& outSize,
                              bool limited, YCbCrLayout* out);
        int cropAndScaleLocked(std::shared_ptr<AllocatedFrame>& in, const Size& outSize,
                               YCbCrLayout* out);

        int cropAndScaleThumbLocked(std::shared_ptr<AllocatedFrame>& in, const Size& outSize,
                                    YCbCrLayout* out);

        int createJpegLocked(HalStreamBuffer& halBuf,
                             const common::V1_0::helper::CameraMetadata& settings);

        void clearIntermediateBuffers();
        void useSensorLocked(int sensor, double lightNs = -1.0);

        // Frames of one sensor's size.
        struct SensorFrames {
            std::shared_ptr<AllocatedFrame> preview, full;
            YCbCrLayout layout{};
            void allocate(int sensor, bool withFull);  // what is missing
        };

        const std::weak_ptr<OutputThreadInterface> mParent;
        const CroppingType mCroppingType;
        const common::V1_0::helper::CameraMetadata mCameraCharacteristics;

        mutable std::mutex mRequestListLock;       // Protect access to mRequestList,
                                                   // mProcessingRequests and mProcessingFrameNumber
        std::condition_variable mRequestCond;      // signaled when a new request is submitted
        std::condition_variable mRequestDoneCond;  // signaled when a request is done processing
        std::list<std::shared_ptr<HalRequest>> mRequestList;
        int mProcessingRequests = 0;
        uint32_t mProcessingFrameNumber = 0;

        // V4L2 frameIn
        // (MJPG decode)-> mYu12Frame
        // (Scale)-> mScaledYu12Frames
        // (Format convert) -> output gralloc frames
        mutable std::mutex mBufferLock;  // Protect access to intermediate buffers
        std::shared_ptr<AllocatedFrame> mYu12Frame;
        std::shared_ptr<AllocatedFrame> mYu12ThumbFrame;
        std::unordered_map<Size, std::shared_ptr<AllocatedFrame>, SizeHasher> mIntermediateBuffers;
        std::unordered_map<Size, std::shared_ptr<AllocatedFrame>, SizeHasher> mScaledYu12Frames;
        std::vector<camss::GpuOutput> mGpuOutputs;  // of the frame at hand
        camss::Preview mPreview;
        // Full-size JPEGs: the RAW frame of the request being processed, and the
        // sensor-size frame it is demosaiced into (only while such a stream exists).
        const uint8_t* mRawData = nullptr;
        size_t mRawSize = 0;
        uint32_t mRawFourcc = 0;
        std::shared_ptr<AllocatedFrame> mFullFrame;
        // The sensor that mYu12Frame and mFullFrame are for, whether full-size JPEGs need the
        // latter, and the frames of the sensors not in use.
        int mFrameSensor = -1;
        bool mNeedFull = false;
        std::map<int, SensorFrames> mOtherFrames;
        double mLightNs = -1.0;  // AeResult::lightNs of the last frame
        // Full-size JPEG scaled up from a zoomed crop of mFullFrame (allocated on first use).
        std::shared_ptr<AllocatedFrame> mZoomFrame;
        // Digital zoom of the request being output (1 = none).
        bool mSkipViewfinder = false;  // for the current frame of a 120 fps stream
        bool mMiddle = false;  // of the current frame, see HalRequest
        unsigned mHardwareFrames = 0, mGpuFrames = 0;
        std::array<unsigned, 5> mGpuReasons{};
        unsigned mDirectFrames = 0;
        std::atomic<bool> mBright{false};
        float mZoom = 1.0f;
        float mOffX = 0.0f, mOffY = 0.0f;  // of the zoomed part's middle, in shares of the frame's width
        YCbCrLayout mYu12FrameLayout;
        YCbCrLayout mYu12ThumbFrameLayout;
        std::vector<uint8_t> mMuteTestPatternFrame;
        uint32_t mTestPatternData[4] = {0, 0, 0, 0};
        bool mCameraMuted = false;
        uint32_t mBlobBufferSize = 0;  // 0 -> HAL derive buffer size, else: use given size

        std::string mExifMake;
        std::string mExifModel;

        const std::shared_ptr<BufferRequestThread> mBufferRequestThread;
    };

  private:
    bool initialize();
    // To init/close different version of output thread
    void initOutputThread();
    void closeOutputThread();
    void closeBufferRequestThread();

    void closeImpl();
    Status initStatus() const;
    status_t initDefaultRequests();

    status_t fillCaptureResult(common::V1_0::helper::CameraMetadata& md, nsecs_t timestamp,
                               const AeResult& ae, const AfResult& af, int activeSensor);
    int configureV4l2StreamLocked(const SupportedV4L2Format& fmt, double fps = 0.0);
    int v4l2StreamOffLocked();
    // Stops the queue and frees its buffers, whatever state a failure left it in.
    void abandonV4l2StreamLocked();
    // The preview-size RAW format of a sensor this camera can use.
    SupportedV4L2Format sensorFormat(int sensor) const;
    // Changes the lens with a restart of the one video node: the picture stands still meanwhile.
    bool switchLogicalSensorLocked(int wantSensor);
    bool startSensorLocked(int sensor, double fps, double sceneNs, int evComp);
    // The rear sensor for a request, with the other one as stand-by. False: no stream is left.
    bool chooseLensLocked(float zoom, bool exact, bool locked);
    // The stand-by stream (see mStandby). Start and stop run on mStandbyThread.
    void startStandbyLocked(int sensor);
    bool stopStandbyLocked(bool force = false);  // false: its last frames are still in use
    void joinStandby();
    void useStandbyLocked();
    void tendStandbyLocked(double level);
    // Exposure on the other rear sensor for the same brightness.
    double otherExposure(double ns, int toSensor) const {
        return ns <= 0.0 ? ns : toSensor == 0 ? ns * mUltrawidePerMain : ns / mUltrawidePerMain;
    }

    std::unique_ptr<V4L2Frame> dequeueV4l2FrameLocked(
            /*out*/ nsecs_t* shutterTs);  // Called with mLock held

    void enqueueV4l2Frame(const std::shared_ptr<V4L2Frame>&);

    // Check if input Stream is one of supported stream setting on this device
    static bool isSupported(const Stream& stream,
                            const std::vector<SupportedV4L2Format>& supportedFormats,
                            const ExternalCameraConfig& cfg);

    Status importBufferLocked(int32_t streamId, uint64_t bufId, buffer_handle_t buf,
                              /*out*/ buffer_handle_t** outBufPtr);
    static void cleanupInflightFences(std::vector<int>& allFences, size_t numFences);
    void cleanupBuffersLocked(int id);

    void updateBufferCaches(const std::vector<BufferCache>& cachesToRemove);

    Status processOneCaptureRequest(const CaptureRequest& request);
    void notifyShutter(int32_t frameNumber, nsecs_t shutterTs);

    void invokeProcessCaptureResultCallback(std::vector<CaptureResult>& results, bool tryWriteFmq);
    Size getMaxJpegResolution() const;

    Size getMaxThumbResolution() const;

    int waitForV4L2BufferReturnLocked(std::unique_lock<std::mutex>& lk);

    // Main body of switchToOffline. This method does not invoke any callbacks
    // but instead returns the necessary callbacks in output arguments so callers
    // can callback later without holding any locks
    Status switchToOffline(const std::vector<int32_t>& offlineStreams,
                           /*out*/ std::vector<NotifyMsg>* msgs,
                           /*out*/ std::vector<CaptureResult>* results,
                           /*out*/ CameraOfflineSessionInfo* info,
                           /*out*/ std::shared_ptr<ICameraOfflineSession>* session);

    bool supportOfflineLocked(int32_t streamId);

    // Whether a request can be completely dropped when switching to offline
    bool canDropRequest(const std::vector<int32_t>& offlineStreams,
                        std::shared_ptr<HalRequest> halReq);

    void fillOfflineSessionInfo(const std::vector<int32_t>& offlineStreams,
                                std::deque<std::shared_ptr<HalRequest>>& offlineReqs,
                                const std::map<int, CirculatingBuffers>& circulatingBuffers,
                                /*out*/ CameraOfflineSessionInfo* info);

    // Protect (most of) HIDL interface methods from synchronized-entering
    mutable Mutex mInterfaceLock;

    mutable Mutex mLock;  // Protect all private members except otherwise noted
    const std::shared_ptr<ICameraDeviceCallback> mCallback;
    const ExternalCameraConfig& mCfg;
    const common::V1_0::helper::CameraMetadata mCameraCharacteristics;
    const std::vector<SupportedV4L2Format> mSupportedFormats;
    const CroppingType mCroppingType;
    const std::string mCameraId;

    // Not protected by mLock, this is almost a const.
    // Setup in constructor, reset in close() after OutputThread is joined
    int mActiveSensor = 0;
    // Above 0 while a recording runs: set by a request with an encoder buffer, counted down by
    // those without.
    static constexpr int kRecordingHoldFrames = 15;
    int mRecordingFrames = 0;
    // Requests in a row that want the other rear sensor, and how many it takes soon after a
    // switch.
    static constexpr int kWantFramesAfterSwitch = 8;
    int mWantFrames = 0;
    camss::Route mRoute;
    unique_fd mV4l2Fd;
    // The CSID and VFE that mRoute goes through; the stand-by stream has the other pair.
    int mPipe = 0;
    // The logical rear camera's other sensor, streaming along unseen: with it a lens change only
    // changes which frames are shown. In the states Starting and Stopping it belongs to
    // mStandbyThread, else to the holder of mLock; it follows the exposure of the sensor in use.
    using StandbyState = camss::LensPolicy::Standby;
    struct Standby {
        camss::Route route;
        unique_fd fd;
        int sensor = -1;
        std::vector<unique_fd> dmabufs;
        std::shared_ptr<camss::HwIsp> hw = std::make_shared<camss::HwIsp>();
        size_t buffers = 0;
        size_t dequeued = 0;  // protected by mV4l2BufferLock, like mNumDequeuedV4l2Buffers
        nsecs_t frameNs = 0;  // when it last delivered a frame
        unsigned steady = 0;  // frames since its exposure changed
    };
    Standby mStandby;
    // The pictures that the hardware makes of the sensor in use, and what the streams need of them.
    std::shared_ptr<camss::HwIsp> mHw = std::make_shared<camss::HwIsp>();
    camss::HwIsp::Plan mHwPlan;
    camss::HwIsp::Plan hwPlanLocked() const;
    // Buffers of the streams that the hardware writes straight into, by its pictures.
    static constexpr size_t kDirectBuffers = 10;
    DirectBuffers mDirect[2] = {
            DirectBuffers([this](const DirectBuffers::Buffers& b) { returnUnused(b); }),
            DirectBuffers([this](const DirectBuffers::Buffers& b) { returnUnused(b); })};
    std::atomic<bool> mDirectOff{false};  // doesn't work with these buffers
    std::mutex mDirectLock;
    bool mDirectLimited[2] = {false, false};  // the range of the streams
    uint32_t mDirectUv[2] = {0, 0};  // where the colours start in one, 0: not known yet
    void returnUnused(const DirectBuffers::Buffers& buffers);
    uint32_t directUv(int picture, const HalStreamBuffer& b);
    // The buffer has come back from the driver and goes there again: without what it took along.
    void takeBack(camss::HwIsp* hw, unsigned index);
    // Before a buffer goes back to the driver. shown: it is of the sensor in use.
    void placeNext(camss::HwIsp* hw, unsigned index, bool shown);
    // Gets all of them back from the driver and returns them.
    void emptyDirectLocked();
    // Without requests for a while: the camera service counts the buffers held here as work.
    void idle() override;
    std::atomic<StandbyState> mStandbyState{StandbyState::Off};
    std::atomic<bool> mStandbyFailed{false};
    std::thread mStandbyThread;
    camss::LensPolicy mLensPolicy;
    camss::ZoomGlide mZoomGlide;
    nsecs_t mGlideFrameNs = 0, mGlideStepNs = 33000000;  // the last frame's time, and the time between two
    unsigned mStandbyChecks = 0;
    // The last shown frame's time: a stream that takes over must go on from there.
    nsecs_t mLastShutterNs = 0;
    // Rear cameras: flash and AE state per request (request thread, mLock).
    camss::FlashControl mFlash;
    bool mFlashSession = false;

    // device is closed either
    //    - closed by user
    //    - init failed
    //    - camera disconnected
    bool mClosed = false;
    bool mInitialized = false;
    bool mInitFail = false;
    bool mFirstRequest = false;
    common::V1_0::helper::CameraMetadata mLatestReqSetting;

    bool mV4l2Streaming = false;
    int mV4l2StreamingSensor = -1;
    // Lens switch of the logical rear camera: the scene's exposure on the sensor
    // left behind until the new one has settled (-1: none), how much more
    // exposure the ultrawide needs (optics' estimate until measured), and the
    // earliest next try after a failed switch.
    double mSwitchSceneNs = -1.0, mUltrawidePerMain = 2.5;
    nsecs_t mSwitchNs = 0, mNextSwitchNs = 0;
    SupportedV4L2Format mV4l2StreamingFmt{};
    double mV4l2StreamingFps = 0.0;
    size_t mV4L2BufferCount = 0;
    // VIDIOC_EXPBUF of each V4L2 buffer (-1: none): the GPU reads frames in place.
    std::vector<unique_fd> mV4l2Dmabufs;

    static const int kBufferWaitTimeoutSec = 3;  // TODO: handle long exposure (or not allowing)
    std::mutex mV4l2BufferLock;                  // protect the buffer count and condition below
    std::condition_variable mV4L2BufferReturned;
    size_t mNumDequeuedV4l2Buffers = 0;
    uint32_t mMaxV4L2BufferSize = 0;

    // Not protected by mLock (but might be used when mLock is locked)
    std::shared_ptr<OutputThread> mOutputThread;

    // Stream ID -> Stream cache
    std::unordered_map<int, Stream> mStreamMap;

    std::mutex mInflightFramesLock;  // protect mInflightFrames
    std::unordered_set<uint32_t> mInflightFrames;

    // Stream ID -> circulating buffers map
    std::map<int, CirculatingBuffers> mCirculatingBuffers;
    // Protect mCirculatingBuffers, must not lock mLock after acquiring this lock
    mutable Mutex mCbsLock;

    uint32_t mBlobBufferSize = 0;

    static HandleImporter sHandleImporter;

    std::shared_ptr<BufferRequestThread> mBufferRequestThread;

    /* Beginning of members not changed after initialize() */
    using RequestMetadataQueue = AidlMessageQueue<int8_t, SynchronizedReadWrite>;
    std::unique_ptr<RequestMetadataQueue> mRequestMetadataQueue;
    using ResultMetadataQueue = AidlMessageQueue<int8_t, SynchronizedReadWrite>;
    std::shared_ptr<ResultMetadataQueue> mResultMetadataQueue;

    // Protect against invokeProcessCaptureResultCallback()
    Mutex mProcessCaptureResultLock;

    // tracks last seen stream config counter
    int32_t mLastStreamConfigCounter = -1;

    std::unordered_map<RequestTemplate, CameraMetadata> mDefaultRequests;

    const Size mMaxThumbResolution;
    const Size mMaxJpegResolution;

    std::string mExifMake;
    std::string mExifModel;
    /* End of members not changed after initialize() */

    // The max tolerant lag between the dequeued v4l2 buffer and current capture request.
    uint64_t mMaxLagNs;
};

}  // namespace implementation
}  // namespace device
}  // namespace camera
}  // namespace hardware
}  // namespace android

#endif  // HARDWARE_INTERFACES_CAMERA_DEVICE_DEFAULT_EXTERNALCAMERADEVICESESSION_H_
