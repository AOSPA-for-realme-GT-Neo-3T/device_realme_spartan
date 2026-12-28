#include <unordered_map>
// SPDX-License-Identifier: Apache-2.0
#define LOG_TAG "SpartanCameraProvider"
#include "ExternalCameraProvider.h"
#include <algorithm>
#include <chrono>
#include <csignal>
#include "ExternalCameraDevice.h"
#include "Camss.h"
#include "AutofocusTest.h"
#include "Flash.h"
#include "FlashTest.h"
#include <aidl/android/hardware/camera/common/CameraMetadataType.h>
#include <aidl/android/hardware/camera/common/TorchModeStatus.h>
#include <system/camera_metadata.h>
#include <system/camera_vendor_tags.h>
#include "convert.h"
#include <android/binder_manager.h>
#include <android/binder_process.h>
#include <log/log.h>

namespace android::hardware::camera::provider::implementation {
using ::aidl::android::hardware::camera::common::Status;
using ::android::hardware::camera::device::implementation::ExternalCameraDevice;
using ::android::hardware::camera::device::implementation::fromStatus;

// Sensor indices select the PHY, Bayer order and frame geometry. Android
// assigns public IDs here once per provider lifetime. Keep the working
// ultrawide available if the main sensor or its metadata cannot initialize.
enum Sensor { ULTRAWIDE=0, FRONT=1, MAIN=2, MACRO=3 };

template<class Add>
static void registerCameras(Add add) {
    const bool mainReady=add(MAIN,0);
    add(FRONT,1);
    add(ULTRAWIDE,mainReady ? 2 : 0);
    add(MACRO,3);
}

static void configure(ExternalCameraConfig& c,int id) {
    c.cameraIdOffset=id;
    c.orientation=(id==1) ? 270 : 90;
    c.depthEnabled=false;
    c.numVideoBuffers=4;
    c.numStillBuffers=4;
    // Full-size JPEG at quality 100 of a noisy frame: allow 1.5 bytes per pixel.
    const auto& m=camss::mode(id);
    c.maxJpegBufSize=std::max<int32_t>(6*1024*1024,static_cast<int32_t>(m.width*m.height/2*3));
}

static const uint32_t kVendorTagIds[] = {
    ExternalCameraDevice::kTagQcomLogicalCameraType,
    ExternalCameraDevice::kTagOplusLogicalCameraType,
    ExternalCameraDevice::kTagManualWbMode,
    ExternalCameraDevice::kTagManualWbKelvin,
    ExternalCameraDevice::kTagManualWbRange,
    ExternalCameraDevice::kTagAwbCct,
};
static constexpr char kManualWbSection[] = "org.codeaurora.qcamera3.manualWB";
static constexpr char kAwbCctSection[] = "com.qti.stats.awbwrapper";

static const char* manualWbTagName(uint32_t tag) {
    switch (tag) {
    case ExternalCameraDevice::kTagManualWbMode: return "partial_mwb_mode";
    case ExternalCameraDevice::kTagManualWbKelvin: return "color_temperature";
    case ExternalCameraDevice::kTagManualWbRange: return "color_temperature_range";
    case ExternalCameraDevice::kTagAwbCct: return "AWBCCT";
    default: return nullptr;
    }
}

static int vtGetTagCount(const vendor_tag_ops_t*) {
    return static_cast<int>(std::size(kVendorTagIds));
}

static void vtGetAllTags(const vendor_tag_ops_t*, uint32_t* tagArray) {
    if (!tagArray) return;
    for (size_t i = 0; i < std::size(kVendorTagIds); ++i) tagArray[i] = kVendorTagIds[i];
}

static const char* vtGetSectionName(const vendor_tag_ops_t*, uint32_t tag) {
    if (tag == ExternalCameraDevice::kTagQcomLogicalCameraType)
        return "org.codeaurora.qcamera3.logicalCameraType";
    if (tag == ExternalCameraDevice::kTagOplusLogicalCameraType)
        return "com.oplus.logical.camera";
    if (tag == ExternalCameraDevice::kTagAwbCct) return kAwbCctSection;
    if (manualWbTagName(tag)) return kManualWbSection;
    return nullptr;
}

static const char* vtGetTagName(const vendor_tag_ops_t*, uint32_t tag) {
    if (tag == ExternalCameraDevice::kTagQcomLogicalCameraType) return "logical_camera_type";
    if (tag == ExternalCameraDevice::kTagOplusLogicalCameraType) return "type";
    return manualWbTagName(tag);
}

static int vtGetTagType(const vendor_tag_ops_t*, uint32_t tag) {
    if (tag == ExternalCameraDevice::kTagQcomLogicalCameraType ||
        tag == ExternalCameraDevice::kTagOplusLogicalCameraType || manualWbTagName(tag))
        return TYPE_INT32;
    return -1;
}

static const vendor_tag_ops_t kVendorTagOps = {
    .get_tag_count = vtGetTagCount,
    .get_all_tags = vtGetAllTags,
    .get_section_name = vtGetSectionName,
    .get_tag_name = vtGetTagName,
    .get_tag_type = vtGetTagType,
};

static void registerVendorTagOps() {
    set_camera_metadata_vendor_ops(&kVendorTagOps);
}

// Exercises the real AIDL metadata and stream checks without registering a
// service, touching a camera or opening any client-supplied path.
static int checkMetadata() {
    registerVendorTagOps();
    namespace device=::aidl::android::hardware::camera::device;
    namespace graphics=::aidl::android::hardware::graphics::common;
    for (int present=0; present<16; ++present) {
        int seen[4]={-1,-1,-1,-1};
        bool duplicate=false;
        registerCameras([&](int sensor,int publicId) {
            if (!(present & (1<<sensor))) return false;
            if (seen[publicId]!=-1) duplicate=true;
            seen[publicId]=sensor;
            return true;
        });
        if (duplicate || seen[0] != ((present&4) ? MAIN : (present&1) ? ULTRAWIDE : -1)
            || seen[1] != ((present&2) ? FRONT : -1)
            || seen[2] != ((present&5)==5 ? ULTRAWIDE : -1)
            || seen[3] != ((present&8) ? MACRO : -1)) return 12;
    }
    puts("PASS 16 sensor combinations, main priority, independent front and macro and ultrawide fallback");
    {
        unsigned frames=0;
        int error=0;
        if (const int r=camss::autofocusModelTest(&frames,&error)) return r;
        printf("PASS autofocus model: 5 subject distances focused within %d codes in at most %u frames"
               " (%u ms at 30 fps); lock, cancel, verify, rescan, AUTO, flat and deep scenes, fixed focus\n",
               error,frames,frames*1000/30);
    }
    {
        unsigned frames=0;
        if (const int r=camss::flashModelTest(&frames)) return 40+r;
        printf("PASS flash model: always, auto in the dark and in daylight, torch, cancel, timeouts;"
               " pre-flash metered in %u frames (%u ms)\n",frames,frames*1000/30);
        if (const int r=camss::torchHubTest()) return 60+r;
        printf("PASS torch: status per camera, changes only, 5 levels, sessions (stand-in LED)\n");
    }
    const bool led=camss::FlashLed::instance().available();
    printf("%s flash LED %s\n",led ? "PASS" : "NOTE",
           led ? camss::FlashLed::instance().name().c_str() : "not found: no flash reported");
    auto checkCommonChars = [&](const camera_metadata_t* raw, bool logicalRear) -> int {
        camera_metadata_ro_entry ce{};
        if (find_camera_metadata_ro_entry(raw, ANDROID_LENS_INFO_HYPERFOCAL_DISTANCE, &ce) ||
            ce.count != 1 || !(ce.data.f[0] >= 0.0f) ||
            (logicalRear ? ce.data.f[0] <= 0.0f : false)) return 101;
        bool hasHfKey = false;
        if (find_camera_metadata_ro_entry(raw, ANDROID_REQUEST_AVAILABLE_CHARACTERISTICS_KEYS, &ce))
            return 102;
        for (size_t i = 0; i < ce.count; ++i) {
            if (ce.data.i32[i] == ANDROID_LENS_INFO_HYPERFOCAL_DISTANCE) hasHfKey = true;
        }
        if (!hasHfKey) return 103;
        const int32_t wantType = logicalRear ? 2 : 0;
        if (find_camera_metadata_ro_entry(raw, ExternalCameraDevice::kTagQcomLogicalCameraType, &ce) ||
            ce.count != 1 || ce.data.i32[0] != wantType) return 104;
        if (find_camera_metadata_ro_entry(raw, ExternalCameraDevice::kTagOplusLogicalCameraType, &ce) ||
            ce.count != 1 || ce.data.i32[0] != wantType) return 105;
        return 0;
    };
    for (int id=0; id<4; ++id) {
        auto c=ExternalCameraConfig::loadFromCfg();
        configure(c,id);
        const int publicId=id==MAIN ? 0 : id==ULTRAWIDE ? 2 : id;
        auto dev=ndk::SharedRefBase::make<ExternalCameraDevice>("/dev/null",c,publicId);
        device::CameraMetadata chars;
        if (!dev->getCameraCharacteristics(&chars).isOk() || chars.metadata.empty()) return 2;
        const auto* raw=reinterpret_cast<const camera_metadata_t*>(chars.metadata.data());
        size_t size=chars.metadata.size();
        if (validate_camera_metadata_structure(raw,&size)) return 3;
        if (const int cr = checkCommonChars(raw, false)) return cr;
        camera_metadata_ro_entry entry{};
        if (find_camera_metadata_ro_entry(raw,ANDROID_LENS_FACING,&entry) || entry.count!=1 ||
            entry.data.u8[0]!=(id==1 ? ANDROID_LENS_FACING_FRONT : ANDROID_LENS_FACING_BACK)) return 4;
        if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_ORIENTATION,&entry) ||
            entry.count!=1 || entry.data.i32[0]!=c.orientation) return 5;
        if (find_camera_metadata_ro_entry(raw,ANDROID_CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES,
                                          &entry) || entry.count%2) return 8;
        bool variable=false, fixed=false;
        for (size_t i=0; i<entry.count; i+=2) {
            const auto lo=entry.data.i32[i], hi=entry.data.i32[i+1];
            variable |= lo==15 && hi==30;
            fixed |= lo==30 && hi==30;
        }
        if (!variable || !fixed) return 9;
        printf("PASS camera %d preview 15-30 and fixed 30 fps targets\n",id);
        const auto& m=camss::mode(id);
        if (m.stride != ((m.width/4*5+15)&~15u)) return 10;
        const unsigned w=m.width/2, h=m.height/2;
        if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_INFO_PIXEL_ARRAY_SIZE,&entry)
            || entry.count!=2 || entry.data.i32[0]!=static_cast<int>(m.width)
            || entry.data.i32[1]!=static_cast<int>(m.height)) return 13;
        unsigned jw, jh;
        camss::fullJpegSize(m,&jw,&jh);
        if (jw*3!=jh*4) return 27;
        printf("PASS public ID %d maps to %s%ux%u preview, %ux%u JPEG (exact 4:3) via %s\n",
               publicId,m.sensor,w,h,jw,jh,m.phy);
        std::vector<uint8_t> packed(m.height*m.stride, 96);
        std::vector<uint8_t> y(w*h), cb(w*h/4), cr(w*h/4);
        camss::Preview conv;
        auto draw=[&](size_t len) {
            return conv.convert(m.fourcc,packed.data(),len,w,h,y.data(),w,
                                cb.data(),cr.data(),w/2);
        };
        if (draw(packed.size()-1)==0 || draw(packed.size())!=0) return 11;
        printf("PASS %s%ux%u synthetic RAW10 and truncated frame rejection\n",
               m.sensor,m.width,m.height);
        {
            // Full-size stills: a flat colour field must give the preview
            // path's colour (proves the Bayer phase; one code apart at most, as
            // the shading gain is taken per chroma sample and those differ in
            // size), and a truncated frame must be rejected.
            const raw10_bayer order=raw10_order(m.pattern);
            const bool quad=raw10_is_quad(m.pattern);
            const unsigned rx=(order==RAW10_BGGR || order==RAW10_GRBG) ? 1 : 0;
            const unsigned ry=(order==RAW10_BGGR || order==RAW10_GBRG) ? 1 : 0;
            std::vector<uint8_t> field(m.height*m.stride, 0);
            for (unsigned yy=0; yy<m.height; ++yy) {
                for (unsigned x=0; x<m.width; ++x) {
                    const size_t bx=raw10_place(x,quad), by=raw10_place(yy,quad);
                    const bool red=(bx&1)==rx && (by&1)==ry, blue=(bx&1)!=rx && (by&1)!=ry;
                    const unsigned v=red ? 600 : blue ? 170 : 330;
                    uint8_t* g=field.data()+yy*m.stride+x/4*5;
                    g[x&3]=static_cast<uint8_t>(v>>2);
                    g[4]=static_cast<uint8_t>((g[4]&~(3u<<(2*(x&3))))|((v&3u)<<(2*(x&3))));
                }
            }
            camss::Preview both;
            std::vector<uint8_t> fy(m.width*m.height), fcb(m.width*m.height/4),
                    fcr(m.width*m.height/4);
            if (both.convert(m.fourcc,field.data(),field.size(),w,h,y.data(),w,
                             cb.data(),cr.data(),w/2)) return 21;
            if (both.convertFull(m.fourcc,field.data(),field.size()-1,m.width,m.height,
                                 fy.data(),m.width,fcb.data(),fcr.data(),m.width/2)==0) return 22;
            const auto t0=std::chrono::steady_clock::now();
            if (both.convertFull(m.fourcc,field.data(),field.size(),m.width,m.height,
                                 fy.data(),m.width,fcb.data(),fcr.data(),m.width/2)) return 23;
            const long long ms=std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now()-t0).count();
            const size_t f=(m.height/2)*m.width+m.width/2, fc=(m.height/4)*(m.width/2)+m.width/4;
            const size_t p=(h/2)*w+w/2, pc=(h/4)*(w/2)+w/4;
            auto differ=[](int a, int b) { return a-b>1 || b-a>1; };
            if (differ(fy[f],y[p]) || differ(fcb[fc],cb[pc]) || differ(fcr[fc],cr[pc]) ||
                fcr[fc]<=128) return 24;
            printf("PASS %s%ux%u full-size demosaic matches preview colour (Y%u Cb%u Cr%u), %lld ms\n",
                   m.sensor,m.width,m.height,fy[f],fcb[fc],fcr[fc],ms);
        }
        const bool lensAf=camss::hasFocusLens(id);
        if (find_camera_metadata_ro_entry(raw,ANDROID_CONTROL_AF_AVAILABLE_MODES,&entry)
            || entry.count!=(lensAf ? 4u : 1u) || entry.data.u8[0]!=ANDROID_CONTROL_AF_MODE_OFF
            || (lensAf && entry.data.u8[3]!=ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE)) return 14;
        if (find_camera_metadata_ro_entry(raw,ANDROID_CONTROL_MAX_REGIONS,&entry) || entry.count!=3
            || entry.data.i32[2]!=(lensAf ? 1 : 0)) return 28;
        if (find_camera_metadata_ro_entry(raw,ANDROID_LENS_INFO_MINIMUM_FOCUS_DISTANCE,&entry)
            || entry.count!=1 || (entry.data.f[0]>0.0f)!=lensAf) return 29;
        if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_INFO_ACTIVE_ARRAY_SIZE,&entry)
            || entry.count!=4) return 18;
        {
            // Own entry: `entry` must keep the active array size for the result test.
            camera_metadata_ro_entry fe{};
            const bool flash=id!=FRONT && led;
            if (find_camera_metadata_ro_entry(raw,ANDROID_FLASH_INFO_AVAILABLE,&fe) || fe.count!=1
                || (fe.data.u8[0]==ANDROID_FLASH_INFO_AVAILABLE_TRUE)!=flash) return 30;
            if (find_camera_metadata_ro_entry(raw,ANDROID_CONTROL_AE_AVAILABLE_MODES,&fe)
                || fe.count!=(flash ? 4u : 2u) || fe.data.u8[0]!=ANDROID_CONTROL_AE_MODE_OFF
                || fe.data.u8[1]!=ANDROID_CONTROL_AE_MODE_ON
                || (flash && fe.data.u8[3]!=ANDROID_CONTROL_AE_MODE_ON_ALWAYS_FLASH)) return 31;
            const bool strength=!find_camera_metadata_ro_entry(raw,
                    ANDROID_FLASH_INFO_STRENGTH_MAXIMUM_LEVEL,&fe);
            if (strength!=flash || (flash && fe.data.i32[0]!=camss::TorchHub::kLevels)) return 32;
            printf("PASS camera %d %s\n",id,flash ? "flash: AE on/auto/always, torch 5 levels" : "no flash");
        }
        for (bool settled : {false,true}) {
            ::android::hardware::camera::common::V1_0::helper::CameraMetadata result;
            const uint8_t trigger=ANDROID_CONTROL_AF_TRIGGER_START;
            ::android::hardware::camera::device::implementation::AeResult aer;
            aer.state=settled ? ANDROID_CONTROL_AE_STATE_CONVERGED : ANDROID_CONTROL_AE_STATE_SEARCHING;
            aer.flashState=ANDROID_FLASH_STATE_READY;
            aer.exposureNs=10000000;
            aer.sensitivity=200;
            aer.frameDurationNs=33333333;
            aer.rollingShutterSkewNs=15000000;
            aer.blackLevel=m.black;
            ::android::hardware::camera::device::implementation::AfResult afr;
            afr.state=settled ? ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED
                              : ANDROID_CONTROL_AF_STATE_ACTIVE_SCAN;
            afr.lensState=settled ? ANDROID_LENS_STATE_STATIONARY : ANDROID_LENS_STATE_MOVING;
            afr.focusDistance=2.5f;
            if (result.update(ANDROID_CONTROL_AF_TRIGGER,&trigger,1) ||
                ::android::hardware::camera::device::implementation::fillCaptureResultCommon(
                    result,1000000,entry,aer,afr)) return 19;
            auto af=result.find(ANDROID_CONTROL_AF_STATE);
            auto ae=result.find(ANDROID_CONTROL_AE_STATE);
            auto lensState=result.find(ANDROID_LENS_STATE);
            auto distance=result.find(ANDROID_LENS_FOCUS_DISTANCE);
            auto flashState=result.find(ANDROID_FLASH_STATE);
            if (flashState.count!=1 || flashState.data.u8[0]!=ANDROID_FLASH_STATE_READY) return 33;
            auto expR=result.find(ANDROID_SENSOR_EXPOSURE_TIME);
            auto isoR=result.find(ANDROID_SENSOR_SENSITIVITY);
            auto durR=result.find(ANDROID_SENSOR_FRAME_DURATION);
            auto blR=result.find(ANDROID_SENSOR_DYNAMIC_BLACK_LEVEL);
            auto wlR=result.find(ANDROID_SENSOR_DYNAMIC_WHITE_LEVEL);
            if (af.count!=1 || af.data.u8[0]!=afr.state ||
                lensState.count!=1 || lensState.data.u8[0]!=afr.lensState ||
                distance.count!=1 || distance.data.f[0]!=2.5f ||
                ae.count!=1 || ae.data.u8[0]!=(settled ? ANDROID_CONTROL_AE_STATE_CONVERGED :
                                                         ANDROID_CONTROL_AE_STATE_SEARCHING) ||
                expR.count!=1 || expR.data.i64[0]!=10000000 ||
                isoR.count!=1 || isoR.data.i32[0]!=200 ||
                durR.count!=1 || durR.data.i64[0]!=33333333 ||
                blR.count!=4 || blR.data.f[0]!=static_cast<float>(m.black) ||
                wlR.count!=1 || wlR.data.i32[0]!=1023) return 20;
        }
        printf("PASS %s%s, AF, lens and exposure result metadata\n",m.sensor,
               lensAf ? "AF modes off/auto/video/picture, 1 AF region" : "fixed focus");
        if (id==MAIN || id==MACRO) {
            // start() uses the per-sensor limits, so the test must too.
            auto limits=camss::OmniExposure::limitsForSensor(id==MAIN ? 2 : 3);
            camss::OmniExposure ae;
            if (!ae.start(id==MAIN,limits.startLines,limits.startGain)) return 15;
            std::fill(packed.begin(),packed.end(),255);
            camss::Preview white;
            if (white.convert(m.fourcc,packed.data(),packed.size(),w,h,y.data(),w,
                                cb.data(),cr.data(),w/2) || y[0]<210 || y.back()<210) return 16;
            int changes=0;
            auto state=ae.update(packed.data(),packed.size(),m.width,m.height,m.stride,
                m.pattern,
                [&](camss::OmniExposure::Control ctrl,int value) {
                    ++changes;
                    return ctrl==camss::OmniExposure::Control::Gain ?
                            value>=limits.minGain && value<limits.startGain :
                            value>=4 && value<limits.startLines;
                });
            // One step down, in time and gain at once
            if (state!=camss::OmniExposure::State::Searching || !changes || changes>2 ||
                ae.exposureLines()>=limits.startLines) return 17;
            printf("PASS %swhite RAW renders bright and reduces exposure\n",m.sensor);
        }
        device::StreamConfiguration config{};
        config.streams.resize(2);
        auto& preview=config.streams[0];
        preview.id=0;
        preview.width=640;
        preview.height=480;
        preview.streamType=device::StreamType::OUTPUT;
        preview.format=graphics::PixelFormat::IMPLEMENTATION_DEFINED;
        auto& jpeg=config.streams[1];
        jpeg.id=1;
        jpeg.width=m.width/2;
        jpeg.height=m.height/2;
        jpeg.streamType=device::StreamType::OUTPUT;
        jpeg.format=graphics::PixelFormat::BLOB;
        jpeg.dataSpace=graphics::Dataspace::JFIF;
        bool ok=false;
        if (!dev->isStreamCombinationSupported(config,&ok).isOk() || !ok) return 6;
        jpeg.width=jw;
        jpeg.height=jh;
        if (!dev->isStreamCombinationSupported(config,&ok).isOk() || !ok) return 25;
        // Verify RAW16 + MANUAL_SENSOR characteristics and stream combos.
        {
            camera_metadata_ro_entry re{};
            if (find_camera_metadata_ro_entry(raw,ANDROID_REQUEST_AVAILABLE_CAPABILITIES,&re)) return 80;
            bool hasRaw=false, hasManual=false, hasBc=false;
            for (size_t i=0; i<re.count; ++i) {
                hasBc |= re.data.u8[i]==ANDROID_REQUEST_AVAILABLE_CAPABILITIES_BACKWARD_COMPATIBLE;
                hasRaw |= re.data.u8[i]==ANDROID_REQUEST_AVAILABLE_CAPABILITIES_RAW;
                hasManual |= re.data.u8[i]==ANDROID_REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR;
            }
            if (!hasBc || !hasRaw || !hasManual) return 81;
            if (find_camera_metadata_ro_entry(raw,ANDROID_REQUEST_MAX_NUM_OUTPUT_STREAMS,&re)
                || re.count!=3 || re.data.i32[0]!=1 || re.data.i32[1]!=2 || re.data.i32[2]!=1) return 82;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_INFO_COLOR_FILTER_ARRANGEMENT,&re)
                || re.count!=1) return 83;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_INFO_WHITE_LEVEL,&re)
                || re.count!=1 || re.data.i32[0]!=1023) return 84;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_BLACK_LEVEL_PATTERN,&re)
                || re.count!=4 || re.data.i32[0]!=m.black) return 85;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_INFO_EXPOSURE_TIME_RANGE,&re)
                || re.count!=2 || re.data.i64[0]<=0 || re.data.i64[1]<=re.data.i64[0]) return 86;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_INFO_SENSITIVITY_RANGE,&re)
                || re.count!=2 || re.data.i32[0]!=100 || re.data.i32[1]<=100) return 87;
            if (find_camera_metadata_ro_entry(raw,ANDROID_CONTROL_AE_LOCK_AVAILABLE,&re)
                || re.count!=1 || re.data.u8[0]!=ANDROID_CONTROL_AE_LOCK_AVAILABLE_TRUE) return 88;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_COLOR_TRANSFORM1,&re)
                || re.count!=9) return 89;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SENSOR_FORWARD_MATRIX1,&re)
                || re.count!=9) return 90;
            if (find_camera_metadata_ro_entry(raw,ANDROID_SCALER_AVAILABLE_STREAM_CONFIGURATIONS,&re)
                || re.count%4) return 91;
            bool foundRawCfg=false;
            for (size_t i=0; i<re.count; i+=4) {
                if (re.data.i32[i]==HAL_PIXEL_FORMAT_RAW16
                    && re.data.i32[i+1]==static_cast<int>(m.width)
                    && re.data.i32[i+2]==static_cast<int>(m.height)) foundRawCfg=true;
            }
            if (!foundRawCfg) return 92;
            device::StreamConfiguration rawCfg{};
            rawCfg.streams.resize(3);
            rawCfg.streams[0]=preview;
            rawCfg.streams[1]=jpeg;
            rawCfg.streams[2].id=2;
            rawCfg.streams[2].width=m.width;
            rawCfg.streams[2].height=m.height;
            rawCfg.streams[2].streamType=device::StreamType::OUTPUT;
            rawCfg.streams[2].format=graphics::PixelFormat::RAW16;
            rawCfg.streams[2].dataSpace=graphics::Dataspace::ARBITRARY;
            if (!dev->isStreamCombinationSupported(rawCfg,&ok).isOk() || !ok) return 93;
            rawCfg.streams[2].dataSpace=graphics::Dataspace::UNKNOWN;
            if (!dev->isStreamCombinationSupported(rawCfg,&ok).isOk() || !ok) return 94;
            rawCfg.streams[2].width=m.width/2;
            if (!dev->isStreamCombinationSupported(rawCfg,&ok).isOk() || ok) return 95;
            // Two RAW16 streams must be rejected.
            rawCfg.streams[2].width=m.width;
            rawCfg.streams.push_back(rawCfg.streams[2]);
            rawCfg.streams[3].id=3;
            if (!dev->isStreamCombinationSupported(rawCfg,&ok).isOk() || ok) return 96;
            // Test raw10_unpack_raw16 bit accuracy + padded stride + bounds check.
            const size_t padStrideBytes = (m.width * 2 + 128);
            std::vector<uint8_t> rawIn(m.height * m.stride, 0);
            for (unsigned yy=0; yy<4; ++yy) {
                uint8_t* row = rawIn.data() + yy * m.stride;
                const unsigned vals[4] = {1023u, 513u, 64u, 255u};
                row[0] = static_cast<uint8_t>(vals[0] >> 2);
                row[1] = static_cast<uint8_t>(vals[1] >> 2);
                row[2] = static_cast<uint8_t>(vals[2] >> 2);
                row[3] = static_cast<uint8_t>(vals[3] >> 2);
                row[4] = static_cast<uint8_t>((vals[0]&3u) | ((vals[1]&3u)<<2)
                                            | ((vals[2]&3u)<<4) | ((vals[3]&3u)<<6));
            }
            std::vector<uint8_t> rawOut(m.height * padStrideBytes, 0xaa);
            const size_t padTail = m.stride - (m.width / 4 * 5);
            if (raw10_unpack_raw16(rawIn.data(), rawIn.size() - padTail - 1, m.stride, m.width, m.height,
                                   m.pattern, reinterpret_cast<uint16_t*>(rawOut.data()), rawOut.size(),
                                   padStrideBytes)) return 97;
            if (!raw10_unpack_raw16(rawIn.data(), rawIn.size(), m.stride, m.width, m.height,
                                    m.pattern, reinterpret_cast<uint16_t*>(rawOut.data()), rawOut.size(),
                                    padStrideBytes)) return 98;
            const auto* p0 = reinterpret_cast<const uint16_t*>(rawOut.data());
            const auto* p1 = reinterpret_cast<const uint16_t*>(rawOut.data() + padStrideBytes);
            const size_t one=raw10_place(1,raw10_is_quad(m.pattern)), two=one^3;
            if (p0[0]!=1023 || p0[one]!=513 || p0[two]!=64 || p0[3]!=255 ||
                p1[0]!=1023 || p1[one]!=513 || p1[two]!=64 || p1[3]!=255 ||
                rawOut[m.width*2]!=0xaa) return 99;
            // Verify ISO <-> gain round-trip bounds for this sensor.
            const auto tm = camss::OmniExposure::timingForSensor(id);
            const int32_t maxIso = camss::OmniExposure::gainCodeToIso(id, tm.drvMaxGain);
            if (camss::OmniExposure::isoToGainCode(id, 100) != tm.drvMinGain ||
                camss::OmniExposure::isoToGainCode(id, maxIso) != tm.drvMaxGain) return 100;
            printf("PASS %sRAW16 (%ux%u), MANUAL_SENSOR (ISO 100..%d, exp %.2f..%.2f ms), DNG metadata, unpack\n",
                   m.sensor, m.width, m.height, maxIso,
                   tm.minLines * tm.lineNs / 1e6, tm.maxLines * tm.lineNs / 1e6);
        }
        preview.width=m.width;
        preview.height=m.height;
        if (!dev->isStreamCombinationSupported(config,&ok).isOk() || ok) return 26;
        preview.width=640;
        preview.height=480;
        jpeg.width=8192;
        if (!dev->isStreamCombinationSupported(config,&ok).isOk() || ok) return 7;
        printf("PASS camera %d metadata, facing, orientation, preview and JPEG combinations\n",id);
    }
    {
        auto c = ExternalCameraConfig::loadFromCfg();
        configure(c, MAIN);
        c.isLogicalRear = true;
        c.minZoom = 0.6f;
        auto dev = ndk::SharedRefBase::make<ExternalCameraDevice>("/dev/null", c, 4);
        device::CameraMetadata chars;
        if (!dev->getCameraCharacteristics(&chars).isOk() || chars.metadata.empty()) return 106;
        const auto* raw = reinterpret_cast<const camera_metadata_t*>(chars.metadata.data());
        size_t size = chars.metadata.size();
        if (validate_camera_metadata_structure(raw, &size)) return 107;
        if (const int cr = checkCommonChars(raw, true)) return 10 + cr;
        puts("PASS logical rear SAT camera 4 metadata, hyperfocal distance, and logical_camera_type=2");
    }
    {
        const auto prov = ndk::SharedRefBase::make<ExternalCameraProvider>();
        std::vector<VendorTagSection> sections;
        if (!prov->getVendorTags(&sections).isOk() || sections.size() != 4 ||
            sections[2].tags.size() != 3 || sections[3].tags.size() != 1) return 120;
        puts("PASS vendor tags declared (qcom + oplus logical_camera_type, manualWB, AWBCCT)");
    }
    return 0;
}

ExternalCameraProvider::ExternalCameraProvider()
    : cfg{ExternalCameraConfig::loadFromCfg(), ExternalCameraConfig::loadFromCfg(),
          ExternalCameraConfig::loadFromCfg(), ExternalCameraConfig::loadFromCfg(),
          ExternalCameraConfig::loadFromCfg()} {
    // A provider that died with the LED on must not leave it on.
    if (camss::FlashLed::instance().available()) camss::FlashLed::instance().set(0);
    std::unordered_map<std::string, std::shared_ptr<ExternalCameraDevice>> rearPhys;
    std::string mainVideo;
    registerCameras([&](int sensor, int publicId) {
        camss::Graph graph;
        if (!graph.discover(sensor)) {
            ALOGI("Missing graph for %s",camss::mode(sensor).sensor);
            return false;
        }
        auto& c=cfg[sensor];
        configure(c,sensor);
        auto dev=ndk::SharedRefBase::make<ExternalCameraDevice>(graph.video,c,publicId);
        if (dev->isInitFailed()) {
            ALOGE("Camera %s metadata initialization failed",camss::mode(sensor).sensor);
            return false;
        }
        std::string name="device@"+ExternalCameraDevice::kDeviceVersion+"/internal/"+std::to_string(publicId);
        if (!devices.emplace(name,dev).second) return false;
        if (sensor!=FRONT) {
            rearPhys.emplace(std::to_string(publicId), dev);
            if (sensor==MAIN) mainVideo = graph.video;
            if (camss::FlashLed::instance().available())
                camss::TorchHub::instance().addCamera(publicId);
        }
        ALOGI("Registered %s for %s on %s",name.c_str(),camss::mode(sensor).sensor,graph.video.c_str());
        return true;
    });
    if (rearPhys.count("0") && rearPhys.count("2") && !mainVideo.empty()) {
        auto& c = cfg[4];
        configure(c, MAIN);
        c.isLogicalRear = true;
        c.minZoom = 0.6f;
        auto dev = ndk::SharedRefBase::make<ExternalCameraDevice>(mainVideo, c, 4);
        if (!dev->isInitFailed()) {
            dev->setPhysicalDevices(rearPhys);
            std::string name = "device@" + ExternalCameraDevice::kDeviceVersion + "/internal/4";
            if (devices.emplace(name, dev).second) {
                if (camss::FlashLed::instance().available())
                    camss::TorchHub::instance().addCamera(4);
                ALOGI("Registered logical rear SAT %s (0=main, 2=uw, zoom 0.6..8.0)", name.c_str());
            }
        } else {
            ALOGE("Logical rear SAT camera 4 metadata initialization failed");
        }
    }
}
ndk::ScopedAStatus ExternalCameraProvider::setCallback(const std::shared_ptr<ICameraProviderCallback>& cb) {
    if (!cb) return fromStatus(Status::ILLEGAL_ARGUMENT);
    Mutex::Autolock l(lock);
    callback=cb;
    // Torch status of every rear camera (they share one LED).
    camss::TorchHub::instance().setNotify([cb](int id,int status) {
        const std::string name="device@"+ExternalCameraDevice::kDeviceVersion+"/internal/"+
                std::to_string(id);
        auto r=cb->torchModeStatusChange(name,
                static_cast<::aidl::android::hardware::camera::common::TorchModeStatus>(status));
        if (!r.isOk()) ALOGW("torchModeStatusChange %s %d failed",name.c_str(),status);
    });
    return ndk::ScopedAStatus::ok();
}
ndk::ScopedAStatus ExternalCameraProvider::getVendorTags(std::vector<VendorTagSection>* out) {
    using ::aidl::android::hardware::camera::common::CameraMetadataType;
    using ::aidl::android::hardware::camera::common::VendorTag;
    out->clear();
    out->push_back(VendorTagSection{
            .sectionName = "org.codeaurora.qcamera3.logicalCameraType",
            .tags = {VendorTag{
                    .tagId = static_cast<int32_t>(ExternalCameraDevice::kTagQcomLogicalCameraType),
                    .tagName = "logical_camera_type",
                    .tagType = CameraMetadataType::INT32,
            }},
    });
    out->push_back(VendorTagSection{
            .sectionName = "com.oplus.logical.camera",
            .tags = {VendorTag{
                    .tagId = static_cast<int32_t>(ExternalCameraDevice::kTagOplusLogicalCameraType),
                    .tagName = "type",
                    .tagType = CameraMetadataType::INT32,
            }},
    });
    VendorTagSection wb;
    wb.sectionName = kManualWbSection;
    for (uint32_t tag : {ExternalCameraDevice::kTagManualWbMode,
                         ExternalCameraDevice::kTagManualWbKelvin,
                         ExternalCameraDevice::kTagManualWbRange}) {
        VendorTag t;
        t.tagId = static_cast<int32_t>(tag);
        t.tagName = manualWbTagName(tag);
        t.tagType = CameraMetadataType::INT32;
        wb.tags.push_back(t);
    }
    out->push_back(wb);
    out->push_back(VendorTagSection{
            .sectionName = kAwbCctSection,
            .tags = {VendorTag{
                    .tagId = static_cast<int32_t>(ExternalCameraDevice::kTagAwbCct),
                    .tagName = manualWbTagName(ExternalCameraDevice::kTagAwbCct),
                    .tagType = CameraMetadataType::INT32,
            }},
    });
    return ndk::ScopedAStatus::ok();
}
ndk::ScopedAStatus ExternalCameraProvider::getCameraIdList(std::vector<std::string>* out) {
    out->clear();
    for (const auto& pair : devices) out->push_back(pair.first);
    return ndk::ScopedAStatus::ok();
}
ndk::ScopedAStatus ExternalCameraProvider::getCameraDeviceInterface(
        const std::string& name, std::shared_ptr<ICameraDevice>* out) {
    auto it=devices.find(name);
    if (it==devices.end()) return fromStatus(Status::ILLEGAL_ARGUMENT);
    *out=it->second;
    return ndk::ScopedAStatus::ok();
}
ndk::ScopedAStatus ExternalCameraProvider::notifyDeviceStateChange(int64_t) {
    return ndk::ScopedAStatus::ok();
}
ndk::ScopedAStatus ExternalCameraProvider::getConcurrentCameraIds(
        std::vector<ConcurrentCameraIdCombination>* out) {
    out->clear();
    return ndk::ScopedAStatus::ok();
}
ndk::ScopedAStatus ExternalCameraProvider::isConcurrentStreamCombinationSupported(
        const std::vector<CameraIdAndStreamCombination>&, bool* out) {
    *out=false;
    return ndk::ScopedAStatus::ok();
}
}
int main(int argc,char** argv) {
    // A dumpsys reader that stops early must not kill the provider.
    signal(SIGPIPE, SIG_IGN);
    android::hardware::camera::provider::implementation::registerVendorTagOps();
    if (argc==2 && std::string(argv[1])=="--check-metadata")
        return android::hardware::camera::provider::implementation::checkMetadata();
    if (argc==2 && std::string(argv[1])=="--check-gpu")
        return camss::checkGpu();
    using android::hardware::camera::provider::implementation::ExternalCameraProvider;
    ABinderProcess_setThreadPoolMaxThreadCount(6);
    auto provider=ndk::SharedRefBase::make<ExternalCameraProvider>();
    std::string name=std::string(ExternalCameraProvider::descriptor)+"/internal/0";
    if (AServiceManager_addService(provider->asBinder().get(),name.c_str())!=EX_NONE) {
        ALOGE("Failed to register %s",name.c_str());
        return 1;
    }
    ABinderProcess_joinThreadPool();
    return 1;
}
