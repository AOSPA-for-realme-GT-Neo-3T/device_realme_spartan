// SPDX-License-Identifier: Apache-2.0
#define LOG_TAG "SpartanGpuIsp"
#include "GpuIsp.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <vulkan/vulkan.h>

#ifdef __ANDROID__
#include <log/log.h>
#else
#include <cstdio>
#define SPARTAN_LOG(level, ...) \
    (fprintf(stderr, level " " LOG_TAG ": " __VA_ARGS__), fputc('\n', stderr))
#define ALOGI(...) SPARTAN_LOG("I", __VA_ARGS__)
#define ALOGW(...) SPARTAN_LOG("W", __VA_ARGS__)
#define ALOGE(...) SPARTAN_LOG("E", __VA_ARGS__)
#endif

#include "gpu_isp_spv.h"
#include "gpu_scale_spv.h"

namespace camss {
namespace {

// Push constants; the layout of Params in gpu_isp.comp.
struct Params {
    int32_t rawW, rawH, rawStride, diag, swapRB, black, sat;
    int32_t col0, row0, cols, rows;
    int32_t thresh, gain, yPitch, cPitch, cSize;
    int32_t srcY, dstY, dstYOut, srcC, dstC, dstCOut;
};
static_assert(sizeof(Params) <= 128, "push constant size");  // Vulkan guarantees 128

// Push constants of gpu_scale.comp.
struct ScaleParams {
    int32_t srcOff, srcPitch, loX, hiX, loY, hiY, x0, y0, dx, dy;
    int32_t dstOff, dstPitch, dstW, dstH, range, srcOff2;
};

// The tables of a frame; the layout of LutBuf in gpu_isp.comp.
struct Tables {
    uint8_t tone[RAW10_TONE_N], toneEnd[4];  // the curve, and its last code once more
    struct { uint16_t r, g; uint32_t b; } grid[RAW10_LSC_N];
    uint32_t stepX, stepY;
    int32_t ccm[9], wb[3];
};
static_assert(sizeof(Tables) == (797 + 12) * 4, "table layout");

constexpr size_t kMaxImports = 8;
// The passes of gpu_isp.comp.
enum Pass : uint32_t {
    kPreview, kChromaSmooth, kLumaDenoise, kLumaSharpen, kFull, kChromaDenoise2, kLumaBoth,
    kPreviewQuad, kFullQuad, kChromaDenoise4, kChromaDenoise8, kLumaDenoise2, kPasses
};
constexpr uint32_t kScales = 5;  // the modes of gpu_scale.comp
constexpr uint32_t kGroupX = 16, kGroupY = 16;  // the workgroup size in both shaders

size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// A zeroed Vulkan info struct of type s.
template <typename T>
T vk(VkStructureType s) {
    T t{};
    t.sType = s;
    return t;
}

// The bindings of gpu_isp.comp: RAW, work (written), out, tables, work (read);
// of gpu_scale.comp: out, scaled.
const std::vector<VkDescriptorType> kIspTypes = {
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER};
const std::vector<VkDescriptorType> kScaleTypes = {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};

double msSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t)
            .count();
}

#define VK_OR_FAIL(call)                                       \
    do {                                                       \
        const VkResult r_ = (call);                            \
        if (r_ != VK_SUCCESS) {                                \
            ALOGE("%s failed: %d", #call, static_cast<int>(r_)); \
            return false;                                      \
        }                                                      \
    } while (0)

}  // namespace

struct GpuIsp::Impl {
    struct Buffer {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        uint8_t* map = nullptr;
        bool coherent = true;
        VkBufferView texels = VK_NULL_HANDLE;  // as 16-byte texels
    };
    struct Import {
        dev_t dev = 0;
        ino_t ino = 0;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBufferView texels = VK_NULL_HANDLE;
        size_t size = 0;
        uint64_t used = 0;
    };

    bool tried = false, ok = false;
    std::string name;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    bool dmabuf = false, foreign = false, importWarned = false;
    PFN_vkGetMemoryFdPropertiesKHR getFdProps = nullptr;
    VkPhysicalDeviceMemoryProperties memProps{};
    struct Program {
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkShaderModule shader = VK_NULL_HANDLE;
        // One for each value of specialization constant 0, made on first use:
        // the driver takes a tenth of a second and more for each.
        std::vector<VkPipeline> pipes;
        std::unique_ptr<std::once_flag[]> once;
    };
    Program isps, scaler;
    std::thread builder;  // makes the pipelines that no frame has asked for yet
    std::atomic_bool stopping{false};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE, scaleSets[2]{};
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    // Per-pass GPU timestamps, when profiling.
    VkQueryPool queries = VK_NULL_HANDLE;
    double tsPeriodNs = 0.0;
    uint64_t tsMask = 0;
    uint64_t waitNs = 2000000000ull;
    bool profile = false;
    Buffer work, out, inner, lut, staging, scaledSlots[2];
    std::vector<Import> imports;
    uint64_t useCount = 0;
    Tables tables{};
    bool lutValid = false;
    Timing timing;

    ~Impl();
    bool init();
    bool makeProgram(Program& p, const uint32_t* code, size_t codeSize,
                     const std::vector<VkDescriptorType>& types, uint32_t pushSize,
                     uint32_t variants);
    void freeProgram(Program& p);
    VkPipeline pipeline(Program& p, uint32_t variant);  // null: failed
    int memoryType(uint32_t bits, VkMemoryPropertyFlags need, VkMemoryPropertyFlags want) const;
    bool makeBuffer(Buffer& b, VkDeviceSize size, VkMemoryPropertyFlags need,
                    VkMemoryPropertyFlags want);
    void freeBuffer(Buffer& b);
    bool makeTexels(VkBuffer buf, VkDeviceSize size, VkBufferView& view);
    const Import* importRaw(int fd, size_t len);
    void freeImport(Import& i);
    void releaseImports();
    void releaseImport(int fd);
    struct Region { int x, y, w, h; };  // luma samples
    static Region regionOf(const GpuFrame& f, int W, int H, int reach);
    bool run(const GpuFrame& f, bool fullRes);
};

GpuIsp::Impl::~Impl() {
    stopping = true;
    if (builder.joinable()) builder.join();
    if (dev) {
        vkDeviceWaitIdle(dev);
        releaseImports();
        freeBuffer(work);
        freeBuffer(out);
        freeBuffer(inner);
        freeBuffer(lut);
        freeBuffer(staging);
        for (Buffer& b : scaledSlots) freeBuffer(b);
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (queries) vkDestroyQueryPool(dev, queries, nullptr);
        if (cmdPool) vkDestroyCommandPool(dev, cmdPool, nullptr);
        if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
        freeProgram(scaler);
        freeProgram(isps);
        vkDestroyDevice(dev, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
}

bool GpuIsp::Impl::init() {
    auto app = vk<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "spartan-camera-isp";
    app.apiVersion = VK_API_VERSION_1_1;
    auto ici = vk<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ici.pApplicationInfo = &app;
    VK_OR_FAIL(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t n = 0;
    VK_OR_FAIL(vkEnumeratePhysicalDevices(instance, &n, nullptr));
    std::vector<VkPhysicalDevice> devices(n);
    VK_OR_FAIL(vkEnumeratePhysicalDevices(instance, &n, devices.data()));
    // A real GPU first; a CPU implementation only when it is all there is (host tests).
    int bestScore = -1;
    for (VkPhysicalDevice d : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(d, &props);
        if (props.apiVersion < VK_API_VERSION_1_1 ||
            props.limits.maxComputeWorkGroupInvocations < kGroupX * kGroupY)
            continue;
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, qs.data());
        int fam = -1;
        for (uint32_t i = 0; i < qn && fam < 0; ++i)
            if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) fam = static_cast<int>(i);
        if (fam < 0) continue;
        const int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU   ? 3
                          : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2
                                                                                     : 1;
        if (score > bestScore) {
            bestScore = score;
            phys = d;
            family = static_cast<uint32_t>(fam);
            name = props.deviceName;
            const uint32_t bits = qs[static_cast<size_t>(fam)].timestampValidBits;
            tsMask = bits >= 64 ? ~0ull : bits ? (1ull << bits) - 1 : 0;
            tsPeriodNs = props.limits.timestampPeriod;
            // A CPU implementation compiles the shaders on their first use.
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) waitNs = 60000000000ull;
        }
    }
    if (!phys) {
        ALOGW("No Vulkan 1.1 device with a compute queue");
        return false;
    }

    uint32_t en = 0;
    VK_OR_FAIL(vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, nullptr));
    std::vector<VkExtensionProperties> exts(en);
    VK_OR_FAIL(vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, exts.data()));
    auto has = [&](const char* e) {
        for (const auto& x : exts)
            if (!strcmp(x.extensionName, e)) return true;
        return false;
    };
    std::vector<const char*> enable;
    if (has(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
        has(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
        enable.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        enable.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        dmabuf = true;
        if (has(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME)) {
            enable.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
            foreign = true;
        }
    }
    // The tables in gpu_isp.comp are arrays of 4-byte values.
    if (!has(VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME)) {
        ALOGW("No scalar block layout");
        return false;
    }
    enable.push_back(VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
    auto scalar = vk<VkPhysicalDeviceScalarBlockLayoutFeatures>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES);
    scalar.scalarBlockLayout = VK_TRUE;
    const float priority = 1.0f;
    auto qci = vk<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    auto dci = vk<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    dci.pNext = &scalar;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enable.size());
    dci.ppEnabledExtensionNames = enable.data();
    VK_OR_FAIL(vkCreateDevice(phys, &dci, nullptr, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);
    if (dmabuf) {
        getFdProps = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
                vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR"));
        dmabuf = getFdProps != nullptr;
    }
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

    if (!makeProgram(isps, kGpuIspSpv, sizeof(kGpuIspSpv), kIspTypes, sizeof(Params), kPasses) ||
        !makeProgram(scaler, kGpuScaleSpv, sizeof(kGpuScaleSpv), kScaleTypes, sizeof(ScaleParams), kScales))
        return false;
    const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4}};
    auto dpc = vk<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    dpc.maxSets = 3;
    dpc.poolSizeCount = 3;
    dpc.pPoolSizes = ps;
    VK_OR_FAIL(vkCreateDescriptorPool(dev, &dpc, nullptr, &pool));
    auto dsa = vk<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    dsa.descriptorPool = pool;
    dsa.descriptorSetCount = 1;
    dsa.pSetLayouts = &isps.setLayout;
    VK_OR_FAIL(vkAllocateDescriptorSets(dev, &dsa, &set));
    dsa.pSetLayouts = &scaler.setLayout;
    for (VkDescriptorSet& s : scaleSets) VK_OR_FAIL(vkAllocateDescriptorSets(dev, &dsa, &s));
    auto cpi = vk<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    VK_OR_FAIL(vkCreateCommandPool(dev, &cpi, nullptr, &cmdPool));
    auto cba = vk<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cba.commandPool = cmdPool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = 1;
    VK_OR_FAIL(vkAllocateCommandBuffers(dev, &cba, &cmd));
    auto fci = vk<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    VK_OR_FAIL(vkCreateFence(dev, &fci, nullptr, &fence));
    if (tsMask) {
        auto qpc = vk<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        qpc.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpc.queryCount = 6;
        if (vkCreateQueryPool(dev, &qpc, nullptr, &queries) != VK_SUCCESS) queries = VK_NULL_HANDLE;
    }
    ALOGI("GPU ISP on %s; RAW frames %s", name.c_str(),
          dmabuf ? "read in place (dma-buf import)" : "copied to the GPU");
    // The first frame waits for its own; those of a photo or a recording are
    // then ready before they are needed.
    builder = std::thread([this] {
        for (uint32_t n = 0; n < kScales && !stopping; ++n) pipeline(scaler, n);
        for (uint32_t n = 0; n < kPasses && !stopping; ++n) pipeline(isps, n);
    });
    return true;
}

bool GpuIsp::Impl::makeProgram(Program& p, const uint32_t* code, size_t codeSize,
                               const std::vector<VkDescriptorType>& types, uint32_t pushSize,
                               uint32_t variants) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(types.size());
    for (uint32_t i = 0; i < types.size(); ++i) {
        bindings[i] = {};
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    auto dl = vk<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    dl.bindingCount = static_cast<uint32_t>(bindings.size());
    dl.pBindings = bindings.data();
    VK_OR_FAIL(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &p.setLayout));
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
    auto plc = vk<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &p.setLayout;
    plc.pushConstantRangeCount = 1;
    plc.pPushConstantRanges = &range;
    VK_OR_FAIL(vkCreatePipelineLayout(dev, &plc, nullptr, &p.layout));
    auto smc = vk<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    smc.codeSize = codeSize;
    smc.pCode = code;
    VK_OR_FAIL(vkCreateShaderModule(dev, &smc, nullptr, &p.shader));
    p.pipes.assign(variants, VK_NULL_HANDLE);
    p.once.reset(new std::once_flag[variants]);
    return true;
}

void GpuIsp::Impl::freeProgram(Program& p) {
    for (VkPipeline pipe : p.pipes) vkDestroyPipeline(dev, pipe, nullptr);
    if (p.shader) vkDestroyShaderModule(dev, p.shader, nullptr);
    if (p.layout) vkDestroyPipelineLayout(dev, p.layout, nullptr);
    if (p.setLayout) vkDestroyDescriptorSetLayout(dev, p.setLayout, nullptr);
}

VkPipeline GpuIsp::Impl::pipeline(Program& p, uint32_t variant) {
    std::call_once(p.once[variant], [&] {
        const VkSpecializationMapEntry entry{0, 0, sizeof(variant)};
        const VkSpecializationInfo special{1, &entry, sizeof(variant), &variant};
        auto cpc = vk<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        cpc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpc.stage.module = p.shader;
        cpc.stage.pName = "main";
        cpc.stage.pSpecializationInfo = &special;
        cpc.layout = p.layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpc, nullptr, &pipe);
        if (r == VK_SUCCESS) p.pipes[variant] = pipe;
        else ALOGE("vkCreateComputePipelines failed for variant %u: %d", variant, static_cast<int>(r));
    });
    return p.pipes[variant];
}

int GpuIsp::Impl::memoryType(uint32_t bits, VkMemoryPropertyFlags need,
                             VkMemoryPropertyFlags want) const {
    int fallback = -1;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if (!(bits & (1u << i))) continue;
        const VkMemoryPropertyFlags f = memProps.memoryTypes[i].propertyFlags;
        if ((f & need) != need) continue;
        if ((f & want) == want) return static_cast<int>(i);
        if (fallback < 0) fallback = static_cast<int>(i);
    }
    return fallback;
}

bool GpuIsp::Impl::makeTexels(VkBuffer buf, VkDeviceSize size, VkBufferView& view) {
    auto bvc = vk<VkBufferViewCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO);
    bvc.buffer = buf;
    bvc.format = VK_FORMAT_R32G32B32A32_UINT;
    bvc.range = size / 16 * 16;
    return vkCreateBufferView(dev, &bvc, nullptr, &view) == VK_SUCCESS;
}

void GpuIsp::Impl::freeBuffer(Buffer& b) {
    if (b.map) vkUnmapMemory(dev, b.mem);
    if (b.texels) vkDestroyBufferView(dev, b.texels, nullptr);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = Buffer{};
}

bool GpuIsp::Impl::makeBuffer(Buffer& b, VkDeviceSize size, VkMemoryPropertyFlags need,
                              VkMemoryPropertyFlags want) {
    freeBuffer(b);
    auto bci = vk<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_OR_FAIL(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    const int type = memoryType(req.memoryTypeBits, need, want);
    if (type < 0) {
        ALOGE("No memory type for a %llu-byte buffer", static_cast<unsigned long long>(size));
        freeBuffer(b);
        return false;
    }
    auto mai = vk<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = static_cast<uint32_t>(type);
    if (vkAllocateMemory(dev, &mai, nullptr, &b.mem) != VK_SUCCESS ||
        vkBindBufferMemory(dev, b.buf, b.mem, 0) != VK_SUCCESS) {
        ALOGE("Could not allocate a %llu-byte buffer", static_cast<unsigned long long>(size));
        freeBuffer(b);
        return false;
    }
    const VkMemoryPropertyFlags flags = memProps.memoryTypes[type].propertyFlags;
    b.coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        void* m = nullptr;
        if (vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &m) != VK_SUCCESS) {
            freeBuffer(b);
            return false;
        }
        b.map = static_cast<uint8_t*>(m);
    }
    if (!makeTexels(b.buf, size, b.texels)) {
        freeBuffer(b);
        return false;
    }
    b.size = size;
    return true;
}

void GpuIsp::Impl::freeImport(Import& i) {
    if (i.texels) vkDestroyBufferView(dev, i.texels, nullptr);
    if (i.buf) vkDestroyBuffer(dev, i.buf, nullptr);
    if (i.mem) vkFreeMemory(dev, i.mem, nullptr);
    i = Import{};
}

void GpuIsp::Impl::releaseImports() {
    for (auto& i : imports) freeImport(i);
    imports.clear();
}

void GpuIsp::Impl::releaseImport(int fd) {
    struct stat st {};
    if (fstat(fd, &st) != 0) return;
    for (auto i = imports.begin(); i != imports.end(); ++i) {
        if (i->dev != st.st_dev || i->ino != st.st_ino) continue;
        freeImport(*i);
        imports.erase(i);
        return;
    }
}

// The RAW dma-buf as a storage buffer, imported once per dma-buf (by inode).
const GpuIsp::Impl::Import* GpuIsp::Impl::importRaw(int fd, size_t len) {
    struct stat st {};
    if (fstat(fd, &st) != 0) return nullptr;
    for (auto& i : imports) {
        if (i.dev == st.st_dev && i.ino == st.st_ino && i.size >= len) {
            i.used = ++useCount;
            return &i;
        }
    }
    const off_t end = lseek(fd, 0, SEEK_END);
    if (end < 0 || static_cast<size_t>(end) < len) return nullptr;
    auto fp = vk<VkMemoryFdPropertiesKHR>(VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR);
    if (getFdProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fp) != VK_SUCCESS)
        return nullptr;
    Import im;
    im.dev = st.st_dev;
    im.ino = st.st_ino;
    im.size = len;
    auto ebi = vk<VkExternalMemoryBufferCreateInfo>(VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
    ebi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    auto bci = vk<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bci.pNext = &ebi;
    bci.size = len;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bci, nullptr, &im.buf) != VK_SUCCESS) return nullptr;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, im.buf, &req);
    const int type = memoryType(req.memoryTypeBits & fp.memoryTypeBits, 0, 0);
    const int dupFd = type < 0 || req.size > static_cast<VkDeviceSize>(end)
                              ? -1
                              : fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (dupFd < 0) {
        freeImport(im);
        return nullptr;
    }
    auto imp = vk<VkImportMemoryFdInfoKHR>(VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR);
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imp.fd = dupFd;  // owned by the driver once the import succeeds
    auto mai = vk<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    mai.pNext = &imp;
    mai.allocationSize = static_cast<VkDeviceSize>(end);
    mai.memoryTypeIndex = static_cast<uint32_t>(type);
    if (vkAllocateMemory(dev, &mai, nullptr, &im.mem) != VK_SUCCESS) {
        close(dupFd);
        freeImport(im);
        return nullptr;
    }
    if (vkBindBufferMemory(dev, im.buf, im.mem, 0) != VK_SUCCESS ||
        !makeTexels(im.buf, len, im.texels)) {
        freeImport(im);
        return nullptr;
    }
    if (imports.size() >= kMaxImports) {
        auto oldest = std::min_element(imports.begin(), imports.end(),
                                       [](const Import& a, const Import& b) { return a.used < b.used; });
        freeImport(*oldest);
        imports.erase(oldest);
    }
    im.used = ++useCount;
    imports.push_back(im);
    return &imports.back();
}

// The part of the frame the outputs need, with what the filters reach beyond
// it: a multiple of 32 luma columns and 4 rows, unless the frame ends.
GpuIsp::Impl::Region GpuIsp::Impl::regionOf(const GpuFrame& f, int W, int H, int reach) {
    Region r{0, 0, W, H};
    if (f.copyOut || !f.outputCount) return r;
    int x0 = W, y0 = H, x1 = 0, y1 = 0;
    for (unsigned i = 0; i < f.outputCount; ++i) {
        const GpuOutput& o = f.outputs[i];
        if (o.from >= 0) continue;
        x0 = std::min(x0, o.cropX);
        y0 = std::min(y0, o.cropY);
        x1 = std::max(x1, o.cropX + o.cropW);
        y1 = std::max(y1, o.cropY + o.cropH);
    }
    r.x = std::max(x0 - reach, 0) / 32 * 32;
    r.y = std::max(y0 - reach, 0) / 4 * 4;
    r.w = std::min((x1 + reach + 31) / 32 * 32, W) - r.x;
    r.h = std::min((y1 + reach + 3) / 4 * 4, H) - r.y;
    return r;
}

bool GpuIsp::Impl::run(const GpuFrame& f, bool fullRes) {
    const auto t0 = std::chrono::steady_clock::now();
    const raw10_isp& isp = *f.isp;
    const int W = static_cast<int>(f.width), H = static_cast<int>(f.height);
    // As in raw10.c: smoothing, then wider edge-preserving passes; luma denoise
    // with neighbours 1 and 2 samples away, then sharpening. A full-size video
    // frame has the preview's chroma filters, and its last two luma steps in one.
    const bool video = fullRes && isp.video;
    const int smooths = !isp.denoise_uv ? 0 : fullRes && !video ? 2 : 1;
    const int wides = isp.denoise_uv && isp.uv_thresh > 0
                              ? std::clamp(isp.uv_passes, 0, fullRes && !video ? 3 : 2) : 0;
    const int chromas = smooths + wides;
    const int rawThresh = fullRes ? (isp.denoise_y_thresh * 3 / 2) : isp.denoise_y_thresh;
    const int yThresh = isp.denoise_y_thresh > 0 ? (rawThresh * 255 + 109) / 219 : 0;
    const int gain = isp.sharpen_q8 > 0 ? isp.sharpen_q8 : 0;
    std::vector<Pass> lumas;
    if (yThresh > 0 && !video) lumas.push_back(kLumaDenoise);
    if (yThresh > 0 && isp.denoise_y_wide) lumas.push_back(kLumaDenoise2);
    if (video ? yThresh > 0 || gain > 0 : gain > 0) lumas.push_back(video ? kLumaBoth : kLumaSharpen);
    const Region at = regionOf(f, fullRes ? W : W / 2, fullRes ? H : H / 2,
                               std::max(2 * (smooths + (2 << wides) - 2), 4));

    const int yw = at.w, yh = at.h, cw = yw / 2, ch = yh / 2;
    const size_t yPitch = alignUp(static_cast<size_t>(yw), 16);
    const size_t cPitch = alignUp(static_cast<size_t>(cw), 16);
    const size_t ySize = yPitch * static_cast<size_t>(yh), cSize = cPitch * static_cast<size_t>(ch);
    // work: Y0 | Y1 | C0 (Cb+Cr) | C1 (Cb+Cr), and 16 bytes that the filters
    // may read past the end; out: Y | Cb Cr.
    const size_t workSize = 2 * ySize + 4 * cSize + 16, outSize = ySize + 2 * cSize;
    if (work.size < workSize && !makeBuffer(work, workSize, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        return false;
    // Memory that the CPU caches only when it reads the frame.
    Buffer& frame = f.copyOut ? out : inner;
    if (frame.size < outSize &&
        !(f.copyOut ? makeBuffer(frame, outSize, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                    : makeBuffer(frame, outSize, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
        return false;
    if (!lut.buf &&
        !makeBuffer(lut, sizeof(tables), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // The scaled outputs behind each other: Y | Cb | Cr of each, or Y | CbCr.
    struct Plane { int32_t off, pitch; };
    std::vector<std::array<Plane, 3>> planes(f.outputCount);
    Buffer& scaled = scaledSlots[f.slot & 1];
    size_t scaledSize = 0;
    for (unsigned i = 0; i < f.outputCount; ++i) {
        const GpuOutput& o = f.outputs[i];
        const size_t w = static_cast<size_t>(o.width), h = static_cast<size_t>(o.height);
        const size_t yp = alignUp(w, 64), cp = o.nv12 ? yp : alignUp(w / 2, 64);
        planes[i][0] = {static_cast<int32_t>(scaledSize), static_cast<int32_t>(yp)};
        scaledSize += yp * h;
        planes[i][1] = {static_cast<int32_t>(scaledSize), static_cast<int32_t>(cp)};
        scaledSize += cp * (h / 2);
        planes[i][2] = {static_cast<int32_t>(scaledSize), static_cast<int32_t>(cp)};
        if (!o.nv12) scaledSize += cp * (h / 2);
    }
    if (scaled.size < scaledSize &&
        !makeBuffer(scaled, scaledSize, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
        return false;

    Tables next{};
    memcpy(next.tone, isp.tone, sizeof(next.tone));
    memset(next.toneEnd, isp.tone[RAW10_TONE_N - 1], sizeof(next.toneEnd));
    for (int i = 0; i < RAW10_LSC_N; ++i) {
        next.grid[i].r = isp.lsc->gain[0][i];
        next.grid[i].g = isp.lsc->gain[1][i];
        next.grid[i].b = isp.lsc->gain[2][i];
    }
    const uint32_t blocksX = static_cast<uint32_t>(W) / (fullRes ? 2 : 4);
    const uint32_t blocksY = static_cast<uint32_t>(H) / (fullRes ? 2 : 4);
    next.stepX = (static_cast<uint32_t>(RAW10_LSC_W - 1) << 16) / blocksX;
    next.stepY = (static_cast<uint32_t>(RAW10_LSC_H - 1) << 16) / blocksY;
    for (int i = 0; i < 9; ++i) next.ccm[i] = isp.ccm_q8[i];
    for (int i = 0; i < 3; ++i) next.wb[i] = isp.gain_q8[i];
    if (!lutValid || memcmp(&next, &tables, sizeof(next))) {
        memcpy(lut.map, &next, sizeof(next));
        if (!lut.coherent) {
            VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, lut.mem, 0,
                                  VK_WHOLE_SIZE};
            VK_OR_FAIL(vkFlushMappedMemoryRanges(dev, 1, &r));
        }
        tables = next;
        lutValid = true;
    }

    // The RAW frame: in place when it comes as a dma-buf, else copied.
    const size_t rawLen = static_cast<size_t>(f.stride) * static_cast<size_t>(H);  // H % 4 == 0
    VkBuffer rawBuf = VK_NULL_HANDLE;
    VkBufferView rawTexels = VK_NULL_HANDLE;
    if (f.dmabuf >= 0 && dmabuf) {
        if (const Import* im = importRaw(f.dmabuf, rawLen)) {
            rawBuf = im->buf;
            rawTexels = im->texels;
        } else if (!importWarned) {
            importWarned = true;
            ALOGW("Could not import the RAW dma-buf; copying frames instead");
        }
    }
    const bool imported = rawBuf != VK_NULL_HANDLE;
    if (!imported) {
        if (!f.raw) return false;
        if (staging.size < rawLen &&
            !makeBuffer(staging, rawLen, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return false;
        memcpy(staging.map, f.raw, rawLen);
        if (!staging.coherent) {
            VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, staging.mem, 0,
                                  VK_WHOLE_SIZE};
            VK_OR_FAIL(vkFlushMappedMemoryRanges(dev, 1, &r));
        }
        rawBuf = staging.buf;
        rawTexels = staging.texels;
    }

    const VkDescriptorBufferInfo infos[3] = {{work.buf, 0, VK_WHOLE_SIZE},
                                             {frame.buf, 0, VK_WHOLE_SIZE},
                                             {lut.buf, 0, sizeof(Tables)}};
    const VkDescriptorBufferInfo scaledInfo{scaled.buf, 0, VK_WHOLE_SIZE};
    std::vector<VkWriteDescriptorSet> writes;
    const auto bind = [&](VkDescriptorSet to, const std::vector<VkDescriptorType>& types,
                          const VkDescriptorBufferInfo* info, const VkBufferView* view) {
        auto w = vk<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        w.dstSet = to;
        w.dstBinding = !writes.empty() && writes.back().dstSet == to ? writes.back().dstBinding + 1 : 0;
        w.descriptorCount = 1;
        w.descriptorType = types[w.dstBinding];
        w.pBufferInfo = info;
        w.pTexelBufferView = view;
        writes.push_back(w);
    };
    bind(set, kIspTypes, nullptr, &rawTexels);
    for (const auto& info : infos) bind(set, kIspTypes, &info, nullptr);
    bind(set, kIspTypes, nullptr, &work.texels);
    if (f.outputCount) {
        // From the ISP's frame, and from another output.
        bind(scaleSets[0], kScaleTypes, nullptr, &frame.texels);
        bind(scaleSets[0], kScaleTypes, &scaledInfo, nullptr);
        bind(scaleSets[1], kScaleTypes, nullptr, &scaled.texels);
        bind(scaleSets[1], kScaleTypes, &scaledInfo, nullptr);
    }
    vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    Params pc{};
    pc.rawW = W;
    pc.rawH = H;
    pc.rawStride = static_cast<int32_t>(f.stride);
    const raw10_bayer order = raw10_order(f.bayer);
    pc.diag = order == RAW10_GBRG || order == RAW10_GRBG;
    pc.swapRB = order == RAW10_RGGB || order == RAW10_GRBG;
    pc.black = isp.black;
    pc.sat = isp.sat_q8 > 0 ? isp.sat_q8 : 256;
    pc.gain = gain;
    pc.yPitch = static_cast<int32_t>(yPitch);
    pc.cPitch = static_cast<int32_t>(cPitch);
    pc.cSize = static_cast<int32_t>(cSize);

    VK_OR_FAIL(vkResetCommandBuffer(cmd, 0));
    auto cbb = vk<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    cbb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_OR_FAIL(vkBeginCommandBuffer(cmd, &cbb));
    const bool stamps = profile && queries;
    auto stamp = [&](uint32_t i) {
        if (stamps)
            vkCmdWriteTimestamp(cmd, i ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                       : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                queries, i);
    };
    if (stamps) vkCmdResetQueryPool(cmd, queries, 0, 6);
    const uint32_t outside = foreign ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_EXTERNAL;
    auto own = vk<VkBufferMemoryBarrier>(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER);
    own.buffer = rawBuf;
    own.offset = 0;
    own.size = VK_WHOLE_SIZE;
    if (imported) {
        // Acquire the frame the camera wrote.
        own.srcAccessMask = 0;
        own.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        own.srcQueueFamilyIndex = outside;
        own.dstQueueFamilyIndex = family;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &own, 0,
                             nullptr);
    }
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, isps.layout, 0, 1, &set, 0, nullptr);
    stamp(0);
    auto barrier = [&] {
        auto mb = vk<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
    };
    bool built = true;
    auto dispatch = [&](Pass pass, int columns, int rows, int layers) {
        const VkPipeline pipe = pipeline(isps, pass);
        if (!pipe) {
            built = false;
            return;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cmd, isps.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (static_cast<uint32_t>(columns) + kGroupX - 1) / kGroupX,
                      (static_cast<uint32_t>(rows) + kGroupY - 1) / kGroupY,
                      static_cast<uint32_t>(layers));
    };
    const int32_t workY[2] = {0, static_cast<int32_t>(ySize)};
    const int32_t workC[2] = {static_cast<int32_t>(2 * ySize),
                              static_cast<int32_t>(2 * ySize + 2 * cSize)};
    const int32_t outY = 0, outC = static_cast<int32_t>(ySize);
    // 1. Demosaic, shading, white balance, colour matrix, tone curve, YCbCr.
    // One invocation makes 16x2 luma samples, in the preview 8x2.
    const int stepW = fullRes ? 16 : 8, stepH = 2;
    pc.col0 = at.x / stepW;
    pc.row0 = at.y / stepH;
    pc.cols = (yw + stepW - 1) / stepW;
    pc.rows = yh / stepH;
    pc.dstYOut = lumas.empty();
    pc.dstY = pc.dstYOut ? outY : workY[0];
    pc.dstCOut = !chromas;
    pc.dstC = pc.dstCOut ? outC : workC[0];
    dispatch(raw10_is_quad(f.bayer) ? (fullRes ? kFullQuad : kPreviewQuad)
                                    : (fullRes ? kFull : kPreview), pc.cols, pc.rows, 1);
    stamp(1);
    barrier();
    // 2. Chroma smoothing and denoise, luma denoise; from one work plane into the other.
    pc.cols = cw;
    pc.rows = ch;
    pc.thresh = std::min(isp.uv_thresh, 255);
    for (int i = 0; i < chromas; ++i) {
        if (i) barrier();
        pc.srcC = workC[i & 1];
        pc.dstCOut = i + 1 == chromas;
        pc.dstC = pc.dstCOut ? outC : workC[~i & 1];
        const Pass denoise[3] = {kChromaDenoise2, kChromaDenoise4, kChromaDenoise8};
        dispatch(i < smooths ? kChromaSmooth : denoise[i - smooths], (cw + 15) / 16, ch, 2);
    }
    stamp(2);
    // 3. Luma; what sharpens comes last.
    pc.cols = yw;
    pc.rows = yh;
    pc.thresh = std::min(yThresh, 255);
    bool sharpens = false;
    for (size_t i = 0; i < lumas.size(); ++i) {
        if (lumas[i] == kLumaSharpen || lumas[i] == kLumaBoth) {
            stamp(3);
            sharpens = true;
        }
        if (i) barrier();
        pc.srcY = workY[i & 1];
        pc.dstYOut = i + 1 == lumas.size();
        pc.dstY = pc.dstYOut ? outY : workY[~i & 1];
        dispatch(lumas[i], (yw + 15) / 16, yh, 1);
    }
    if (!sharpens) stamp(3);
    stamp(4);
    // 4. The further sizes, from the finished frame; then those made from another one.
    for (int level = 0; level < 2; ++level) {
        bool first = true;
        for (unsigned i = 0; i < f.outputCount; ++i) {
            const GpuOutput& o = f.outputs[i];
            if ((o.from >= 0) != (level == 1)) continue;
            if (first) {
                barrier();
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, scaler.layout, 0, 1,
                                        &scaleSets[level], 0, nullptr);
                first = false;
            }
            const size_t s = static_cast<size_t>(std::max(o.from, 0));
            for (int c = 0; c < (o.nv12 ? 2 : 3); ++c) {
                const int half = c ? 2 : 1;
                // Inside the source: another output, or the region at hand of the frame.
                const int left = level ? 0 : at.x, top = level ? 0 : at.y;
                const ScaleAxis h = scaleAxis(o.cropX - left, o.cropW, o.w16 ? o.x16 - (left << 16) : 0,
                                              o.w16, o.width, half);
                const ScaleAxis v = scaleAxis(o.cropY - top, o.cropH, o.h16 ? o.y16 - (top << 16) : 0,
                                              o.h16, o.height, half);
                const Plane& plane = planes[i][static_cast<size_t>(c)];
                ScaleParams sp{};
                if (level) {
                    sp.srcOff = planes[s][static_cast<size_t>(c)].off;
                    sp.srcPitch = planes[s][static_cast<size_t>(c)].pitch;
                } else {
                    sp.srcOff = c == 0 ? outY : outC + (c == 2 ? static_cast<int32_t>(cSize) : 0);
                    sp.srcPitch = static_cast<int32_t>(c ? cPitch : yPitch);
                    sp.srcOff2 = outC + static_cast<int32_t>(cSize);
                }
                sp.loX = h.lo;
                sp.hiX = h.hi;
                sp.loY = v.lo;
                sp.hiY = v.hi;
                sp.dstOff = plane.off;
                sp.dstPitch = plane.pitch;
                sp.dstW = o.width / half;
                sp.dstH = o.height / half;
                sp.dx = h.step;
                sp.dy = v.step;
                sp.x0 = h.start;
                sp.y0 = v.start;
                sp.range = !o.limited || (level && f.outputs[s].limited) ? 0 : c ? 2 : 1;
                const bool pairs = c && o.nv12;
                const bool asItIs = h.step == 1 << 16 && v.step == 1 << 16 && h.start == h.lo << 16 &&
                                    v.start == v.lo << 16 && (sp.srcOff + h.lo) % 16 == 0;
                const VkPipeline pipe = pipeline(
                        scaler, pairs ? (level ? 2 : 1) : asItIs ? 4 : h.step > 2 << 16 ? 3 : 0);
                if (!pipe) return false;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdPushConstants(cmd, scaler.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
                const int per = pairs ? 8 : 16;
                vkCmdDispatch(cmd, (static_cast<uint32_t>((sp.dstW + per - 1) / per) + kGroupX - 1) / kGroupX,
                              (static_cast<uint32_t>(sp.dstH) + kGroupY - 1) / kGroupY, 1);
            }
        }
    }
    stamp(5);
    auto hb = vk<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    hb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &hb, 0, nullptr, 0, nullptr);
    if (imported) {
        // Hand the buffer back to the camera.
        own.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        own.dstAccessMask = 0;
        own.srcQueueFamilyIndex = family;
        own.dstQueueFamilyIndex = outside;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &own, 0,
                             nullptr);
    }
    VK_OR_FAIL(vkEndCommandBuffer(cmd));
    if (!built) return false;

    const auto t1 = std::chrono::steady_clock::now();
    auto si = vk<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_OR_FAIL(vkQueueSubmit(queue, 1, &si, fence));
    // On a timeout the fence stays pending: the caller turns the GPU path off.
    VK_OR_FAIL(vkWaitForFences(dev, 1, &fence, VK_TRUE, waitNs));
    VK_OR_FAIL(vkResetFences(dev, 1, &fence));
    const double gpuMs = msSince(t1);
    if (stamps) {
        uint64_t ts[6]{};
        if (vkGetQueryPoolResults(dev, queries, 0, 6, sizeof(ts), ts, sizeof(ts[0]),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            for (int i = 0; i < 5; ++i)
                timing.passMs[i] += static_cast<double>((ts[i + 1] - ts[i]) & tsMask) *
                                    tsPeriodNs / 1e6;
        }
    }

    const auto t2 = std::chrono::steady_clock::now();
    const auto invalidate = [&](const Buffer& b) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0,
                              VK_WHOLE_SIZE};
        return b.coherent || vkInvalidateMappedMemoryRanges(dev, 1, &r) == VK_SUCCESS;
    };
    if (f.outputCount && !invalidate(scaled)) return false;
    for (unsigned i = 0; i < f.outputCount; ++i) {
        GpuOutput& o = f.outputs[i];
        o.y = scaled.map + planes[i][0].off;
        o.cb = scaled.map + planes[i][1].off;
        o.cr = o.nv12 ? o.cb + 1 : scaled.map + planes[i][2].off;
        o.yStride = static_cast<size_t>(planes[i][0].pitch);
        o.cStride = static_cast<size_t>(planes[i][1].pitch);
    }
    if (f.copyOut) {
        if (!invalidate(out)) return false;
        for (int r = 0; r < yh; ++r)
            memcpy(f.y + static_cast<size_t>(r) * f.yStride,
                   out.map + static_cast<size_t>(r) * yPitch, static_cast<size_t>(yw));
        for (int r = 0; r < ch; ++r) {
            memcpy(f.cb + static_cast<size_t>(r) * f.cStride,
                   out.map + ySize + static_cast<size_t>(r) * cPitch, static_cast<size_t>(cw));
            memcpy(f.cr + static_cast<size_t>(r) * f.cStride,
                   out.map + ySize + cSize + static_cast<size_t>(r) * cPitch,
                   static_cast<size_t>(cw));
        }
    }
    timing.frames++;
    timing.gpuMs += gpuMs;
    timing.copyMs += msSince(t2);
    timing.totalMs += msSince(t0);
    timing.zeroCopy += imported;
    return true;
}

// Whether a frame can be made; scale: 2 for the half-size preview, 1 for full size.
static bool frameOk(const GpuFrame& f, unsigned scale) {
    const unsigned w = f.width / scale, h = f.height / scale;
    // The shading grid's columns must be wider than the 16 pixels of an invocation.
    if (!f.isp || !f.isp->tone || !f.isp->lsc || static_cast<unsigned>(f.bayer) > RAW10_QUAD_GRBG ||
        (f.width | f.height) % 4 || f.width < 256 || f.height < 16 ||
        f.width > 16384 || f.height > 16384 || f.stride < f.width / 4 * 5 || f.stride > 65536 ||
        f.stride % 4 || f.len < static_cast<size_t>(f.stride) * f.height)
        return false;
    if (f.copyOut && (!f.y || !f.cb || !f.cr || f.yStride < w || f.cStride < w / 2)) return false;
    if (!f.copyOut && !f.outputCount) return false;
    // Along one axis: the exact crop lies in the even one and is at most `times` the output.
    const auto exactOk = [](int crop, int size, int32_t at16, int32_t size16, int out, int times) {
        if (!size16) return !at16 && size <= times * out;
        const int64_t end = int64_t{at16} + size16;
        return size16 >= 65536 && size16 <= int64_t{out} * times << 16 && at16 >= int64_t{crop} << 16 &&
               end <= int64_t{crop + size} << 16;
    };
    bool any = false;
    for (unsigned i = 0; i < f.outputCount; ++i) {
        const GpuOutput& o = f.outputs[i];
        int sw = static_cast<int>(w), sh = static_cast<int>(h);
        const int times = o.nv12 ? 2 : 3;
        if (o.from >= 0) {
            if (static_cast<unsigned>(o.from) >= f.outputCount) return false;
            const GpuOutput& s = f.outputs[o.from];
            if (s.from >= 0 || s.nv12 != o.nv12 || (s.limited && !o.limited)) return false;
            sw = s.width;
            sh = s.height;
        } else {
            any = true;
        }
        if (o.width < 2 || o.height < 2 || o.cropX < 0 || o.cropY < 0 || o.cropW < 2 ||
            o.cropH < 2 || (o.width | o.height | o.cropX | o.cropY | o.cropW | o.cropH) % 2 ||
            o.cropX + o.cropW > sw || o.cropY + o.cropH > sh || o.width > 8192 ||
            o.height > 8192 || !exactOk(o.cropX, o.cropW, o.x16, o.w16, o.width, times) ||
            !exactOk(o.cropY, o.cropH, o.y16, o.h16, o.height, times))
            return false;
    }
    return any || f.copyOut;
}

GpuIsp& GpuIsp::instance() {
    static GpuIsp* const isp = new GpuIsp();  // never destroyed: used until the process exits
    return *isp;
}

GpuIsp::GpuIsp() : impl(new Impl) {}
GpuIsp::~GpuIsp() = default;

bool GpuIsp::available() {
    std::lock_guard<std::mutex> l(lock);
    if (!impl->tried) {
        impl->tried = true;
        impl->ok = impl->init();
    }
    return impl->ok;
}

bool GpuIsp::convert(const GpuFrame& f) {
    if (!frameOk(f, 2) || !available()) return false;
    std::lock_guard<std::mutex> l(lock);
    if (!impl->ok) return false;
    if (!impl->run(f, false)) {
        impl->ok = false;
        ALOGE("GPU ISP failed; the preview stays on the CPU");
        return false;
    }
    return true;
}

bool GpuIsp::convertFull(const GpuFrame& f) {
    if (!frameOk(f, 1) || !available()) return false;
    std::lock_guard<std::mutex> l(lock);
    if (!impl->ok) return false;
    if (!impl->run(f, true)) {
        impl->ok = false;
        ALOGE("GPU full-res ISP failed; falling back to CPU");
        return false;
    }
    return true;
}

void GpuIsp::releaseImports() {
    std::lock_guard<std::mutex> l(lock);
    if (impl->dev) impl->releaseImports();
}

void GpuIsp::releaseImport(int dmabuf) {
    std::lock_guard<std::mutex> l(lock);
    if (impl->dev) impl->releaseImport(dmabuf);
}

void GpuIsp::setProfiling(bool on) {
    std::lock_guard<std::mutex> l(lock);
    impl->profile = on;
}

void GpuIsp::disable() {
    std::lock_guard<std::mutex> l(lock);
    impl->tried = true;
    impl->ok = false;
}

std::string GpuIsp::describe() {
    std::lock_guard<std::mutex> l(lock);
    if (!impl->ok) return "off";
    return impl->name + (impl->dmabuf ? ", dma-buf import" : ", copy");
}

GpuIsp::Timing GpuIsp::takeTiming() {
    std::lock_guard<std::mutex> l(lock);
    const Timing t = impl->timing;
    impl->timing = Timing{};
    return t;
}

}  // namespace camss
