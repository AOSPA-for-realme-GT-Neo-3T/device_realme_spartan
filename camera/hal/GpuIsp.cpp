// SPDX-License-Identifier: Apache-2.0
#define LOG_TAG "SpartanGpuIsp"
#include "GpuIsp.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <string>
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
    int32_t ccm[9], wb[3];
    int32_t stride, thresh, gain, yPitch, cPitch;
    int32_t srcY, dstY, dstYOut, srcC, dstC, dstCOut, full, quad;
};
static_assert(sizeof(Params) == 128, "push constant layout");  // Vulkan guarantees 128

// Push constants of gpu_scale.comp.
struct ScaleParams {
    int32_t srcOff, srcPitch, loX, hiX, loY, hiY, x0, y0, dx, dy;
    int32_t dstOff, dstPitch, dstW, dstH, range;
};

// The tables of a frame; the layout of LutBuf in gpu_isp.comp.
struct Tables {
    uint8_t tone[RAW10_TONE_N];
    struct { uint16_t r, g; uint32_t b; } grid[RAW10_LSC_N];
    uint32_t stepX, stepY;
};
static_assert(sizeof(Tables) == 796 * 4, "table layout");

constexpr uint64_t kWaitNs = 2000000000ull;
constexpr size_t kMaxImports = 8;
constexpr uint32_t kPasses = 6;  // of gpu_isp.comp
constexpr uint32_t kGroupX = 64, kGroupY = 4;  // the workgroup size in gpu_isp.comp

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
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    std::vector<VkPipeline> pipelines;  // one for each pass
    VkDescriptorSetLayout scaleSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout scaleLayout = VK_NULL_HANDLE;
    VkShaderModule scaleShader = VK_NULL_HANDLE;
    std::vector<VkPipeline> scalePipelines;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE, scaleSet = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    // Per-pass GPU timestamps, when profiling.
    VkQueryPool queries = VK_NULL_HANDLE;
    double tsPeriodNs = 0.0;
    uint64_t tsMask = 0;
    bool profile = false;
    Buffer work, out, lut, staging, scaled;
    std::vector<Import> imports;
    uint64_t useCount = 0;
    Tables tables{};
    bool lutValid = false;
    Timing timing;

    ~Impl();
    bool init();
    bool makePipeline(const uint32_t* code, size_t codeSize,
                      const std::vector<VkDescriptorType>& types, uint32_t pushSize,
                      VkDescriptorSetLayout& sl, VkPipelineLayout& pl, VkShaderModule& sm,
                      uint32_t variants, std::vector<VkPipeline>& pipes);
    int memoryType(uint32_t bits, VkMemoryPropertyFlags need, VkMemoryPropertyFlags want) const;
    bool makeBuffer(Buffer& b, VkDeviceSize size, VkMemoryPropertyFlags need,
                    VkMemoryPropertyFlags want);
    void freeBuffer(Buffer& b);
    bool makeTexels(VkBuffer buf, VkDeviceSize size, VkBufferView& view);
    const Import* importRaw(int fd, size_t len);
    void freeImport(Import& i);
    void releaseImports();
    bool run(const GpuFrame& f, bool fullRes);
};

GpuIsp::Impl::~Impl() {
    if (dev) {
        vkDeviceWaitIdle(dev);
        releaseImports();
        freeBuffer(work);
        freeBuffer(out);
        freeBuffer(lut);
        freeBuffer(staging);
        freeBuffer(scaled);
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (queries) vkDestroyQueryPool(dev, queries, nullptr);
        if (cmdPool) vkDestroyCommandPool(dev, cmdPool, nullptr);
        if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
        for (VkPipeline p : scalePipelines) vkDestroyPipeline(dev, p, nullptr);
        if (scaleShader) vkDestroyShaderModule(dev, scaleShader, nullptr);
        if (scaleLayout) vkDestroyPipelineLayout(dev, scaleLayout, nullptr);
        if (scaleSetLayout) vkDestroyDescriptorSetLayout(dev, scaleSetLayout, nullptr);
        for (VkPipeline p : pipelines) vkDestroyPipeline(dev, p, nullptr);
        if (shader) vkDestroyShaderModule(dev, shader, nullptr);
        if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(dev, setLayout, nullptr);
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
    const float priority = 1.0f;
    auto qci = vk<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    auto dci = vk<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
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

    if (!makePipeline(kGpuIspSpv, sizeof(kGpuIspSpv), kIspTypes, sizeof(Params), setLayout, layout, shader,
                      kPasses, pipelines) ||
        !makePipeline(kGpuScaleSpv, sizeof(kGpuScaleSpv), kScaleTypes, sizeof(ScaleParams), scaleSetLayout,
                      scaleLayout, scaleShader, 1, scalePipelines))
        return false;
    const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 3}};
    auto dpc = vk<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    dpc.maxSets = 2;
    dpc.poolSizeCount = 3;
    dpc.pPoolSizes = ps;
    VK_OR_FAIL(vkCreateDescriptorPool(dev, &dpc, nullptr, &pool));
    auto dsa = vk<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    dsa.descriptorPool = pool;
    dsa.descriptorSetCount = 1;
    dsa.pSetLayouts = &setLayout;
    VK_OR_FAIL(vkAllocateDescriptorSets(dev, &dsa, &set));
    dsa.pSetLayouts = &scaleSetLayout;
    VK_OR_FAIL(vkAllocateDescriptorSets(dev, &dsa, &scaleSet));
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
    return true;
}

bool GpuIsp::Impl::makePipeline(const uint32_t* code, size_t codeSize,
                                const std::vector<VkDescriptorType>& types, uint32_t pushSize, VkDescriptorSetLayout& sl, VkPipelineLayout& pl,
                                VkShaderModule& sm, uint32_t variants,
                                std::vector<VkPipeline>& pipes) {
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
    VK_OR_FAIL(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &sl));
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
    auto plc = vk<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    plc.setLayoutCount = 1;
    plc.pSetLayouts = &sl;
    plc.pushConstantRangeCount = 1;
    plc.pPushConstantRanges = &range;
    VK_OR_FAIL(vkCreatePipelineLayout(dev, &plc, nullptr, &pl));
    auto smc = vk<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    smc.codeSize = codeSize;
    smc.pCode = code;
    VK_OR_FAIL(vkCreateShaderModule(dev, &smc, nullptr, &sm));
    auto cpc = vk<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    cpc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpc.stage.module = sm;
    cpc.stage.pName = "main";
    cpc.layout = pl;
    // Variant n has specialization constant 0 set to n.
    for (uint32_t n = 0; n < variants; ++n) {
        const VkSpecializationMapEntry entry{0, 0, sizeof(n)};
        const VkSpecializationInfo special{1, &entry, sizeof(n), &n};
        if (variants > 1) cpc.stage.pSpecializationInfo = &special;
        VkPipeline pipe = VK_NULL_HANDLE;
        VK_OR_FAIL(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpc, nullptr, &pipe));
        pipes.push_back(pipe);
    }
    return true;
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

bool GpuIsp::Impl::run(const GpuFrame& f, bool fullRes) {
    const auto t0 = std::chrono::steady_clock::now();
    const raw10_isp& isp = *f.isp;
    const int W = static_cast<int>(f.width), H = static_cast<int>(f.height);
    const int cw = fullRes ? W / 2 : W / 4, ch = fullRes ? H / 2 : H / 4;
    const int yw = fullRes ? W : W / 2, yh = fullRes ? H : H / 2;
    const int groups = (cw + 3) / 4;  // one invocation: 4 chroma samples, 8 luma per row
    const size_t yPitch = alignUp(8 * static_cast<size_t>(groups), 16);
    const size_t cPitch = alignUp(4 * static_cast<size_t>(groups), 16);
    const size_t ySize = yPitch * static_cast<size_t>(yh), cSize = cPitch * static_cast<size_t>(ch);
    // work: Y0 | Y1 | C0 (Cb+Cr) | C1 (Cb+Cr); out: Y | Cb Cr.
    const size_t workSize = 2 * ySize + 4 * cSize, outSize = ySize + 2 * cSize;
    if (work.size < workSize && !makeBuffer(work, workSize, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        return false;
    if (out.size < outSize &&
        !makeBuffer(out, outSize, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
        return false;
    if (!lut.buf &&
        !makeBuffer(lut, sizeof(tables), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        return false;

    // The scaled outputs behind each other: Y | Cb | Cr of each.
    struct Plane { int32_t off, pitch; };
    std::vector<std::array<Plane, 3>> planes(f.outputCount);
    size_t scaledSize = 0;
    for (unsigned i = 0; i < f.outputCount; ++i) {
        const GpuOutput& o = f.outputs[i];
        const size_t yp = alignUp(static_cast<size_t>(o.width), 64);
        const size_t cp = alignUp(static_cast<size_t>(o.width) / 2, 64);
        const size_t rows[3] = {static_cast<size_t>(o.height), static_cast<size_t>(o.height) / 2,
                                static_cast<size_t>(o.height) / 2};
        for (size_t c = 0; c < 3; ++c) {
            const size_t pitch = c ? cp : yp;
            planes[i][c] = {static_cast<int32_t>(scaledSize), static_cast<int32_t>(pitch)};
            scaledSize += pitch * rows[c];
        }
    }
    if (scaled.size < scaledSize &&
        !makeBuffer(scaled, scaledSize, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
        return false;

    Tables next{};
    memcpy(next.tone, isp.tone, sizeof(next.tone));
    for (int i = 0; i < RAW10_LSC_N; ++i) {
        next.grid[i].r = isp.lsc->gain[0][i];
        next.grid[i].g = isp.lsc->gain[1][i];
        next.grid[i].b = isp.lsc->gain[2][i];
    }
    next.stepX = (static_cast<uint32_t>(RAW10_LSC_W - 1) << 16) / static_cast<uint32_t>(cw);
    next.stepY = (static_cast<uint32_t>(RAW10_LSC_H - 1) << 16) / static_cast<uint32_t>(ch);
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
                                             {out.buf, 0, VK_WHOLE_SIZE},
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
        bind(scaleSet, kScaleTypes, nullptr, &out.texels);
        bind(scaleSet, kScaleTypes, &scaledInfo, nullptr);
    }
    vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    Params pc{};
    pc.rawW = W;
    pc.rawH = H;
    pc.rawStride = static_cast<int32_t>(f.stride);
    const raw10_bayer order = raw10_order(f.bayer);
    pc.diag = order == RAW10_GBRG || order == RAW10_GRBG;
    pc.swapRB = order == RAW10_RGGB || order == RAW10_GRBG;
    pc.quad = raw10_is_quad(f.bayer);
    pc.black = isp.black;
    pc.sat = isp.sat_q8 > 0 ? isp.sat_q8 : 256;
    for (int i = 0; i < 9; ++i) pc.ccm[i] = isp.ccm_q8[i];
    for (int i = 0; i < 3; ++i) pc.wb[i] = isp.gain_q8[i];
    const int rawThresh = fullRes ? (isp.denoise_y_thresh * 3 / 2) : isp.denoise_y_thresh;
    const int yThresh = isp.denoise_y_thresh > 0 ? (rawThresh * 255 + 109) / 219 : 0;
    pc.full = fullRes ? 1 : 0;
    pc.gain = isp.sharpen_q8 > 0 ? isp.sharpen_q8 : 0;
    pc.yPitch = static_cast<int32_t>(yPitch);
    pc.cPitch = static_cast<int32_t>(cPitch);
    // As in raw10.c: smoothing, then wider edge-preserving passes; luma denoise
    // with neighbours 1 and 2 samples away.
    const int smooths = !isp.denoise_uv ? 0 : fullRes ? 2 : 1;
    const int wides = isp.denoise_uv && isp.uv_thresh > 0
                              ? std::clamp(isp.uv_passes, 0, fullRes ? 3 : 2) : 0;
    const int chromas = smooths + wides;
    const int denoises = yThresh <= 0 ? 0 : isp.denoise_y_wide ? 2 : 1;
    const bool sharpen = pc.gain > 0;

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
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    stamp(0);
    auto barrier = [&] {
        auto mb = vk<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
    };
    auto dispatch = [&](int pass, int columns, int rows, int planes) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[static_cast<size_t>(pass)]);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (static_cast<uint32_t>(columns) + kGroupX - 1) / kGroupX,
                      (static_cast<uint32_t>(rows) + kGroupY - 1) / kGroupY,
                      static_cast<uint32_t>(planes));
    };
    const int32_t workY[2] = {0, static_cast<int32_t>(ySize)};
    const int32_t workC[2] = {static_cast<int32_t>(2 * ySize),
                              static_cast<int32_t>(2 * ySize + 2 * cSize)};
    const int32_t outY = 0, outC = static_cast<int32_t>(ySize);
    // 1. Demosaic, shading, white balance, colour matrix, tone curve, YCbCr.
    pc.dstYOut = !denoises && !sharpen;
    pc.dstY = pc.dstYOut ? outY : workY[0];
    pc.dstCOut = !chromas;
    pc.dstC = pc.dstCOut ? outC : workC[0];
    dispatch(fullRes ? 4 : 0, groups, ch, 1);
    stamp(1);
    barrier();
    // 2. Chroma smoothing and denoise, luma denoise; from one work plane into the other.
    for (int i = 0; i < chromas; ++i) {
        if (i) barrier();
        pc.srcC = workC[i & 1];
        pc.dstCOut = i + 1 == chromas;
        pc.dstC = pc.dstCOut ? outC : workC[~i & 1];
        pc.thresh = isp.uv_thresh;
        pc.stride = i < smooths ? 1 : 2 << (i - smooths);
        dispatch(i < smooths ? 1 : 5, (cw + 15) / 16, ch, 2);
    }
    stamp(2);
    for (int i = 0; i < denoises; ++i) {
        if (i) barrier();
        pc.srcY = workY[i & 1];
        pc.dstYOut = i + 1 == denoises && !sharpen;
        pc.dstY = pc.dstYOut ? outY : workY[~i & 1];
        pc.thresh = yThresh;
        pc.stride = 1 << i;
        dispatch(2, (yw + 15) / 16, yh, 1);
    }
    stamp(3);
    // 3. Sharpen.
    if (sharpen) {
        if (denoises) barrier();
        pc.srcY = workY[denoises & 1];
        pc.dstY = outY;
        pc.dstYOut = 1;
        dispatch(3, (yw + 15) / 16, yh, 1);
    }
    stamp(4);
    // 4. The further sizes, from the finished frame.
    if (f.outputCount) {
        barrier();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, scalePipelines[0]);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, scaleLayout, 0, 1, &scaleSet, 0,
                                nullptr);
        for (unsigned i = 0; i < f.outputCount; ++i) {
            const GpuOutput& o = f.outputs[i];
            for (int c = 0; c < 3; ++c) {
                const int half = c ? 2 : 1;
                const int cropW = o.cropW / half, cropH = o.cropH / half;
                const Plane& plane = planes[i][static_cast<size_t>(c)];
                ScaleParams sp{};
                sp.srcOff = c == 0 ? outY : outC + (c == 2 ? static_cast<int32_t>(cSize) : 0);
                sp.srcPitch = static_cast<int32_t>(c ? cPitch : yPitch);
                sp.loX = o.cropX / half;
                sp.hiX = sp.loX + cropW - 1;
                sp.loY = o.cropY / half;
                sp.hiY = sp.loY + cropH - 1;
                sp.dstOff = plane.off;
                sp.dstPitch = plane.pitch;
                sp.dstW = o.width / half;
                sp.dstH = o.height / half;
                sp.dx = static_cast<int32_t>((static_cast<int64_t>(cropW) << 16) / sp.dstW);
                sp.dy = static_cast<int32_t>((static_cast<int64_t>(cropH) << 16) / sp.dstH);
                sp.x0 = (sp.loX << 16) + sp.dx / 2 - 32768;
                sp.y0 = (sp.loY << 16) + sp.dy / 2 - 32768;
                sp.range = !o.limited ? 0 : c ? 2 : 1;
                vkCmdPushConstants(cmd, scaleLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
                vkCmdDispatch(cmd, (static_cast<uint32_t>(sp.dstW + 15) / 16 + kGroupX - 1) / kGroupX,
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

    const auto t1 = std::chrono::steady_clock::now();
    auto si = vk<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_OR_FAIL(vkQueueSubmit(queue, 1, &si, fence));
    // On a timeout the fence stays pending: the caller turns the GPU path off.
    VK_OR_FAIL(vkWaitForFences(dev, 1, &fence, VK_TRUE, kWaitNs));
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
        o.cr = scaled.map + planes[i][2].off;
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
    const bool bayerOk = static_cast<unsigned>(f.bayer) <= RAW10_QUAD_GRBG;
    if (!f.isp || !f.isp->tone || !f.isp->lsc || !f.y || !f.cb || !f.cr || !bayerOk || (f.width | f.height) % 4 ||
        f.width < 8 || f.height < 8 || f.width > 16384 || f.height > 16384 ||
        f.stride < f.width / 4 * 5 || f.stride > 65536 || f.stride % 4 ||
        f.len < static_cast<size_t>(f.stride) * f.height || f.yStride < f.width / 2 ||
        f.cStride < f.width / 4)
        return false;
    for (unsigned i = 0; i < f.outputCount; ++i) {
        const GpuOutput& o = f.outputs[i];
        if (o.width < 2 || o.height < 2 || o.cropX < 0 || o.cropY < 0 || o.cropW < 2 ||
            o.cropH < 2 || (o.width | o.height | o.cropX | o.cropY | o.cropW | o.cropH) % 2 ||
            o.cropX + o.cropW > static_cast<int>(f.width / 2) ||
            o.cropY + o.cropH > static_cast<int>(f.height / 2) || o.cropW > 2 * o.width ||
            o.cropH > 2 * o.height || o.width > 8192 || o.height > 8192)
            return false;
    }
    if (!available()) return false;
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
    const bool bayerOk = static_cast<unsigned>(f.bayer) <= RAW10_QUAD_GRBG;
    if (!f.isp || !f.isp->tone || !f.isp->lsc || !f.y || !f.cb || !f.cr || !bayerOk || (f.width | f.height) % 4 ||
        f.width < 8 || f.height < 8 || f.width > 16384 || f.height > 16384 ||
        f.stride < f.width / 4 * 5 || f.stride > 65536 || f.stride % 4 ||
        f.len < static_cast<size_t>(f.stride) * f.height || f.yStride < f.width ||
        f.cStride < f.width / 2)
        return false;
    if (!available()) return false;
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
