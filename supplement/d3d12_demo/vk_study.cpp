// MIT. Vulkan 1.3 offscreen counterpart to the D3D12 comparison study.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>
namespace fs = std::filesystem;
using namespace std;
using U = uint32_t;
constexpr U W = 1280, H = 720, N = W * H;
constexpr auto F = VK_FORMAT_R16G16B16A16_SFLOAT, M = VK_FORMAT_R8G8B8A8_UNORM,
               R = VK_FORMAT_R8_UINT, S = VK_FORMAT_S8_UINT,
               C = VK_FORMAT_R16_SFLOAT;
constexpr auto one = VK_SAMPLE_COUNT_1_BIT, four = VK_SAMPLE_COUNT_4_BIT;
constexpr auto general = VK_IMAGE_LAYOUT_GENERAL;
constexpr auto stages = VK_SHADER_STAGE_VERTEX_BIT |
                        VK_SHADER_STAGE_FRAGMENT_BIT |
                        VK_SHADER_STAGE_COMPUTE_BIT;
#define OK(x)                                                                  \
  do {                                                                         \
    auto result = (x);                                                         \
    if (result != VK_SUCCESS)                                                  \
      throw runtime_error(string(#x) + " " + to_string(result));               \
  } while (0)
struct Cleanup {
  vector<function<void()>> jobs;
  ~Cleanup() {
    for (auto i = jobs.rbegin(); i != jobs.rend(); ++i)
      (*i)();
  }
};
struct Image {
  VkImage im;
  VkImageView view;
  VkFormat fmt;
};
struct Draw {
  U count, start, blend;
  float alpha, r, g, b;
  int clip;
};
static_assert(sizeof(Draw) == 32);
struct Host {
  VkInstance instance{};
  VkDevice d{};
  VkPhysicalDevice gpu{};
  VkPhysicalDeviceProperties props{};
  VkQueue queue{};
  VkCommandBuffer cmd{};
  VkPipelineLayout layout{};
  VkDescriptorSetLayout sl{};
  VkQueryPool queries{};
  VkSampler linear{}, aniso{};
  map<string, VkShaderModule> modules;
  map<string, VkPipeline> pipes;
  fs::path root;
  Cleanup life;
  Host(fs::path path) : root(path) {
    VkApplicationInfo info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    info.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ic.pApplicationInfo = &info;
    OK(vkCreateInstance(&ic, nullptr, &instance));
    life.jobs.push_back([this] { vkDestroyInstance(instance, nullptr); });
    U n = 0;
    OK(vkEnumeratePhysicalDevices(instance, &n, nullptr));
    vector<VkPhysicalDevice> devices(n);
    OK(vkEnumeratePhysicalDevices(instance, &n, devices.data()));
    for (auto g : devices) {
      vkGetPhysicalDeviceProperties(g, &props);
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        gpu = g;
        break;
      }
    }
    if (!gpu)
      throw runtime_error("No discrete GPU");
    cout << props.deviceName << " timestamp ns " << props.limits.timestampPeriod
         << endl;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
    vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families.data());
    U family = 0;
    while (family < n && ((families[family].queueFlags & 3) != 3 ||
                          families[family].timestampValidBits != 64))
      ++family;
    if (family == n)
      throw runtime_error("Need graphics, compute and 64-bit timestamps");
    float priority = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkPhysicalDeviceFeatures features{};
    features.independentBlend = features.samplerAnisotropy =
        features.sampleRateShading =
            features.shaderStorageImageExtendedFormats = VK_TRUE;
    VkPhysicalDeviceVulkan13Features v13{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.dynamicRendering = VK_TRUE;
    v13.maintenance4 = VK_TRUE;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.pNext = &v13;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.pEnabledFeatures = &features;
    OK(vkCreateDevice(gpu, &di, nullptr, &d));
    life.jobs.push_back([this] { vkDestroyDevice(d, nullptr); });
    vkGetDeviceQueue(d, family, 0, &queue);
    VkCommandPool pool;
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = family;
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    OK(vkCreateCommandPool(d, &pi, nullptr, &pool));
    life.jobs.push_back([=] { vkDestroyCommandPool(d, pool, nullptr); });
    VkCommandBufferAllocateInfo ai{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.commandBufferCount = 1;
    OK(vkAllocateCommandBuffers(d, &ai, &cmd));
    VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qc.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qc.queryCount = 5;
    OK(vkCreateQueryPool(d, &qc, nullptr, &queries));
    life.jobs.push_back([this] { vkDestroyQueryPool(d, queries, nullptr); });
    VkDescriptorSetLayoutBinding bindings[6]{};
    for (U i = 0; i < 6; i++)
      bindings[i] = {i,
                     i < 4    ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                     : i == 4 ? VK_DESCRIPTOR_TYPE_SAMPLER
                              : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                     1, stages, nullptr};
    VkDescriptorSetLayoutCreateInfo si{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.bindingCount = 6;
    si.pBindings = bindings;
    OK(vkCreateDescriptorSetLayout(d, &si, nullptr, &sl));
    life.jobs.push_back(
        [this] { vkDestroyDescriptorSetLayout(d, sl, nullptr); });
    VkPushConstantRange range{stages, 0, 96};
    VkPipelineLayoutCreateInfo lc{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &sl;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges = &range;
    OK(vkCreatePipelineLayout(d, &lc, nullptr, &layout));
    life.jobs.push_back(
        [this] { vkDestroyPipelineLayout(d, layout, nullptr); });
    for (bool a : {false, true}) {
      VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
      sc.magFilter = sc.minFilter = VK_FILTER_LINEAR;
      sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
      sc.addressModeU = sc.addressModeV = sc.addressModeW =
          VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
      sc.anisotropyEnable = a;
      sc.maxAnisotropy = 8;
      sc.maxLod = a ? VK_LOD_CLAMP_NONE : 0;
      VkSampler sampler;
      OK(vkCreateSampler(d, &sc, nullptr, &sampler));
      life.jobs.push_back([=] { vkDestroySampler(d, sampler, nullptr); });
      (a ? aniso : linear) = sampler;
    }
    build();
  }
  void begin() {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    OK(vkBeginCommandBuffer(cmd, &bi));
  }
  void submit() {
    OK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    OK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    OK(vkQueueWaitIdle(queue));
  }
  void barrier() {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
  }
  VkDeviceMemory memory(Cleanup &scope, VkMemoryRequirements req, U flags) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    for (U i = 0; i < mp.memoryTypeCount; i++)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & flags) == flags) {
        VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        a.memoryTypeIndex = i;
        a.allocationSize = req.size;
        VkDeviceMemory m;
        OK(vkAllocateMemory(d, &a, nullptr, &m));
        scope.jobs.push_back([=] { vkFreeMemory(d, m, nullptr); });
        return m;
      }
    throw runtime_error("No compatible memory");
  }
  Image image(Cleanup &scope, VkFormat fmt, U usage,
              VkSampleCountFlagBits samples = one, U w = W, U h = H,
              U levels = 1) {
    VkImageCreateInfo i{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    i.imageType = VK_IMAGE_TYPE_2D;
    i.format = fmt;
    i.extent = {w, h, 1};
    i.mipLevels = levels;
    i.arrayLayers = 1;
    i.samples = samples;
    i.usage = usage;
    VkImage im;
    OK(vkCreateImage(d, &i, nullptr, &im));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(d, im, &req);
    auto m = memory(scope, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    scope.jobs.push_back([=] { vkDestroyImage(d, im, nullptr); });
    OK(vkBindImageMemory(d, im, m, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VkImageAspectFlags(fmt == S
                                                  ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                  : VK_IMAGE_ASPECT_COLOR_BIT),
                           0, levels, 0, 1};
    VkImageView view;
    OK(vkCreateImageView(d, &vi, nullptr, &view));
    scope.jobs.push_back([=] { vkDestroyImageView(d, view, nullptr); });
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.newLayout = general;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im;
    b.subresourceRange = vi.subresourceRange;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
    return {im, view, fmt};
  }
  VkPipelineShaderStageCreateInfo shader(const char *entry,
                                         VkShaderStageFlagBits stage) {
    if (!modules.count(entry)) {
      ifstream f(root / "spv" / (string(entry) + ".spv"),
                 ios::binary | ios::ate);
      f.exceptions(ios::badbit | ios::failbit);
      vector<U> data(size_t(f.tellg()) / 4);
      f.seekg(0);
      f.read((char *)data.data(), data.size() * 4);
      VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
      mc.codeSize = data.size() * 4;
      mc.pCode = data.data();
      VkShaderModule mod;
      OK(vkCreateShaderModule(d, &mc, nullptr, &mod));
      modules[entry] = mod;
      life.jobs.push_back([=] { vkDestroyShaderModule(d, mod, nullptr); });
    }
    VkPipelineShaderStageCreateInfo info{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage = stage;
    info.module = modules.at(entry);
    info.pName = entry;
    return info;
  }

  void build() {
    for (auto name : {"CsTile", "CsHistogram"}) {
      VkComputePipelineCreateInfo ci{
          VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      ci.layout = layout;
      ci.stage = shader(name, VK_SHADER_STAGE_COMPUTE_BIT);
      VkPipeline p;
      OK(vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
      pipes[name] = p;
      life.jobs.push_back([=] { vkDestroyPipeline(d, p, nullptr); });
    }
    auto graphics = [&](string key, const char *ps, vector<VkFormat> colors,
                        int blend = -1, int stencil = 0) {
      bool mesh = blend >= 0, ms = stencil != 0;
      VkPipelineShaderStageCreateInfo ss[] = {
          shader(mesh ? (ms ? "VsExtMsaa" : "VsExt") : "VsScreen",
                 VK_SHADER_STAGE_VERTEX_BIT),
          shader(ps, VK_SHADER_STAGE_FRAGMENT_BIT)};
      VkPipelineVertexInputStateCreateInfo vi{
          VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
      VkVertexInputBindingDescription binding{0, 16,
                                              VK_VERTEX_INPUT_RATE_VERTEX};
      VkVertexInputAttributeDescription attrs[] = {
          {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
          {1, 0, VK_FORMAT_R32G32_SFLOAT, 8}};
      if (mesh) {
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &binding;
        vi.vertexAttributeDescriptionCount = 2;
        vi.pVertexAttributeDescriptions = attrs;
      }
      VkPipelineInputAssemblyStateCreateInfo ia{
          VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
      ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      VkViewport vp{0, float(H), float(W), -float(H), 0, 1};
      VkRect2D rect{{0, 0}, {W, H}};
      VkPipelineViewportStateCreateInfo vs{
          VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
      vs.viewportCount = vs.scissorCount = 1;
      vs.pViewports = &vp;
      vs.pScissors = &rect;
      VkPipelineRasterizationStateCreateInfo rs{
          VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
      rs.lineWidth = 1;
      VkPipelineMultisampleStateCreateInfo multi{
          VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
      multi.rasterizationSamples = ms ? four : one;
      multi.sampleShadingEnable = ms && mesh;
      multi.minSampleShading = 1;
      VkPipelineDepthStencilStateCreateInfo ds{
          VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
      ds.stencilTestEnable = ms;
      ds.front =
          ds.back = {VK_STENCIL_OP_KEEP,
                     stencil == 1 ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP,
                     VK_STENCIL_OP_KEEP,
                     stencil == 1 ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_EQUAL,
                     255,
                     stencil == 1 ? 255u : 0u,
                     1};
      VkPipelineColorBlendAttachmentState blendStates[2]{};
      for (U j = 0; j < colors.size(); j++) {
        auto &b = blendStates[j];
        b.colorWriteMask = stencil == 1 ? 0 : 15;
        b.blendEnable = mesh;
        int op = j ? 0 : blend;
        b.srcColorBlendFactor =
            op == 1 ? VK_BLEND_FACTOR_DST_COLOR : VK_BLEND_FACTOR_ONE;
        b.dstColorBlendFactor =
            op >= 2 ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        b.srcAlphaBlendFactor = op ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE;
        b.dstAlphaBlendFactor =
            op ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        if (op == 3)
          b.colorBlendOp = b.alphaBlendOp = VK_BLEND_OP_MAX;
      }
      VkPipelineColorBlendStateCreateInfo cb{
          VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
      cb.attachmentCount = U(colors.size());
      cb.pAttachments = blendStates;
      VkPipelineRenderingCreateInfo render{
          VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
      render.colorAttachmentCount = U(colors.size());
      render.pColorAttachmentFormats = colors.data();
      if (ms)
        render.stencilAttachmentFormat = S;
      VkGraphicsPipelineCreateInfo g{
          VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
      g.pNext = &render;
      g.layout = layout;
      g.stageCount = 2;
      g.pStages = ss;
      g.pVertexInputState = &vi;
      g.pInputAssemblyState = &ia;
      g.pViewportState = &vs;
      g.pRasterizationState = &rs;
      g.pMultisampleState = &multi;
      g.pDepthStencilState = &ds;
      g.pColorBlendState = &cb;
      VkPipeline p;
      OK(vkCreateGraphicsPipelines(d, VK_NULL_HANDLE, 1, &g, nullptr, &p));
      pipes[key] = p;
      life.jobs.push_back([=] { vkDestroyPipeline(d, p, nullptr); });
    };
    for (int i = 0; i < 3; i++) {
      graphics("p1" + to_string(i), "PsExtP1", {F, M}, i);
      graphics("p2" + to_string(i), "PsExtMsaaP2", {F}, i, 2);
    }
    graphics("clip", "PsExtMask", {C}, 3);
    for (auto name : {"PsTile", "PsAdaptive", "PsStencilClassify", "PsFull"})
      graphics(name, name, {F}, -1, 1);
    graphics("seed", "PsSparseMsaaSeedClear", {F}, -1, 2);
    graphics("resolve", "PsSparseMsaaFusedResolve", {F});
    graphics("bits", "PsBits", {R});
  }
  void run(string label) {
    auto dir = root / label;
    auto out = dir / "vk";
    fs::create_directories(out);
    ifstream file(dir / "scene.bin", ios::binary);
    file.exceptions(ios::failbit | ios::badbit);
    U h[6];
    file.read((char *)h, sizeof(h));
    auto [n, levels, nv, ni, nm, nd] = h;
    if (n > 8192 || levels > 14 || nv > 10000000 || ni > 30000000 ||
        nm > 10000 || nd > 10000 || !n || !levels)
      throw runtime_error("Scene limits");
    Cleanup scope;
    vector<Draw> masks(nm), draws(nd);
    size_t meshBytes = nv * 16ull + ni * 4ull, bytes = meshBytes;
    vector<VkBufferImageCopy> copies;
    for (U j = 0; j < levels; ++j) {
      U dim = max(1u, n >> j);
      VkBufferImageCopy copy{};
      copy.bufferOffset = bytes;
      copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, j, 0, 1};
      copy.imageExtent = {dim, dim, 1};
      copies.push_back(copy);
      bytes += dim * dim * 4;
    }
    VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bc.size = bytes + N * 17;
    bc.usage =
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    OK(vkCreateBuffer(d, &bc, nullptr, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d, buf, &req);
    auto mem = memory(scope, req,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    scope.jobs.push_back([=] { vkDestroyBuffer(d, buf, nullptr); });
    OK(vkBindBufferMemory(d, buf, mem, 0));
    void *ptr;
    OK(vkMapMemory(d, mem, 0, VK_WHOLE_SIZE, 0, &ptr));
    scope.jobs.push_back([=] { vkUnmapMemory(d, mem); });
    auto data = (char *)ptr;
    file.read(data, meshBytes);
    if (nm)
      file.read((char *)masks.data(), nm * sizeof(Draw));
    file.read((char *)draws.data(), nd * sizeof(Draw));
    file.read(data + meshBytes, bytes - meshBytes);
    begin();
    constexpr U rt = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    auto tex =
        image(scope, VK_FORMAT_R8G8B8A8_SRGB,
              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, one,
              n, n, levels);
    vkCmdCopyBufferToImage(cmd, buf, tex.im, general, levels, copies.data());
    auto p1 = image(scope, F, rt), mrt = image(scope, M, rt),
         clip = image(scope, C, rt), ms = image(scope, F, rt, four),
         ds =
             image(scope, S, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, four);
    auto mask = image(scope, R,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT),
         output = image(scope, F, rt), bits = image(scope, R, rt);
    barrier();
    submit();
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 20},
                                    {VK_DESCRIPTOR_TYPE_SAMPLER, 5},
                                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 5}};
    VkDescriptorPoolCreateInfo pc{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pc.maxSets = 5;
    pc.poolSizeCount = 3;
    pc.pPoolSizes = sizes;
    VkDescriptorPool pool;
    OK(vkCreateDescriptorPool(d, &pc, nullptr, &pool));
    scope.jobs.push_back([=] { vkDestroyDescriptorPool(d, pool, nullptr); });
    auto descriptors = [&](Image a, Image b, VkSampler sampler) {
      VkDescriptorSetAllocateInfo ai{
          VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      ai.descriptorPool = pool;
      ai.descriptorSetCount = 1;
      ai.pSetLayouts = &sl;
      VkDescriptorSet set;
      OK(vkAllocateDescriptorSets(d, &ai, &set));
      VkDescriptorImageInfo ii[] = {
          {nullptr, a.view, general},  {nullptr, b.view, general},
          {nullptr, p1.view, general}, {nullptr, ms.view, general},
          {sampler, nullptr, general}, {nullptr, mask.view, general}};
      for (U i = 0; i < 6; i++) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = i;
        w.descriptorCount = 1;
        w.descriptorType = sizes[i < 4 ? 0 : i - 3].type;
        w.pImageInfo = &ii[i];
        vkUpdateDescriptorSets(d, 1, &w, 0, nullptr);
      }
      return set;
    };
    auto mesh = descriptors(tex, clip, aniso),
         st = descriptors(mrt, p1, linear), cl = descriptors(tex, tex, linear),
         sel = descriptors(mask, p1, linear);
    auto render = [&](initializer_list<Image> targets, bool stencil,
                      bool clear) {
      VkRenderingAttachmentInfo a[3]{};
      U i = 0;
      auto attachment = [&](Image img) {
        auto &v = a[i++];
        v.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        v.imageView = img.view;
        v.imageLayout = general;
        v.loadOp =
            clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        v.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (img.im == ms.im)
          for (float &c : v.clearValue.color.float32)
            c = -1;
      };
      for (auto target : targets)
        attachment(target);
      VkRenderingInfo r{VK_STRUCTURE_TYPE_RENDERING_INFO};
      r.renderArea.extent = {W, H};
      r.layerCount = 1;
      r.colorAttachmentCount = i;
      r.pColorAttachments = a;
      if (stencil) {
        r.pStencilAttachment = a + i;
        attachment(ds);
      }
      vkCmdBeginRendering(cmd, &r);
    };
    auto end = [&] {
      vkCmdEndRendering(cmd);
      barrier();
    };
    auto bind = [&](string key, VkDescriptorSet set, const void *constants,
                    U size, bool compute = false) {
      auto kind = compute ? VK_PIPELINE_BIND_POINT_COMPUTE
                          : VK_PIPELINE_BIND_POINT_GRAPHICS;
      vkCmdBindPipeline(cmd, kind, pipes.at(key));
      vkCmdBindDescriptorSets(cmd, kind, layout, 0, 1, &set, 0, nullptr);
      vkCmdPushConstants(cmd, layout, stages, 0, size, constants);
    };
    float zero[24]{};
    auto quad = [&](string key, VkDescriptorSet set) {
      bind(key, set, zero, 96);
      vkCmdDraw(cmd, 3, 1, 0, 0);
    };
    auto objects = [&](bool second) {
      int group = -999;
      auto draw = [&](Draw obj, bool isMask) {
        float f = float(n), bias = second ? -1.f : 0.f;
        float c[24] = {f,
                       f,
                       1 / f,
                       1 / f,
                       float(levels - 1),
                       1,
                       bias,
                       0,
                       0,
                       0,
                       1,
                       1,
                       0,
                       0,
                       float(obj.blend),
                       bias,
                       obj.r,
                       obj.g,
                       obj.b,
                       obj.alpha,
                       second ? 1.f : 0.f,
                       obj.clip >= 0 ? 1.f : 0.f,
                       1.f / W,
                       1.f / H};
        bind(isMask ? "clip"
                    : string(second ? "p2" : "p1") + to_string(obj.blend),
             isMask ? cl : mesh, c, 96);
        vkCmdDrawIndexed(cmd, obj.count, 1, obj.start, 0, 0);
      };
      for (auto obj : draws) {
        if (obj.clip >= 0 && group != obj.clip) {
          end();
          render({clip}, false, true);
          group = obj.clip;
          for (auto objMask : masks)
            if (objMask.clip == group)
              draw(objMask, true);
          end();
          if (second)
            render({ms}, true, false);
          else
            render({p1, mrt}, false, false);
        }
        draw(obj, false);
      }
      end();
    };

    ofstream log(out / "compare.csv");
    log.exceptions(ios::badbit | ios::failbit);
    log << "pair,method,total_ms,classify_ms,dispatch_ms\n"
        << fixed << setprecision(8);
    const char *names[] = {"baseline", "tile", "hist", "a32",  "a48", "a64",
                           "a80",      "a96",  "a128", "a192", "full"};
    int levelsT[] = {0, 0, 0, 32, 48, 64, 80, 96, 128, 192, 0};
    for (int cycle = 0; cycle < 53; ++cycle)
      for (int slot = 0; slot < (cycle == 52 ? 1 : 10); ++slot) {
        int method = cycle == 52 ? 10 : (slot + cycle) % 10;
        bool tile = method == 1 || method == 2;
        begin();
        vkCmdResetQueryPool(cmd, queries, 0, 5);
        auto stamp = [&](U i) {
          vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                              queries, i);
        };
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &buf, &off);
        vkCmdBindIndexBuffer(cmd, buf, nv * 16, VK_INDEX_TYPE_UINT32);
        stamp(0);
        render({p1, mrt}, false, true);
        objects(false);
        stamp(1);
        int dims[] = {W, H, levelsT[method], 0};
        if (tile) {
          bind(method == 1 ? "CsTile" : "CsHistogram", st, dims, 16, true);
          vkCmdDispatch(cmd, W / 16, H / 16, 1);
          barrier();
        }
        stamp(2);
        render({ms}, true, true);
        bind(method == 10  ? "PsFull"
             : tile        ? "PsTile"
             : method == 0 ? "PsStencilClassify"
                           : "PsAdaptive",
             tile ? sel : st, dims, 16);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        stamp(3);
        quad("seed", st);
        objects(true);
        render({output}, false, true);
        quad("resolve", st);
        end();
        stamp(4);
        if (cycle >= 51) {
          render({bits}, false, true);
          quad("bits", st);
          end();
          auto copy = [&](Image img, size_t offset) {
            VkBufferImageCopy region{};
            region.bufferOffset = bytes + offset;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {W, H, 1};
            vkCmdCopyImageToBuffer(cmd, img.im, general, buf, 1, &region);
          };
          copy(output, 0);
          copy(bits, 8 * N);
          copy(p1, 9 * N);
        }
        submit();
        if (cycle >= 12 && cycle < 52) {
          uint64_t t[5];
          OK(vkGetQueryPoolResults(d, queries, 0, 5, sizeof(t), t, 8,
                                   VK_QUERY_RESULT_64_BIT |
                                       VK_QUERY_RESULT_WAIT_BIT));
          auto diff = [&](int a, int b) {
            return double(t[b] - t[a]) * props.limits.timestampPeriod * 1e-6;
          };
          log << cycle - 12 << "," << names[method] << "," << diff(0, 4) << ","
              << diff(1, 3) << "," << diff(1, 2) << "\n";
        }
        if (cycle >= 51) {
          auto save = [&](string fileName, size_t offset, size_t count) {
            ofstream f(out / fileName, ios::binary);
            f.exceptions(ios::badbit | ios::failbit);
            f.write(data + bytes + offset, count);
          };
          save(string(names[method]) + ".f16", 0, 8 * N);
          save(string(names[method]) + ".u8", 8 * N, N);
          if (!method)
            save("p1.f16", 9 * N, 8 * N);
        }
      }
    cout << label << " completed" << endl;
  }
};
int main(int argc, char **argv) try {
  if (argc != 2)
    throw runtime_error("Supply capture directory");
  Host host(argv[1]);
  if (fs::exists(host.root / "M0" / "scene.bin")) {
    for (int i = 0; i < 8; ++i)
      host.run("M" + to_string(i));
    return 0;
  }
  if (fs::exists(host.root / "B0" / "scene.bin")) {
    for (int i = 0; i < 8; ++i)
      host.run("B" + to_string(i));
    return 0;
  }
  for (int i = 1; i <= 6; i++)
    host.run("S" + to_string(i));
  host.run("H1");
  host.run("H2");
  for (int i = 0; i < 8; i++)
    host.run("H3_f" + to_string(i));
  return 0;
} catch (const exception &e) {
  cerr << e.what() << endl;
  return 1;
}
