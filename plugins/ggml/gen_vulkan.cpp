// SPDX-License-Identifier: MIT OR Apache-2.0
// (vulkan round 1) Generated kernels on ggml-vulkan: the SPIR-V libskein compiled from a kernel's Slang (sk_kernel_compile, target "spirv"), made a
// compute pipeline on ggml-vulkan's own VkDevice and launched on its compute queue, in its place among ggml's parts (an own node, compute_own_ops).
//
// ggml-vulkan has no call for this: the plugin reads its private structs (ggml-vulkan-types.h of the ggml it is built against, as gen_kernels.cu
// reads ggml-cuda's context) for the device, the queue and each tensor's buffer. The kernel's operands and results are reached by their buffers'
// device addresses (bufferDeviceAddress, which ggml-vulkan enables where the device has it and puts every buffer's address in): they are the
// kernel's parameters, a push constant block of 8 bytes each (Slang's entry point parameters), so no descriptor sets. A launch is submitted on the
// queue ggml-vulkan submits its own work on (its submit mutex), and waited for with a fence of ours: ggml computes a part and waits for it
// (ggml_backend_graph_compute), so everything the kernel reads is written when it starts, and everything it writes is when the next part starts.
//
// The Vulkan calls are the C API of the loader (libvulkan, opened here: a machine without it only has no generated kernels on Vulkan).
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <vector>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"   /* (ggml's private headers: static functions this file does not use) */
#include "ggml-vulkan-types.h"
#include "ggml-backend-impl.h"
#pragma GCC diagnostic pop

// (ggml-vulkan-types.h: vulkan.hpp's default dispatcher is ggml-vulkan's own; the plugin's is never used, the C API below is)
DispatchLoaderDynamic &ggml_vk_default_dispatcher() { static DispatchLoaderDynamic d; return d; }

namespace {

struct Api {
	void *dl = nullptr;
	std::string err;
	PFN_vkGetPhysicalDeviceProperties2 getProps2 = nullptr;
	PFN_vkGetPhysicalDeviceFeatures2 getFeat2 = nullptr;
	PFN_vkCreateShaderModule createModule = nullptr;
	PFN_vkDestroyShaderModule destroyModule = nullptr;
	PFN_vkCreatePipelineLayout createLayout = nullptr;
	PFN_vkCreateComputePipelines createPipelines = nullptr;
	PFN_vkCreateCommandPool createPool = nullptr;
	PFN_vkAllocateCommandBuffers allocCmd = nullptr;
	PFN_vkBeginCommandBuffer beginCmd = nullptr;
	PFN_vkEndCommandBuffer endCmd = nullptr;
	PFN_vkResetCommandBuffer resetCmd = nullptr;
	PFN_vkCmdBindPipeline bindPipeline = nullptr;
	PFN_vkCmdPushConstants pushConstants = nullptr;
	PFN_vkCmdDispatch dispatch = nullptr;
	PFN_vkCmdPipelineBarrier barrier = nullptr;
	PFN_vkCreateFence createFence = nullptr;
	PFN_vkWaitForFences waitFences = nullptr;
	PFN_vkResetFences resetFences = nullptr;
};
std::once_flag api_once;
Api api;
const Api *get_api()
{
	std::call_once(api_once, [] {
		api.dl = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
		if (!api.dl) { api.err = "the Vulkan loader (libvulkan.so.1) is not found"; return; }
#define LOAD(f, n) do { api.f = (decltype(api.f))dlsym(api.dl, n); if (!api.f) { api.err = std::string("the Vulkan loader has no ") + n; return; } } while (0)
		LOAD(getProps2, "vkGetPhysicalDeviceProperties2"); LOAD(getFeat2, "vkGetPhysicalDeviceFeatures2");
		LOAD(createModule, "vkCreateShaderModule"); LOAD(destroyModule, "vkDestroyShaderModule"); LOAD(createLayout, "vkCreatePipelineLayout");
		LOAD(createPipelines, "vkCreateComputePipelines"); LOAD(createPool, "vkCreateCommandPool"); LOAD(allocCmd, "vkAllocateCommandBuffers");
		LOAD(beginCmd, "vkBeginCommandBuffer"); LOAD(endCmd, "vkEndCommandBuffer"); LOAD(resetCmd, "vkResetCommandBuffer");
		LOAD(barrier, "vkCmdPipelineBarrier"); LOAD(bindPipeline, "vkCmdBindPipeline"); LOAD(pushConstants, "vkCmdPushConstants"); LOAD(dispatch, "vkCmdDispatch");
		LOAD(createFence, "vkCreateFence"); LOAD(waitFences, "vkWaitForFences"); LOAD(resetFences, "vkResetFences");
#undef LOAD
	});
	return api.err.empty() ? &api : nullptr;
}

/* ggml-vulkan's backend context of `be`: null if it is not ggml-vulkan's (or its layout is not what this header says: the device's name is read back) */
ggml_backend_vk_context *vk_ctx(ggml_backend_t be)
{
	if (!be || strncmp(ggml_backend_name(be), "Vulkan", 6)) return nullptr;   /* (ggml-vulkan's backends are named Vulkan<n>) */
	ggml_backend_vk_context *c = (ggml_backend_vk_context *)be->context;
	if (!c || !c->device || !c->device->device || !c->device->compute_queue) return nullptr;
	return c;
}

/* per device: the command pool, command buffer and fence of the launches (one at a time) */
struct DevState {
	std::mutex mu;
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer cb = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	bool open = false;   /* a batch is being recorded: mu is held (by the thread that recorded it) until skein_genvk_flush() */
};
std::mutex states_mu;
std::map<vk_device_struct *, DevState *> states;
DevState *state_of(ggml_backend_vk_context *c, const Api *a, std::string &err)
{
	std::lock_guard<std::mutex> lk(states_mu);
	DevState *&s = states[c->device.get()];
	if (s) return s;
	VkDevice dev = (VkDevice)c->device->device;
	DevState *n = new DevState();
	VkCommandPoolCreateInfo pi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, c->device->compute_queue->queue_family_index };
	VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, VK_NULL_HANDLE, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
	VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
	if (a->createPool(dev, &pi, nullptr, &n->pool) != VK_SUCCESS || (ai.commandPool = n->pool, a->allocCmd(dev, &ai, &n->cb) != VK_SUCCESS) || a->createFence(dev, &fi, nullptr, &n->fence) != VK_SUCCESS) {
		err = "the device's command pool for generated kernels could not be made";
		delete n;
		return nullptr;
	}
	s = n;
	return n;
}

/* why a device cannot run the generator's warp shuffles ("" if it can): they read lane (lane & 31) ^ s of the warp, which is a subgroup of 32 invocations,
 * all of them (a workgroup of a multiple of 32 threads), with the shuffle operation on compute shaders. A device whose subgroup size can be chosen
 * (VK_EXT_subgroup_size_control, the pipeline's required size) would be run at 32; not done here */
std::string subgroup_why(const Api *a, VkPhysicalDevice pd)
{
	VkPhysicalDeviceSubgroupSizeControlProperties sc = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
	VkPhysicalDeviceSubgroupProperties sg = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, &sc };
	VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg };
	a->getProps2(pd, &p2);
	if (!(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || !(sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) return "the device has no subgroup shuffles in compute shaders";
	if (sg.subgroupSize != 32 || (sc.minSubgroupSize && (sc.minSubgroupSize != 32 || sc.maxSubgroupSize != 32)))
		return "its subgroups are not always 32 invocations (" + std::to_string(sg.subgroupSize) + "; " + std::to_string(sc.minSubgroupSize) + " to " + std::to_string(sc.maxSubgroupSize) + ")";
	return "";
}

struct Pipe { VkPipeline pipe; VkPipelineLayout layout; int nptrs; };

/* the Vulkan capabilities a module names, and the features that give them (SPIR-V capability numbers) */
bool caps_ok(const void *spv, size_t size, const VkPhysicalDeviceFeatures2 &f, const VkPhysicalDeviceVulkan12Features &f12, const std::string &sg_why, bool coopmat, std::string &why)
{
	const uint32_t *w = (const uint32_t *)spv;
	size_t n = size / 4;
	for (size_t i = 5; i < n;) {
		uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;
		if (!wc || i + wc > n) { why = "not a SPIR-V module"; return false; }
		if (op == 17) {
			uint32_t c = w[i + 1];
			const char *need = nullptr;
			switch (c) {
			case 1: case 5347: case 4464: case 4466: break;   /* Shader, PhysicalStorageBufferAddresses (below), DenormPreserve, SignedZeroInfNanPreserve (checked by the caller) */
			case 61: case 65:   /* GroupNonUniform, GroupNonUniformShuffle: the reductions' warp shuffles (the generator's: a warp of 32) */
				if (!sg_why.empty()) { why = sg_why; return false; }
				break;
			case 9: need = f12.shaderFloat16 ? nullptr : "shaderFloat16"; break;
			case 10: need = f.features.shaderFloat64 ? nullptr : "shaderFloat64"; break;
			case 11: need = f.features.shaderInt64 ? nullptr : "shaderInt64"; break;
			case 22: need = f.features.shaderInt16 ? nullptr : "shaderInt16"; break;
			case 39: need = f12.shaderInt8 ? nullptr : "shaderInt8"; break;
			case 5345: need = f12.vulkanMemoryModel ? nullptr : "vulkanMemoryModel"; break;   /* (a module with cooperative matrices is of the Vulkan memory model) */
			case 5346: need = f12.vulkanMemoryModelDeviceScope ? nullptr : "vulkanMemoryModelDeviceScope"; break;
			case 6022: need = coopmat ? nullptr : "cooperative matrices (VK_KHR_cooperative_matrix, enabled by ggml-vulkan)"; break;   /* CooperativeMatrixKHR: a product on the matrix units */
			default: why = "the kernel needs SPIR-V capability " + std::to_string(c); return false;
			}
			if (c == 5347 && !f12.bufferDeviceAddress) need = "bufferDeviceAddress";
			if (need) { why = std::string("the device lacks ") + need; return false; }
		} else if (op != 10) break;   /* (the capabilities come first, then the extensions) */
		i += wc;
	}
	return true;
}

} // namespace

struct SkGenVkInfo {
	uint32_t shared_max, max_invocations, max_groups_x, max_group_x, max_push;
	int denorm32, infnan32, bda;
	int coopmat;   /* (compiler round 3) cooperative matrices of 16 x 16 x 16 Float16 with a Float32 accumulator, enabled on ggml-vulkan's device */
};

/* the limits and features of the ggml-vulkan device `be` that decide what kernels it can run. 0 on success, else err says why */
extern "C" int skein_genvk_device(ggml_backend_t be, SkGenVkInfo *info, char *err, size_t n)
{
	const Api *a = get_api();
	if (!a) { snprintf(err, n, "%s", api.err.c_str()); return 1; }
	ggml_backend_vk_context *c = vk_ctx(be);
	if (!c) { snprintf(err, n, "not a ggml-vulkan device"); return 1; }
	VkPhysicalDevice pd = (VkPhysicalDevice)c->device->physical_device;
	VkPhysicalDeviceVulkan12Properties p12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
	VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p12 };
	a->getProps2(pd, &p2);
	if (strncmp(p2.properties.deviceName, c->device->properties.deviceName.data(), 255)) { snprintf(err, n, "ggml-vulkan's device structure is not the one this plugin was built against"); return 1; }   /* (a layout that differs reads another name) */
	VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12 };
	a->getFeat2(pd, &f2);
	const VkPhysicalDeviceLimits &l = p2.properties.limits;
	info->shared_max = l.maxComputeSharedMemorySize;
	info->max_invocations = l.maxComputeWorkGroupInvocations;
	info->max_group_x = l.maxComputeWorkGroupSize[0];
	info->max_groups_x = l.maxComputeWorkGroupCount[0];
	info->max_push = l.maxPushConstantsSize;
	info->denorm32 = p12.shaderDenormPreserveFloat32 ? 1 : 0;
	info->infnan32 = p12.shaderSignedZeroInfNanPreserveFloat32 ? 1 : 0;
	info->bda = f12.bufferDeviceAddress && c->device->buffer_device_address ? 1 : 0;
	info->coopmat = c->device->fp16 && c->device->coopmat_support && c->device->coopmat_support_16x16x16_f32acc ? 1 : 0;
	return 0;
}

/* the module `spv` (entry point "main", parameters push constants of nptrs addresses) made a pipeline on the device: *fn, for skein_genvk_launch */
extern "C" int skein_genvk_load(ggml_backend_t be, const void *spv, size_t size, int nptrs, void **fn, char *err, size_t n)
{
	*fn = nullptr;
	const Api *a = get_api();
	ggml_backend_vk_context *c = vk_ctx(be);
	if (!a || !c) { snprintf(err, n, "%s", a ? "not a ggml-vulkan device" : api.err.c_str()); return 1; }
	VkPhysicalDevice pd = (VkPhysicalDevice)c->device->physical_device;
	VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12 };
	a->getFeat2(pd, &f2);
	std::string why;
	if (!caps_ok(spv, size, f2, f12, subgroup_why(a, pd), c->device->fp16 && c->device->coopmat_support && c->device->coopmat_support_16x16x16_f32acc, why)) { snprintf(err, n, "%s", why.c_str()); return 1; }
	VkDevice dev = (VkDevice)c->device->device;
	VkShaderModuleCreateInfo mi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, size, (const uint32_t *)spv };
	VkShaderModule mod;
	if (a->createModule(dev, &mi, nullptr, &mod) != VK_SUCCESS) { snprintf(err, n, "the driver does not take the kernel's SPIR-V"); return 1; }
	VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)(8 * nptrs) };
	VkPipelineLayoutCreateInfo li = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pr };
	VkPipelineLayout lay;
	if (a->createLayout(dev, &li, nullptr, &lay) != VK_SUCCESS) { a->destroyModule(dev, mod, nullptr); snprintf(err, n, "the kernel's pipeline layout could not be made"); return 1; }
	VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr }, lay, VK_NULL_HANDLE, 0 };
	VkPipeline pipe;
	VkResult r = a->createPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe);
	a->destroyModule(dev, mod, nullptr);
	if (r != VK_SUCCESS) { snprintf(err, n, "the driver does not compile the kernel's pipeline (VkResult %d)", (int)r); return 1; }
	*fn = new Pipe{ pipe, lay, nptrs };
	return 0;
}

/* a launch: `grid` groups; the kernel's parameters the addresses of ts[i] + offs[i] bytes (operands, then results), recorded in the device's batch of
 * kernels (a command buffer, started by the first), with a barrier after it for the next one. The batch runs, on the device's compute queue, at
 * skein_genvk_flush(): the caller flushes before ggml computes anything else and when it is done. The device is the caller's (its lock held) from
 * the first launch until the flush. 0 on success */
extern "C" int skein_genvk_launch(ggml_backend_t be, void *fn, unsigned grid, ggml_tensor *const *ts, const size_t *offs, int nts, char *err, size_t n)
{
	const Api *a = get_api();
	ggml_backend_vk_context *c = vk_ctx(be);
	Pipe *p = (Pipe *)fn;
	if (!a || !c || !p || p->nptrs != nts || nts > 32) { snprintf(err, n, "a generated kernel's launch is not valid"); return 1; }
	uint64_t addr[32];
	for (int i = 0; i < nts; i++) {
		const ggml_tensor *t = ts[i], *base = t->view_src ? t->view_src : t;
		ggml_backend_buffer_t b = base->buffer;
		const char *bn = b ? ggml_backend_buft_name(b->buft) : "";   /* (a device buffer type is Vulkan<n>; the pinned host one, Vulkan_Host, has no address of its own here) */
		if (!b || strncmp(bn, "Vulkan", 6) || !strcmp(bn, "Vulkan_Host")) { snprintf(err, n, "operand %d of a generated kernel is not in ggml-vulkan's device memory", i); return 1; }
		ggml_backend_vk_buffer_context *bc = (ggml_backend_vk_buffer_context *)b->context;
		if (!bc || !bc->dev_buffer || !bc->dev_buffer->bda_addr) { snprintf(err, n, "operand %d of a generated kernel has no device address", i); return 1; }
		const uintptr_t vk_ptr_base = 0x1000;   /* (ggml-vulkan's base address of every buffer's tensors: vk_tensor_offset) */
		const size_t off = (t->view_src ? (uintptr_t)t->view_src->data - vk_ptr_base + t->view_offs : (uintptr_t)t->data - vk_ptr_base);
		addr[i] = (uint64_t)bc->dev_buffer->bda_addr + off + offs[i];
	}
	std::string why;
	DevState *s = state_of(c, a, why);
	if (!s) { snprintf(err, n, "%s", why.c_str()); return 1; }
	if (!s->open) {
		s->mu.lock();
		VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
		if (a->resetCmd(s->cb, 0) != VK_SUCCESS || a->beginCmd(s->cb, &bi) != VK_SUCCESS) { s->mu.unlock(); snprintf(err, n, "a generated kernel's command buffer could not be started"); return 1; }
		s->open = true;
	}
	a->bindPipeline(s->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
	a->pushConstants(s->cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)(8 * nts), addr);
	a->dispatch(s->cb, grid, 1, 1);
	VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
	a->barrier(s->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
	return 0;
}

/* the device's batch of launched kernels run on its compute queue, and waited for (nothing open: nothing done). 0 on success */
extern "C" int skein_genvk_flush(ggml_backend_t be, char *err, size_t n)
{
	const Api *a = get_api();
	ggml_backend_vk_context *c = vk_ctx(be);
	if (!a || !c) return 0;
	std::string why;
	DevState *s = state_of(c, a, why);
	if (!s || !s->open) return 0;
	s->open = false;
	int r = 0;
	VkDevice dev = (VkDevice)c->device->device;
	if (a->endCmd(s->cb) != VK_SUCCESS) { snprintf(err, n, "a generated kernel's command buffer could not be recorded"); r = 1; }
	else {
		vk::CommandBuffer cb = s->cb;
		vk::SubmitInfo si({}, {}, cb, {});
		a->resetFences(dev, 1, &s->fence);
		try { c->device->compute_queue->handle->submit(si, vk::Fence(s->fence)); }
		catch (const std::exception &e) { snprintf(err, n, "the device does not take a generated kernel: %s", e.what()); r = 1; }
		if (!r && a->waitFences(dev, 1, &s->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { snprintf(err, n, "a generated kernel did not complete"); r = 1; }
	}
	s->mu.unlock();
	return r;
}
