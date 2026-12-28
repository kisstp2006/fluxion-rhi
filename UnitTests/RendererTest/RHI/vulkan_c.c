/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The Vulkan backend on the card, looked at from the inside where what is
 * drawn does not tell: what a pipeline cache that could not be read leaves to
 * be saved, and what becomes of whoever waits for a card that does not
 * answer. Its queue then waits for a semaphore of the test's own, which is
 * signalled before the test is over: the card itself has nothing to do. */
#include <stdio.h>
#include <string.h>

#include "Vulkan/fluxion_rhi_vulkan.h"
#include "fluxion_rhi_internal.h"
#include "fluxion_test.h"
#include "inside.h"

static vkr_device *inside(fx_rhi_device *device) { return device->impl; }

/* ---- The pipeline cache ------------------------------------------------- */

static void count_kept(void *context, const uint8_t key[32], const void *bytes, size_t size) {
    (void)key, (void)bytes, (void)size;
    ++*(int *)context;
}

/* It grew between the asking of its size and its reading. */
static VkResult VKAPI_CALL it_grew(VkDevice device, VkPipelineCache cache, size_t *size, void *bytes) {
    (void)device, (void)cache;
    if (!bytes) *size = 1;
    return bytes ? VK_INCOMPLETE : VK_SUCCESS;
}

static void what_was_not_saved_is_saved_later(void) {
    int kept = 0;
    fx_rhi_shader_cache cache = {.context = &kept, .load = never_kept, .store = count_kept};
    fx_rhi_device_desc desc = {.backend = FX_RHI_VULKAN, .shader_cache = &cache};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device)) return;
    vkr_device *d = inside(device);
    PFN_vkGetPipelineCacheData own = d->vk.getPipelineCacheData;
    d->pipelines_unsaved = 1;
    d->vk.getPipelineCacheData = it_grew;
    fx_rhi__vk_save_pipeline_cache(d);
    uint32_t unsaved = d->pipelines_unsaved;
    int before = kept;
    d->vk.getPipelineCacheData = own;
    fx_rhi__vk_save_pipeline_cache(d);
    printf("  unsaved after a read that failed: %u, writes kept after it: %d\n", unsaved, kept - before);
    FX_CHECK(unsaved == 1 && !before && kept == 1 && d->pipelines_unsaved == 0);
    fx_rhi_device_close(device);
}

/* ---- A card that does not answer ---------------------------------------- */

/* What a queue waits behind, and the driver's own waits: whoever asks one to
 * wait without an end while the gate is shut would never come back. It is
 * counted, and the gate opened. */
static struct {
    fx_vk_device vk;
    vkr_commands more;
    PFN_vkSignalSemaphore signal;
    VkDevice device;
    VkSemaphore semaphore;
    bool shut;
    int endless, freed, devices;
} gate;

static void open_gate(void) {
    if (!gate.shut) return;
    gate.shut = false;
    gate.signal(gate.device, &(VkSemaphoreSignalInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, NULL, gate.semaphore, 1});
}
static void count_endless(uint64_t timeout) {
    if (gate.shut && timeout == UINT64_MAX) gate.endless++, open_gate();
}
static VkResult VKAPI_CALL wait_fences(VkDevice device, uint32_t count, const VkFence *fences, VkBool32 all, uint64_t timeout) {
    count_endless(timeout);
    return gate.vk.waitForFences(device, count, fences, all, timeout);
}
static VkResult VKAPI_CALL wait_semaphores(VkDevice device, const VkSemaphoreWaitInfo *info, uint64_t timeout) {
    count_endless(timeout);
    return gate.more.waitSemaphores(device, info, timeout);
}
static VkResult VKAPI_CALL acquire_image(VkDevice device, VkSwapchainKHR chain, uint64_t timeout, VkSemaphore semaphore, VkFence fence, uint32_t *index) {
    count_endless(timeout);
    return gate.vk.acquireNextImageKHR(device, chain, timeout, semaphore, fence, index);
}
static VkResult VKAPI_CALL wait_device(VkDevice device) {
    count_endless(UINT64_MAX);
    return gate.vk.deviceWaitIdle(device);
}
static void VKAPI_CALL free_buffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *how) {
    gate.freed++;
    gate.vk.destroyBuffer(device, buffer, how);
}
static void VKAPI_CALL free_device(VkDevice device, const VkAllocationCallbacks *how) {
    gate.devices++;
    gate.vk.destroyDevice(device, how);
}

static void hold(vkr_device *d, VkQueue queue) {
    gate.vk = d->vk, gate.more = d->more, gate.device = d->device;
    gate.endless = gate.freed = gate.devices = 0;
    gate.signal = (PFN_vkSignalSemaphore)d->in.getDeviceProcAddr(d->device, "vkSignalSemaphore");
    VkSemaphoreTypeCreateInfo type = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    FX_REQUIRE(!d->vk.createSemaphore(d->device, &(VkSemaphoreCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type, 0}, NULL, &gate.semaphore));
    uint64_t value = 1;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkTimelineSemaphoreSubmitInfo values = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 1, &value, 0, NULL};
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &values, 1, &gate.semaphore, &stage, 0, NULL, 0, NULL};
    FX_REQUIRE(!d->vk.queueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    gate.shut = true;
    d->vk.waitForFences = wait_fences, d->more.waitSemaphores = wait_semaphores, d->vk.acquireNextImageKHR = acquire_image;
    d->vk.deviceWaitIdle = wait_device, d->vk.destroyBuffer = free_buffer, d->vk.destroyDevice = free_device;
}

/* The card goes on, and the gate itself is let go. */
static void let_go(void) {
    open_gate();
    gate.vk.deviceWaitIdle(gate.device);
    gate.vk.destroySemaphore(gate.device, gate.semaphore, NULL);
}

static void open_gate_at(const char *sentence) { (void)sentence, open_gate(); }

/* NULL without a second queue: what it needs of the driver is what the gate is made of. */
static fx_rhi_device *open_told(told *t) {
    fx_rhi_device_desc desc = {.backend = FX_RHI_VULKAN, .teller = &(fx_rhi_teller){t, tell}};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device)) return NULL;
    if (!inside(device)->compute.queue) return fx_rhi_device_close(device), NULL;
    inside(device)->patience = (fx_rhi__patience){STEP_MS, TELL_MS, GIVE_UP_MS};
    return device;
}

static fx_rhi_result submit_nothing(fx_rhi_device *device, fx_rhi_queue queue, fx_rhi_fence *done) {
    fx_rhi_begin(device);
    return fx_rhi_submit_to(device, queue, (fx_rhi_fence){0}, done);
}

static void a_card_that_never_answers_is_told_of_and_given_up(int wait) {
    told heard = {0};
    fx_rhi_device *device = open_told(&heard);
    if (!device) return;
    fx_rhi_queue queue = wait == FOR_THE_COMPUTE_FENCE ? FX_RHI_QUEUE_COMPUTE : FX_RHI_QUEUE_GRAPHICS;
    fx_rhi_buffer buffer;
    uint32_t word = 0;
    fx_rhi_buffer_desc desc = {.kind = FX_RHI_STORAGE_BUFFER, .size = sizeof word, .data = &word, .data_size = sizeof word};
    FX_REQUIRE(!fx_rhi_create_buffer(device, &desc, &buffer));
    hold(inside(device), queue == FX_RHI_QUEUE_COMPUTE ? inside(device)->compute.queue : inside(device)->queue);
    fx_rhi_fence fence;
    fx_rhi_result r = submit_nothing(device, queue, &fence);
    FX_REQUIRE(!r);
    switch (wait) {
    case FOR_THE_FENCE:
    case FOR_THE_COMPUTE_FENCE: r = fx_rhi_wait_fence(device, fence); break;
    case FOR_A_BUFFER: r = fx_rhi_read_buffer(device, buffer, 0, &word, sizeof word); break;
    case FOR_A_SLOT:
        for (int i = 0; i < VKR_SLOTS && !r; i++) r = submit_nothing(device, queue, &(fx_rhi_fence){0});
        break;
    case FOR_THE_SCREEN: r = show_frames(device); break;
    case TO_CLOSE: fx_rhi_device_close(device); break;
    }
    printf("  waiting for %s: %s with %d, told %d times, last: %s\n", waits[wait], gate.endless ? "WITHOUT AN END" : "came back", (int)r, heard.count, heard.last);
    FX_CHECK(!gate.endless && heard.count == 2 && strstr(heard.last, "given up"));
    if (wait != TO_CLOSE) {
        FX_CHECK(r == FX_RHI_DEVICE_LOST && fx_rhi_wait_fence(device, fence) == FX_RHI_DEVICE_LOST);
        FX_CHECK(strstr(fx_rhi_device_diagnostics(device), "given up"));
        fx_rhi_destroy_buffer(device, buffer);
        FX_CHECK(!gate.freed);
        let_go();
        fx_rhi_device_close(device);
        FX_CHECK(gate.freed && gate.devices == 1); /* done with after all */
        return;
    }
    /* What the card may still use is left as it is, the device with it. */
    printf("  freed on closing: %d buffers, %d devices\n", gate.freed, gate.devices);
    FX_CHECK(!gate.freed && !gate.devices);
    if (!gate.devices) let_go();
}

static void a_card_only_slow_is_waited_for(void) {
    told heard = {.then = open_gate_at};
    fx_rhi_device *device = open_told(&heard);
    if (!device) return;
    hold(inside(device), inside(device)->queue);
    fx_rhi_fence done;
    fx_rhi_result r = submit_nothing(device, FX_RHI_QUEUE_GRAPHICS, &done);
    if (!r) r = fx_rhi_wait_fence(device, done);
    printf("  a slow one: %d, told %d times: %s\n", (int)r, heard.count, heard.last);
    FX_CHECK(r == FX_RHI_OK && heard.count == 1 && !strstr(heard.last, "given up") && !fx_rhi_device_diagnostics(device)[0]);
    let_go();
    fx_rhi_device_close(device);
}

/* What the driver says once is so from then on. */
static VkResult VKAPI_CALL say_lost(VkDevice device, uint32_t count, const VkFence *fences, VkBool32 all, uint64_t timeout) {
    (void)device, (void)count, (void)fences, (void)all, (void)timeout;
    return VK_ERROR_DEVICE_LOST;
}
static VkResult VKAPI_CALL not_yet(VkDevice device, VkFence fence) { return (void)device, (void)fence, VK_NOT_READY; }
static void a_device_lost_stays_lost(void) {
    fx_rhi_device *device;
    if (fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_VULKAN}, &device)) return;
    vkr_device *d = inside(device);
    fx_vk_device own = d->vk;
    fx_rhi_fence done;
    FX_REQUIRE(!submit_nothing(device, FX_RHI_QUEUE_GRAPHICS, &done));
    d->vk.waitForFences = say_lost, d->vk.getFenceStatus = not_yet;
    fx_rhi_result lost = fx_rhi_wait_fence(device, done);
    d->vk = own;
    own.deviceWaitIdle(d->device);
    fx_rhi_result later = submit_nothing(device, FX_RHI_QUEUE_GRAPHICS, &done);
    printf("  a device lost: %d, and later %d (%s)\n", (int)lost, (int)later, fx_rhi_device_diagnostics(device));
    FX_CHECK(lost == FX_RHI_DEVICE_LOST && later == FX_RHI_DEVICE_LOST && fx_rhi_device_diagnostics(device)[0]);
    fx_rhi_device_close(device);
}

/* ---- A submit that fails ------------------------------------------------ */

static VkResult VKAPI_CALL refuse_view(VkDevice device, const VkImageViewCreateInfo *info, const VkAllocationCallbacks *how, VkImageView *view) {
    return (void)device, (void)info, (void)how, (void)view, VK_ERROR_OUT_OF_HOST_MEMORY;
}

/* A picture's view is what fails here. What was recorded before it runs all
 * the same. */
static void what_was_recorded_before_a_failure_holds(void) {
    fx_rhi_device *device;
    if (fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_VULKAN}, &device)) return;
    fx_rhi_buffer buffer;
    fx_rhi_texture picture;
    fx_rhi_texture_desc desc = {.format = FX_RHI_RGBA8_UNORM, .width = 4, .height = 4, .usage = FX_RHI_USAGE_STORAGE};
    FX_REQUIRE(!fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_STORAGE_BUFFER, .size = 4}, &buffer));
    FX_REQUIRE(!fx_rhi_create_texture(device, &desc, &picture));
    PFN_vkCreateImageView own = inside(device)->vk.createImageView;
    inside(device)->vk.createImageView = refuse_view;
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, buffer, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_storage_texture(device, 0, picture, 0);
    fx_rhi_cmd_barrier_buffer(device, buffer, FX_RHI_ACCESS_READ);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OUT_OF_MEMORY);
    inside(device)->vk.createImageView = own;
    int bytes = fx_rhi_buffer_of(device, buffer.bits)->access, texels = fx_rhi_texture_of(device, picture.bits)->access;
    printf("  after a failure the buffer is agreed to be in %d, the picture in %d\n", bytes, texels);
    FX_CHECK(bytes == FX_RHI_ACCESS_STORAGE && texels == FX_RHI_ACCESS_STORAGE);
    fx_rhi_device_close(device);
}

static VkResult VKAPI_CALL refuse_end(VkCommandBuffer cmd) { return (void)cmd, VK_ERROR_OUT_OF_HOST_MEMORY; }
static VkResult VKAPI_CALL refuse_submit(VkQueue queue, uint32_t count, const VkSubmitInfo *submits, VkFence fence) {
    return (void)queue, (void)count, (void)submits, (void)fence, VK_ERROR_OUT_OF_HOST_MEMORY;
}

static fx_rhi_result submit_refused(fx_rhi_device *device, bool at_its_end, fx_rhi_queue queue) {
    vkr_device *d = inside(device);
    fx_vk_device own = d->vk;
    if (at_its_end) d->vk.endCommandBuffer = refuse_end;
    else d->vk.queueSubmit = refuse_submit;
    fx_rhi_result r = submit_nothing(device, queue, &(fx_rhi_fence){0});
    d->vk = own;
    return r;
}

/* A list that was not taken leaves the layouts kept for its pictures untrue. */
static void a_list_vulkan_refuses_is_a_lost_device(bool at_its_end, fx_rhi_queue queue) {
    fx_rhi_device *device;
    if (fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_VULKAN}, &device)) return;
    fx_rhi_fence first, second;
    FX_CHECK(!submit_nothing(device, queue, &first) && !fx_rhi_wait_fence(device, first));
    fx_rhi_result refused = submit_refused(device, at_its_end, queue), later = submit_nothing(device, queue, &second), flushed = fx_rhi_flush(device);
    printf("  its %s refused: %d, later %d, a flush %d (%s)\n", at_its_end ? "end" : "submit", (int)refused, (int)later, (int)flushed, fx_rhi_device_diagnostics(device));
    FX_CHECK(refused == FX_RHI_DEVICE_LOST && later == FX_RHI_DEVICE_LOST && flushed == FX_RHI_DEVICE_LOST && fx_rhi_device_diagnostics(device)[0]);
    fx_rhi_device_close(device);
}

/* The card is there all the same and may be at what it was given before:
 * closing waits for that, and not without an end. */
static void a_device_lost_to_a_refusal_waits_no_longer_than_another(void) {
    told heard = {0};
    fx_rhi_device *device = open_told(&heard);
    if (!device) return;
    hold(inside(device), inside(device)->queue);
    FX_REQUIRE(!submit_nothing(device, FX_RHI_QUEUE_GRAPHICS, &(fx_rhi_fence){0}));
    fx_rhi_result refused = submit_refused(device, true, FX_RHI_QUEUE_GRAPHICS);
    fx_rhi_device_close(device);
    printf("  closed after a refusal (%d): %s, told %d times\n", (int)refused, gate.endless ? "WITHOUT AN END" : "came back", heard.count);
    FX_CHECK(refused == FX_RHI_DEVICE_LOST && !gate.endless && heard.count == 2 && !gate.devices);
    if (!gate.devices) let_go();
}

static int freed_early;
static void VKAPI_CALL free_semaphore(VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks *how) {
    freed_early += gate.shut;
    open_gate();
    gate.vk.deviceWaitIdle(device);
    gate.vk.destroySemaphore(device, semaphore, how);
}

/* Nor is what the queue has yet to signal let go of before it has. */
static void a_fence_yet_to_be_signalled_outlives_a_refusal(void) {
    told heard = {.then = open_gate_at};
    fx_rhi_device *device = open_told(&heard), *maker = NULL;
    if (!device) return;
    uintptr_t handle = 0;
    fx_rhi_shared_fence made, opened;
    if (!(fx_rhi_device_caps(device)->features & FX_RHI_FEATURE_OPENS_SHARED) ||
        fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_D3D12, .adapter_luid = inside(device)->luid}, &maker)) {
        fx_rhi_device_close(device);
        return;
    }
    FX_REQUIRE(!fx_rhi_create_shared_fence(maker, &made, &handle) && !fx_rhi_open_shared_fence(device, handle, &opened));
    CloseHandle((HANDLE)handle);
    hold(inside(device), inside(device)->queue);
    inside(device)->vk.destroySemaphore = free_semaphore;
    FX_CHECK(!fx_rhi_signal_shared_fence(device, opened, 1));
    FX_CHECK(submit_refused(device, true, FX_RHI_QUEUE_GRAPHICS) == FX_RHI_DEVICE_LOST);
    fx_rhi_destroy_shared_fence(device, opened);
    printf("  a fence destroyed after a refusal: %s, told %d times\n", freed_early ? "BEFORE IT WAS SIGNALLED" : "once it was signalled", heard.count);
    FX_CHECK(!freed_early && heard.count == 1);
    let_go();
    fx_rhi_device_close(device);
    fx_rhi_device_close(maker);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0); /* in order with the failures on stderr */
    fx_rhi_device *device;
    if (fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_VULKAN}, &device)) {
        printf("vulkan: no card here, passed over\n");
        return 0;
    }
    printf("vulkan: %s\n", fx_rhi_device_info(device).renderer);
    fx_rhi_device_close(device);
    what_was_not_saved_is_saved_later();
    printf("a card that does not answer\n");
    a_device_lost_stays_lost();
    a_card_only_slow_is_waited_for();
    for (int wait = 0; wait < WAITS; wait++) a_card_that_never_answers_is_told_of_and_given_up(wait);
    printf("a submit that fails\n");
    what_was_recorded_before_a_failure_holds();
    for (int i = 0; i < 4; i++) a_list_vulkan_refuses_is_a_lost_device(i & 1, i & 2 ? FX_RHI_QUEUE_COMPUTE : FX_RHI_QUEUE_GRAPHICS);
    a_device_lost_to_a_refusal_waits_no_longer_than_another();
    a_fence_yet_to_be_signalled_outlives_a_refusal();
    return fx_test_result("fluxion_rhi Vulkan from the inside");
}
