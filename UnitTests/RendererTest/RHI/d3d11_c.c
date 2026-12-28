/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The Direct3D 11 backend on the card, looked at from the inside: what a
 * program that waits for it is told. The card is held by a fence of the
 * test's own, which a second device signals late: it has nothing to do in the
 * meantime. Not on the software device: there a second device waits for the
 * first one's Map to end, and so would never signal. */
#include <stdio.h>
#include <string.h>

#include "D3D11/fluxion_rhi_d3d11.h"
#include <d3d11_4.h>
#include "fluxion_test.h"
#include "inside.h"

static const GUID iid_device5 = {0x8ffde202, 0xa0e7, 0x45df, {0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0}};
static const GUID iid_context4 = {0x917600da, 0xf58c, 0x4c33, {0x98, 0xd8, 0x3e, 0x15, 0xb3, 0x90, 0xfa, 0x24}};
static const GUID iid_fence = {0xaffde9d1, 0x1df7, 0x4bb7, {0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80}};

enum { LATE_MS = 10 * TELL_MS, SIDE = 4 };

static d3d11_device *inside(fx_rhi_device *device) { return device->impl; }

/* A fence both devices have: the first one's context waits for it, the second one's signals it. */
typedef struct gate { ID3D11Fence *fence; ID3D11DeviceContext4 *context; } gate;

static gate gate_of(fx_rhi_device *device) {
    gate g = {0};
    FX_REQUIRE(SUCCEEDED(ID3D11DeviceContext_QueryInterface(inside(device)->context, &iid_context4, (void **)&g.context)));
    return g;
}
static ID3D11Device5 *device5_of(fx_rhi_device *device) {
    ID3D11Device5 *out;
    FX_REQUIRE(SUCCEEDED(ID3D11Device_QueryInterface(inside(device)->device, &iid_device5, (void **)&out)));
    return out;
}
static void free_gate(gate *g) { D3D11_RELEASE(g->fence), D3D11_RELEASE(g->context); }

static DWORD WINAPI open_late(void *argument) {
    gate *g = argument;
    Sleep(LATE_MS);
    ID3D11DeviceContext4_Signal(g->context, g->fence, 1);
    ID3D11DeviceContext4_Flush(g->context);
    return 0;
}

static void a_wait_for_a_slow_card_is_told_of(bool for_a_picture) {
    told heard = {0};
    fx_rhi_device_desc desc = {.backend = FX_RHI_D3D11, .teller = &(fx_rhi_teller){&heard, tell}};
    fx_rhi_device *device, *other;
    if (fx_rhi_device_open(&desc, &device)) return;
    if (!fx_rhi__d3d11_opens_shared(inside(device)) || fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_D3D11}, &other)) {
        fx_rhi_device_close(device);
        return;
    }
    inside(device)->patience.step_ms = STEP_MS, inside(device)->patience.tell_ms = TELL_MS;
    uint8_t in[SIDE * SIDE * 4], out[sizeof in] = {0};
    for (size_t i = 0; i < sizeof in; i++) in[i] = (uint8_t)i;
    fx_rhi_buffer buffer;
    fx_rhi_texture picture;
    FX_REQUIRE(!fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_STORAGE_BUFFER, .size = sizeof in, .data = in, .data_size = sizeof in}, &buffer));
    FX_REQUIRE(!fx_rhi_create_texture(device, &(fx_rhi_texture_desc){.format = FX_RHI_RGBA8_UNORM, .width = SIDE, .height = SIDE, .data = in, .data_size = sizeof in}, &picture));

    gate held = gate_of(device), opens = gate_of(other);
    ID3D11Device5 *maker = device5_of(device), *taker = device5_of(other);
    HANDLE shared;
    FX_REQUIRE(SUCCEEDED(ID3D11Device5_CreateFence(maker, 0, D3D11_FENCE_FLAG_SHARED, &iid_fence, (void **)&held.fence)));
    FX_REQUIRE(SUCCEEDED(ID3D11Fence_CreateSharedHandle(held.fence, NULL, GENERIC_ALL, NULL, &shared)));
    FX_REQUIRE(SUCCEEDED(ID3D11Device5_OpenSharedFence(taker, shared, &iid_fence, (void **)&opens.fence)));
    CloseHandle(shared);
    FX_REQUIRE(SUCCEEDED(ID3D11DeviceContext4_Wait(held.context, held.fence, 1)));
    HANDLE thread = CreateThread(NULL, 0, open_late, &opens, 0, NULL);
    FX_REQUIRE(thread != NULL);
    fx_rhi_result r = for_a_picture ? fx_rhi_read_texture(device, picture, NULL, out, sizeof out) : fx_rhi_read_buffer(device, buffer, 0, out, sizeof out);
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    printf("  waiting for a %s: %d, told %d times: %s\n", for_a_picture ? "picture" : "buffer", (int)r, heard.count, heard.last);
    FX_CHECK(r == FX_RHI_OK && !memcmp(in, out, sizeof in));
    FX_CHECK(heard.count == 1 && !fx_rhi_device_diagnostics(device)[0]);

    free_gate(&held), free_gate(&opens);
    D3D11_RELEASE(maker), D3D11_RELEASE(taker);
    fx_rhi_device_close(other);
    fx_rhi_device_close(device);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0); /* in order with the failures on stderr */
    printf("a card that is slow to answer\n");
    a_wait_for_a_slow_card_is_told_of(false);
    a_wait_for_a_slow_card_is_told_of(true);
    return fx_test_result("fluxion_rhi Direct3D 11 from the inside");
}
