/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What is told of a card that stopped, or that gets nothing done: the reason
 * and the parts of the frame it was at always, and on a device opened for
 * debugging also the commands, and whose memory it reached for in vain.
 * Windows keeps those itself (its device removed extended data), with no
 * optional feature installed; it costs a little of every command, and so is
 * not kept for a device that only draws. */
#include "fluxion_rhi_d3d12.h"

#include <stdarg.h>
#include <stdio.h>

static const GUID iid_settings = {0x82bc481c, 0x6b9b, 0x4030, {0xae, 0xdb, 0x7e, 0xe3, 0xd1, 0xdf, 0x1e, 0x63}};
static const GUID iid_settings1 = {0xdbd5ae51, 0x3317, 0x4f0a, {0xad, 0xf9, 0x1d, 0x7c, 0xed, 0xca, 0xae, 0x0b}};
static const GUID iid_data1 = {0x9727a022, 0xcf1d, 0x4dda, {0x9e, 0xba, 0xef, 0xfa, 0x65, 0x3f, 0xc5, 0x06}};

/* Before the device is made: one there already is not watched. */
void fx_rhi__d3d12_watch(d3d12_device *d) {
    if (!d->lib.D3D12GetDebugInterface) return;
    ID3D12DeviceRemovedExtendedDataSettings *settings = NULL;
    if (FAILED(d->lib.D3D12GetDebugInterface((const fx_d3d_guid *)&iid_settings, (void **)&settings))) return;
    ID3D12DeviceRemovedExtendedDataSettings_SetAutoBreadcrumbsEnablement(settings, D3D12_DRED_ENABLEMENT_FORCED_ON);
    ID3D12DeviceRemovedExtendedDataSettings_SetPageFaultEnablement(settings, D3D12_DRED_ENABLEMENT_FORCED_ON);
    ID3D12DeviceRemovedExtendedDataSettings_Release(settings);
    ID3D12DeviceRemovedExtendedDataSettings1 *more = NULL;
    if (FAILED(d->lib.D3D12GetDebugInterface((const fx_d3d_guid *)&iid_settings1, (void **)&more))) return;
    ID3D12DeviceRemovedExtendedDataSettings1_SetBreadcrumbContextEnablement(more, D3D12_DRED_ENABLEMENT_FORCED_ON);
    ID3D12DeviceRemovedExtendedDataSettings1_Release(more);
}

static void widen(const char *text, WCHAR out[D3D12_NAME]) {
    if (!MultiByteToWideChar(CP_UTF8, 0, text, -1, out, D3D12_NAME)) out[0] = 0;
    out[D3D12_NAME - 1] = 0;
}

/* The name it goes by in what is told. */
void fx_rhi__d3d12_name(d3d12_device *d, void *object, const char *label) {
    if (!d->debug || !label || !object) return;
    WCHAR name[D3D12_NAME];
    widen(label, name);
    ID3D12Object_SetName((ID3D12Object *)object, name);
}

/* What the commands after it are for. */
void fx_rhi__d3d12_say(d3d12_device *d, const char *label) {
    WCHAR said[D3D12_NAME];
    widen(label, said);
    ID3D12GraphicsCommandList_SetMarker(d->list, 0, said, (UINT)((wcslen(said) + 1) * sizeof *said));
}

/* ---- Telling ------------------------------------------------------------ */

/* The names Windows keeps are wide, which fx_rhi_log_print does not write. */
static void add(fx_rhi_log *out, const char *format, ...) {
    va_list with;
    va_start(with, format);
    vsnprintf(out->text + out->length, out->capacity - out->length, format, with);
    va_end(with);
    out->length += strlen(out->text + out->length);
}

/* The commands a list was at: those last begun, and what they are for. */
static void tell_commands(fx_rhi_log *out, const D3D12_AUTO_BREADCRUMB_NODE1 *list) {
    enum { BEFORE = 6, AFTER = 3 };
    uint32_t done = list->pLastBreadcrumbValue ? *list->pLastBreadcrumbValue : 0;
    if (done == 0 || done >= list->BreadcrumbCount) return; /* not begun, or done */
    add(out, "\n  a list stopped at its command %u of %u:", done, list->BreadcrumbCount);
    for (uint32_t i = done > BEFORE ? done - BEFORE : 0; i < list->BreadcrumbCount && i < done + AFTER; i++) {
        /* D3D12_AUTO_BREADCRUMB_OP, by number. */
        add(out, "%s %u", i == done ? " |" : "", (unsigned)list->pCommandHistory[i]);
    }
    const D3D12_DRED_BREADCRUMB_CONTEXT *last = NULL;
    for (uint32_t i = 0; i < list->BreadcrumbContextsCount; i++)
        if (list->pBreadcrumbContexts[i].BreadcrumbIndex <= done) last = &list->pBreadcrumbContexts[i];
    if (last && last->pContextString) add(out, ", for \"%ls\"", last->pContextString);
}

static void tell_memory(fx_rhi_log *out, const char *what, const D3D12_DRED_ALLOCATION_NODE1 *node) {
    enum { MOST = 8 };
    for (uint32_t i = 0; node && i < MOST; node = node->pNext, i++)
        add(out, "\n  %s: %ls (kind %d)", what, node->ObjectNameW ? node->ObjectNameW : L"without a name", (int)node->AllocationType);
}

/* What Windows kept of it, on a watched device. */
static void tell_kept(d3d12_device *d, fx_rhi_log *out) {
    ID3D12DeviceRemovedExtendedData1 *data = NULL;
    if (!d->debug || FAILED(ID3D12Device_QueryInterface(d->device, &iid_data1, (void **)&data))) return;
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 commands;
    if (SUCCEEDED(ID3D12DeviceRemovedExtendedData1_GetAutoBreadcrumbsOutput1(data, &commands)))
        for (const D3D12_AUTO_BREADCRUMB_NODE1 *list = commands.pHeadAutoBreadcrumbNode; list; list = list->pNext) tell_commands(out, list);
    D3D12_DRED_PAGE_FAULT_OUTPUT1 memory;
    if (SUCCEEDED(ID3D12DeviceRemovedExtendedData1_GetPageFaultAllocationOutput1(data, &memory)) && memory.PageFaultVA) {
        add(out, "\n  it reached for memory at 0x%llx in vain", (unsigned long long)memory.PageFaultVA);
        tell_memory(out, "what is there", memory.pHeadExistingAllocationNode);
        tell_memory(out, "what was there", memory.pHeadRecentFreedAllocationNode);
    }
    ID3D12DeviceRemovedExtendedData1_Release(data);
}

/* Told once, and kept: what the driver says of it later is of its closing. */
const char *fx_rhi__d3d12_fault(void *impl) {
    d3d12_device *d = impl;
    if (d->fault[0]) return d->fault;
    HRESULT reason = ID3D12Device_GetDeviceRemovedReason(d->device);
    if (SUCCEEDED(reason)) return d->fault;
    fx_rhi_memory left;
    fx_rhi_d3d_tell_stopped(reason, fx_rhi__d3d12_memory(d, &left) ? &left : NULL, d->fault, sizeof d->fault);
    fx_rhi_log out = {d->fault, strlen(d->fault), sizeof d->fault};
    fx_rhi__d3d12_tell_parts(d, &out);
    tell_kept(d, &out);
    return d->fault;
}

/* To the program while it waits: the fault stays empty, as the card may go on yet. */
void fx_rhi__d3d12_tell_still(d3d12_device *d, uint32_t still_ms) {
    char text[sizeof d->fault] = "";
    fx_rhi_log out = {text, 0, sizeof text};
    add(&out, FX_RHI__STILL, still_ms / 1000);
    fx_rhi__d3d12_tell_parts(d, &out);
    fx_rhi__tell(&d->teller, text);
}

/* Direct3D is told that the card is not to be waited for: every fence reads
 * as passed, and what the device had is let go when the card can. A Windows
 * too old to be told keeps it, and this device waits no more all the same.
 * It is the process's one device of that card that goes, for whoever in it
 * has it. */
static void remove_device(d3d12_device *d) {
    ID3D12Device5 *device5;
    if (SUCCEEDED(ID3D12Device_QueryInterface(d->device, &fx_rhi_iid_d3d12_device5, (void **)&device5))) {
        ID3D12Device5_RemoveDevice(device5);
        ID3D12Device5_Release(device5);
    }
    d->lost = d->gone = true;
}

void fx_rhi__d3d12_give_up(d3d12_device *d, uint32_t still_ms) {
    fx_rhi_log out = {d->fault, 0, sizeof d->fault};
    add(&out, FX_RHI__GIVEN_UP, still_ms / 1000);
    fx_rhi__d3d12_tell_parts(d, &out);
    remove_device(d);
    tell_kept(d, &out);
    fx_rhi__tell(&d->teller, d->fault);
}

/* A list that was not taken leaves the states kept for what is in it untrue:
 * nothing more is recorded, as on a device that is lost. One that runs, but
 * whose end is not said (running), could be waited for by nobody: the device
 * goes with it. */
fx_rhi_result fx_rhi__d3d12_refused(d3d12_device *d, HRESULT why, bool running) {
    if (SUCCEEDED(ID3D12Device_GetDeviceRemovedReason(d->device)) && !d->fault[0]) {
        fx_rhi_log out = {d->fault, 0, sizeof d->fault};
        add(&out, "Direct3D refused a list of commands (0x%08lx): the device is lost with it", (unsigned long)why);
    }
    fx_rhi__d3d12_fault(d);
    if (running) remove_device(d);
    d->lost = true;
    return FX_RHI_DEVICE_LOST;
}
