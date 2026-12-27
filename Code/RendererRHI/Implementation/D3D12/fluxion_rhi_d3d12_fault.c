/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What is told of a card that stopped: the reason always, and on a device
 * opened for debugging also what the card was at, and whose memory it reached
 * for in vain. Windows keeps that itself (its device removed extended data),
 * with no optional feature installed; it costs a little of every command, and
 * so is not kept for a device that only draws. */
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

static void add(d3d12_device *d, const char *format, ...) {
    size_t used = strlen(d->fault);
    va_list with;
    va_start(with, format);
    vsnprintf(d->fault + used, sizeof d->fault - used, format, with);
    va_end(with);
}

static const char *reason_of(HRESULT hr) {
    switch (hr) {
    case DXGI_ERROR_DEVICE_HUNG: return "it could not do what it was told, or took too long";
    case DXGI_ERROR_DEVICE_REMOVED: return "it was taken out, or its driver was made anew";
    case DXGI_ERROR_DEVICE_RESET: return "a command was wrong";
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR: return "its driver had an error of its own";
    case DXGI_ERROR_INVALID_CALL: return "it was called in a wrong way";
    default: return "for a reason not known here";
    }
}

/* The commands a list was at: those last begun, and what they are for. */
static void tell_commands(d3d12_device *d, const D3D12_AUTO_BREADCRUMB_NODE1 *list) {
    enum { BEFORE = 6, AFTER = 3 };
    uint32_t done = list->pLastBreadcrumbValue ? *list->pLastBreadcrumbValue : 0;
    if (done == 0 || done >= list->BreadcrumbCount) return; /* not begun, or done */
    add(d, "\n  a list stopped at its command %u of %u:", done, list->BreadcrumbCount);
    for (uint32_t i = done > BEFORE ? done - BEFORE : 0; i < list->BreadcrumbCount && i < done + AFTER; i++) {
        /* D3D12_AUTO_BREADCRUMB_OP, by number. */
        add(d, "%s %u", i == done ? " |" : "", (unsigned)list->pCommandHistory[i]);
    }
    const D3D12_DRED_BREADCRUMB_CONTEXT *last = NULL;
    for (uint32_t i = 0; i < list->BreadcrumbContextsCount; i++)
        if (list->pBreadcrumbContexts[i].BreadcrumbIndex <= done) last = &list->pBreadcrumbContexts[i];
    if (last && last->pContextString) add(d, ", for \"%ls\"", last->pContextString);
}

static void tell_memory(d3d12_device *d, const char *what, const D3D12_DRED_ALLOCATION_NODE1 *node) {
    enum { MOST = 8 };
    for (uint32_t i = 0; node && i < MOST; node = node->pNext, i++)
        add(d, "\n  %s: %ls (kind %d)", what, node->ObjectNameW ? node->ObjectNameW : L"without a name", (int)node->AllocationType);
}

const char *fx_rhi__d3d12_fault(void *impl) {
    d3d12_device *d = impl;
    HRESULT reason = ID3D12Device_GetDeviceRemovedReason(d->device);
    if (d->fault[0] || SUCCEEDED(reason)) return d->fault;
    add(d, "the graphics card stopped: %s (0x%08lx)", reason_of(reason), (unsigned long)reason);
    fx_rhi_memory left;
    if (fx_rhi__d3d12_memory(d, &left))
        add(d, "; %llu of its %llu MB were free for this program", (unsigned long long)left.available_kib / 1024, (unsigned long long)left.total_kib / 1024);
    ID3D12DeviceRemovedExtendedData1 *data = NULL;
    if (!d->debug || FAILED(ID3D12Device_QueryInterface(d->device, &iid_data1, (void **)&data))) return d->fault;
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 commands;
    if (SUCCEEDED(ID3D12DeviceRemovedExtendedData1_GetAutoBreadcrumbsOutput1(data, &commands)))
        for (const D3D12_AUTO_BREADCRUMB_NODE1 *list = commands.pHeadAutoBreadcrumbNode; list; list = list->pNext) tell_commands(d, list);
    D3D12_DRED_PAGE_FAULT_OUTPUT1 memory;
    if (SUCCEEDED(ID3D12DeviceRemovedExtendedData1_GetPageFaultAllocationOutput1(data, &memory)) && memory.PageFaultVA) {
        add(d, "\n  it reached for memory at 0x%llx in vain", (unsigned long long)memory.PageFaultVA);
        tell_memory(d, "what is there", memory.pHeadExistingAllocationNode);
        tell_memory(d, "what was there", memory.pHeadRecentFreedAllocationNode);
    }
    ID3D12DeviceRemovedExtendedData1_Release(data);
    return d->fault;
}
