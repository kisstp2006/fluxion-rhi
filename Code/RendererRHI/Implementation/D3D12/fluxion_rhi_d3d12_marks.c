/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What the card is at, kept on every device and all the time: as each named
 * part of a list begins and as it ends its queue writes the part's number
 * into memory of this process's own, which outlives a device that is lost,
 * and the names are kept here by the same numbers. The one is written as the
 * card begins the commands after it, the other once it is done with those
 * before: neither holds anything up. */
#include "fluxion_rhi_d3d12.h"

enum { MEMORY = 64 << 10 }; /* what VirtualAlloc hands out, and a heap is made of whole */

/* ---- The memory --------------------------------------------------------- */

/* A buffer in this process's own memory: a readback buffer's may be taken
 * back with the device. */
static bool open_own_memory(d3d12_device *d) {
    d3d12_marks *m = &d->marks;
    ID3D12Device3 *device3;
    if (FAILED(ID3D12Device_QueryInterface(d->device, &fx_rhi_iid_d3d12_device3, (void **)&device3))) return false;
    m->memory = VirtualAlloc(NULL, MEMORY, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    bool opened = m->memory && SUCCEEDED(ID3D12Device3_OpenExistingHeapFromAddress(device3, m->memory, &fx_rhi_iid_d3d12_memory, (void **)&m->heap));
    ID3D12Device3_Release(device3);
    D3D12_RESOURCE_DESC desc = {.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER, .Width = MEMORY, .Height = 1, .DepthOrArraySize = 1, .MipLevels = 1,
                                .SampleDesc = {1, 0}, .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR, .Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER};
    if (opened && SUCCEEDED(ID3D12Device_CreatePlacedResource(d->device, m->heap, 0, &desc, D3D12_RESOURCE_STATE_COPY_DEST, NULL, &fx_rhi_iid_d3d12_resource,
                                                              (void **)&m->buffer)))
        return m->seen = m->memory, true;
    fx_rhi__d3d12_close_marks(d);
    return false;
}

static bool open_readback(d3d12_device *d) {
    d3d12_marks *m = &d->marks;
    void *mapped;
    if (fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_READBACK, MEMORY, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, &m->buffer)) return false;
    if (FAILED(ID3D12Resource_Map(m->buffer, 0, NULL, &mapped))) return fx_rhi__d3d12_close_marks(d), false;
    memset(mapped, 0, D3D12_QUEUES * sizeof *m->seen);
    return m->seen = mapped, true;
}

/* Best-effort: a queue whose lists cannot write a number keeps no marks. */
void fx_rhi__d3d12_open_marks(d3d12_device *d, bool own_memory) {
    static const D3D12_COMMAND_LIST_SUPPORT_FLAGS flag_of[D3D12_QUEUES] = {D3D12_COMMAND_LIST_SUPPORT_FLAG_DIRECT, D3D12_COMMAND_LIST_SUPPORT_FLAG_COMPUTE};
    d3d12_marks *m = &d->marks;
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 options = {0};
    if (FAILED(ID3D12Device_CheckFeatureSupport(d->device, D3D12_FEATURE_D3D12_OPTIONS3, &options, sizeof options))) return;
    if (!(own_memory && open_own_memory(d)) && !open_readback(d)) return;
    m->address = ID3D12Resource_GetGPUVirtualAddress(m->buffer);
    ID3D12GraphicsCommandList *lists[D3D12_QUEUES] = {d->graphics_list, d->compute.list};
    for (uint32_t q = 0; q < D3D12_QUEUES; q++)
        if (!lists[q] || !(options.WriteBufferImmediateSupportFlags & flag_of[q]) ||
            FAILED(ID3D12GraphicsCommandList_QueryInterface(lists[q], &fx_rhi_iid_d3d12_list2, (void **)&m->lists[q])))
            m->lists[q] = NULL;
}

/* A device given up may write its numbers yet: its memory stays then. */
void fx_rhi__d3d12_close_marks(d3d12_device *d) {
    d3d12_marks *m = &d->marks;
    for (uint32_t q = 0; q < D3D12_QUEUES; q++) D3D12_RELEASE(m->lists[q]);
    D3D12_RELEASE(m->buffer);
    D3D12_RELEASE(m->heap);
    if (m->memory && !d->lost) VirtualFree(m->memory, 0, MEM_RELEASE);
    memset(m, 0, sizeof *m);
}

/* ---- Marking ------------------------------------------------------------ */

/* The part before ends where the next begins: both numbers in one call. */
static void next_part(d3d12_device *d, d3d12_part part) {
    d3d12_marks *m = &d->marks;
    uint32_t q = d->list_queue, ends = m->last[q];
    if (!m->lists[q]) return;
    D3D12_GPU_VIRTUAL_ADDRESS at = m->address + q * sizeof *m->seen;
    const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER numbers[] = {{at + offsetof(d3d12_seen, ended), ends}, {at + offsetof(d3d12_seen, begun), ends + 1}};
    static const D3D12_WRITEBUFFERIMMEDIATE_MODE modes[] = {D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN};
    uint32_t open = ends != m->given[q];
    ID3D12GraphicsCommandList2_WriteBufferImmediate(m->lists[q], 1 + open, numbers + !open, modes + !open);
    m->parts[q][++m->last[q] % D3D12_PARTS] = part;
}

/* A submit begins, with a part of its own unless its first command makes one:
 * one more command in a list is what a mark costs. */
void fx_rhi__d3d12_mark_submit(d3d12_device *d, fx_rhi_command_kind first) {
    d->marks.pass = 0, d->marks.named = false;
    if (first != FX_RHI_CMD_NAME && first != FX_RHI_CMD_BEGIN_PASS) next_part(d, (d3d12_part){.submit = d->submit});
}

void fx_rhi__d3d12_mark_name(d3d12_device *d, const char *name, uint32_t size) {
    d3d12_part part = {.submit = d->submit, .size = size};
    memcpy(part.name, name, size);
    d->marks.named = size != 0;
    next_part(d, part);
    if (!d->debug) return;
    char said[FX_RHI_MAX_NAME + 1] = "";
    fx_rhi__d3d12_say(d, memcpy(said, name, size)); /* for what Windows keeps itself, on a watched device */
}

/* A pass is a part of its own only where nothing said what it is for. */
void fx_rhi__d3d12_mark_pass(d3d12_device *d) {
    d->marks.pass++;
    if (!d->marks.named) next_part(d, (d3d12_part){.submit = d->submit, .pass = d->marks.pass});
}

/* Before the list is closed: what is in it ends with it. */
void fx_rhi__d3d12_mark_end(d3d12_device *d) {
    d3d12_marks *m = &d->marks;
    uint32_t q = d->list_queue;
    if (m->last[q] == m->given[q]) return;
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER number = {m->address + q * sizeof *m->seen + offsetof(d3d12_seen, ended), m->last[q]};
    D3D12_WRITEBUFFERIMMEDIATE_MODE mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
    ID3D12GraphicsCommandList2_WriteBufferImmediate(m->lists[q], 1, &number, &mode);
    m->given[q] = m->last[q];
}

/* A submit goes on in the next list, and the part it was in with it. */
void fx_rhi__d3d12_mark_again(d3d12_device *d) {
    d3d12_marks *m = &d->marks;
    next_part(d, m->parts[d->list_queue][m->last[d->list_queue] % D3D12_PARTS]);
}

/* ---- Telling ------------------------------------------------------------ */

/* Changes whenever the card gets anything done, in the middle of a list too. */
uint64_t fx_rhi__d3d12_progress(const d3d12_device *d) {
    uint64_t sum = d->completed + d->compute.completed;
    for (uint32_t q = 0; q < D3D12_QUEUES; q++)
        if (d->marks.lists[q]) sum += (uint64_t)d->marks.seen[q].begun + d->marks.seen[q].ended;
    return sum;
}

static void add_part(fx_rhi_log *out, const d3d12_marks *m, uint32_t q, uint32_t number) {
    const d3d12_part *part = &m->parts[q][number % D3D12_PARTS];
    if (m->last[q] - number >= D3D12_PARTS) fx_rhi_log_print(out, "a part forgotten since");
    else if (part->size) fx_rhi_log_write(out, "\"", 1), fx_rhi_log_write(out, part->name, part->size), fx_rhi_log_write(out, "\"", 1);
    else if (part->pass) fx_rhi_log_print(out, "pass %u of submit %llu", part->pass, (unsigned long long)part->submit);
    else fx_rhi_log_print(out, "submit %llu", (unsigned long long)part->submit);
}

/* Of each queue that has not done all it was given: the parts begun and not
 * ended, or, where it stands between two of them, which two. */
void fx_rhi__d3d12_tell_parts(const d3d12_device *d, fx_rhi_log *out) {
    enum { MOST = 6 };
    static const char *const queues[D3D12_QUEUES] = {"it", "its compute queue"};
    const d3d12_marks *m = &d->marks;
    for (uint32_t q = 0; q < D3D12_QUEUES; q++) {
        if (!m->lists[q]) continue;
        /* The numbers may go round past nought: only the ways between them count. */
        uint32_t ended = m->seen[q].ended, begun = m->seen[q].begun;
        if (ended == m->given[q]) continue;
        fx_rhi_log_print(out, "; %s ", queues[q]);
        if (begun == ended) {
            if (ended) fx_rhi_log_print(out, "was past "), add_part(out, m, q, ended), fx_rhi_log_print(out, " and ");
            fx_rhi_log_print(out, "had not begun ");
            add_part(out, m, q, ended + 1);
            continue;
        }
        fx_rhi_log_print(out, "was at ");
        for (uint32_t i = 1; i <= begun - ended && i <= MOST; i++) {
            if (i > 1) fx_rhi_log_print(out, ", ");
            add_part(out, m, q, ended + i);
        }
        if (begun - ended > MOST) fx_rhi_log_print(out, " and %u more", begun - ended - MOST);
    }
}
