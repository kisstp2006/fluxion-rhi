/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The Direct3D 12 backend on the software device and the card, looked at from
 * the inside where what is drawn does not tell: what a list started anew in
 * the middle of a submit remembers, how many threads are in the pipeline
 * library at once, that no wait is without an end, what is told of a card
 * that stands still or is gone, and what is agreed after a submit that
 * failed. Nothing here gives a card much work: where one has to be behind,
 * its queue waits for a fence of the test's own, which is signalled before
 * the test is over. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "D3D12/fluxion_rhi_d3d12.h"
#include "fluxion_rhi_internal.h"
#include "fluxion_test.h"
#include "inside.h"

enum {
    GROUP = 64, /* the threads of fill's workgroups */
    RING_TABLES = D3D12_RING_SAMPLERS / D3D12_TEXTURE_SLOTS, /* the samplers' tables a recording has room for */
};

static const char fill_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/fill.hlsl"
    , 0};
static const char fullscreen_vertex_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/fullscreen-vertex.hlsl"
    , 0};
static const char white_pixel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/white-pixel.hlsl"
    , 0};

/* ---- Helpers ------------------------------------------------------------ */

static d3d12_device *inside(fx_rhi_device *device) { return device->impl; }
static d3d12_buffer *buffer_inside(fx_rhi_device *device, fx_rhi_buffer b) { return fx_rhi_buffer_of(device, b.bits)->native; }

static fx_rhi_result said(fx_rhi_device *device, fx_rhi_result r, const char *what) {
    if (r) fprintf(stderr, "%s: %d %s\n", what, (int)r, fx_rhi_device_diagnostics(device));
    return r;
}

static fx_rhi_device *open_device(bool software) {
    fx_rhi_device_desc desc = {.backend = FX_RHI_D3D12, .software = software};
    fx_rhi_device *device;
    return fx_rhi_device_open(&desc, &device) == FX_RHI_OK ? device : NULL;
}

/* Direct3D has one device a card in a process: one closed has to be let go
 * of wholly, or the next to be opened is the same, lost where this one was.
 * The gate its queue waits behind goes after it; NULL: none. */
static void close_wholly(fx_rhi_device *device, ID3D12Fence *gate) {
    ID3D12Device *own = inside(device)->device;
    ID3D12Device_AddRef(own);
    fx_rhi_device_close(device);
    D3D12_RELEASE(gate);
    ULONG left = ID3D12Device_Release(own);
    if (left) printf("  %lu references left\n", left);
    FX_CHECK(!left);
}

static fx_rhi_pipeline fill_pipeline(fx_rhi_device *device) {
    fx_rhi_shader shader;
    fx_rhi_pipeline pipeline;
    FX_REQUIRE(said(device, fx_rhi_create_shader(device, &(fx_rhi_shader_desc){.hlsl = {.compute = fill_hlsl}}, &shader), "create_shader") == FX_RHI_OK);
    FX_REQUIRE(said(device, fx_rhi_create_compute_pipeline(device, &(fx_rhi_compute_pipeline_desc){.shader = shader}, &pipeline), "create_pipeline") == FX_RHI_OK);
    fx_rhi_destroy_shader(device, shader);
    return pipeline;
}

static fx_rhi_buffer buffer_of(fx_rhi_device *device, fx_rhi_buffer_kind kind, size_t size, const void *data) {
    fx_rhi_buffer buffer;
    fx_rhi_buffer_desc desc = {.kind = kind, .size = size, .data = data, .data_size = data ? size : 0};
    FX_REQUIRE(said(device, fx_rhi_create_buffer(device, &desc, &buffer), "create_buffer") == FX_RHI_OK);
    return buffer;
}

/* What one of fill's dispatches needs: it writes values and counts its threads. */
typedef struct filling { fx_rhi_pipeline pipeline; fx_rhi_buffer look, values, counter; } filling;

enum { BIAS = 7 };
static filling make_filling(fx_rhi_device *device) {
    static const uint32_t bias[4] = {BIAS}, zero[GROUP];
    return (filling){fill_pipeline(device), buffer_of(device, FX_RHI_UNIFORM_BUFFER, sizeof bias, bias),
                     buffer_of(device, FX_RHI_STORAGE_BUFFER, sizeof zero, zero), buffer_of(device, FX_RHI_STORAGE_BUFFER, 4, zero)};
}

static void record_bound(fx_rhi_device *device, const filling *f) {
    fx_rhi_cmd_set_pipeline(device, f->pipeline);
    fx_rhi_cmd_set_uniform_buffer(device, 0, f->look, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, f->values, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, f->counter, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
}

static void record_fill(fx_rhi_device *device, const filling *f) {
    fx_rhi_cmd_barrier_buffer(device, f->values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, f->counter, FX_RHI_ACCESS_STORAGE);
    record_bound(device, f);
}

static uint32_t word_of(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t index) {
    uint32_t word = 0xDEADBEEF;
    said(device, fx_rhi_read_buffer(device, buffer, (size_t)index * 4, &word, sizeof word), "read_buffer");
    return word;
}

/* ---- Tests -------------------------------------------------------------- */

/* Two submits of one list use the same buffers, and the second has more
 * tables than its part of the ring: the list it goes on in uses them too. So
 * the uniform buffer, written again once the first list is done, is written
 * beside what the second still reads, and the storage buffer is where the
 * second's dispatches write it. */
static void a_list_started_anew_remembers_what_earlier_submits_touched(fx_rhi_device *device) {
    static const uint32_t before[4] = {1}, after[4] = {2}, white = 0xFFFFFFFF;
    d3d12_device *d = inside(device);
    fx_rhi_pipeline fill = fill_pipeline(device);
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, sizeof before, before);
    fx_rhi_buffer values = buffer_of(device, FX_RHI_STORAGE_BUFFER, GROUP * 4, NULL), counter = buffer_of(device, FX_RHI_STORAGE_BUFFER, 4, NULL);
    fx_rhi_texture texture;
    fx_rhi_texture_desc td = {.width = 1, .height = 1, .format = FX_RHI_RGBA8_UNORM, .data = &white, .data_size = sizeof white};
    FX_REQUIRE(fx_rhi_create_texture(device, &td, &texture) == FX_RHI_OK);
    fx_rhi_sampler samplers[2];
    FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){0}, &samplers[0]) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){.wrap_u = FX_RHI_REPEAT}, &samplers[1]) == FX_RHI_OK);
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);

    static const char name[] = "many tables";
    uint64_t executed = d->fence_value;
    for (int submit = 0; submit < 2; submit++) {
        fx_rhi_begin(device);
        if (submit) {
            fx_rhi_cmd_name(device, name);
        } else {
            fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
            fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
        }
        fx_rhi_cmd_set_pipeline(device, fill);
        fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
        fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
        fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
        for (int i = 0; i < (submit ? RING_TABLES : 1); i++) {
            fx_rhi_cmd_set_texture(device, 0, texture, samplers[i % 2]);
            fx_rhi_cmd_dispatch(device, 1, 1, 1);
        }
        FX_CHECK(said(device, fx_rhi_submit(device), "submit") == FX_RHI_OK);
    }
    FX_CHECK(d->fence_value == executed + 1 && d->recording); /* started anew, once */
    uint64_t next = d3d12_next(d, D3D12_GRAPHICS);
    const d3d12_buffer *look_in = buffer_inside(device, look), *values_in = buffer_inside(device, values);
    printf("  the open list is %llu: the uniform buffer is busy until %llu, the storage buffer's state is of list %llu\n", (unsigned long long)next,
           (unsigned long long)look_in->current.busy[D3D12_GRAPHICS], (unsigned long long)values_in->held[D3D12_GRAPHICS].list);
    FX_CHECK(look_in->current.busy[D3D12_GRAPHICS] == next);
    FX_CHECK(values_in->current.busy[D3D12_GRAPHICS] == next && values_in->held[D3D12_GRAPHICS].list == next);
    const d3d12_marks *m = &d->marks;
    if (m->lists[D3D12_GRAPHICS]) { /* and is told of by the same name */
        uint32_t last = m->last[D3D12_GRAPHICS];
        FX_CHECK(last == m->given[D3D12_GRAPHICS] + 1 && !strcmp(m->parts[D3D12_GRAPHICS][last % D3D12_PARTS].name, name));
    }

    FX_CHECK(fx_rhi__d3d12_wait_for(d, d->fence_value) == FX_RHI_OK);
    FX_CHECK(fx_rhi_update_buffer(device, look, 0, after, sizeof after) == FX_RHI_OK);
    uint32_t first = word_of(device, values, 0), last = word_of(device, values, GROUP - 1);
    printf("  written from the uniform it was recorded with: %u and %u\n", first, last);
    FX_CHECK(first == before[0] && last == (GROUP - 1) * 3 + before[0]);

    fx_rhi_destroy_buffer(device, look);
    fx_rhi_destroy_buffer(device, values);
    fx_rhi_destroy_buffer(device, counter);
    fx_rhi_destroy_texture(device, texture);
    fx_rhi_destroy_sampler(device, samplers[0]);
    fx_rhi_destroy_sampler(device, samplers[1]);
    fx_rhi_destroy_pipeline(device, fill);
}

/* A table of every place there is, let go of while an open list names it and
 * made again: its places are waited for. */
static void a_tables_places_are_waited_for(fx_rhi_device *device) {
    const fx_rhi_bindless_desc all = {.textures = fx_rhi_device_caps(device)->limits.max_bindless_textures};
    if (!all.textures) return;
    d3d12_device *d = inside(device);
    fx_rhi_bindless table;
    FX_REQUIRE(said(device, fx_rhi_create_bindless(device, &all, &table), "create_bindless") == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_set_bindless(device, table);
    FX_CHECK(said(device, fx_rhi_submit(device), "submit") == FX_RHI_OK);
    uint64_t list = d3d12_next(d, D3D12_GRAPHICS);
    fx_rhi_destroy_bindless(device, table);
    fx_rhi_result r = fx_rhi_create_bindless(device, &all, &table);
    printf("  a table made where one was let go of: %d, the card is past list %llu of %llu\n", (int)r, (unsigned long long)d->completed, (unsigned long long)list);
    FX_CHECK(r == FX_RHI_OK && d->completed >= list);
    fx_rhi_destroy_bindless(device, table);
}

/* ---- The pipeline library ----------------------------------------------- */

enum {
    MAKERS = 8,     /* the threads that make a pipeline each */
    ALIKE = 4,      /* of them, those that make the same one */
    LINGER_MS = 40, /* how long the stand-in is at a thing, so that threads meet in it */
    KEPT_BYTES = 16,
};

/* A pipeline library that keeps nothing and counts who is in it. */
typedef struct stand_in {
    ID3D12PipelineLibrary library; /* first: what the backend calls */
    WCHAR loading[MAKERS][2 * 32 + 1];
    SRWLOCK lock;
    LONG inside, most_inside, alike_inside, stores, measured, stored_while_written;
    bool fails; /* to be written out */
} stand_in;

static HRESULT STDMETHODCALLTYPE nothing_loaded(ID3D12PipelineLibrary *library, const WCHAR *name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC *desc, REFIID iid,
                                                void **out) {
    stand_in *s = (stand_in *)library;
    (void)desc, (void)iid, (void)out;
    int mine = -1;
    AcquireSRWLockExclusive(&s->lock);
    if (++s->inside > s->most_inside) s->most_inside = s->inside;
    for (int i = 0; i < MAKERS; i++) {
        if (!wcscmp(s->loading[i], name)) s->alike_inside++;
        if (mine < 0 && !s->loading[i][0]) mine = i;
    }
    wcscpy(s->loading[mine], name);
    ReleaseSRWLockExclusive(&s->lock);
    Sleep(LINGER_MS);
    AcquireSRWLockExclusive(&s->lock);
    s->inside--;
    s->loading[mine][0] = 0;
    ReleaseSRWLockExclusive(&s->lock);
    return E_INVALIDARG;
}

static HRESULT STDMETHODCALLTYPE stored(ID3D12PipelineLibrary *library, const WCHAR *name, ID3D12PipelineState *pipeline) {
    stand_in *s = (stand_in *)library;
    (void)name, (void)pipeline;
    if (s->measured) InterlockedIncrement(&s->stored_while_written);
    InterlockedIncrement(&s->stores);
    return S_OK;
}

static SIZE_T STDMETHODCALLTYPE measured(ID3D12PipelineLibrary *library) {
    InterlockedExchange(&((stand_in *)library)->measured, 1);
    Sleep(LINGER_MS);
    return KEPT_BYTES;
}

static HRESULT STDMETHODCALLTYPE written(ID3D12PipelineLibrary *library, void *bytes, SIZE_T size) {
    stand_in *s = (stand_in *)library;
    memset(bytes, 0, size);
    InterlockedExchange(&s->measured, 0);
    return s->fails ? E_INVALIDARG : S_OK;
}

static ID3D12PipelineLibraryVtbl stand_in_calls = {
    .StorePipeline = stored, .LoadGraphicsPipeline = nothing_loaded, .GetSerializedSize = measured, .Serialize = written};

static void count_kept(void *context, const uint8_t key[32], const void *bytes, size_t size) {
    (void)key, (void)bytes;
    if (size == 64 + KEPT_BYTES) ++*(int *)context; /* the library's, with what stands before it */
}

static DWORD WINAPI make_one(void *work) {
    fx_rhi_make_pipeline(work);
    return 0;
}

/* Threads make pipelines at once, some the same one: a name is loaded by one
 * thread at a time, as Direct3D asks, and others beside it. The library is
 * written out while nobody stores into it, and what a write that failed left
 * unsaved is saved by the next. */
static void the_pipeline_library_is_used_as_direct3d_asks(bool software) {
    int kept = 0;
    fx_rhi_shader_cache cache = {.context = &kept, .load = never_kept, .store = count_kept};
    fx_rhi_device_desc desc = {.backend = FX_RHI_D3D12, .software = software, .shader_cache = &cache};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device)) return;
    d3d12_device *d = inside(device);
    if (!d->library) return fx_rhi_device_close(device);
    static stand_in s;
    s = (stand_in){.library = {&stand_in_calls}, .lock = SRWLOCK_INIT};
    ID3D12PipelineLibrary *own = d->library;
    d->library = &s.library;

    fx_rhi_shader shader;
    fx_rhi_shader_desc sd = {.hlsl = {.vertex = fullscreen_vertex_hlsl, .fragment = white_pixel_hlsl}};
    FX_REQUIRE(said(device, fx_rhi_create_shader(device, &sd, &shader), "create_shader") == FX_RHI_OK);
    fx_rhi_pipeline_work *work[MAKERS];
    HANDLE threads[MAKERS];
    for (int i = 0; i < MAKERS; i++) {
        fx_rhi_pipeline_desc pd = {.shader = shader, .color_formats = {FX_RHI_RGBA8_UNORM}, .depth = {.bias = i < ALIKE ? 0 : i}};
        FX_REQUIRE(fx_rhi_begin_pipeline(device, &pd, &work[i]) == FX_RHI_OK);
    }
    for (int i = 0; i < MAKERS; i++) FX_REQUIRE((threads[i] = CreateThread(NULL, 0, make_one, work[i], 0, NULL)) != NULL);
    while (!s.stores) Sleep(1);
    fx_rhi__d3d12_save_library(d); /* while the rest are made */
    WaitForMultipleObjects(MAKERS, threads, TRUE, INFINITE);
    printf("  loading one name beside another thread: %ld, at most %ld threads loading, stored while it was written out: %ld\n", s.alike_inside, s.most_inside,
           s.stored_while_written);
    FX_CHECK(s.alike_inside == 0);
    FX_CHECK(s.most_inside > 1);
    FX_CHECK(s.stored_while_written == 0);
    for (int i = 0; i < MAKERS; i++) {
        fx_rhi_pipeline pipeline;
        CloseHandle(threads[i]);
        FX_CHECK(said(device, fx_rhi_finish_pipeline(device, work[i], &pipeline), "finish_pipeline") == FX_RHI_OK);
        fx_rhi_destroy_pipeline(device, pipeline);
    }

    fx_rhi__d3d12_save_library(d);
    FX_CHECK(d->pipelines_unsaved == 0);
    int before = kept;
    d->pipelines_unsaved = 1, s.fails = true;
    fx_rhi__d3d12_save_library(d);
    uint32_t unsaved = d->pipelines_unsaved;
    s.fails = false;
    fx_rhi__d3d12_save_library(d);
    printf("  unsaved after a write that failed: %u, writes kept after it: %d\n", unsaved, kept - before);
    FX_CHECK(unsaved == 1 && kept == before + 1 && d->pipelines_unsaved == 0);

    d->library = own;
    fx_rhi_destroy_shader(device, shader);
    close_wholly(device, NULL);
}

/* ---- A card that does not answer ---------------------------------------- */

/* Only the software device is given up here: the card is other programs' too. */
enum { BOUND_MS = 10 * 1000 }; /* what is to come back by itself, on a busy computer too */

/* A device removed lets its queues go on, and the software one draws in
 * threads of this very process: they get the time for what was behind the
 * gate before anything it uses is freed. No program meets this, as a software
 * device is never given up; a card's memory is the system's to keep. */
static void let_software_finish(void) { Sleep(4 * TELL_MS); }

static void let_what_was_given_up_finish(const char *sentence) {
    if (strstr(sentence, "given up")) let_software_finish();
}

/* As the driver does it when a card is taken out; false on a Windows that cannot. */
static bool take_away(d3d12_device *d) {
    ID3D12Device5 *device5;
    if (FAILED(ID3D12Device_QueryInterface(d->device, &fx_rhi_iid_d3d12_device5, (void **)&device5))) return false;
    ID3D12Device5_RemoveDevice(device5);
    ID3D12Device5_Release(device5);
    let_software_finish();
    return true;
}

static fx_rhi_device *open_told(bool software, told *t) {
    t->then = let_what_was_given_up_finish;
    fx_rhi_device_desc desc = {.backend = FX_RHI_D3D12, .software = software, .teller = &(fx_rhi_teller){t, tell}};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device)) return NULL;
    inside(device)->patience.step_ms = STEP_MS, inside(device)->patience.tell_ms = TELL_MS;
    return device;
}

/* A queue behind a fence nothing has signalled yet. */
static ID3D12Fence *hold(d3d12_device *d, uint32_t queue) {
    ID3D12Fence *gate;
    FX_REQUIRE(SUCCEEDED(ID3D12Device_CreateFence(d->device, 0, D3D12_FENCE_FLAG_NONE, &fx_rhi_iid_d3d12_fence, (void **)&gate)));
    FX_REQUIRE(SUCCEEDED(ID3D12CommandQueue_Wait(queue == D3D12_COMPUTE ? d->compute.queue : d->queue, gate, 1)));
    return gate;
}

/* A dispatch behind whatever its queue waits for. */
static fx_rhi_fence fill_on(fx_rhi_device *device, fx_rhi_queue queue, const filling *f) {
    fx_rhi_fence done = {0};
    fx_rhi_begin(device);
    record_fill(device, f);
    FX_CHECK(said(device, fx_rhi_submit_to(device, queue, (fx_rhi_fence){0}, &done), "submit_to") == FX_RHI_OK);
    return done;
}

/* A wait on a thread of its own, as one that never came back would hold up the tests. */
typedef struct errand {
    fx_rhi_device *device;
    int wait;
    fx_rhi_fence fence;
    fx_rhi_buffer buffer;
    fx_rhi_result result;
} errand;

static DWORD WINAPI run_errand(void *argument) {
    errand *e = argument;
    uint32_t word;
    switch (e->wait) {
    case FOR_THE_FENCE:
    case FOR_THE_COMPUTE_FENCE: e->result = fx_rhi_wait_fence(e->device, e->fence); break;
    case FOR_A_BUFFER: e->result = fx_rhi_read_buffer(e->device, e->buffer, 0, &word, sizeof word); break;
    case FOR_A_SLOT:
        for (int i = 0; i < D3D12_SLOTS + 1 && !e->result; i++) {
            fx_rhi_begin(e->device);
            e->result = fx_rhi_submit(e->device);
            if (!e->result) e->result = fx_rhi_flush(e->device);
        }
        break;
    case FOR_THE_SCREEN: e->result = show_frames(e->device); break;
    case TO_CLOSE: fx_rhi_device_close(e->device); break;
    }
    return 0;
}

/* Whether it came back by itself. A gate left shut is opened for one that did not. */
static bool comes_back(errand *e, ID3D12Fence *gate) {
    HANDLE thread = CreateThread(NULL, 0, run_errand, e, 0, NULL);
    FX_REQUIRE(thread != NULL);
    bool back = WaitForSingleObject(thread, BOUND_MS) == WAIT_OBJECT_0;
    if (!back) ID3D12Fence_Signal(gate, 1), WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return back;
}

static void a_card_that_never_answers_is_told_of_and_given_up(int wait) {
    told heard = {0};
    fx_rhi_device *device = open_told(true, &heard);
    if (!device) return;
    d3d12_device *d = inside(device);
    d->patience.give_up_ms = GIVE_UP_MS;
    fx_rhi_queue queue = wait == FOR_THE_COMPUTE_FENCE ? FX_RHI_QUEUE_COMPUTE : FX_RHI_QUEUE_GRAPHICS;
    if (queue == FX_RHI_QUEUE_COMPUTE && !d->compute.queue) return fx_rhi_device_close(device);
    filling f = make_filling(device);
    ID3D12Fence *gate = hold(d, queue);
    /* The screen without more work than its frames': DXGI holds the fourth one first, for a second, and then lets it by. */
    errand e = {device, wait, wait == FOR_THE_SCREEN ? (fx_rhi_fence){0} : fill_on(device, queue, &f), f.values, FX_RHI_OK};
    bool back = comes_back(&e, gate);
    printf("  waiting for %s: %s with %d, told %d times, last: %s\n", waits[wait], back ? "came back" : "NEVER CAME BACK", (int)e.result, heard.count, heard.last);
    FX_CHECK(back && heard.count == 2 && strstr(heard.last, "given up"));
    if (wait != TO_CLOSE) {
        FX_CHECK(e.result == FX_RHI_DEVICE_LOST);
        FX_CHECK(wait == FOR_THE_SCREEN || fx_rhi_wait_fence(device, e.fence) == FX_RHI_DEVICE_LOST);
        FX_CHECK(strstr(fx_rhi_device_diagnostics(device), "given up"));
        errand closing = {.device = device, .wait = TO_CLOSE};
        FX_CHECK(comes_back(&closing, gate));
    }
    ID3D12Fence_Release(gate);
}

/* The gate opens once the wait behind it was told of, or late if it never is. */
typedef struct late { const told *heard; ID3D12Fence *gate; } late;
static DWORD WINAPI open_late(void *context) {
    const late *l = context;
    for (int waited = 0; waited < BOUND_MS && !l->heard->count; waited += STEP_MS) Sleep(STEP_MS);
    ID3D12Fence_Signal(l->gate, 1);
    return 0;
}

static void wait_behind(fx_rhi_device *device, const told *heard, ID3D12Fence *gate, fx_rhi_fence done) {
    HANDLE thread = CreateThread(NULL, 0, open_late, &(late){heard, gate}, 0, NULL);
    FX_REQUIRE(thread != NULL);
    FX_CHECK(fx_rhi_wait_fence(device, done) == FX_RHI_OK);
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
}

static void a_card_only_slow_is_waited_for(bool software) {
    told heard = {0};
    fx_rhi_device *device = open_told(software, &heard);
    if (!device) return;
    d3d12_device *d = inside(device);
    FX_CHECK(software ? !d->patience.give_up_ms : d->patience.give_up_ms > d->patience.tell_ms);
    filling f = make_filling(device);
    ID3D12Fence *gate = hold(d, D3D12_GRAPHICS);
    fx_rhi_fence done = fill_on(device, FX_RHI_QUEUE_GRAPHICS, &f);
    wait_behind(device, &heard, gate, done);
    printf("  a slow one: told %d times: %s\n", heard.count, heard.last);
    FX_CHECK(heard.count == 1 && !strstr(heard.last, "given up"));
    FX_CHECK(!fx_rhi_device_diagnostics(device)[0] && word_of(device, f.counter, 0) == GROUP);
    close_wholly(device, gate);
}

/* A LUID names a software device without saying that it is one. */
static void a_software_device_is_never_given_up(void) {
    fx_rhi_dxgi dxgi;
    FX_REQUIRE(!fx_rhi_dxgi_open(&dxgi, false));
    void *adapter;
    for (uint32_t i = 0; FX_D3D_SUCCEEDED(fx_d3d_dxgi_adapter(dxgi.factory, i, &adapter)); i++) {
        fx_d3d_adapter_info info;
        fx_rhi_device *device;
        bool software = FX_D3D_SUCCEEDED(fx_d3d_dxgi_describe(adapter, &info)) && info.software;
        fx_d3d_release(adapter);
        if (!software || fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_D3D12, .adapter_luid = (uint64_t)info.luid}, &device)) continue;
        printf("  %s, by its LUID: given up after %u ms (0: never)\n", fx_rhi_device_info(device).renderer, inside(device)->patience.give_up_ms);
        FX_CHECK(!inside(device)->patience.give_up_ms);
        close_wholly(device, NULL);
    }
    fx_rhi_dxgi_close(&dxgi);
}

/* A fence of a device that is gone reads as passed: whoever waited for it is
 * told that the device is lost, not that its work is done, and whoever asked
 * for something else first has not hidden it. */
static void a_device_that_is_gone_is_told_as_lost(bool asked_first) {
    fx_rhi_device *device = open_device(true);
    if (!device) return;
    d3d12_device *d = inside(device);
    filling f = make_filling(device);
    ID3D12Fence *gate = hold(d, D3D12_GRAPHICS);
    fx_rhi_fence done = fill_on(device, FX_RHI_QUEUE_GRAPHICS, &f);
    if (take_away(d)) {
        fx_rhi_timings times;
        bool timed = asked_first && fx_rhi_device_timings(device, &times);
        fx_rhi_result r = fx_rhi_wait_fence(device, done);
        printf("  a wait for a device that is gone%s: %d (%s)\n", asked_first ? ", its timings asked for first" : "", (int)r, fx_rhi_device_diagnostics(device));
        FX_CHECK(!timed && r == FX_RHI_DEVICE_LOST);
        fx_rhi_begin(device);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_DEVICE_LOST);
    }
    ID3D12Fence_Signal(gate, 1);
    close_wholly(device, gate);
}

/* Taken away while it has nothing to do, which no wait tells: whichever call
 * is the first after it says so, and so do those that only take memory. */
static void what_a_lost_device_is_asked_for_fails_for_that(void) {
    enum { FLUSH, SUBMIT, SUBMIT_BESIDE, MAKE_A_BUFFER, MAKE_A_TEXTURE, MAKE_A_PIPELINE, WRITE_A_TEXTURE, READ_A_BUFFER, READ_LATER, CALLS };
    static const char *const calls[] = {"flush", "submit", "submit to the compute queue", "create a buffer", "create a texture", "create a pipeline",
                                        "write a texture", "read a buffer", "read a buffer later"};
    static const uint32_t white = 0xFFFFFFFF;
    printf("  after a device is gone,");
    for (int call = 0; call < CALLS; call++) {
        fx_rhi_device *device = open_device(true);
        if (!device) return;
        filling f = make_filling(device);
        fx_rhi_texture texture, made;
        fx_rhi_texture_desc td = {.width = 1, .height = 1, .format = FX_RHI_RGBA8_UNORM, .data = &white, .data_size = sizeof white};
        fx_rhi_shader shader;
        FX_REQUIRE(!fx_rhi_create_texture(device, &td, &texture));
        FX_REQUIRE(!fx_rhi_create_shader(device, &(fx_rhi_shader_desc){.hlsl = {.compute = fill_hlsl}}, &shader));
        FX_CHECK(!fx_rhi_flush(device) && word_of(device, f.counter, 0) == 0);
        fx_rhi_result r = FX_RHI_DEVICE_LOST;
        if (take_away(inside(device))) {
            uint32_t word;
            fx_rhi_begin(device);
            switch (call) {
            case FLUSH: r = fx_rhi_flush(device); break;
            case SUBMIT: r = fx_rhi_submit(device); break;
            case SUBMIT_BESIDE: r = fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, &(fx_rhi_fence){0}); break;
            case MAKE_A_BUFFER: r = fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_STORAGE_BUFFER, .size = 4}, &(fx_rhi_buffer){0}); break;
            case MAKE_A_TEXTURE: r = fx_rhi_create_texture(device, &td, &made); break;
            case MAKE_A_PIPELINE: r = fx_rhi_create_compute_pipeline(device, &(fx_rhi_compute_pipeline_desc){.shader = shader}, &(fx_rhi_pipeline){0}); break;
            case WRITE_A_TEXTURE: r = fx_rhi_write_texture(device, texture, NULL, &white, sizeof white, 0, 0); break;
            case READ_A_BUFFER: r = fx_rhi_read_buffer(device, f.values, 0, &word, sizeof word); break;
            case READ_LATER: r = fx_rhi_read_buffer_later(device, f.values, 0, sizeof word, &(fx_rhi_readback){0}); break;
            }
        }
        printf("%s %s: %d", call ? "," : "", calls[call], (int)r);
        FX_CHECK(r == FX_RHI_DEVICE_LOST);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_DEVICE_LOST);
        close_wholly(device, NULL);
    }
    printf("\n");
}

/* Direct3D has one device a card in a process: while somebody has one that is
 * gone, whoever opens the card gets that very one, and is told so. */
static void a_card_that_is_gone_is_not_opened_again(void) {
    fx_rhi_device *device = open_device(true);
    if (!device) return;
    if (take_away(inside(device))) {
        fx_rhi_device *again = NULL;
        fx_rhi_result r = fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_D3D12, .software = true}, &again);
        printf("  a card that is gone, opened again: %d\n", (int)r);
        FX_CHECK(r == FX_RHI_DEVICE_LOST && !again);
    }
    close_wholly(device, NULL);
}

/* What a thread takes away, and how long after another begins to open it. */
typedef struct { d3d12_device *d; LONG delay_us; HANDLE begun; bool gone; } taking;

static DWORD WINAPI take_later(void *context) {
    taking *t = context;
    LARGE_INTEGER hz, now, till;
    WaitForSingleObject(t->begun, INFINITE);
    QueryPerformanceFrequency(&hz);
    QueryPerformanceCounter(&till);
    till.QuadPart += hz.QuadPart * t->delay_us / 1000000;
    do QueryPerformanceCounter(&now);
    while (now.QuadPart < till.QuadPart);
    ID3D12Device5 *device5;
    if (FAILED(ID3D12Device_QueryInterface(t->d->device, &fx_rhi_iid_d3d12_device5, (void **)&device5))) return 0;
    ID3D12Device5_RemoveDevice(device5);
    ID3D12Device5_Release(device5);
    return t->gone = true, 0;
}

/* A card may stop at any moment, one in which another device of it is opened
 * too: that one is lost from its first day, or it is none. */
static void a_card_that_goes_while_it_is_opened_is_told_of(bool software) {
    enum { TIMES = 48, STEP_US = 400 };
    int opened = 0, none = 0;
    for (int time = 0; time < TIMES; time++) {
        fx_rhi_device *device = open_device(software), *again = NULL;
        if (!device) return;
        taking t = {inside(device), time * STEP_US, CreateEventA(NULL, FALSE, FALSE, NULL), false};
        HANDLE thread = CreateThread(NULL, 0, take_later, &t, 0, NULL);
        FX_REQUIRE(t.begun && thread);
        SetEvent(t.begun);
        fx_rhi_result r = fx_rhi_device_open(&(fx_rhi_device_desc){.backend = FX_RHI_D3D12, .software = software}, &again);
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread), CloseHandle(t.begun);
        if (software) let_software_finish();
        if (r == FX_RHI_OK) {
            opened++;
            fx_rhi_begin(again);
            if (t.gone) FX_CHECK(fx_rhi_submit(again) == FX_RHI_DEVICE_LOST);
            fx_rhi_device_close(again);
        } else none++;
        close_wholly(device, NULL);
    }
    printf("  a card that goes while it is opened: %d times opened and lost, %d times none\n", opened, none);
}

/* ---- What the card was at ----------------------------------------------- */

static fx_rhi_fence submit_named(fx_rhi_device *device, fx_rhi_queue queue, const filling *f, const char *const *names, int count) {
    fx_rhi_fence done = {0};
    fx_rhi_begin(device);
    for (int i = 0; i < count; i++) {
        fx_rhi_cmd_name(device, names[i]);
        record_fill(device, f);
    }
    FX_CHECK(said(device, fx_rhi_submit_to(device, queue, (fx_rhi_fence){0}, &done), "submit_to") == FX_RHI_OK);
    return done;
}

/* Nothing of the second list had begun: the gate is before it. */
static void a_card_that_stands_still_is_told_of_by_the_names(bool software, fx_rhi_queue queue) {
    told heard = {0};
    fx_rhi_device *device = open_told(software, &heard);
    if (!device) return;
    if (queue == FX_RHI_QUEUE_COMPUTE && !inside(device)->compute.queue) return fx_rhi_device_close(device);
    filling f = make_filling(device);
    fx_rhi_fence first = submit_named(device, queue, &f, (const char *const[]){"the sky"}, 1);
    FX_CHECK(fx_rhi_wait_fence(device, first) == FX_RHI_OK);
    ID3D12Fence *gate = hold(inside(device), queue);
    fx_rhi_fence second = submit_named(device, queue, &f, (const char *const[]){"the sun's shadows", "the picture"}, 2);
    wait_behind(device, &heard, gate, second);
    printf("  %s\n", heard.last);
    FX_CHECK(strstr(heard.last, "past \"the sky\"") && strstr(heard.last, "not begun \"the sun's shadows\"") && !strstr(heard.last, "the picture"));
    FX_CHECK(!strstr(heard.last, "compute queue") == (queue == FX_RHI_QUEUE_GRAPHICS));
    FX_CHECK(!fx_rhi_device_diagnostics(device)[0] && word_of(device, f.counter, 0) == 3 * GROUP);
    close_wholly(device, gate);
}

/* The numbers of a device that is gone are there still, and say the names of
 * what it was at. No card is brought to stop in the middle of a part here:
 * its last numbers are written for it, where it wrote its own before. */
static void a_device_that_is_gone_leaves_what_it_was_at(bool own_memory) {
    fx_rhi_device *device = open_device(true);
    if (!device) return;
    d3d12_device *d = inside(device);
    d3d12_marks *m = &d->marks;
    FX_CHECK(m->lists[D3D12_GRAPHICS] && m->lists[D3D12_COMPUTE] && m->memory); /* the software device can, so none is passed over */
    if (!own_memory) {
        fx_rhi__d3d12_close_marks(d);
        fx_rhi__d3d12_open_marks(d, false);
        FX_CHECK(m->lists[D3D12_GRAPHICS] && !m->memory);
    }
    filling f = make_filling(device);
    enum { PARTS = 3 };
    fx_rhi_fence done = submit_named(device, FX_RHI_QUEUE_GRAPHICS, &f, (const char *const[]){"the sky", "the sun's shadows", "the picture"}, PARTS);
    FX_CHECK(fx_rhi_wait_fence(device, done) == FX_RHI_OK);
    volatile d3d12_seen *seen = &m->seen[D3D12_GRAPHICS];
    printf("  %u begun and %u ended of %u\n", seen->begun, seen->ended, m->given[D3D12_GRAPHICS]);
    FX_CHECK(seen->begun == PARTS && seen->ended == PARTS && m->given[D3D12_GRAPHICS] == PARTS);
    if (take_away(d)) {
        FX_CHECK(seen->begun == PARTS && seen->ended == PARTS);
        seen->ended = 1;
        printf("  %s\n", fx_rhi_device_diagnostics(device));
        FX_CHECK(strstr(fx_rhi_device_diagnostics(device), "it was at \"the sun's shadows\", \"the picture\""));
    }
    close_wholly(device, NULL);
}

/* Without a name a submit says its number, and its passes theirs. */
static void what_has_no_name_is_numbered(void) {
    fx_rhi_device *device = open_device(true);
    if (!device) return;
    d3d12_device *d = inside(device);
    d3d12_marks *m = &d->marks;
    fx_rhi_texture picture;
    enum { SIDE = 4 };
    FX_REQUIRE(!fx_rhi_create_texture(device, &(fx_rhi_texture_desc){.format = FX_RHI_RGBA8_UNORM, .width = SIDE, .height = SIDE, .usage = FX_RHI_USAGE_RENDER_TARGET}, &picture));
    fx_rhi_pass_desc pass = {.color_count = 1};
    pass.colors[0] = fx_rhi_color_to_texture(picture);
    filling f = make_filling(device);
    fx_rhi_begin(device);
    record_fill(device, &f);
    FX_CHECK(!fx_rhi_submit(device));
    for (int i = 0; i < 2; i++) fx_rhi_cmd_begin_pass(device, &pass), fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_name(device, "named");
    fx_rhi_cmd_begin_pass(device, &pass), fx_rhi_cmd_end_pass(device);
    FX_CHECK(!fx_rhi_submit(device));
    enum { PARTS = 4 }; /* a submit, two passes, and a name with a pass in it */
    FX_CHECK(m->last[D3D12_GRAPHICS] == PARTS && !m->given[D3D12_GRAPHICS]);
    FX_CHECK(!fx_rhi_flush(device) && m->given[D3D12_GRAPHICS] == PARTS);
    fx_rhi__d3d12_wait_idle(d);
    m->seen[D3D12_GRAPHICS].ended = 0;
    char text[256] = "";
    fx_rhi__d3d12_tell_parts(d, &(fx_rhi_log){text, 0, sizeof text});
    printf("  %s\n", text);
    FX_CHECK(!strcmp(text, "; it was at submit 1, pass 1 of submit 2, pass 2 of submit 2, \"named\""));
    m->seen[D3D12_GRAPHICS].ended = PARTS;
    close_wholly(device, NULL);
}

/* ---- A submit that fails ------------------------------------------------ */

/* The levels are what fails here: this backend alone is told that it cannot
 * make them. What was recorded before runs all the same. */
static void what_was_recorded_before_a_failure_holds(bool software) {
    fx_rhi_device *device = open_device(software);
    if (!device) return;
    filling f = make_filling(device);
    fx_rhi_texture picture;
    fx_rhi_texture_desc desc = {.format = FX_RHI_RGBA8_UNORM, .width = 4, .height = 4, .mip_levels = 2, .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
    FX_REQUIRE(!fx_rhi_create_texture(device, &desc, &picture));
    inside(device)->caps.formats[desc.format].flags &= ~(uint32_t)FX_RHI_FORMAT_GENERATE_MIPS;
    const fx_rhi_buffer_entry *values = fx_rhi_buffer_of(device, f.values.bits);

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, f.values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, f.counter, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_generate_mips(device, picture);
    fx_rhi_cmd_barrier_buffer(device, f.values, FX_RHI_ACCESS_READ);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    printf("  after a failure the buffer is agreed to be in %d and is in %d\n", values->access, (int)buffer_inside(device, f.values)->access);
    FX_CHECK(values->access == FX_RHI_ACCESS_STORAGE && buffer_inside(device, f.values)->access == FX_RHI_ACCESS_STORAGE);

    fx_rhi_begin(device);
    record_bound(device, &f);
    FX_CHECK(said(device, fx_rhi_submit(device), "submit") == FX_RHI_OK);
    FX_CHECK(word_of(device, f.counter, 0) == GROUP);
    close_wholly(device, NULL);
}

static HRESULT STDMETHODCALLTYPE refuse_close(ID3D12GraphicsCommandList *list) { return (void)list, E_OUTOFMEMORY; }
static HRESULT STDMETHODCALLTYPE refuse_signal(ID3D12CommandQueue *queue, ID3D12Fence *fence, UINT64 value) { return (void)queue, (void)fence, (void)value, E_OUTOFMEMORY; }

/* A list that was not taken leaves the states kept for its buffers untrue,
 * and one that says nothing when it is done is never known to be. */
static void a_list_direct3d_refuses_is_a_lost_device(bool at_close, fx_rhi_queue queue) {
    fx_rhi_device *device = open_device(true);
    if (!device) return;
    d3d12_device *d = inside(device);
    filling f = make_filling(device);
    fx_rhi_fence first = fill_on(device, queue, &f), second = {0};
    FX_CHECK(fx_rhi_wait_fence(device, first) == FX_RHI_OK);

    ID3D12GraphicsCommandList *list = d->graphics_list;
    ID3D12CommandQueue *lane = queue == FX_RHI_QUEUE_COMPUTE ? d->compute.queue : d->queue;
    if (at_close) FX_CHECK(!fx_rhi__d3d12_begin_recording(d)); /* a list open has other calls than a closed one */
    ID3D12GraphicsCommandListVtbl *list_calls = list->lpVtbl;
    ID3D12CommandQueueVtbl *lane_calls = lane->lpVtbl;
    struct { ID3D12GraphicsCommandListVtbl calls; void *newer[64]; } list_copy; /* what the list calls of itself is there too */
    ID3D12CommandQueueVtbl lane_copy = *lane_calls;
    memcpy(&list_copy, list_calls, sizeof list_copy);
    list_copy.calls.Close = refuse_close;
    lane_copy.Signal = refuse_signal;
    if (at_close) list->lpVtbl = &list_copy.calls;
    else lane->lpVtbl = &lane_copy;
    fx_rhi_begin(device);
    record_fill(device, &f);
    fx_rhi_result refused = fx_rhi_submit_to(device, queue, (fx_rhi_fence){0}, &second);
    list->lpVtbl = list_calls, lane->lpVtbl = lane_calls;

    uint64_t executed = d->fence_value;
    fx_rhi_begin(device);
    record_fill(device, &f);
    fx_rhi_result later = fx_rhi_submit_to(device, queue, (fx_rhi_fence){0}, &second);
    fx_rhi_begin(device);
    fx_rhi_result beside = fx_rhi_submit(device), flushed = fx_rhi_flush(device);
    printf("  its %s refused: %d, and later %d, on the graphics queue %d and %d, %llu lists more (%s)\n", at_close ? "end" : "signal", (int)refused, (int)later,
           (int)beside, (int)flushed, (unsigned long long)(d->fence_value - executed), fx_rhi_device_diagnostics(device));
    FX_CHECK(refused == FX_RHI_DEVICE_LOST && later == FX_RHI_DEVICE_LOST && fx_rhi_device_diagnostics(device)[0]);
    FX_CHECK(beside == FX_RHI_DEVICE_LOST && flushed == FX_RHI_DEVICE_LOST && d->fence_value == executed);
    close_wholly(device, NULL);
}

/* A frame refused as it is shown loses the device, but the card is there and
 * may be at the frame before: that is waited for before the swap chain's
 * buffers go, whatever is asked of the device first. */
static void a_frame_refused_as_it_is_shown_waits_for_the_one_before(void) {
    enum { SIDE = 64 };
    told heard = {0};
    fx_rhi_device *device = open_told(true, &heard);
    if (!device) return;
    d3d12_device *d = inside(device);
    HWND window = CreateWindowExA(0, "STATIC", "fluxion-rhi", WS_POPUP, 0, 0, SIDE, SIDE, NULL, NULL, NULL, NULL);
    fx_rhi_surface surface;
    FX_REQUIRE(!fx_rhi_create_surface(device, &(fx_rhi_surface_desc){.native_window = (uintptr_t)window, .width = SIDE, .height = SIDE}, &surface));
    fx_rhi_pass_desc pass = {.color_count = 1};
    pass.colors[0] = fx_rhi_color_to_surface(surface);
    ID3D12Fence *gate = hold(d, D3D12_GRAPHICS);
    for (int frame = 0; frame < 2; frame++) {
        if (frame) FX_CHECK(!fx_rhi_flush(device));
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass), fx_rhi_cmd_end_pass(device);
        FX_CHECK(!fx_rhi_submit(device));
    }
    ID3D12GraphicsCommandListVtbl *calls = d->graphics_list->lpVtbl;
    struct { ID3D12GraphicsCommandListVtbl calls; void *newer[64]; } copy;
    memcpy(&copy, calls, sizeof copy);
    copy.calls.Close = refuse_close;
    d->graphics_list->lpVtbl = &copy.calls;
    fx_rhi_result shown = fx_rhi_present(device, surface);
    d->graphics_list->lpVtbl = calls;
    bool gone = d->gone;
    HANDLE thread = CreateThread(NULL, 0, open_late, &(late){&heard, gate}, 0, NULL);
    FX_REQUIRE(thread != NULL);
    fx_rhi_destroy_surface(device, surface);
    uint64_t opened = ID3D12Fence_GetCompletedValue(gate);
    printf("  its end refused as it is shown: %d, the device is %s, and the surface went %s\n", (int)shown, gone ? "gone" : "there", opened ? "after its frame" : "BEFORE ITS FRAME");
    FX_CHECK(shown == FX_RHI_DEVICE_LOST && !gone && opened);
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    let_software_finish();
    close_wholly(device, gate);
    DestroyWindow(window);
}

/* ---- Each device -------------------------------------------------------- */

static void on(bool software) {
    fx_rhi_device *device = open_device(software);
    if (!device) {
        printf("d3d12: no %s here, passed over\n", software ? "software device" : "card");
        return;
    }
    printf("d3d12: %s\n", fx_rhi_device_info(device).renderer);
    a_list_started_anew_remembers_what_earlier_submits_touched(device);
    a_tables_places_are_waited_for(device);
    close_wholly(device, NULL);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0); /* in order with the failures on stderr */
    on(true);
    on(false);
    printf("the pipeline library\n");
    the_pipeline_library_is_used_as_direct3d_asks(true);
    printf("a card that does not answer\n");
    a_software_device_is_never_given_up();
    a_device_that_is_gone_is_told_as_lost(false);
    a_device_that_is_gone_is_told_as_lost(true);
    what_a_lost_device_is_asked_for_fails_for_that();
    a_card_that_is_gone_is_not_opened_again();
    a_card_that_goes_while_it_is_opened_is_told_of(true);
    a_card_that_goes_while_it_is_opened_is_told_of(false);
    a_card_only_slow_is_waited_for(true);
    a_card_only_slow_is_waited_for(false);
    for (int wait = 0; wait < WAITS; wait++) a_card_that_never_answers_is_told_of_and_given_up(wait);
    printf("what the card was at\n");
    for (int software = 1; software >= 0; software--)
        for (fx_rhi_queue queue = FX_RHI_QUEUE_GRAPHICS; queue <= FX_RHI_QUEUE_COMPUTE; queue++) a_card_that_stands_still_is_told_of_by_the_names(software, queue);
    a_device_that_is_gone_leaves_what_it_was_at(true);
    a_device_that_is_gone_leaves_what_it_was_at(false);
    what_has_no_name_is_numbered();
    printf("a submit that fails\n");
    what_was_recorded_before_a_failure_holds(true);
    what_was_recorded_before_a_failure_holds(false);
    a_list_direct3d_refuses_is_a_lost_device(true, FX_RHI_QUEUE_GRAPHICS);
    a_list_direct3d_refuses_is_a_lost_device(false, FX_RHI_QUEUE_GRAPHICS);
    a_list_direct3d_refuses_is_a_lost_device(false, FX_RHI_QUEUE_COMPUTE);
    a_frame_refused_as_it_is_shown_waits_for_the_one_before();
    return fx_test_result("fluxion_rhi Direct3D 12 from the inside");
}
