/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The handle pools, the free places of something of a fixed size, and the
 * log a refusal or a compiler writes into. */
#include <stdarg.h>

#include "fluxion_rhi_internal.h"

void fx_rhi__pool_init(fx_rhi__pool *pool, uint32_t item_size) {
    memset(pool, 0, sizeof *pool);
    pool->item_size = item_size;
}

void fx_rhi__pool_free(fx_rhi__pool *pool) {
    free(pool->items);
    free(pool->generations);
    free(pool->free);
    fx_rhi__pool_init(pool, pool->item_size);
}

static bool grow(fx_rhi__pool *pool) {
    uint32_t capacity = pool->capacity ? pool->capacity * 2 : 16;
    uint8_t *items = realloc(pool->items, (size_t)capacity * pool->item_size);
    if (!items) return false;
    pool->items = items;
    uint32_t *generations = realloc(pool->generations, capacity * sizeof *generations);
    if (!generations) return false;
    pool->generations = generations;
    uint32_t *slots = realloc(pool->free, capacity * sizeof *slots);
    if (!slots) return false;
    pool->free = slots;
    pool->capacity = capacity;
    return true;
}

uint64_t fx_rhi__pool_add(fx_rhi__pool *pool, const void *item) {
    uint32_t index;
    if (pool->free_count) {
        index = pool->free[--pool->free_count];
    } else {
        if (pool->count == pool->capacity && !grow(pool)) return 0;
        index = pool->count++;
        pool->generations[index] = 0;
    }
    uint32_t generation = ++pool->generations[index];
    memcpy(pool->items + (size_t)index * pool->item_size, item, pool->item_size);
    return (uint64_t)generation << 32 | index;
}

void *fx_rhi__pool_remove(fx_rhi__pool *pool, uint64_t handle) {
    void *item = fx_rhi__pool_get(pool, handle);
    if (!item) return NULL;
    uint32_t index = (uint32_t)handle;
    pool->generations[index]++;
    pool->free[pool->free_count++] = index;
    return item;
}

void *fx_rhi__pool_next(const fx_rhi__pool *pool, uint32_t *cursor) {
    for (uint32_t i = *cursor; i < pool->count; i++) {
        if (pool->generations[i] & 1) {
            *cursor = i + 1;
            return pool->items + (size_t)i * pool->item_size;
        }
    }
    *cursor = pool->count;
    return NULL;
}

bool fx_rhi__make_slots(fx_rhi__slots *slots, uint32_t first, uint32_t limit) {
    slots->next = first, slots->limit = limit;
    return (slots->free = malloc(limit * sizeof *slots->free)) != NULL;
}

bool fx_rhi__take(fx_rhi__slots *slots, uint32_t *index) {
    if (slots->free_count) return *index = slots->free[--slots->free_count], true;
    if (slots->next >= slots->limit) return false;
    *index = slots->next++;
    return true;
}

void fx_rhi__give(fx_rhi__slots *slots, uint32_t index) { slots->free[slots->free_count++] = index; }

/* ---- The log ------------------------------------------------------------ */

void fx_rhi_log_write(fx_rhi_log *log, const char *text, size_t length) {
    if (!log->capacity) return;
    size_t room = log->capacity - 1 - log->length;
    if (length > room) length = room;
    memcpy(log->text + log->length, text, length);
    log->length += length;
    log->text[log->length] = 0;
}

/* Enough of a character to make up written's length to width. */
static void pad(fx_rhi_log *log, char with, unsigned width, size_t written) {
    for (; written < width; written++) fx_rhi_log_write(log, &with, 1);
}

/* A number as printf writes it: at least width characters, made up with
 * zeros after the sign or with spaces before it. */
static void write_number(fx_rhi_log *log, bool negative, unsigned long long value, unsigned base, unsigned width, bool zeros) {
    char digits[24];
    size_t at = sizeof digits;
    do {
        digits[--at] = "0123456789abcdef"[value % base];
        value /= base;
    } while (value);
    size_t length = sizeof digits - at + negative;
    if (!zeros) pad(log, ' ', width, length);
    if (negative) fx_rhi_log_write(log, "-", 1);
    if (zeros) pad(log, '0', width, length);
    fx_rhi_log_write(log, digits + at, sizeof digits - at);
}

/* The few conversions the core and its backends use - %s %d %u %x %zu %llu
 * %lld and %%, each with a width and the 0 flag, as in an HRESULT's %08lx -
 * with no C library behind them, which a browser build lacks. */
void fx_rhi_log_print(fx_rhi_log *log, const char *format, ...) {
    va_list args;
    va_start(args, format);
    for (const char *p = format; *p; p++) {
        if (*p != '%') {
            const char *run = p;
            while (p[1] && p[1] != '%') p++;
            fx_rhi_log_write(log, run, (size_t)(p - run) + 1);
            continue;
        }
        p++;
        bool zeros = *p == '0';
        if (zeros) p++;
        unsigned width = 0;
        while (*p >= '0' && *p <= '9') width = width * 10 + (unsigned)(*p++ - '0');
        int longs = 0, size = 0;
        while (*p == 'l') longs++, p++;
        if (*p == 'z') size = 1, p++;
        switch (*p) {
        case 's': {
            const char *s = va_arg(args, const char *);
            s = s ? s : "(null)";
            size_t length = strlen(s);
            pad(log, ' ', width, length);
            fx_rhi_log_write(log, s, length);
            break;
        }
        case 'd': {
            long long v = longs >= 2 ? va_arg(args, long long) : longs ? va_arg(args, long) : va_arg(args, int);
            write_number(log, v < 0, v < 0 ? 0ull - (unsigned long long)v : (unsigned long long)v, 10, width, zeros);
            break;
        }
        case 'u':
        case 'x': {
            unsigned long long v = size ? va_arg(args, size_t)
                                 : longs >= 2 ? va_arg(args, unsigned long long)
                                 : longs ? va_arg(args, unsigned long) : va_arg(args, unsigned);
            write_number(log, false, v, *p == 'x' ? 16 : 10, width, zeros);
            break;
        }
        case '%': fx_rhi_log_write(log, "%", 1); break;
        default:
            if (!*p) p--;
            break;
        }
    }
    va_end(args);
}

fx_rhi_result fx_rhi__refuse(fx_rhi_device *device, fx_rhi_result result, size_t at, const char *message) {
    fx_rhi__clear_log(device);
    if (at != SIZE_MAX) fx_rhi_log_print(&device->log, "command %zu: ", at);
    fx_rhi_log_write(&device->log, message, strlen(message));
    return result;
}
