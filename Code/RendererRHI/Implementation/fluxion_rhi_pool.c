/* SPDX-License-Identifier: BSL-1.0 */
/* The handle pools, and the log a refusal or a compiler writes into. */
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

/* ---- The log ------------------------------------------------------------ */

void fx_rhi_log_write(fx_rhi_log *log, const char *text, size_t length) {
    if (!log->capacity) return;
    size_t room = log->capacity - 1 - log->length;
    if (length > room) length = room;
    memcpy(log->text + log->length, text, length);
    log->length += length;
    log->text[log->length] = 0;
}

static void write_unsigned(fx_rhi_log *log, unsigned long long value, unsigned base) {
    char digits[24];
    size_t at = sizeof digits;
    do {
        digits[--at] = "0123456789abcdef"[value % base];
        value /= base;
    } while (value);
    fx_rhi_log_write(log, digits + at, sizeof digits - at);
}

/* The few conversions the core and its backends use - %s %d %u %x %zu %llu
 * %lld and %% - with no C library behind them, which a browser build lacks. */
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
        int longs = 0, size = 0;
        while (*p == 'l') longs++, p++;
        if (*p == 'z') size = 1, p++;
        switch (*p) {
        case 's': {
            const char *s = va_arg(args, const char *);
            s = s ? s : "(null)";
            fx_rhi_log_write(log, s, strlen(s));
            break;
        }
        case 'd': {
            long long v = longs >= 2 ? va_arg(args, long long) : longs ? va_arg(args, long) : va_arg(args, int);
            if (v < 0) fx_rhi_log_write(log, "-", 1);
            write_unsigned(log, v < 0 ? 0ull - (unsigned long long)v : (unsigned long long)v, 10);
            break;
        }
        case 'u':
        case 'x': {
            unsigned long long v = size ? va_arg(args, size_t)
                                 : longs >= 2 ? va_arg(args, unsigned long long)
                                 : longs ? va_arg(args, unsigned long) : va_arg(args, unsigned);
            write_unsigned(log, v, *p == 'x' ? 16 : 10);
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
