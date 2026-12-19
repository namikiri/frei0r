/* datam0sh.c
 * Copyright (C) 2026 Marko Deinterlace
 * Motion-compensated datamosh effect
 *
 * This file is a Frei0r plugin.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA.
 */

#include <stdlib.h>
#include <assert.h>
#include <string.h>

#include "frei0r.h"

#define DATAM0SH_FREQUENCY_MAX 1000
#define DATAM0SH_BLOCK_MAX 10

typedef struct motion { int x, y; } motion_t;

typedef struct datam0sh_instance
{
    unsigned int width;
    unsigned int height;
    size_t size;
    unsigned int frequency;
    unsigned int block_size;
    double threshold;
    double intensity; // user range 0..3
    motion_t *motion;
    unsigned int motion_block;
    unsigned int motion_cols;
    unsigned int motion_rows;
    double last_time;
    unsigned int age;
    int initialized;
    uint32_t *reference;
    uint32_t *previous;
    uint32_t *history;
    uint32_t *next;
} datam0sh_instance_t;

int f0r_init(void)
{
    return 1;
}

void f0r_deinit(void)
{ /* no initialization required */ }

void f0r_get_plugin_info(f0r_plugin_info_t* info)
{
    info->name = "datam0sh";
    info->author = "Marko Deinterlace";
    info->plugin_type = F0R_PLUGIN_TYPE_FILTER;
    info->color_model = F0R_COLOR_MODEL_RGBA8888;
    info->frei0r_version = FREI0R_MAJOR_VERSION;
    info->major_version = 0;
    info->minor_version = 5;
    info->num_params = 4;
    info->explanation = "Datamosh with block motion compensation and accumulated smearing";
}

void f0r_get_param_info(f0r_param_info_t* info, int param_index)
{
    info->type = F0R_PARAM_DOUBLE;
    switch (param_index) {
        case 0:
            info->name = "Frequency";
            info->explanation = "Reference refresh interval: 0 to 1000 frames; 0 keeps the first frame";
            break;
        case 1:
            info->name = "Block size";
            info->explanation = "Motion and comparison block side: 1 to 10 pixels";
            break;
        case 2:
            info->name = "Threshold";
            info->explanation = "Mean RGB difference from reference, 0 to 1; larger differences use the current block";
            break;
        case 3:
            info->name = "Intensity";
            info->explanation = "0 to 3: original motion to amplified, persistent motion with suppressed prediction residuals";
            break;
    }
}

f0r_instance_t f0r_construct(unsigned int width, unsigned int height)
{
    if (width == 0 || height == 0 || (size_t)width > SIZE_MAX / height)
        return NULL;
    size_t size = (size_t)width * height;
    if (size > SIZE_MAX / sizeof(uint32_t)) return NULL;

    datam0sh_instance_t* inst = calloc(1, sizeof(*inst));
    if (inst == NULL) return NULL;
    inst->width = width;
    inst->height = height;
    inst->size = size;
    inst->block_size = 8;
    inst->threshold = 0.25;
    return (f0r_instance_t)inst;
}

void f0r_destruct(f0r_instance_t instance)
{
    datam0sh_instance_t* inst = instance;
    if (!inst) return;
    free(inst->reference);
    free(inst->previous);
    free(inst->history);
    free(inst->next);
    free(inst->motion);
    free(inst);
}

void f0r_set_param_value(f0r_instance_t instance,
                         f0r_param_t param, int param_index)
{
    assert(instance);
    datam0sh_instance_t* inst = instance;
    double value = *(double*)param;
    if (!(value >= 0.0)) value = 0.0; // includes NaN
    if (value > 1.0) value = 1.0;
    switch (param_index) {
        case 0:
            inst->frequency = (unsigned int)(value * DATAM0SH_FREQUENCY_MAX + 0.5);
            break;
        case 1:
            inst->block_size = 1 + (unsigned int)(value * (DATAM0SH_BLOCK_MAX - 1) + 0.5);
            break;
        case 2:
            inst->threshold = value;
            break;
        case 3:
            inst->intensity = value * 3.0;
            break;
    }
}

void f0r_get_param_value(f0r_instance_t instance,
                         f0r_param_t param, int param_index)
{
    assert(instance);
    datam0sh_instance_t* inst = instance;
    switch (param_index) {
        case 0: *(double*)param = (double)inst->frequency / DATAM0SH_FREQUENCY_MAX; break;
        case 1: *(double*)param = (double)(inst->block_size - 1) / (DATAM0SH_BLOCK_MAX - 1); break;
        case 2: *(double*)param = inst->threshold; break;
        case 3: *(double*)param = inst->intensity / 3.0; break;
    }
}

// RGB SAD, excluding alpha. Stop when a candidate cannot beat the current best.
// Blocks have at most 100 pixels, so sums fit comfortably in unsigned int.
static unsigned int block_sad(const uint8_t* current, const uint8_t* other,
                               unsigned int width, unsigned int x, unsigned int y,
                               unsigned int bx, unsigned int by,
                               unsigned int bw, unsigned int bh, unsigned int stride,
                               unsigned int limit)
{
    unsigned int sum = 0;
    for (unsigned int j = 0; j < bh; j += stride) {
        const uint8_t* a = current + ((size_t)(y + j) * width + x) * 4;
        const uint8_t* b = other + ((size_t)(by + j) * width + bx) * 4;
        for (unsigned int i = 0; i < bw; i += stride) {
            sum += abs((int)a[4*i] - b[4*i]);
            sum += abs((int)a[4*i+1] - b[4*i+1]);
            sum += abs((int)a[4*i+2] - b[4*i+2]);
        }
        if (sum >= limit) break;
    }
    return sum;
}

static void motion_vector(datam0sh_instance_t* inst, const uint8_t* src,
                          unsigned int x, unsigned int y,
                          unsigned int bw, unsigned int bh, int* dx, int* dy)
{
    const uint8_t* previous = (const uint8_t*)inst->previous;
    int vx = 0, vy = 0;
    unsigned int samples = ((bw + 1) / 2) * ((bh + 1) / 2);
    unsigned int scale = samples * 765;
    // Integer equivalent of SAD / scale + vector_length * 0.0002.
    unsigned int best = 5000 * block_sad(src, previous, inst->width,
                                        x, y, x, y, bw, bh, 2, scale + 1);
    *dx = 0;
    *dy = 0;
    if (best == 0) return;
    // Coarse-to-fine backward search, bounded to +/-16 pixels.
    for (int step = 8; step >= 1; step /= 2) {
        int best_x = vx, best_y = vy;
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                int cx = vx + i * step, cy = vy + j * step;
                if (cx < -16 || cx > 16 || cy < -16 || cy > 16) continue;
                if ((cx < 0 && x < (unsigned int)-cx) ||
                    (cy < 0 && y < (unsigned int)-cy)) continue;
                unsigned int px = x + cx, py = y + cy;
                if (px > inst->width - bw || py > inst->height - bh) continue;
                if (cx == vx && cy == vy) continue;
                // Prefer small vectors in flat or ambiguous regions.
                unsigned int penalty = (abs(cx) + abs(cy)) * scale;
                if (penalty >= best) continue;
                unsigned int limit = (best - penalty + 4999) / 5000;
                unsigned int cost = 5000 * block_sad(src, previous, inst->width,
                                                     x, y, px, py, bw, bh, 2, limit)
                                    + penalty;
                if (cost < best) {
                    best = cost;
                    best_x = cx;
                    best_y = cy;
                }
            }
        }
        vx = best_x;
        vy = best_y;
    }
    *dx = vx;
    *dy = vy;
}

static uint8_t clamp_byte(int value)
{
    return value < 0 ? 0 : value > 255 ? 255 : value;
}

// Bilinear prediction in 1/256-pixel coordinates. Fractional motion softens
// transported edges naturally, instead of blurring the whole frame each time.
static void predict(const uint8_t* image, unsigned int width, unsigned int height,
                    int64_t x, int64_t y, int rgb[3])
{
    int64_t max_x = ((int64_t)width - 1) * 256;
    int64_t max_y = ((int64_t)height - 1) * 256;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x > max_x) x = max_x;
    if (y > max_y) y = max_y;
    unsigned int ix = (unsigned int)(x / 256), iy = (unsigned int)(y / 256);
    unsigned int fx = (unsigned int)x & 255, fy = (unsigned int)y & 255;
    unsigned int nx = ix + (ix + 1 < width), ny = iy + (iy + 1 < height);
    const uint8_t* a = image + ((size_t)iy * width + ix) * 4;
    const uint8_t* b = image + ((size_t)iy * width + nx) * 4;
    const uint8_t* c = image + ((size_t)ny * width + ix) * 4;
    const uint8_t* d = image + ((size_t)ny * width + nx) * 4;
    for (unsigned int channel = 0; channel < 3; ++channel) {
        unsigned int top = a[channel] * (256 - fx) + b[channel] * fx;
        unsigned int bottom = c[channel] * (256 - fx) + d[channel] * fx;
        rgb[channel] = (top * (256 - fy) + bottom * fy + 32768) / 65536;
    }
}

static int prepare_motion(datam0sh_instance_t* inst, const uint8_t* input)
{
    unsigned int block = inst->block_size;
    unsigned int cols = 1 + (inst->width - 1) / block;
    unsigned int rows = 1 + (inst->height - 1) / block;
    if (inst->motion_block != block) {
        if ((size_t)cols > SIZE_MAX / rows / sizeof(motion_t)) return 0;
        motion_t* field = calloc((size_t)cols * rows, sizeof(*field));
        if (!field) return 0;
        free(inst->motion);
        inst->motion = field;
        inst->motion_block = block;
        inst->motion_cols = cols;
        inst->motion_rows = rows;
    }
    for (unsigned int by = 0; by < rows; ++by) {
        unsigned int y = by * block;
        unsigned int bh = inst->height - y < block ? inst->height - y : block;
        for (unsigned int bx = 0; bx < cols; ++bx) {
            unsigned int x = bx * block;
            unsigned int bw = inst->width - x < block ? inst->width - x : block;
            int dx, dy;
            motion_vector(inst, input, x, y, bw, bh, &dx, &dy);
            motion_t* vector = inst->motion + (size_t)by * cols + bx;
            // Smooth changing estimates, but stop on a truly stationary block.
            if (dx == 0 && dy == 0) {
                vector->x = vector->y = 0;
            } else {
                vector->x = (vector->x + 3 * dx * 256) / 4;
                vector->y = (vector->y + 3 * dy * 256) / 4;
            }
        }
    }
    return 1;
}

// Interpolate neighboring block vectors to prevent independent square tiles
// from tearing apart. The accumulated picture deforms as a continuous surface.
static motion_t smooth_motion(datam0sh_instance_t* inst, unsigned int x, unsigned int y)
{
    int64_t gx = ((int64_t)x * 256 + 128) / inst->block_size - 128;
    int64_t gy = ((int64_t)y * 256 + 128) / inst->block_size - 128;
    if (gx < 0) gx = 0;
    if (gy < 0) gy = 0;
    unsigned int ix = (unsigned int)(gx / 256), iy = (unsigned int)(gy / 256);
    unsigned int nx = ix + (ix + 1 < inst->motion_cols);
    unsigned int ny = iy + (iy + 1 < inst->motion_rows);
    int fx = (int)gx & 255, fy = (int)gy & 255;
    motion_t a = inst->motion[(size_t)iy * inst->motion_cols + ix];
    motion_t b = inst->motion[(size_t)iy * inst->motion_cols + nx];
    motion_t c = inst->motion[(size_t)ny * inst->motion_cols + ix];
    motion_t d = inst->motion[(size_t)ny * inst->motion_cols + nx];
    motion_t result;
    // Divide each axis separately to keep interpolation products within int.
    result.x = (((a.x * (256-fx) + b.x * fx) / 256) * (256-fy) +
                ((c.x * (256-fx) + d.x * fx) / 256) * fy) / 256;
    result.y = (((a.y * (256-fx) + b.y * fx) / 256) * (256-fy) +
                ((c.y * (256-fx) + d.y * fx) / 256) * fy) / 256;
    return result;
}

static void render_prediction(datam0sh_instance_t* inst, const uint8_t* input)
{
    const uint8_t* history = (const uint8_t*)inst->history;
    const uint8_t* previous = (const uint8_t*)inst->previous;
    uint8_t* output = (uint8_t*)inst->next;
    int gain = 256 + (int)(inst->intensity * 160);
    int residual_gain = 256 - (int)(inst->intensity * (256.0 / 3.0));
    int chroma_delay = inst->intensity > 1.0 ? (int)((inst->intensity - 1.0) * 48) : 0;
    unsigned int block = inst->block_size;
    for (unsigned int by = 0; by < inst->motion_rows; ++by) {
        unsigned int y = by * block;
        unsigned int bh = inst->height - y < block ? inst->height - y : block;
        for (unsigned int bx = 0; bx < inst->motion_cols; ++bx) {
            unsigned int x = bx * block;
            unsigned int bw = inst->width - x < block ? inst->width - x : block;
            unsigned int difference = block_sad(input, (const uint8_t*)inst->reference,
                inst->width, x, y, x, y, bw, bh, 1, bw * bh * 765 + 1);
            int fresh = difference / (bw * bh * 765.0) > inst->threshold;
            int moving = 0;
            unsigned int left = bx ? bx - 1 : 0;
            unsigned int top = by ? by - 1 : 0;
            unsigned int right = bx + 1 < inst->motion_cols ? bx + 1 : bx;
            unsigned int bottom = by + 1 < inst->motion_rows ? by + 1 : by;
            for (unsigned int cy = top; cy <= bottom; ++cy)
                for (unsigned int cx = left; cx <= right; ++cx) {
                    motion_t v = inst->motion[(size_t)cy * inst->motion_cols + cx];
                    moving |= v.x || v.y;
                }
            for (unsigned int j = 0; j < bh; ++j) {
                for (unsigned int i = 0; i < bw; ++i) {
                    size_t pos = ((size_t)(y + j) * inst->width + x + i) * 4;
                    if (fresh) {
                        memcpy(output + pos, input + pos, 4);
                        continue;
                    }
                    if (!moving) {
                        for (unsigned int c = 0; c < 3; ++c)
                            output[pos + c] = clamp_byte(history[pos + c] +
                                ((int)input[pos + c] - previous[pos + c]) * residual_gain / 256);
                        output[pos + 3] = input[pos + 3];
                        continue;
                    }
                    motion_t v = smooth_motion(inst, x + i, y + j);
                    int64_t px = (int64_t)(x + i) * 256;
                    int64_t py = (int64_t)(y + j) * 256;
                    int prediction[3], original[3];
                    predict(history, inst->width, inst->height,
                            px + v.x * gain / 256, py + v.y * gain / 256, prediction);
                    predict(previous, inst->width, inst->height, px + v.x, py + v.y, original);
                    if (chroma_delay && (v.x || v.y)) {
                        int delayed[3];
                        predict(history, inst->width, inst->height,
                                px + v.x * (gain + 128) / 256,
                                py + v.y * (gain + 128) / 256, delayed);
                        int old_y = (77 * prediction[0] + 150 * prediction[1] + 29 * prediction[2]) / 256;
                        int new_y = (77 * delayed[0] + 150 * delayed[1] + 29 * delayed[2]) / 256;
                        // Borrow transported chroma, preserving the predicted luminance.
                        // No artificial tint accumulates on a stationary image.
                        for (unsigned int c = 0; c < 3; ++c)
                            prediction[c] += (delayed[c] - new_y - prediction[c] + old_y) * chroma_delay / 256;
                    }
                    for (unsigned int c = 0; c < 3; ++c)
                        output[pos + c] = clamp_byte(prediction[c] +
                            ((int)input[pos + c] - original[c]) * residual_gain / 256);
                    output[pos + 3] = input[pos + 3];
                }
            }
        }
    }
}

void f0r_update(f0r_instance_t instance, double time,
                const uint32_t* src, uint32_t* dst)
{
    assert(instance);
    datam0sh_instance_t* inst = instance;
    size_t bytes = inst->size * sizeof(uint32_t);
    // Retry allocation on subsequent frames if memory is temporarily unavailable.
    if (!inst->reference) inst->reference = malloc(bytes);
    if (!inst->previous) inst->previous = malloc(bytes);
    if (!inst->history) inst->history = malloc(bytes);
    if (!inst->next) inst->next = malloc(bytes);
    if (!inst->reference || !inst->previous || !inst->history || !inst->next) {
        memmove(dst, src, bytes);
        return;
    }

    if (inst->initialized && time == inst->last_time) {
        memmove(dst, inst->history, bytes);
        return;
    }
    int rewind = inst->initialized && time < inst->last_time;
    inst->last_time = time;
    if (!inst->initialized || rewind || (inst->frequency && inst->age >= inst->frequency)) {
        if (inst->motion) memset(inst->motion, 0,
            (size_t)inst->motion_cols * inst->motion_rows * sizeof(*inst->motion));
        memcpy(inst->reference, src, bytes);
        memcpy(inst->history, src, bytes);
        memcpy(inst->previous, src, bytes);
        memmove(dst, src, bytes);
        inst->initialized = 1;
        inst->age = 1;
        return;
    }

    if (inst->intensity > 0.0 && prepare_motion(inst, (const uint8_t*)src)) {
        render_prediction(inst, (const uint8_t*)src);
    } else {
        const uint8_t* input = (const uint8_t*)src;
        const uint8_t* history = (const uint8_t*)inst->history;
        uint8_t* output = (uint8_t*)inst->next;
        unsigned int block = inst->block_size;
        for (unsigned int y = 0; y < inst->height;) {
            unsigned int bh = inst->height - y < block ? inst->height - y : block;
            for (unsigned int x = 0; x < inst->width;) {
                unsigned int bw = inst->width - x < block ? inst->width - x : block;
                unsigned int difference = block_sad(input, (const uint8_t*)inst->reference,
                                                     inst->width, x, y, x, y, bw, bh, 1,
                                                     bw * bh * 765 + 1);
                int dx = 0, dy = 0;
                int fresh = difference / (bw * bh * 765.0) > inst->threshold;
                if (!fresh) motion_vector(inst, input, x, y, bw, bh, &dx, &dy);
                for (unsigned int j = 0; j < bh; ++j) {
                    for (unsigned int i = 0; i < bw; ++i) {
                        size_t pos = ((size_t)(y + j) * inst->width + x + i) * 4;
                        size_t moved = ((size_t)(y + j + dy) * inst->width + x + i + dx) * 4;
                        // A quarter-pixel trail along motion progressively smears texture.
                        unsigned int tx = x + i + dx, ty = y + j + dy;
                        if (dx > 0 && tx + 1 < inst->width) ++tx;
                        if (dx < 0 && tx > 0) --tx;
                        if (dy > 0 && ty + 1 < inst->height) ++ty;
                        if (dy < 0 && ty > 0) --ty;
                        size_t trail = ((size_t)ty * inst->width + tx) * 4;
                        for (unsigned int c = 0; c < 3; ++c)
                            output[pos + c] = fresh ? input[pos + c] :
                                (3 * history[moved + c] + history[trail + c] + 2) / 4;
                        output[pos + 3] = input[pos + 3];
                    }
                }
                x += bw;
            }
            y += bh;
        }
    }
    // Save input before writing dst: hosts may process frames in place.
    memcpy(inst->previous, src, bytes);
    memmove(dst, inst->next, bytes);
    uint32_t* swap = inst->history;
    inst->history = inst->next;
    inst->next = swap;
    if (inst->age < DATAM0SH_FREQUENCY_MAX) ++inst->age;
}
