#include "../include/ml_io.h"

#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#define MLIO_MAGIC_0 'M'
#define MLIO_MAGIC_1 'L'
#define MLIO_MAGIC_2 'F'
#define MLIO_MAGIC_3 'W'
#define MLIO_MAGIC_4 'G'
#define MLIO_MAGIC_5 'T'
#define MLIO_MAGIC_6 0x1A
#define MLIO_MAGIC_7 0x01

#define MLIO_VERSION_MAJOR 1u
#define MLIO_VERSION_MINOR 0u

#define MLIO_FLAG_LITTLE_ENDIAN (1u << 0)
#define MLIO_FLAG_FLOAT32       (1u << 1)

#define MLIO_FIXED_HEADER_SIZE 36u

static uint32_t mlio_crc32_table[256];
static int mlio_crc32_table_ready = 0;

static void mlio_crc32_init(void) {
    if (mlio_crc32_table_ready) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
        }
        mlio_crc32_table[i] = c;
    }
    mlio_crc32_table_ready = 1;
}

static uint32_t mlio_crc32_update(uint32_t crc, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = mlio_crc32_table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

static int mlio_u64_add(uint64_t a, uint64_t b, uint64_t* out) {
    if (!out) return 0;
    if (UINT64_MAX - a < b) return 0;
    *out = a + b;
    return 1;
}

static int mlio_u64_mul(uint64_t a, uint64_t b, uint64_t* out) {
    if (!out) return 0;
    if (a != 0 && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int mlio_write_bytes(FILE* fp, const void* data, size_t len, uint32_t* crc) {
    if (len == 0) return 1;
    if (fwrite(data, 1, len, fp) != len) return 0;
    if (crc) *crc = mlio_crc32_update(*crc, data, len);
    return 1;
}

static int mlio_read_bytes(FILE* fp, void* data, size_t len, uint32_t* crc) {
    if (len == 0) return 1;
    if (fread(data, 1, len, fp) != len) return 0;
    if (crc) *crc = mlio_crc32_update(*crc, data, len);
    return 1;
}

static int mlio_write_u16_le(FILE* fp, uint16_t v, uint32_t* crc) {
    uint8_t b[2];
    b[0] = (uint8_t)(v & 0xFFu);
    b[1] = (uint8_t)((v >> 8) & 0xFFu);
    return mlio_write_bytes(fp, b, sizeof(b), crc);
}

static int mlio_write_u32_le(FILE* fp, uint32_t v, uint32_t* crc) {
    uint8_t b[4];
    b[0] = (uint8_t)(v & 0xFFu);
    b[1] = (uint8_t)((v >> 8) & 0xFFu);
    b[2] = (uint8_t)((v >> 16) & 0xFFu);
    b[3] = (uint8_t)((v >> 24) & 0xFFu);
    return mlio_write_bytes(fp, b, sizeof(b), crc);
}

static int mlio_read_u16_le(FILE* fp, uint16_t* out, uint32_t* crc) {
    uint8_t b[2];
    if (!out) return 0;
    if (!mlio_read_bytes(fp, b, sizeof(b), crc)) return 0;
    *out = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    return 1;
}

static int mlio_read_u32_le(FILE* fp, uint32_t* out, uint32_t* crc) {
    uint8_t b[4];
    if (!out) return 0;
    if (!mlio_read_bytes(fp, b, sizeof(b), crc)) return 0;
    *out = (uint32_t)b[0]
        | ((uint32_t)b[1] << 8)
        | ((uint32_t)b[2] << 16)
        | ((uint32_t)b[3] << 24);
    return 1;
}

int io_save_weights(const char* filepath, Tensor** params, int num_params) {
    if (!filepath || !params || num_params < 0) return -1;
    if (sizeof(float) != 4) return -1;

    mlio_crc32_init();

    uint64_t total_data_bytes64 = 0;
    uint64_t header_size64 = MLIO_FIXED_HEADER_SIZE;
    uint32_t data_crc = 0;

    for (int i = 0; i < num_params; i++) {
        Tensor* t = params[i];
        if (!t || !t->data || t->ndim < 0 || t->ndim > MAX_DIMS || t->size < 0) return -1;

        uint64_t desc_bytes = (uint64_t)12u + (uint64_t)4u * (uint64_t)t->ndim;
        if (!mlio_u64_add(header_size64, desc_bytes, &header_size64)) return -1;

        uint64_t tensor_bytes = 0;
        if (!mlio_u64_mul((uint64_t)t->size, (uint64_t)sizeof(float), &tensor_bytes)) return -1;
        if (!mlio_u64_add(total_data_bytes64, tensor_bytes, &total_data_bytes64)) return -1;

        data_crc = mlio_crc32_update(data_crc, t->data, (size_t)tensor_bytes);
    }

    if (header_size64 > UINT32_MAX || total_data_bytes64 > UINT32_MAX) return -1;

    const uint32_t header_size = (uint32_t)header_size64;
    const uint32_t data_size = (uint32_t)total_data_bytes64;

    FILE* fp = fopen(filepath, "wb");
    if (!fp) return -1;

    uint8_t magic[8] = {
        MLIO_MAGIC_0, MLIO_MAGIC_1, MLIO_MAGIC_2, MLIO_MAGIC_3,
        MLIO_MAGIC_4, MLIO_MAGIC_5, MLIO_MAGIC_6, MLIO_MAGIC_7
    };

    uint32_t header_crc = 0;
    uint32_t offset = 0;

    if (!mlio_write_bytes(fp, magic, sizeof(magic), &header_crc)
        || !mlio_write_u16_le(fp, (uint16_t)MLIO_VERSION_MAJOR, &header_crc)
        || !mlio_write_u16_le(fp, (uint16_t)MLIO_VERSION_MINOR, &header_crc)
        || !mlio_write_u32_le(fp, (uint32_t)num_params, &header_crc)
        || !mlio_write_u32_le(fp, MLIO_FLAG_LITTLE_ENDIAN | MLIO_FLAG_FLOAT32, &header_crc)
        || !mlio_write_u32_le(fp, header_size, &header_crc)
        || !mlio_write_u32_le(fp, data_size, &header_crc)) {
        fclose(fp);
        return -1;
    }

    // Header CRC field is excluded from header CRC computation and backfilled later.
    if (!mlio_write_u32_le(fp, 0u, NULL)
        || !mlio_write_u32_le(fp, data_crc, &header_crc)) {
        fclose(fp);
        return -1;
    }

    for (int i = 0; i < num_params; i++) {
        Tensor* t = params[i];

        if (!mlio_write_u32_le(fp, (uint32_t)t->ndim, &header_crc)
            || !mlio_write_u32_le(fp, (uint32_t)t->size, &header_crc)
            || !mlio_write_u32_le(fp, offset, &header_crc)) {
            fclose(fp);
            return -1;
        }

        for (int d = 0; d < t->ndim; d++) {
            if (t->shape[d] <= 0) {
                fclose(fp);
                return -1;
            }
            if (!mlio_write_u32_le(fp, (uint32_t)t->shape[d], &header_crc)) {
                fclose(fp);
                return -1;
            }
        }

        uint64_t tensor_bytes = 0;
        if (!mlio_u64_mul((uint64_t)t->size, (uint64_t)sizeof(float), &tensor_bytes)) {
            fclose(fp);
            return -1;
        }
        if (tensor_bytes > UINT32_MAX - offset) {
            fclose(fp);
            return -1;
        }
        offset += (uint32_t)tensor_bytes;
    }

    // Backfill header CRC after all header bytes are finalized.
    if (fseek(fp, 28L, SEEK_SET) != 0 || !mlio_write_u32_le(fp, header_crc, NULL) || fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }

    for (int i = 0; i < num_params; i++) {
        Tensor* t = params[i];
        uint64_t tensor_bytes = 0;
        if (!mlio_u64_mul((uint64_t)t->size, (uint64_t)sizeof(float), &tensor_bytes)) {
            fclose(fp);
            return -1;
        }

        if (fwrite(t->data, 1, (size_t)tensor_bytes, fp) != (size_t)tensor_bytes) {
            fclose(fp);
            return -1;
        }
    }

    return fclose(fp) == 0 ? 0 : -1;
}

int io_load_weights(const char* filepath, Tensor** params, int num_params) {
    if (!filepath || !params || num_params < 0) return -1;
    if (sizeof(float) != 4) return -1;

    mlio_crc32_init();

    FILE* fp = fopen(filepath, "rb");
    if (!fp) return -1;

    uint32_t header_crc = 0;
    uint8_t magic[8] = {0};
    uint16_t ver_major = 0;
    uint16_t ver_minor = 0;
    uint32_t file_num_params = 0;
    uint32_t flags = 0;
    uint32_t header_size = 0;
    uint32_t data_size = 0;
    uint32_t file_header_crc = 0;
    uint32_t file_data_crc = 0;

    if (!mlio_read_bytes(fp, magic, sizeof(magic), &header_crc)
        || !mlio_read_u16_le(fp, &ver_major, &header_crc)
        || !mlio_read_u16_le(fp, &ver_minor, &header_crc)
        || !mlio_read_u32_le(fp, &file_num_params, &header_crc)
        || !mlio_read_u32_le(fp, &flags, &header_crc)
        || !mlio_read_u32_le(fp, &header_size, &header_crc)
        || !mlio_read_u32_le(fp, &data_size, &header_crc)
        || !mlio_read_u32_le(fp, &file_header_crc, NULL)
        || !mlio_read_u32_le(fp, &file_data_crc, &header_crc)) {
        fclose(fp);
        return -1;
    }

    uint8_t expected_magic[8] = {
        MLIO_MAGIC_0, MLIO_MAGIC_1, MLIO_MAGIC_2, MLIO_MAGIC_3,
        MLIO_MAGIC_4, MLIO_MAGIC_5, MLIO_MAGIC_6, MLIO_MAGIC_7
    };

    if (memcmp(magic, expected_magic, sizeof(magic)) != 0
        || ver_major != MLIO_VERSION_MAJOR
        || (flags & (MLIO_FLAG_LITTLE_ENDIAN | MLIO_FLAG_FLOAT32)) != (MLIO_FLAG_LITTLE_ENDIAN | MLIO_FLAG_FLOAT32)
        || file_num_params != (uint32_t)num_params
        || header_size < MLIO_FIXED_HEADER_SIZE
        || ver_minor > MLIO_VERSION_MINOR) {
        fclose(fp);
        return -1;
    }

    uint32_t consumed = MLIO_FIXED_HEADER_SIZE;
    uint32_t expected_offset = 0;

    for (int i = 0; i < num_params; i++) {
        Tensor* t = params[i];
        uint32_t ndim = 0;
        uint32_t size = 0;
        uint32_t offset = 0;

        if (!t || !t->data || t->ndim < 0 || t->ndim > MAX_DIMS || t->size < 0) {
            fclose(fp);
            return -1;
        }

        if (!mlio_read_u32_le(fp, &ndim, &header_crc)
            || !mlio_read_u32_le(fp, &size, &header_crc)
            || !mlio_read_u32_le(fp, &offset, &header_crc)) {
            fclose(fp);
            return -1;
        }

        consumed += 12u;
        if (consumed > header_size || ndim > MAX_DIMS) {
            fclose(fp);
            return -1;
        }

        if ((int)ndim != t->ndim || (int)size != t->size || offset != expected_offset) {
            fclose(fp);
            return -1;
        }

        uint64_t shape_product = 1;
        for (uint32_t d = 0; d < ndim; d++) {
            uint32_t dim = 0;
            if (!mlio_read_u32_le(fp, &dim, &header_crc)) {
                fclose(fp);
                return -1;
            }

            consumed += 4u;
            if (consumed > header_size || dim == 0u || (int)dim != t->shape[d]) {
                fclose(fp);
                return -1;
            }

            if (!mlio_u64_mul(shape_product, (uint64_t)dim, &shape_product) || shape_product > (uint64_t)size) {
                fclose(fp);
                return -1;
            }
        }

        if (shape_product != (uint64_t)size) {
            fclose(fp);
            return -1;
        }

        uint64_t tensor_bytes = 0;
        if (!mlio_u64_mul((uint64_t)size, (uint64_t)sizeof(float), &tensor_bytes)) {
            fclose(fp);
            return -1;
        }
        if (tensor_bytes > UINT32_MAX - expected_offset) {
            fclose(fp);
            return -1;
        }
        expected_offset += (uint32_t)tensor_bytes;
    }

    if (consumed != header_size || expected_offset != data_size || header_crc != file_header_crc) {
        fclose(fp);
        return -1;
    }

    // Validate the complete payload before replacing any live parameter.
    uint8_t* payload = malloc(data_size ? data_size : 1);
    uint32_t data_crc = 0;
    int valid = payload && mlio_read_bytes(fp, payload, data_size, &data_crc)
        && data_crc == file_data_crc && fgetc(fp) == EOF && !ferror(fp);
    if (fclose(fp) != 0) valid = 0;
    if (valid) {
        size_t offset = 0;
        for (int i = 0; i < num_params; i++) {
            size_t bytes = (size_t)params[i]->size * sizeof(float);
            memcpy(params[i]->data, payload + offset, bytes);
            offset += bytes;
        }
    }
    free(payload);
    return valid ? 0 : -1;
}
