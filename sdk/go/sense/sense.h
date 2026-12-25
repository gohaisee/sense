#ifndef SENSE_CAPI_H
#define SENSE_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SenseEngineHandle SenseEngineHandle;

typedef struct {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} SenseByteBuf;

typedef struct {
    const char *turn_id;
    uint8_t role;
    uint8_t kind;
    const char *text;
    size_t token_count;
    const char *source_ref;
    float lam;
} SenseCompactTurnIn;

typedef struct {
    char *turn_id;
    uint8_t action;
    char *text;
    size_t orig_tokens;
    size_t out_tokens;
} SenseCompactTurnOut;

typedef struct {
    SenseCompactTurnOut *turns;
    size_t len;
    size_t cap;
    size_t orig_total_tokens;
    size_t out_total_tokens;
    size_t kept_verbatim_count;
    size_t pointerized_count;
    size_t dropped_count;
    size_t superseded_count;
} SenseCompactResultC;

SenseEngineHandle *sense_engine_new(size_t budget_bytes, size_t d_k, uint8_t codec_id);
void sense_engine_free(SenseEngineHandle *handle);
int32_t sense_engine_load_sbit(SenseEngineHandle *handle, const uint8_t *data, size_t len);
size_t sense_engine_used_bytes(const SenseEngineHandle *handle);

int32_t sense_engine_write_bitemporal(
    SenseEngineHandle *handle,
    const char *fact_id,
    uint64_t step,
    uint8_t source_type,
    float lam,
    const float *key_ptr,
    size_t key_len,
    const float *feat_ptr,
    size_t feat_len,
    const char *payload,
    const char *source_ref,
    uint8_t auto_supersede,
    float *out_score
);

int32_t sense_engine_query_bitemporal_top1(
    SenseEngineHandle *handle,
    const float *query_ptr,
    size_t query_len,
    const char *query_text,
    uint64_t step,
    uint64_t as_of,
    uint8_t enable_graph_hop,
    float *out_score,
    char *out_fid_buf,
    size_t out_fid_cap
);

SenseByteBuf sense_engine_save_snapshot(const SenseEngineHandle *handle);
void sense_bytes_free(SenseByteBuf buf);
int32_t sense_engine_load_snapshot(SenseEngineHandle *handle, const uint8_t *data, size_t len);

SenseCompactResultC sense_compact_turns_c(
    const SenseCompactTurnIn *turns_ptr,
    size_t turns_len,
    size_t target_token_budget,
    size_t keep_recent_turns,
    uint8_t enable_change_guard,
    uint8_t enable_pointerize
);
void sense_compact_result_free(SenseCompactResultC res);

#ifdef __cplusplus
}
#endif

#endif
