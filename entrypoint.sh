#!/bin/sh
set -eu

if [ "$#" -gt 0 ]; then
    case "$1" in
        --help|--version|--list-devices) exec /opt/llama/llama-server "$@" ;;
        /*) exec "$@" ;;
    esac
fi

MODEL_PATH=${MODEL_PATH:-/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
if [ ! -r "$MODEL_PATH" ]; then
    printf 'Model is not readable: %s\nMount the model directory and all GGUF shards.\n' "$MODEL_PATH" >&2
    exit 1
fi
case "$MODEL_PATH" in
    *-00001-of-00002.gguf)
        shard="${MODEL_PATH%-00001-of-00002.gguf}-00002-of-00002.gguf"
        if [ ! -r "$shard" ]; then
            printf 'Required second GGUF shard is not readable: %s\n' "$shard" >&2
            exit 1
        fi
        ;;
esac

for value in "${PARALLEL:-4}" "${CTX_SIZE:-32768}" "${BATCH_SIZE:-1024}" \
    "${UBATCH_SIZE:-256}" "${THREADS:-16}"; do
    case "$value" in
        ''|*[!0-9]*|0) printf 'Slot, context, batch and thread settings must be positive integers: %s\n' "$value" >&2; exit 1 ;;
    esac
done

if [ -n "${SPEC_DRAFT_N_MAX:-}" ]; then
    case "$SPEC_DRAFT_N_MAX" in
        *[!0-9]*|0) printf 'SPEC_DRAFT_N_MAX must be a positive integer: %s\n' "$SPEC_DRAFT_N_MAX" >&2; exit 1 ;;
    esac
    set -- --spec-type draft-mtp --spec-draft-n-max "$SPEC_DRAFT_N_MAX" "$@"
fi

exec /opt/llama/llama-server \
    --model "$MODEL_PATH" --alias qwen4 \
    --host 0.0.0.0 --port 8080 \
    --load-mode mmap --lazy-mode "${LAZY_MODE:-on}" \
    --override-tensor per_layer_token_embd=CPU \
    --n-gpu-layers "${GPU_LAYERS:-99}" \
    --split-mode "${SPLIT_MODE:-layer}" --tensor-split "${TENSOR_SPLIT:-1,1}" \
    --parallel "${PARALLEL:-4}" --ctx-size "${CTX_SIZE:-32768}" \
    --cont-batching --batch-size "${BATCH_SIZE:-1024}" --ubatch-size "${UBATCH_SIZE:-256}" \
    --threads "${THREADS:-16}" --threads-batch "${THREADS:-16}" \
    --flash-attn "${FLASH_ATTN:-auto}" \
    --cache-type-k "${CACHE_TYPE_K:-f16}" --cache-type-v "${CACHE_TYPE_V:-f16}" \
    --metrics --no-context-shift \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    "$@"
