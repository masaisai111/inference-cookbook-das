#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/config.sh"
cd "${WORK_DIR}"
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=0
export ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_DEVICES}"
export DEEPEP_ENABLE_LL_LAYERED_OPT=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_DEEPGEMM_MOE=1
export SGLANG_USE_FP8_W8A8_MOE=1
export ALLREDUCE_STREAM_WITH_COMPUTE=1
export HIP_KERNEL_EVENT_SYSTENFENCE=1
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100
export GPU_FORCE_BLIT_COPY_SIZE=16
export HSA_KERNARG_POOL_SIZE=8388608
export ROC_AQL_QUEUE_SIZE=131072
export HIP_GRAPH_USE_CMD_CACHE=0
export HSA_ENABLE_COREDUMP=1
export SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD=0
export SGLANG_NSA_FUSE_TOPK=1
export ROCSHMEM_HEAP_SIZE=4737418240
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=96
export MC_TE_FILTERS="${IB_DEVICES}"
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_MAX_NUM_CONTEXTS=96
export SGLANG_ASSIGN_EXTEND_CACHE_LOCS=1
export SGLANG_ASSIGN_REQ_TO_TOKEN_POOL=1
export SGLANG_GET_LAST_LOC=1
export SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON=1
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export ROCSHMEM_IB_GID_INDEX="${ROCSHMEM_IB_GID_INDEX:-0}"
export MC_GID_INDEX=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export SGLANG_CREATE_EXTEND_AFTER_DECODE_SPEC_INFO=1
export SGLANG_CREATE_CHUNKED_PREFIX_CACHE_KV_INDICES=1
export SGLANG_DSA_ENABLE_MTP_PRECOMPUTE_METADATA=0
export SGLANG_DSA_KPOOL_LIGHTOP_TOPK=1
export SGLANG_ROCM_USE_AITER_TILELANG_MHC=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1
export SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER=1
export SGLANG_USE_AITER_CHUNK_GATED_DELTA_H_HIP=1
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3000
export SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT=3000
export SGLANG_HEALTH_CHECK_TIMEOUT=3001
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export SGLANG_USE_AITER_AR=0
export SGLANG_CUSTOM_ALLREDUCE_INPUT_FENCE=thread0
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=0
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_USE_FUSED_RMS_QUANT=1
export SGLANG_USE_FUSED_SILU_MUL_QUANT=1
export SGLANG_USE_LIGHTOP_PREFILL_DEQUANT=1
export SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT=1
export SGLANG_USE_HICACHE_OPTIMIZATION_KERNEL=1
export GLM_ENABLE_ENCODER_SESSION_ID_HEADER=1
export SGLANG_HTTP_WORKER_REUSE_PORT=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export ROCSHMEM_PRINT_TOPO=1
export USE_DCU_CUSTOM_ALLREDUCE=0
unset ROCSHMEM_DISABLE_HDP_FLUSH
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1
export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120
export GPU_MAX_HW_QUEUES=4
export SGLANG_OPT_USE_TOPK_V2=0
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1
export SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK=1
export LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA=3
export HIP_BUFFER_EXTRA_SIZE=0
export SGLANG_USE_LIGHTOP_MASK_TOPK=1
export SGL_CHUNKED_PREFIX_CACHE_THRESHOLD=0
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
export HSA_USE_SVM=0
export SGLANG_ENABLE_RUNTIME_FAST_PATH=1
export SGLANG_USE_LEGACY_FUSED_RMS_QUANT=0
export SGLANG_KVALLOC_KERNEL=0
export SGLANG_KDA_REPLAYSSM_DEFER_COMMIT=1
export SGLANG_KDA_USE_TILELANG_VERIFY=1
export SGLANG_HCU_SPEC_ASYNC_SCHEDULING=1
export SGLANG_TIMEOUT_KEEP_ALIVE=120
export ROCBLAS_TENSILE_LIBPATH="/opt/dtk/tuning/fp8/library_gpu6"
export HIPBLASLT_TUNING_OVERRIDE_FILE="/opt/dtk/tuning/fp8/hipblaslt.config"

exec python3 -m sglang.launch_server \
    --nnodes 2 \
    --node-rank 0 \
    --dist-init-addr "${D0_HOST}:${DIST_PORT}" \
    --model-path "$MODEL_PATH" \
    --trust-remote-code \
    --language-only \
    --encoder-urls http://${E_HOST}:${E_PORT} \
    --encoder-transfer-backend mooncake \
    --disaggregation-bootstrap-port ${BOOTSTRAP_PORT} \
    --nccl-port ${DECODE_NCCL_PORT} \
    --served-model-name GLM-5.3-Flash-Channel-FP8-w8a8 \
    --host "${D0_HOST}" \
    --port ${D_PORT} \
    --max-running-requests 128 \
    --random-seed 42 \
    --disable-shared-experts-fusion \
    --disable-piecewise-cuda-graph \
    --disable-chunked-prefix-cache \
    --disable-radix-cache \
    --cuda-graph-bs 1 2 3 4 5 6 7 8 9 10 \
    --mem-fraction-static 0.85 \
    --context-length 1048576 \
    --page-size 64 \
    --dtype bfloat16 \
    --max-mamba-cache-size 320 \
    --mamba-scheduler-strategy no_buffer \
    --tp-size 16 \
    --dp-size 16 \
    --ep-size 16 \
    --moe-dense-tp-size 1 \
    --enable-dp-attention \
    --enable-dp-lm-head \
    --moe-a2a-backend deepep \
    --deepep-mode low_latency \
    --attention-backend nsa \
    --nsa-prefill-backend flashmla_auto \
    --nsa-decode-backend flashmla_kv \
    --linear-attn-backend triton \
    --kv-cache-dtype fp8_e4m3 \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "${IB_DEVICES}" \
    --disaggregation-mode decode \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --enable-cache-report \
    --enable-metrics \
    --tokenizer-worker-num=16 \
    --json-model-override-args '{"index_share_for_mtp_iteration": true}' \
    --numa-node ${NUMA_NODES} \
    --enable-linear-replayssm-spec \
    2>&1 | tee "${RESULT_DIR}/d1-$(date +%Y%m%d-%H%M%S).log"
