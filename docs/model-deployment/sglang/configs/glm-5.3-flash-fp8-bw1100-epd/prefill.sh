#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/config.sh"
cd "${WORK_DIR}"
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export HSA_ENABLE_COREDUMP=1
export ALLREDUCE_STREAM_WITH_COMPUTE=1
export HIP_KERNEL_EVENT_SYSTENFENCE=1
export SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD=0
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100
export GPU_FORCE_BLIT_COPY_SIZE=16
export HSA_KERNARG_POOL_SIZE=8388608
export ROC_AQL_QUEUE_SIZE=131072
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_DEEPGEMM_MOE=1
export SGLANG_USE_FP8_W8A8_MOE=1
export SGLANG_KVALLOC_KERNEL=1
export SGLANG_CREATE_EXTEND_AFTER_DECODE_SPEC_INFO=1
export SGLANG_ASSIGN_EXTEND_CACHE_LOCS=1
export SGLANG_ASSIGN_REQ_TO_TOKEN_POOL=1
export SGLANG_GET_LAST_LOC=1
export SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON=1
export SGLANG_CREATE_CHUNKED_PREFIX_CACHE_KV_INDICES=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export HIP_GRAPH_USE_CMD_CACHE=0
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export NCCL_IB_GID_INDEX=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export ROCSHMEM_IB_GID_INDEX=0
export ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME="${SOCKET_IFNAME}"
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_HEAP_SIZE=3173741824
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_ROCM_USE_AITER_TILELANG_MHC=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1
export SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_UVICORN_WORKER_STARTUP_TIMEOUT=1800
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=600
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=3000
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3000
export SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT=3000
export SGLANG_HEALTH_CHECK_TIMEOUT=3001
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export SGLANG_USE_AITER_AR=0
export SGLANG_CUSTOM_ALLREDUCE_INPUT_FENCE=thread0
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=0
export ROCSHMEM_MAX_NUM_CONTEXTS=60
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_USE_AITER_CHUNK_GATED_DELTA_H_HIP=1
export SGLANG_USE_FUSED_RMS_QUANT=1
export SGLANG_USE_FUSED_SILU_MUL_QUANT=1
export SGLANG_USE_LIGHTOP_PREFILL_DEQUANT=1
export SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT=1
export SGLANG_USE_HICACHE_OPTIMIZATION_KERNEL=1
export GLM_ENABLE_ENCODER_SESSION_ID_HEADER=1
export SGLANG_HTTP_WORKER_REUSE_PORT=1
export TOKENIZERS_PARALLELISM=false
export GPU_MAX_HW_QUEUES=4
export OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export HSA_USE_SVM=0
export ROCSHMEM_PRINT_TOPO=1
export USE_DCU_CUSTOM_ALLREDUCE=0
export SGLANG_NSA_FUSE_TOPK=1
export SGLANG_USE_MODELSCOPE=1
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_DSA_KPOOL_LIGHTOP_TOPK=1
export SGLANG_SCHEDULER_MAX_RECV_PER_POLL=8
export SGLANG_MC_RDMA_POOL_MAX_MB=4096
export SGLANG_MC_RDMA_POOL_MAX_BUFFERS=16
export SGLANG_DSA_ENABLE_MTP_PRECOMPUTE_METADATA=0
export SGLANG_HCU_SPEC_ASYNC_SCHEDULING=1
export SGLANG_TIMEOUT_KEEP_ALIVE=120
exec python3 -m sglang.launch_server  \
    --model-path ${MODEL_PATH} \
    --served-model-name GLM-5.3-Flash-Channel-FP8-w8a8 \
    --trust-remote-code \
    --host "${P_HOST}" \
    --port ${P_PORT} \
    --random-seed 42 \
    --context-length 1048576 \
    --chunked-prefill-size 32768 \
    --max-prefill-tokens 32768  \
    --language-only \
    --encoder-urls http://${E_HOST}:${E_PORT} \
    --encoder-transfer-backend mooncake \
    --disaggregation-bootstrap-port ${BOOTSTRAP_PORT} \
    --nccl-port ${PREFILL_NCCL_PORT} \
    --disable-shared-experts-fusion \
    --disable-piecewise-cuda-graph  \
    --disable-chunked-prefix-cache \
    --disaggregation-mode prefill \
    --disaggregation-ib-device "${IB_DEVICES}" \
    --disaggregation-transfer-backend mooncake  \
    --mem-fraction-static ${P_MEM_FRACTION:-0.8} \
    --max-running-requests 16 \
    --max-mamba-cache-size 96  \
    --mamba-scheduler-strategy extra_buffer \
    --page-size 64 \
    --disable-cuda-graph \
    --enable-single-batch-overlap \
    --tp-size 8 \
    --ep-size 8 \
    --attn-cp-size 8 \
    --enable-nsa-prefill-context-parallel  \
    --nsa-prefill-cp-mode round-robin-split \
    --moe-a2a-backend deepep \
    --deepep-mode normal  \
    --attention-backend nsa \
    --nsa-prefill-backend flashmla_auto \
    --nsa-decode-backend flashmla_kv  \
    --kv-cache-dtype fp8_e4m3 \
    --numa-node ${NUMA_NODES}  \
    --enable-hierarchical-cache \
    --hicache-size ${P_HICACHE_SIZE:-12} \
    --hicache-write-policy write_through  \
    --hicache-io-backend kernel \
    --hicache-mem-layout layer_first \
    --speculative-algorithm EAGLE  \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6  \
    --enable-cache-report \
    --enable-metrics \
    --tokenizer-worker-num=8  \
    --deepep-config "${EP_CONFIG}" \
    --json-model-override-args '{"index_share_for_mtp_iteration": true}' \
    2>&1 | tee "${RESULT_DIR}/prefill-$(date +%Y%m%d-%H%M%S).log"
