# GLM-5.3-Flash-Channel-FP8-w8a8 · BW1100 mlx

模型权重见 [hygon/GLM-5.3-Flash-Channel-FP8-w8a8](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-Channel-FP8-w8a8)。

将各命令块中的 `.example` 地址替换为实际节点地址。从仓库根目录启动，或设置 `GLM53_CONFIG_DIR` 指向容器中的配置目录。各命令块可单独保存为 Bash 脚本。

EPD 先启动 Encoder，再启动 Prefill 和 Decode，后端就绪后启动 Router。IFB 运行单节点启动命令。

## EPD

### Encoder

```bash
#!/usr/bin/env bash
set -eo pipefail
# 本节点配置
#!/usr/bin/env bash
_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${_CFG_DIR}"
export RESULT_DIR="${_CFG_DIR}/log"
export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export E_PORT=18080
export P_PORT=8080
export D_PORT=8080
export DIST_PORT=20000
export BOOTSTRAP_PORT=8998
export ROUTER_HOST=0.0.0.0
export ROUTER_PORT=31025
export ROUTER_PROM_PORT=11025
export MODEL_PATH="/models/GLM-5.3-Flash-Channel-FP8-w8a8"
export IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
export PD_IB_DEVICES="${IB_DEVICES}"
export SOCKET_IFNAME=ens19f0
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_DEVICES}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_IB_GID_INDEX=0
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MOONCAKE_PROTOCOL=rdma
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUMA_NODES="0 0 1 1 2 2 3 3"
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/glm53-fp8-pycache
mkdir -p "${RESULT_DIR}"
export PREFILL_NCCL_PORT=7198
export DECODE_NCCL_PORT=7199
cd "${WORK_DIR}"
ulimit -s 67108864
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export SGLANG_ENABLE_SPEC_V2=1
export HSA_ENABLE_COREDUMP=1
export USE_DCU_CUSTOM_ALLREDUCE=0
export SGLANG_USE_AITER_AR=0
export SGLANG_CUSTOM_ALLREDUCE_INPUT_FENCE=thread0
export ALLREDUCE_STREAM_WITH_COMPUTE=1
export HIP_KERNEL_EVENT_SYSTENFENCE=1
export SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD=0
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100
export GPU_FORCE_BLIT_COPY_SIZE=16
export HSA_KERNARG_POOL_SIZE=8388608
export ROC_AQL_QUEUE_SIZE=131072
export SGLANG_USE_LIGHTOP=1
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_KVALLOC_KERNEL=1
export SGLANG_CREATE_EXTEND_AFTER_DECODE_SPEC_INFO=1
export SGLANG_ASSIGN_EXTEND_CACHE_LOCS=1
export SGLANG_ASSIGN_REQ_TO_TOKEN_POOL=1
export SGLANG_GET_LAST_LOC=1
export SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON=1
export SGLANG_CREATE_CHUNKED_PREFIX_CACHE_KV_INDICES=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export HIP_GRAPH_USE_CMD_CACHE=0
export SGLANG_ROCM_USE_AITER_TILELANG_MHC=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1
export SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=0
export SGLANG_DISABLE_CUDNN_CHECK=1
export W8A8_SUPPORT_METHODS=1
export SGLANG_MM_BUFFER_SIZE_MB=512
export SGLANG_VLM_CACHE_SIZE_MB=10240
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1
export SGLANG_ENCODER_MM_LOAD_WORKERS=8
export SGLANG_ENCODER_MAX_CONCURRENT_VIDEO=4
export SGLANG_ENCODER_GLM_VIDEO_DECODE_WORKERS=4
export SGLANG_VLM_MAX_PATCHES_PER_VIT=10000
export SGLANG_VLM_MAX_IMAGES_PER_VIT=40
export MOONCAKE_PROTOCOL=rdma
export SGLANG_MC_RDMA_POOL_MAX_MB=4096
export SGLANG_MC_RDMA_POOL_MAX_BUFFERS=16
export MC_TCP_ENABLE_CONNECTION_POOL=true
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export GLM_ENABLE_ENCODER_SESSION_ID_HEADER=1
export SERVED_MODEL_NAME=glm-vlm-epd
export HIP_VISIBLE_DEVICES="${ENCODER_GPU:-0}"
export ENCODER_TP="${ENCODER_TP:-1}"
export ENCODER_MEM_FRACTION="${ENCODER_MEM_FRACTION:-0.10}"
export ENCODER_TRANSFER_BACKEND=mooncake
export EPD_RDMA_DEVICES="${IB_DEVICES}"
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}
export GPU_MAX_HW_QUEUES=3
exec python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --tp-size ${ENCODER_TP} \
    --served-model-name ${SERVED_MODEL_NAME} \
    --host 0.0.0.0 \
    --port ${E_PORT} \
    --trust-remote-code \
    --encoder-only \
    --encoder-transfer-backend ${ENCODER_TRANSFER_BACKEND} \
    --disaggregation-ib-device ${EPD_RDMA_DEVICES} \
    --dtype bfloat16 \
    --enable-metrics \
    --log-requests \
    --log-requests-level 1 \
    --enable-request-time-stats-logging \
    --mm-attention-backend fa3 \
    --mem-fraction-static ${ENCODER_MEM_FRACTION} \
    --numa-node ${ENCODER_NUMA_NODE:-0} \
    --watchdog-timeout 3600000 \
    --disable-radix-cache \
    --enable-prefix-mm-cache \
    2>&1 | tee "${RESULT_DIR}/encoder-$(date +%Y%m%d-%H%M%S).log"
```

### Prefill

```bash
#!/usr/bin/env bash
export GLM53_CONFIG_DIR="${GLM53_CONFIG_DIR:-$PWD/docs/model-deployment/sglang/configs/glm-5.3-flash}"
set -eo pipefail
# 本节点配置
#!/usr/bin/env bash
_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${_CFG_DIR}"
export RESULT_DIR="${_CFG_DIR}/log"
export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export E_PORT=18080
export P_PORT=8080
export D_PORT=8080
export DIST_PORT=20000
export BOOTSTRAP_PORT=8998
export ROUTER_HOST=0.0.0.0
export ROUTER_PORT=31025
export ROUTER_PROM_PORT=11025
export MODEL_PATH="/models/GLM-5.3-Flash-Channel-FP8-w8a8"
export EP_CONFIG="${GLM53_CONFIG_DIR}/ep_config.json"
export IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
export PD_IB_DEVICES="${IB_DEVICES}"
export SOCKET_IFNAME=ens19f0
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_DEVICES}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_IB_GID_INDEX=0
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MOONCAKE_PROTOCOL=rdma
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUMA_NODES="0 0 1 1 2 2 3 3"
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/glm53-fp8-pycache
mkdir -p "${RESULT_DIR}"
export PREFILL_NCCL_PORT=7198
export DECODE_NCCL_PORT=7199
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
```

### Decode rank 0

```bash
#!/usr/bin/env bash
set -eo pipefail
# 本节点配置
#!/usr/bin/env bash
_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${_CFG_DIR}"
export RESULT_DIR="${_CFG_DIR}/log"
export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export E_PORT=18080
export P_PORT=8080
export D_PORT=8080
export DIST_PORT=20000
export BOOTSTRAP_PORT=8998
export ROUTER_HOST=0.0.0.0
export ROUTER_PORT=31025
export ROUTER_PROM_PORT=11025
export MODEL_PATH="/models/GLM-5.3-Flash-Channel-FP8-w8a8"
export IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
export PD_IB_DEVICES="${IB_DEVICES}"
export SOCKET_IFNAME=ens19f0
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_DEVICES}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_IB_GID_INDEX=0
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MOONCAKE_PROTOCOL=rdma
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUMA_NODES="0 0 1 1 2 2 3 3"
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/glm53-fp8-pycache
mkdir -p "${RESULT_DIR}"
export PREFILL_NCCL_PORT=7198
export DECODE_NCCL_PORT=7199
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
```

### Decode rank 1

```bash
#!/usr/bin/env bash
set -eo pipefail
# 本节点配置
#!/usr/bin/env bash
_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${_CFG_DIR}"
export RESULT_DIR="${_CFG_DIR}/log"
export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export E_PORT=18080
export P_PORT=8080
export D_PORT=8080
export DIST_PORT=20000
export BOOTSTRAP_PORT=8998
export ROUTER_HOST=0.0.0.0
export ROUTER_PORT=31025
export ROUTER_PROM_PORT=11025
export MODEL_PATH="/models/GLM-5.3-Flash-Channel-FP8-w8a8"
export IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
export PD_IB_DEVICES="${IB_DEVICES}"
export SOCKET_IFNAME=ens19f0
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_DEVICES}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_IB_GID_INDEX=0
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MOONCAKE_PROTOCOL=rdma
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUMA_NODES="0 0 1 1 2 2 3 3"
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/glm53-fp8-pycache
mkdir -p "${RESULT_DIR}"
export PREFILL_NCCL_PORT=7198
export DECODE_NCCL_PORT=7199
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
    --node-rank 1 \
    --dist-init-addr "${D0_HOST}:${DIST_PORT}" \
    --model-path "$MODEL_PATH" \
    --trust-remote-code \
    --language-only \
    --encoder-urls http://${E_HOST}:${E_PORT} \
    --encoder-transfer-backend mooncake \
    --disaggregation-bootstrap-port ${BOOTSTRAP_PORT} \
    --nccl-port ${DECODE_NCCL_PORT} \
    --served-model-name GLM-5.3-Flash-Channel-FP8-w8a8 \
    --host "${D1_HOST}" \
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
    2>&1 | tee "${RESULT_DIR}/d2-$(date +%Y%m%d-%H%M%S).log"
```

### Router

```bash
#!/usr/bin/env bash
# 本节点配置
#!/usr/bin/env bash
_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${_CFG_DIR}"
export RESULT_DIR="${_CFG_DIR}/log"
export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export E_PORT=18080
export P_PORT=8080
export D_PORT=8080
export DIST_PORT=20000
export BOOTSTRAP_PORT=8998
export ROUTER_HOST=0.0.0.0
export ROUTER_PORT=31025
export ROUTER_PROM_PORT=11025
export MODEL_PATH="/models/GLM-5.3-Flash-Channel-FP8-w8a8"
export IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9
export PD_IB_DEVICES="${IB_DEVICES}"
export SOCKET_IFNAME=ens19f0
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_DEVICES}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_IB_GID_INDEX=0
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MOONCAKE_PROTOCOL=rdma
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUMA_NODES="0 0 1 1 2 2 3 3"
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/glm53-fp8-pycache
mkdir -p "${RESULT_DIR}"
export PREFILL_NCCL_PORT=7198
export DECODE_NCCL_PORT=7199
set -euo pipefail
cd /tmp
export NO_PROXY='*'
export no_proxy='*'
exec python3 -m sglang_router.launch_router \
    --host "${ROUTER_HOST}" \
    --port "${ROUTER_PORT}" \
    --prometheus-port "${ROUTER_PROM_PORT}" \
    --pd-disaggregation \
    --prefill http://${P_HOST}:${P_PORT} ${BOOTSTRAP_PORT} \
    --decode http://${D0_HOST}:${D_PORT} \
    --policy cache_aware \
    --request-timeout-secs 72000 \
    --worker-startup-timeout-secs 3600 \
    --disable-retries \
    --max-payload-size 536870912 \
    2>&1 | tee "$RESULT_DIR/router-$(date +%Y%m%d-%H%M%S).log"
```

## IFB

### 单节点启动命令

```bash
#!/usr/bin/env bash
set -eo pipefail

export MODEL_PATH="${MODEL_PATH:-/models/GLM-5.3-Flash-Channel-FP8-w8a8}"
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export WORK_DIR="${WORK_DIR:-$script_dir}"
export RESULT_DIR="${RESULT_DIR:-/mnt/FP8-IFB-nmz15/log}"
mkdir -p "$RESULT_DIR"
RESULT_DIR=$(cd "$RESULT_DIR" && pwd)
export RESULT_DIR
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export SGLANG_HCU_SPEC_ASYNC_SCHEDULING=1
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export SGLANG_DSA_FUSE_TOPK=1
unset SGLANG_KERNEL_API_LOGLEVEL
unset SGLANG_KERNEL_API_LOGDEST
export HSA_ENABLE_COREDUMP="${HSA_ENABLE_COREDUMP:-0}"
export USE_DCU_CUSTOM_ALLREDUCE=0
export SGLANG_USE_AITER_AR=0
export SGLANG_CUSTOM_ALLREDUCE_INPUT_FENCE=thread0
export ALLREDUCE_STREAM_WITH_COMPUTE=1
export HIP_KERNEL_EVENT_SYSTENFENCE=1
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100
export GPU_FORCE_BLIT_COPY_SIZE=16
export HSA_KERNARG_POOL_SIZE=8388608
export ROC_AQL_QUEUE_SIZE=131072
export SGLANG_USE_LIGHTOP=1
export SGLANG_ROCM_USE_AITER_MOE=0
export W8A8_SUPPORT_METHODS=3
export SGLANG_KVALLOC_KERNEL=1
export SGLANG_ASSIGN_EXTEND_CACHE_LOCS=1
export SGLANG_ASSIGN_REQ_TO_TOKEN_POOL=1
export SGLANG_GET_LAST_LOC=1
export SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
export HIP_GRAPH_USE_CMD_CACHE=0
export SGLANG_ROCM_USE_AITER_TILELANG_MHC=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1
export SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
unset PRINT_MOE_ARGS
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=0
unset ROCSHMEM_DISABLE_HDP_FLUSH
export GPU_MAX_HW_QUEUES=3

export SGLANG_USE_DEEPGEMM_MOE=1
export SGLANG_USE_FUSED_RMS_QUANT=1
export SGLANG_USE_FUSED_SILU_MUL_QUANT=1
export SGLANG_DSA_KPOOL_LIGHTOP_TOPK=1
export SGLANG_USE_LIGHTOP_PREFILL_DEQUANT=1
export SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER=1
export SGLANG_USE_AITER_CHUNK_GATED_DELTA_H_HIP=1
export SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
export HSA_USE_SVM=0

cd "$WORK_DIR"

export ROCBLAS_TENSILE_LIBPATH=/opt/dtk/tuning/IFB-fp8/library_gpu6

export SGLANG_USE_FP8_W8A8_MOE=1
export LIGHTOP_MQA_LOGITS_BETA=1

exec python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --trust-remote-code \
    --random-seed 648620208 \
    --chunked-prefill-size 8192 \
    --max-prefill-tokens 32768 \
    --host 0.0.0.0 \
    --port 8000 \
    --max-running-requests 32 \
    --disable-shared-experts-fusion \
    --disable-piecewise-cuda-graph \
    --disable-chunked-prefix-cache \
    --mem-fraction-static 0.80 \
    --context-length 1048576 \
    --page-size 64 \
    --dtype bfloat16 \
    --max-mamba-cache-size 320 \
    --mamba-scheduler-strategy extra_buffer \
    --tp-size 8 \
    --cuda-graph-max-bs-decode 40 \
    --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 12 16 24 32 \
    --attention-backend nsa \
    --nsa-prefill-backend flashmla_auto \
    --nsa-decode-backend flashmla_kv \
    --kv-cache-dtype fp8_e4m3 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 2 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 3 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --grammar-backend xgrammar \
    --glm-adaptive-max-tokens \
    --enable-cache-report \
    --enable-metrics \
    --tokenizer-worker-num=8 \
    --json-model-override-args '{"index_share_for_mtp_iteration": true}' \
    --enable-kda-replayssm-spec \
    2>&1 | tee "${RESULT_DIR}/ifb-fp8-$(date +%Y%m%d-%H%M%S).log"
```
