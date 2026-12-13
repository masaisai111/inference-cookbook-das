# GLM-5.3-Flash-W8A8-INT8 · BW1000 mlx

模型权重见 [hygon/GLM-5.3-Flash-W8A8-INT8](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-W8A8-INT8)。

将各命令块中的 `.example` 地址替换为实际节点地址。从仓库根目录启动，或设置 `GLM53_CONFIG_DIR` 指向容器中的配置目录。各命令块可单独保存为 Bash 脚本。

本组拓扑文件包括 [topo.config](../configs/glm-5.3-flash/bw1000-mlx/topo.config) 和 [topo_mooncake.json](../configs/glm-5.3-flash/bw1000-mlx/topo_mooncake.json)。

先启动 Mooncake Master 和 Store。两份拓扑文件中的 PCI 地址和设备映射应与当前机器一致。

Encoder 与 P/D 的网卡分配不同，使用拓扑前分别核对。

EPD 先启动 Encoder，再启动 Prefill 和 Decode，后端就绪后启动 Router。IFB 运行单节点启动命令。

## EPD

### Mooncake Master

```bash
#!/usr/bin/env bash
set -euo pipefail

export NODE_IP=prefill.example
export SOCKET_IFNAME=ens61f0np0
export IB_DEVICES=mlx5_0,mlx5_2,mlx5_4,mlx5_8
GPU_NUMA=(0 0 1 1 2 2 3 3)
export PD_IB_DEVICES=mlx5_0

# 本节点配置
#!/usr/bin/env bash

_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export M_HOST=$P_HOST

export WORK_DIR="$_CFG_DIR"
export MODEL_PATH=/models/GLM-5.3-Flash-W8A8-INT8
export BASE_URL=http://127.0.0.1:31025

export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_IB_HCA="=${IB_DEVICES//,/:1,}:1"
export NCCL_IB_GID_INDEX=3
export ROCSHMEM_IB_GID_INDEX=3
export MC_IB_GID_INDEX=3

export IB_DEVICES=$PD_IB_DEVICES
export MC_ALLOWED_IBV_DEVICES=$IB_DEVICES
export MOONCAKE_DEVICE=$IB_DEVICES
export RESULT_DIR="${WORK_DIR}/log/node1"
mkdir -p "$RESULT_DIR"

export NODE_IP="${NODE_IP:-${M_HOST}}"
export MASTER_BIND_HOST="${MASTER_BIND_HOST:-$NODE_IP}"
export MASTER_PORT="${MASTER_PORT:-50156}"
export MASTER_METRICS_PORT="${MASTER_METRICS_PORT:-9014}"
export METADATA_BIND_HOST="${METADATA_BIND_HOST:-$NODE_IP}"
export METADATA_PORT="${METADATA_PORT:-8095}"
export CLIENT_TTL="${CLIENT_TTL:-60}"
export RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${RESULT_DIR}/master"

exec mooncake_master \
  --rpc_address="$MASTER_BIND_HOST" \
  --rpc_port="$MASTER_PORT" \
  --metrics_port="$MASTER_METRICS_PORT" \
  --enable_http_metadata_server=true \
  --http_metadata_server_host="$METADATA_BIND_HOST" \
  --http_metadata_server_port="$METADATA_PORT" \
  --client_ttl="$CLIENT_TTL" \
  --logtostderr=true \
  --minloglevel=0 \
  2>&1 | tee "${RESULT_DIR}/master/master_${RUN_TS}.log"
```

### Mooncake Store

```bash
#!/usr/bin/env bash
export GLM53_CONFIG_DIR="${GLM53_CONFIG_DIR:-$PWD/docs/model-deployment/sglang/configs/glm-5.3-flash}"
set -euo pipefail

export NODE_IP=prefill.example
export SOCKET_IFNAME=ens61f0np0
export IB_DEVICES=mlx5_0,mlx5_2,mlx5_4,mlx5_8
GPU_NUMA=(0 0 1 1 2 2 3 3)
export PD_IB_DEVICES=mlx5_0

# 本节点配置
#!/usr/bin/env bash

_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export M_HOST=$P_HOST

export WORK_DIR="$_CFG_DIR"
export MODEL_PATH=/models/GLM-5.3-Flash-W8A8-INT8
export TOPO_MOONCAKE="${GLM53_CONFIG_DIR}/bw1000-mlx/topo_mooncake.json"
export BASE_URL=http://127.0.0.1:31025

export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_IB_HCA="=${IB_DEVICES//,/:1,}:1"
export NCCL_IB_GID_INDEX=3
export ROCSHMEM_IB_GID_INDEX=3
export MC_IB_GID_INDEX=3

export IB_DEVICES=$PD_IB_DEVICES
export MC_ALLOWED_IBV_DEVICES=$IB_DEVICES
export MOONCAKE_DEVICE=$IB_DEVICES
export RESULT_DIR="${WORK_DIR}/log/node1"
mkdir -p "$RESULT_DIR"

export NODE_IP="${NODE_IP:-${M_HOST}}"
export MASTER_HOST="${MASTER_HOST:-${M_HOST}}"
export MASTER_PORT="${MASTER_PORT:-50156}"
export METADATA_PORT="${METADATA_PORT:-8095}"

export STORE_BIND_HOST="${STORE_BIND_HOST:-$NODE_IP}"
export STORE_PORT="${STORE_PORT:-50052}"
export STORE_HTTP_PORT="${STORE_HTTP_PORT:-9300}"
export STORE_GLOBAL_SEGMENT_SIZE="${STORE_GLOBAL_SEGMENT_SIZE:-100gb}"
export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-rdma}"
export RDMA_DEVICES="${RDMA_DEVICES:-${IB_DEVICES}}"
export MC_ALLOWED_IBV_DEVICES="${MC_ALLOWED_IBV_DEVICES:-$RDMA_DEVICES}"
export MC_ENABLE_DEST_DEVICE_AFFINITY="${MC_ENABLE_DEST_DEVICE_AFFINITY:-1}"
export MC_IB_GID_INDEX="${MC_IB_GID_INDEX:-3}"
export MC_IB_PCI_RELAXED_ORDERING="${MC_IB_PCI_RELAXED_ORDERING:-0}"
export RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
export MC_MS_AUTO_DISC=1
export MC_CUSTOM_TOPO_JSON=${TOPO_MOONCAKE}

mkdir -p "${RESULT_DIR}/store/prefill"

exec env -u MC_FORCE_TCP -u LD_PRELOAD mooncake_client \
  --host="$STORE_BIND_HOST" \
  --port="$STORE_PORT" \
  --master_server_address="$MASTER_HOST:$MASTER_PORT" \
  --metadata_server="http://$MASTER_HOST:$METADATA_PORT/metadata" \
  --protocol="$MOONCAKE_PROTOCOL" \
  --device_names="$RDMA_DEVICES" \
  --global_segment_size="$STORE_GLOBAL_SEGMENT_SIZE" \
  --enable_http_server=true \
  --http_port="$STORE_HTTP_PORT" \
  2>&1 | tee "${RESULT_DIR}/store/prefill/store_${RUN_TS}.log"
```

### Encoder

```bash
#!/usr/bin/env bash
export GLM53_CONFIG_DIR="${GLM53_CONFIG_DIR:-$PWD/docs/model-deployment/sglang/configs/glm-5.3-flash}"

export NODE_IP=encoder.example
export SOCKET_IFNAME=ens66f0np0
export IB_DEVICES=mlx5_2,mlx5_4,mlx5_6,mlx5_8
GPU_NUMA=(3 1 1 0 7 5 5 4)
export ENCODER_GPU=1
export PD_IB_DEVICES=mlx5_2

# 本节点配置
#!/usr/bin/env bash

_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export M_HOST=$P_HOST

export WORK_DIR="$_CFG_DIR"
export MODEL_PATH=/models/GLM-5.3-Flash-W8A8-INT8
export TOPO_FILE="${GLM53_CONFIG_DIR}/bw1000-mlx/topo.config"
export BASE_URL=http://127.0.0.1:31025

export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_IB_HCA="=${IB_DEVICES//,/:1,}:1"
export NCCL_IB_GID_INDEX=3
export ROCSHMEM_IB_GID_INDEX=3
export MC_IB_GID_INDEX=3

export IB_DEVICES=$PD_IB_DEVICES
export MC_ALLOWED_IBV_DEVICES=$IB_DEVICES
export MOONCAKE_DEVICE=$IB_DEVICES
export RESULT_DIR="${WORK_DIR}/log/node4"
mkdir -p "$RESULT_DIR"

export PYTHONPYCACHEPREFIX=/tmp/glm53-encoder-pycache
cd ${WORK_DIR}
set -eo pipefail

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
export SGLANG_ENCODER_GLM_VIDEO_DECODE_WORKERS=4
export SGLANG_VLM_MAX_PATCHES_PER_VIT=10000
export SGLANG_VLM_MAX_IMAGES_PER_VIT=40

export MOONCAKE_PROTOCOL=rdma
export SGLANG_MC_RDMA_POOL_MAX_MB=4096
export MC_TCP_ENABLE_CONNECTION_POOL=true
export MC_ENABLE_DEST_DEVICE_AFFINITY=1

export MODEL_PATH=${MODEL_PATH}
export SERVED_MODEL_NAME=glm-vlm-epd
export ENCODER_TP=1
export HIP_VISIBLE_DEVICES=${ENCODER_GPU}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
export ENCODER_MEM_FRACTION=0.60
export ENCODER_TRANSFER_BACKEND=mooncake
export EPD_RDMA_DEVICES=${IB_DEVICES}
export ROCSHMEM_TOPO_FILE_FORCE=${TOPO_FILE}

export NCCL_SOCKET_IFNAME=${SOCKET_IFNAME}
export GLOO_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}
export GPU_MAX_HW_QUEUES=3

python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --tp ${ENCODER_TP} \
    --served-model-name ${SERVED_MODEL_NAME} \
    --host 0.0.0.0 \
    --port "${ENCODER_PORT:-18080}" \
    --trust-remote-code \
    --encoder-only \
    --encoder-transfer-backend ${ENCODER_TRANSFER_BACKEND} \
    --disaggregation-ib-device ${EPD_RDMA_DEVICES} \
    --dtype bfloat16 \
    --enable-metrics \
    --mm-attention-backend fa3 \
    --mem-fraction-static ${ENCODER_MEM_FRACTION} \
    --watchdog-timeout 3600000 \
    --disable-radix-cache \
    --enable-prefix-mm-cache \
    --image-processor-backend=pil \
    2>&1 | tee "${RESULT_DIR}/encoder-$(date +%Y%m%d-%H%M%S).log"
```

### Prefill

```bash
#!/usr/bin/env bash
export GLM53_CONFIG_DIR="${GLM53_CONFIG_DIR:-$PWD/docs/model-deployment/sglang/configs/glm-5.3-flash}"

export NODE_IP=prefill.example
export SOCKET_IFNAME=ens61f0np0
export IB_DEVICES=mlx5_0,mlx5_2,mlx5_4,mlx5_8
GPU_NUMA=(0 0 1 1 2 2 3 3)
export PD_IB_DEVICES=mlx5_0

# 本节点配置
#!/usr/bin/env bash

_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export M_HOST=$P_HOST

export WORK_DIR="$_CFG_DIR"
export MODEL_PATH=/models/GLM-5.3-Flash-W8A8-INT8
export TOPO_FILE="${GLM53_CONFIG_DIR}/bw1000-mlx/topo.config"
export EP_CONFIG="${GLM53_CONFIG_DIR}/ep_config.json"
export BASE_URL=http://127.0.0.1:31025

export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_IB_HCA="=${IB_DEVICES//,/:1,}:1"
export NCCL_IB_GID_INDEX=3
export ROCSHMEM_IB_GID_INDEX=3
export MC_IB_GID_INDEX=3

export IB_DEVICES=$PD_IB_DEVICES
export MC_ALLOWED_IBV_DEVICES=$IB_DEVICES
export MOONCAKE_DEVICE=$IB_DEVICES
export RESULT_DIR="${WORK_DIR}/log/node1"
mkdir -p "$RESULT_DIR"
set -eo pipefail

unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_SIMULATED_EXPERT_BALANCE
export SGLANG_HCU_SPEC_ASYNC_SCHEDULING=1
ulimit -s 67108864
export ROCSHMEM_TOPO_FILE_FORCE=${TOPO_FILE}
unset NCCL_MIN_NCHANNELS
unset NCCL_MAX_NCHANNELS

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
export SGLANG_ASSIGN_EXTEND_CACHE_LOCS=1
export SGLANG_ASSIGN_REQ_TO_TOKEN_POOL=1
export SGLANG_GET_LAST_LOC=1
export SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON=1

export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export HIP_GRAPH_USE_CMD_CACHE=0
export SGLANG_ROCM_USE_AITER_TILELANG_MHC=1
export SGLANG_OPT_USE_TILELANG_MHC_PRE=1
export SGLANG_OPT_USE_TILELANG_MHC_POST=1
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=0

export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_MAX_NUM_CONTEXTS=60
export ROCSHMEM_ALLOWED_IBV_DEVICES=${IB_DEVICES}
export SGLANG_USE_DEEPGEMM_MOE=1
export SGLANG_INT8_DEEPGEMM_ASM=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_REUSE_W8A8_INT8_EP_MOE_WORKSPACE=0
export SGLANG_DSA_HCU_MQA_LOGITS_WORKSPACE_GB=1
export SGLANG_ENABLE_LOGITS_PROCESSER_CHUNK=1
export SGLANG_LOGITS_PROCESSER_CHUNK_SIZE=1024
export SGLANG_USE_AITER_CHUNK_GATED_DELTA_H_HIP=1
export SGLANG_USE_FUSED_RMS_QUANT=1
export SGLANG_USE_FUSED_SILU_MUL_QUANT=1
export SGLANG_USE_LIGHTOP_PREFILL_DEQUANT=1
export SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT=1
export SGLANG_DSA_KPOOL_AITER_TOPK=1
export SGLANG_KERNEL_KPOOL_TOPK_SORT_WRITEBACK=1
export SGLANG_USE_HICACHE_OPTIMIZATION_KERNEL=1
export MC_ENABLE_DEST_DEVICE_AFFINITY=1

export SGLANG_SCHEDULER_MAX_RECV_PER_POLL=8
export SGLANG_UVICORN_WORKER_STARTUP_TIMEOUT=1800
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=600
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800
export SGLANG_TIMEOUT_KEEP_ALIVE=120

export MOONCAKE_LOCAL_HOSTNAME=${P_HOST}
export MOONCAKE_TE_META_DATA_SERVER=http://${M_HOST}:8095/metadata
export MOONCAKE_MASTER=${M_HOST}:50156
export MOONCAKE_PROTOCOL=rdma
export MOONCAKE_GLOBAL_SEGMENT_SIZE=0GB
export MOONCAKE_CHECK_SERVER=0
export SGLANG_KV_LAYOUT_HCU_FA=0
export MOONCAKE_STANDALONE_STORAGE=0

export SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
export PYTHONPYCACHEPREFIX=/tmp/sglang-pycache-main_glm53_flash_feature_cleanup

cd ${WORK_DIR}
ENCODER_ARGS=(--language-only --encoder-urls http://${E_HOST}:18080 --encoder-transfer-backend mooncake)
unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_SIMULATED_EXPERT_BALANCE

exec python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --served-model-name GLM-5.3-Flash-W8A8-INT8 \
    --trust-remote-code \
    "${ENCODER_ARGS[@]}" \
    --host ${P_HOST} \
    --port 8080 \
    --random-seed 42 \
    --context-length 1048576 \
    --chunked-prefill-size 32768 \
    --max-prefill-tokens 32768 \
    --disable-shared-experts-fusion \
    --cuda-graph-backend-prefill disabled \
    --disable-chunked-prefix-cache \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device ${IB_DEVICES} \
    --mem-fraction-static 0.85 \
    --mamba-full-memory-ratio 0.9 \
    --max-mamba-cache-size 96 \
    --mamba-radix-cache-strategy extra_buffer \
    --page-size 64 \
    --cuda-graph-backend-decode disabled \
    --tp-size 8 \
    --ep-size 8 \
    --attn-cp-size 8 \
    --enable-prefill-cp \
    --max-running-requests 16 \
    --cp-strategy interleave \
    --moe-a2a-backend deepep \
    --deepep-mode normal \
    --attention-backend dsa \
    --dsa-prefill-backend flashmla_sparse \
    --dsa-decode-backend flashmla_kv \
    --kv-cache-dtype fp8_e4m3 \
    --quantization w8a8_int8 \
    --enable-dsa-cache-layer-split \
    --mla-kv-prefetch-ring-size 1 \
    --numa-node "${GPU_NUMA[@]}" \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --grammar-backend xgrammar \
    --glm-adaptive-max-tokens \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6 \
    --enable-cache-report \
    --enable-metrics \
    --tokenizer-worker-num=8 \
    --json-model-override-args '{"index_share_for_mtp_iteration": true}' \
    --deepep-config ${EP_CONFIG} \
    --enable-unified-cache-external-linker \
    --unified-cache-external-linker-backend mooncake \
    2>&1 | tee -a "${RESULT_DIR}/prefill-$(date +%Y%m%d-%H%M%S).log"
```

### Decode rank 0

```bash
#!/usr/bin/env bash
export GLM53_CONFIG_DIR="${GLM53_CONFIG_DIR:-$PWD/docs/model-deployment/sglang/configs/glm-5.3-flash}"

export NODE_IP=decode-rank0.example
export SOCKET_IFNAME=ens61f0np0
export IB_DEVICES=mlx5_0,mlx5_2,mlx5_4,mlx5_8
GPU_NUMA=(0 0 0 0 1 1 1 1)
export PD_IB_DEVICES=mlx5_0

# 本节点配置
#!/usr/bin/env bash

_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export M_HOST=$P_HOST

export WORK_DIR="$_CFG_DIR"
export MODEL_PATH=/models/GLM-5.3-Flash-W8A8-INT8
export TOPO_FILE="${GLM53_CONFIG_DIR}/bw1000-mlx/topo.config"
export BASE_URL=http://127.0.0.1:31025

export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_IB_HCA="=${IB_DEVICES//,/:1,}:1"
export NCCL_IB_GID_INDEX=3
export ROCSHMEM_IB_GID_INDEX=3
export MC_IB_GID_INDEX=3

export IB_DEVICES=$PD_IB_DEVICES
export MC_ALLOWED_IBV_DEVICES=$IB_DEVICES
export MOONCAKE_DEVICE=$IB_DEVICES
export RESULT_DIR="${WORK_DIR}/log/node2"
mkdir -p "$RESULT_DIR"
set -eo pipefail

export PYTHONPYCACHEPREFIX=/tmp/glm53-pycache-fixed4
export SGLANG_ENABLE_RUNTIME_FAST_PATH=1
export SGLANG_HCU_SPEC_ASYNC_SCHEDULING=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_NSA_FUSE_TOPK=1
export ROCSHMEM_TOPO_FILE_FORCE=${TOPO_FILE}
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export SGLANG_DSA_FUSE_TOPK=1

unset SGLANG_KERNEL_API_LOGLEVEL
unset SGLANG_KERNEL_API_LOGDEST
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
export W8A8_SUPPORT_METHODS=3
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

export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_MAX_NUM_CONTEXTS=96
export ROCSHMEM_HEAP_SIZE=1073741824
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=96
export ROCSHMEM_ALLOWED_IBV_DEVICES=${IB_DEVICES}
export ROCSHMEM_IB_GID_INDEX=3
export DEEPEP_ENABLE_LL_LAYERED_OPT=1

export SGLANG_USE_DEEPGEMM_MOE=1
export SGLANG_INT8_DEEPGEMM_ASM=1
export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1
export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1
export SGLANG_DSA_ENABLE_MTP_PRECOMPUTE_METADATA=0
export SGLANG_USE_LEGACY_FUSED_RMS_QUANT=0
export SGLANG_USE_FUSED_RMS_QUANT=1
export SGLANG_USE_FUSED_SILU_MUL_QUANT=1
export SGLANG_DSA_KPOOL_LIGHTOP_TOPK=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_USE_LIGHTOP_PREFILL_DEQUANT=1
export SGLANG_REUSE_W8A8_INT8_EP_MOE_WORKSPACE=65536
export SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER=1
export SGLANG_USE_AITER_CHUNK_GATED_DELTA_H_HIP=1
export SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT=1
export MC_ENABLE_DEST_DEVICE_AFFINITY=1

export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
export HSA_USE_SVM=0
export SGLANG_KDA_USE_TILELANG_VERIFY=1
export SGLANG_TIMEOUT_KEEP_ALIVE=120

cd ${WORK_DIR}
ENCODER_ARGS=(--language-only --encoder-urls http://${E_HOST}:18080 --encoder-transfer-backend mooncake)
unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_SIMULATED_EXPERT_BALANCE

exec python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --served-model-name GLM-5.3-Flash-W8A8-INT8 \
    --trust-remote-code \
    "${ENCODER_ARGS[@]}" \
    --random-seed 648620208 \
    --nnodes 2 \
    --node-rank 0 \
    --host ${D0_HOST} \
    --port 8080 \
    --dist-init-addr ${D0_HOST}:20000 \
    --max-running-requests 128 \
    --disable-shared-experts-fusion \
    --disable-piecewise-cuda-graph \
    --disable-chunked-prefix-cache \
    --disable-radix-cache \
    --cuda-graph-bs 1 2 3 4 5 6 7 8 \
    --mem-fraction-static 0.80 \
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
    --quantization w8a8_int8 \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device ${IB_DEVICES} \
    --disaggregation-mode decode \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --grammar-backend xgrammar \
    --glm-adaptive-max-tokens \
    --enable-cache-report \
    --enable-metrics \
    --tokenizer-worker-num=16 \
    --json-model-override-args '{"index_share_for_mtp_iteration": true}' \
    --numa-node "${GPU_NUMA[@]}" \
    --enable-kda-replayssm-spec \
    2>&1 | tee "${RESULT_DIR}/decoder-1-$(date +%Y%m%d-%H%M%S).log"
```

### Decode rank 1

```bash
#!/usr/bin/env bash
export GLM53_CONFIG_DIR="${GLM53_CONFIG_DIR:-$PWD/docs/model-deployment/sglang/configs/glm-5.3-flash}"

export NODE_IP=decode-rank1.example
export SOCKET_IFNAME=ens61f0np0
export IB_DEVICES=mlx5_0,mlx5_2,mlx5_4,mlx5_8
GPU_NUMA=(0 0 0 0 1 1 1 1)
export PD_IB_DEVICES=mlx5_0

# 本节点配置
#!/usr/bin/env bash

_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export M_HOST=$P_HOST

export WORK_DIR="$_CFG_DIR"
export MODEL_PATH=/models/GLM-5.3-Flash-W8A8-INT8
export TOPO_FILE="${GLM53_CONFIG_DIR}/bw1000-mlx/topo.config"
export BASE_URL=http://127.0.0.1:31025

export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_IB_HCA="=${IB_DEVICES//,/:1,}:1"
export NCCL_IB_GID_INDEX=3
export ROCSHMEM_IB_GID_INDEX=3
export MC_IB_GID_INDEX=3

export IB_DEVICES=$PD_IB_DEVICES
export MC_ALLOWED_IBV_DEVICES=$IB_DEVICES
export MOONCAKE_DEVICE=$IB_DEVICES
export RESULT_DIR="${WORK_DIR}/log/node3"
mkdir -p "$RESULT_DIR"
set -eo pipefail

export PYTHONPYCACHEPREFIX=/tmp/glm53-pycache-fixed4
export SGLANG_ENABLE_RUNTIME_FAST_PATH=1
export SGLANG_HCU_SPEC_ASYNC_SCHEDULING=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_NSA_FUSE_TOPK=1
export ROCSHMEM_TOPO_FILE_FORCE=${TOPO_FILE}
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export SGLANG_DSA_FUSE_TOPK=1

unset SGLANG_KERNEL_API_LOGLEVEL
unset SGLANG_KERNEL_API_LOGDEST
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
export W8A8_SUPPORT_METHODS=3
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

export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_MAX_NUM_CONTEXTS=96
export ROCSHMEM_HEAP_SIZE=1073741824
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=96
export ROCSHMEM_ALLOWED_IBV_DEVICES=${IB_DEVICES}
export DEEPEP_ENABLE_LL_LAYERED_OPT=1
export ROCSHMEM_IB_GID_INDEX=3

export SGLANG_USE_DEEPGEMM_MOE=1
export SGLANG_INT8_DEEPGEMM_ASM=1
export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1
export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1
export SGLANG_DSA_ENABLE_MTP_PRECOMPUTE_METADATA=0
export SGLANG_USE_LEGACY_FUSED_RMS_QUANT=0
export SGLANG_USE_FUSED_RMS_QUANT=1
export SGLANG_USE_FUSED_SILU_MUL_QUANT=1
export SGLANG_DSA_KPOOL_LIGHTOP_TOPK=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_USE_LIGHTOP_PREFILL_DEQUANT=1
export SGLANG_REUSE_W8A8_INT8_EP_MOE_WORKSPACE=65536
export SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER=1
export SGLANG_USE_AITER_CHUNK_GATED_DELTA_H_HIP=1
export SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT=1
export MC_ENABLE_DEST_DEVICE_AFFINITY=1

export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
export HSA_USE_SVM=0
export SGLANG_KDA_USE_TILELANG_VERIFY=1
export SGLANG_TIMEOUT_KEEP_ALIVE=120

cd ${WORK_DIR}
ENCODER_ARGS=(--language-only --encoder-urls http://${E_HOST}:18080 --encoder-transfer-backend mooncake)
unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_SIMULATED_EXPERT_BALANCE

exec python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --served-model-name GLM-5.3-Flash-W8A8-INT8 \
    --trust-remote-code \
    "${ENCODER_ARGS[@]}" \
    --random-seed 648620208 \
    --nnodes 2 \
    --node-rank 1 \
    --host ${D1_HOST} \
    --port 8080 \
    --dist-init-addr ${D0_HOST}:20000 \
    --max-running-requests 128 \
    --disable-shared-experts-fusion \
    --disable-piecewise-cuda-graph \
    --disable-chunked-prefix-cache \
    --disable-radix-cache \
    --cuda-graph-bs 1 2 3 4 5 6 7 8 \
    --mem-fraction-static 0.80 \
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
    --quantization w8a8_int8 \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device ${IB_DEVICES} \
    --disaggregation-mode decode \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --grammar-backend xgrammar \
    --glm-adaptive-max-tokens \
    --enable-cache-report \
    --enable-metrics \
    --tokenizer-worker-num=16 \
    --json-model-override-args '{"index_share_for_mtp_iteration": true}' \
    --numa-node "${GPU_NUMA[@]}" \
    --enable-kda-replayssm-spec \
    2>&1 | tee "${RESULT_DIR}/decoder-2-$(date +%Y%m%d-%H%M%S).log"
```

### Router

```bash
#!/usr/bin/env bash

export NODE_IP=encoder.example
export SOCKET_IFNAME=ens66f0np0
export IB_DEVICES=mlx5_2,mlx5_4,mlx5_6,mlx5_8
GPU_NUMA=(3 1 1 0 7 5 5 4)
export ENCODER_GPU=1
export PD_IB_DEVICES=mlx5_2

# 本节点配置
#!/usr/bin/env bash

_CFG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export E_HOST=encoder.example
export P_HOST=prefill.example
export D0_HOST=decode-rank0.example
export D1_HOST=decode-rank1.example
export M_HOST=$P_HOST

export WORK_DIR="$_CFG_DIR"
export MODEL_PATH=/models/GLM-5.3-Flash-W8A8-INT8
export BASE_URL=http://127.0.0.1:31025

export NCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export NCCL_IB_HCA="=${IB_DEVICES//,/:1,}:1"
export NCCL_IB_GID_INDEX=3
export ROCSHMEM_IB_GID_INDEX=3
export MC_IB_GID_INDEX=3

export IB_DEVICES=$PD_IB_DEVICES
export MC_ALLOWED_IBV_DEVICES=$IB_DEVICES
export MOONCAKE_DEVICE=$IB_DEVICES
export RESULT_DIR="${WORK_DIR}/log/node4"
mkdir -p "$RESULT_DIR"
set -euo pipefail
cd /tmp

export NO_PROXY='*'
export no_proxy='*'

exec python3 -m sglang_router.launch_router \
    --host 0.0.0.0 \
    --port 31025 \
    --prometheus-port 11025 \
    --pd-disaggregation \
    --prefill http://${P_HOST}:8080 8998 \
    --decode http://${D0_HOST}:8080 \
    --policy cache_aware \
    --request-timeout-secs 72000 \
    --worker-startup-timeout-secs 3600 \
    --disable-retries \
    --max-payload-size 536870912
```
