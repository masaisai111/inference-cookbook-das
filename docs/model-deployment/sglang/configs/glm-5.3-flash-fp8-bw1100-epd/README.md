# GLM-5.3-Flash FP8 在 BW1100 上的 EPD 部署

Encoder、Prefill 和 Decode 共用 [hygon/GLM-5.3-Flash-Channel-FP8-w8a8](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-Channel-FP8-w8a8) 权重。将本目录复制到四台节点，在测试所用的 SGLang HCU 环境中执行以下命令。

## 准备配置

- 在每台节点设置 `E_HOST`、`P_HOST`、`D0_HOST`、`D1_HOST`，填写对应节点互相可达的地址。
- 按环境检查 [config.sh](config.sh) 里的 `MODEL_PATH`、`IB_DEVICES`、`SOCKET_IFNAME` 和 `NUMA_NODES`。默认权重挂载点为 `/models/GLM-5.3-Flash-Channel-FP8-w8a8`，网卡为 mlx。
- 保留 [ep_config.json](ep_config.json) 和 `config.sh` 在同一目录。Prefill 通过 `--deepep-config` 读取其中的 `normal_dispatch` 和 `normal_combine` 参数。

## 启动顺序

| 角色 | 节点 | 并行配置 | 命令 |
| --- | --- | --- | --- |
| Encoder | `E_HOST` | 默认 TP1，1 卡 | `bash encoder.sh` |
| Prefill | `P_HOST` | TP8、EP8，8 卡 | `bash prefill.sh` |
| Decode rank 0 | `D0_HOST` | TP16、DP16、EP16 的 rank 0，8 卡 | `bash d1.sh` |
| Decode rank 1 | `D1_HOST` | TP16、DP16、EP16 的 rank 1，8 卡 | `bash d2.sh` |
| Router | `P_HOST` | 对外提供 API | `bash router.sh` |

Encoder 就绪后启动 Prefill 和两台 Decode，两个 Decode rank 使用同一个分布式地址。Prefill 和 Decode 就绪后启动 Router。客户端指向 Router 的 31025 端口，使用模型名 `GLM-5.3-Flash-Channel-FP8-w8a8`。各进程日志写到此目录的 `log/` 下。
