# GLM-5.3-Flash · SGLang

E、P、D 分别指 Encoder、Prefill 和 Decode。

## 测试环境

测试使用基于 SGLang 0.5.18 的 HCU 镜像。

- mlx `sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-20261210-1421-glm`
- shca `sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-sf_b075-20261210-1421-glm`

## 配置文件

- [ep_config.json](./configs/glm-5.3-flash/ep_config.json) 保存公共 DeepEP dispatch/combine 参数。

## 方案

| 模型权重 | 量化 | 硬件和网卡 | 部署方式 | 启动命令 |
| --- | --- | --- | --- | --- |
| [GLM-5.3-Flash-W8A8-INT8](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-W8A8-INT8) | INT8 | BW1100 mlx | 25 卡 EPD / 8 卡 IFB | [启动命令](./glm-5.3-flash/int8-bw1100-mlx.md) |
| [GLM-5.3-Flash-W8A8-INT8](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-W8A8-INT8) | INT8 | BW1000 mlx | 25 卡 EPD | [启动命令](./glm-5.3-flash/int8-bw1000-mlx.md) |
| [GLM-5.3-Flash-W8A8-INT8](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-W8A8-INT8) | INT8 | BW1000 shca | 25 卡 EPD | [启动命令](./glm-5.3-flash/int8-bw1000-shca.md) |
| [GLM-5.3-Flash-Channel-FP8-w8a8](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-Channel-FP8-w8a8) | FP8 | BW1100 mlx | 25 卡 EPD / 8 卡 IFB | [启动命令](./glm-5.3-flash/fp8-bw1100-mlx.md) |
| [GLM-5.3-Flash-W4A8-INT4](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-W4A8-INT4) | INT4 | BW1100 mlx | EPD Decode EP8 / EP16 | [启动命令](./glm-5.3-flash/int4-bw1100-mlx.md) |
| [GLM-5.3-Flash-W4A8-INT4](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-W4A8-INT4) | INT4 | BW1000 mlx | EPD Decode EP8 / EP16 | [启动命令](./glm-5.3-flash/int4-bw1000-mlx.md) |
| [GLM-5.3-Flash-W4A8-INT4](https://www.modelscope.cn/models/hygon/GLM-5.3-Flash-W4A8-INT4) | INT4 | BW1000 shca | EPD Decode EP8 / EP16 | [启动命令](./glm-5.3-flash/int4-bw1000-shca.md) |
