`0.28.1` 的镜像地址均为模拟示例。其他版本的网卡类型未记录，以 `—` 标示。

| 框架 | 版本号 | 适用硬件 | 网卡类型 | 推荐镜像 |
| --- | --- | --- | --- | --- |
| vLLM | 0.15 | BW1100 / BW1000 / K100_AI | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.15.1-ubuntu22.04-dtk26.04-py3.10` |
| vLLM | 0.18 | BW1100 / BW1000 / K100_AI | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.18.1-ubuntu22.04-dtk26.04-py3.10` |
| vLLM | 0.18-hotfix | BW1100 / BW1000 / K100_AI | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/custom:vllm0.18.1-hotfix-ubuntu22.04-dtk2604-py3.10` |
| vLLM | 0.21 | BW1100 / BW1000 / K100_AI | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.21.0-ubuntu22.04-dtk2604-py3.10` |
| vLLM | <a id="vllm-0281-mlx"></a>0.28.1 | BW1100 / BW1000 / BW100 / K100_AI | mlx | `docker pull registry.example.com/hcu/admin/base/vllm:0.28.1-ubuntu22.04-dtk2604-py3.10-demo` |
| vLLM | <a id="vllm-0281-shca"></a>0.28.1 | BW1300 | shca | `docker pull registry.example.com/hcu/admin/base/vllm:0.28.1-ubuntu22.04-dtk2604-py3.10-demo` |
| vLLM | <a id="vllm-0281-shcasf_b075"></a>0.28.1 | BW1000 | shca(sf_b075) | `docker pull registry.example.com/hcu/admin/base/vllm:0.28.1-ubuntu22.04-dtk2604-py3.10-sf_b075-demo` |
| SGLang | 0.5.10 | BW1100 / BW1000 / K100_AI | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.10rc0-ubuntu22.04-dtk26.04-py3.10` |
| SGLang | 0.5.12 | BW1100 / BW1000 / K100_AI | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.12-ubuntu22.04-dtk2604-py3.10` |
| SGLang | 0.5.12 | scaleX40-3G | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.12-ubuntu22.04-dtk26041-py3.10-scalex40-sf_b020` |
| SGLang | 0.5.18 | BW1100 / BW1000 / BW100 / K100_AI | — | `docker pull harbor.sourcefind.cn:5443/hcu/admin/base/sglang:0.5.18-ubuntu22.04-dtk26041-py3.10` |

> **Tips：** 更多镜像获取可见：[SourceFind 开发者平台](https://developer.sourcefind.cn/servicelist)
