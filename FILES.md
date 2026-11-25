# FILES.md

| Path | Type | Description |
| --- | --- | --- |
| README.md | FILE | 项目环境配置、训练、推理与 Docker 运行指引 |
| FILES.md | FILE | 目录与代码文件结构说明 |
| Dockerfile | FILE | S2B-FieldNet 镜像构建配置和推理入口 |
| .dockerignore | FILE | 构建上下文文件范围 |
| requirements.txt | FILE | Python 依赖清单，PyTorch 安装方式见 README.md |
| src/ | DIR | 核心模型、数据和运行入口 |
| src/__init__.py | FILE | Python 包入口 |
| src/infer.py | FILE | 标准测试集推理和 UInt8 TIFF 写出 |
| src/train.py | FILE | 重训与微调，按验证 mIoU 导出最佳权重 |
| src/dataset.py | FILE | TIFF 配对读取、RRN 和成对增强 |
| src/model.py | FILE | S2B-FieldNet 网络定义与 MiT-B2 初始化 |
| src/farseg.py | FILE | 带局部邻域支持的多尺度场景关系模块 |
| src/boundary.py | FILE | 细节提取、软边界监督与半分辨率细化 |
| models/ | DIR | MiT-B2 预训练资源 |
| models/mit-b2/config.json | FILE | NVIDIA MiT-B2 上游配置 |
| models/mit-b2/pytorch_model.bin | FILE | NVIDIA MiT-B2 ImageNet 预训练权重 |
| config/ | DIR | 超参数、固定数据划分与推理配置 |
| config/train.json | FILE | 训练超参数 |
| config/inference.json | FILE | 默认阈值和推理数值设置 |
| config/split.json | FILE | seed 42 固定训练和验证划分，含文件校验值 |
| licenses/ | DIR | 第三方许可与署名 |
| licenses/NVIDIA-SegFormer.txt | FILE | NVIDIA SegFormer 许可 |

