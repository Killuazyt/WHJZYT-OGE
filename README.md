# 王恒基 and 郑宇涛
使用了rschange的数据增强，迁移了farseg的思想并做了修改，感谢这2个项目
# S2B-FieldNet

第一届“东方航天港杯”开放地球引擎（OGE）应用创新大赛，赛道三，武汉一号耕地二值语义分割。参赛编号 **OGE2026-T0053**，团队 **满天下**。

模型使用 MiT-B2 编码器、全局上下文金字塔、带局部邻域支持的 FarSeg 场景关系、软边界监督和半分辨率细化。最终选用模型在固定 seed 42 划分的 180 张验证图上取得 **85.9751% mIoU**，最佳轮为第 63 轮。

## 环境配置

推荐 Python 3.11、PyTorch 2.5.1、torchvision 0.20.1 和 CUDA 12.1。在解压目录执行以下命令。

```bash
conda create -n s2b-fieldnet python=3.11 -y
conda activate s2b-fieldnet
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
```

训练和推理默认使用 CUDA。使用 CPU 时，将 PyTorch 安装命令中的 `cu121` 改为 `cpu`，并在运行入口中传入 `--device cpu`。权重保存在本地，运行阶段无需联网。

## 训练与微调

准备官方数据目录 `datasets/train/images/` 和 `datasets/train/masks/`。影像以三波段 UInt16 TIFF 存放，掩膜为同名 512×512 单波段 UInt8 TIFF，类别为 0 背景、1 耕地。默认使用 `config/split.json` 中的 720/180 划分。自定义数据可用 `--split` 指定 JSON，其中 `version` 为 `1`，`train` 和 `validation` 分别是互不重叠的文件名列表，合计覆盖全部影像与掩膜。

```bash
python -m src.train --data-root ../datasets --output-dir ./runs/s2b
```

训练使用包内 NVIDIA MiT-B2 预训练权重初始化编码器，在训练划分拟合 RRN，按验证 mIoU 保存 `runs/s2b/best.pt`。默认训练 100 轮，批量大小 8。可在 `config/train.json` 调整超参数，也可通过 `--epochs`、`--warmup-epochs`、`--batch-size` 和 `--workers` 覆盖对应值。输出目录需为新路径。微调已有的 S2B-FieldNet 分割权重时，加 `--checkpoint /path/to/best.pt`，并指定一个新的输出目录。

## 标准推理

将待推理的影像放入 `test_dataset/test/images/`，再将 `--input_dataset` 指向 `test_dataset`。源码包随附 MiT-B2 预训练权重。推理需要训练生成的 `best.pt` 或另行提供的 S2B-FieldNet 分割 checkpoint。

```bash
python -m src.infer --checkpoint ./runs/s2b/best.pt --input_dataset ./test_dataset --output_dir ./predictions
```

输出目录直接生成同名 `.tif` 掩膜，保留影像尺寸和地理参考。输出为单波段 UInt8，0 表示背景，1 表示耕地，阈值为 0.5。推理沿用 checkpoint 中的 RRN 统计量，输入只需影像文件。重复运行请使用新的输出目录。

## Docker


```bash
docker build -t s2b-fieldnet:source .
docker run --rm --gpus 1 --network none \
  --mount type=bind,source=/absolute/path/best.pt,target=/weights/best.pt,readonly \
  --mount type=bind,source=/absolute/path/test_dataset,target=/dataset,readonly \
  --mount type=bind,source=/absolute/path/predictions,target=/output \
  s2b-fieldnet:source --checkpoint /weights/best.pt --input_dataset /dataset --output_dir /output
```

## 数据与预训练来源

本研究所使用的语义分割样本数据来源于 OGE 平台，版权归原作者所有。[OGE 平台](http://openge.org.cn/)

预训练权重来自 NVIDIA `mit-b2`，固定版本 `3bb39e8739149c3777d0325349b2a6c32c6413db`，SHA-256 为 `4500b5665471b593e6757e15bcca5034f433fe3902fe8ec2b7230774a57f264f`。权重适用于非商业研究和评估。[NVIDIA MiT-B2](https://huggingface.co/nvidia/mit-b2/tree/3bb39e8739149c3777d0325349b2a6c32c6413db)
