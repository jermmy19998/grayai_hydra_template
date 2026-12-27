<h1 align="center">GrayAI Hydra Template</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="setup.py"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="requirements.txt"><img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://pypi.org/project/grayai/0.14.0/"><img alt="GrayAI 0.14.0" src="https://img.shields.io/badge/GrayAI-0.14.0-52525b"></a>
  <a href="https://github.com/jermmy19998/grayai_hydra_template/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/jermmy19998/grayai_hydra_template/actions/workflows/test.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-22863a"></a>
</p>

用原生 PyTorch 训练图像分类模型。Hydra 组合实验配置，Hugging Face Accelerate 管理设备和多进程训练，[GrayAI](https://graymedicalcomputinglaboratory.github.io/Gray/) 提供权重保存、早停、日志和环境工具。模型和数据按 Module、DataModule 组织，无需安装 Lightning。

## 快速开始

在 Linux 或 WSL 的 Bash 中运行，建议使用 Python 3.12。GPU 用户请先安装与设备匹配的 PyTorch 和 torchvision。配置库的包名是 `hydra-core`，已在依赖清单中指定。

```bash
git clone https://github.com/jermmy19998/grayai_hydra_template.git
cd grayai_hydra_template
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py data=synthetic trainer=cpu trainer.max_epochs=1 logger=csv hydra.run.dir=logs/demo
```

这条命令用合成数据在 CPU 上训练一轮，无需下载数据集。打开 `logs/demo/metrics.json` 查看指标，`metrics.csv` 记录每轮训练和验证结果，`infer.csv` 记录训练后的测试集结果。

下面两条命令分别用最佳权重评估、从最后一轮恢复并训练到第 2 轮。

```bash
python src/eval.py data=synthetic ckpt_path=logs/demo/checkpoints/best.ckpt
python src/train.py data=synthetic trainer.max_epochs=2 ckpt_path=logs/demo/checkpoints/last.ckpt
```

运行 `python src/train.py` 使用 MNIST，首次运行会下载到 `data/`。训练、验证和测试分别使用 55,000、5,000 和 10,000 个样本。评估和续训时请沿用原实验的模型、数据配置和种子。

## Trainer 用法

在 [训练入口](src/train.py) 中，`cfg` 来自 [Hydra 训练配置](configs/train.yaml)。先创建 Trainer 初始化设备和随机种子，再实例化模型与数据模块。

```python
from hydra.utils import instantiate

from src.engine import Trainer

trainer = Trainer(cfg)
try:
    model = instantiate(cfg.model)
    datamodule = instantiate(cfg.data)
    trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)
    if cfg.infer:
        metrics = trainer.infer(ckpt_path=trainer.best_model_path)
finally:
    trainer.close()
```

`fit()` 已按配置执行验证。需要完整验证结果或逐样本预测时，在 `try` 内、`fit()` 之后按需调用下表中的方法。`finally` 确保训练失败时也能关闭日志记录器并释放 Accelerate 资源。

| 方法 | 用途 | 返回值 |
| --- | --- | --- |
| `fit()` | 训练并按配置验证、保存权重 | 训练和验证指标 |
| `trainer.validate(ckpt_path="best")` | 用最佳权重评估验证集 | `score, loss, logits, targets` |
| `infer()` | 在带标签的测试集上评估 | `infer/acc`、`infer/loss`、`infer/samples` |
| `trainer.predict(ckpt_path="best")` | 按数据集顺序收集模型输出 | 本例返回未归一化的 logits |

训练后默认执行 `infer()`，用 `infer=false` 跳过。只有本次训练保存了最佳权重才能传 `"best"`。省略 `ckpt_path` 会沿用当前权重。示例的 `predict_step` 接收图像和标签，使用无标签数据时需同步调整批次解包。

## 换成自己的任务

1. 在 [数据配置](configs/data/) 中设置 `_target_`，参考 [MNISTDataModule](src/data/mnist_datamodule.py) 实现 `setup(stage)` 以及各阶段的 DataLoader。
2. 在 [模型配置](configs/model/mnist.yaml) 中设置网络、损失、优化器和调度器。在 [MNISTModule](src/models/mnist_module.py) 中修改单批计算。当前示例使用单标签分类，验证和推理需要逐样本的损失和分数。
3. [Trainer](src/engine/trainer.py) 负责梯度更新、跨进程汇总和回调。更换指标时同步检查指标名称、监控方向与输出形状。

## 启动环境

启动训练或评估时，GrayAI 的 `activate_env()` 会在 Hydra 组合配置前读取项目根目录的可选 `.env`，已有环境变量优先。PyTorch 已在此之前导入，依赖导入时机的变量请在启动命令前设置。可在配置中使用 `${oc.env:MY_VAR}`。各进程分别加载，只有主进程显示加载计数。

主进程用 `get_environment_info()` 获取系统、Python、PyTorch、GrayAI、CUDA 和 GPU 信息，表格另列 Accelerate、运行设备、进程数和混合精度。环境表不会列出 `.env` 的键值。用 `extras.print_environment=false` 关闭环境表，`extras.print_config=false` 单独关闭配置树。

## 单 GPU、双 GPU 和双 CPU 进程

```bash
python src/train.py trainer=gpu
accelerate launch --multi_gpu --num_processes 2 src/train.py trainer=ddp logger=csv
python -m torch.distributed.run --standalone --nproc_per_node=2 src/train.py trainer=ddp_sim data=synthetic trainer.max_epochs=1
```

`data.batch_size` 是全局批量大小，必须能被进程数整除。默认模型使用 BatchNorm，每个进程至少两个训练样本。训练丢弃不足一批的尾部，验证和测试保留全部样本，使用 `gather_for_metrics` 去掉补齐的重复项。各进程需要能够访问同一个输出目录。只有主进程写日志和权重。通过 `trainer.mixed_precision=bf16` 或 `fp16` 选择设备支持的精度。

## 训练与恢复

- `monitor.metric=val/acc monitor.mode=max` 默认选最高准确率。按损失选最佳模型时同时传 `monitor.metric=val/loss monitor.mode=min`。早停与最佳模型共享方向和阈值。从 `trainer.min_epochs` 开始统计早停，最佳模型从第一次验证开始记录。
- 默认在验证后保存 `checkpoints/best.ckpt` 和 `last.ckpt`，测试前重新加载最佳模型。对应的 `.stop.pt` 伴随文件保存早停计数。续训时保留同目录最佳权重和伴随文件。只使用受信任的检查点。新运行的最大轮次须大于已完成轮次。
- `callbacks.model_checkpoint.save_strategy=all` 额外保存各轮。选 `callbacks.model_checkpoint.format=pt` 或 `pkl` 仅保存权重。关闭回调用 `callbacks=none`，测试将使用当前模型。
- `logger=csv` 写入训练指标和独立的推理表 `infer.csv`，每次运行另存 `metrics.json`。可选 `logger=swanlab`、`tensorboard`、`wandb`、`many_loggers`、`aim`、`comet`、`mlflow`、`neptune`，需要自行安装对应 SDK。SwanLab 和 W&B 默认离线。
- `extras.snapshot=true` 保存源代码和配置目录，跳过本地配置目录。请勿在配置中硬编码密钥。项目根目录的可选 `.env` 由 `activate_env` 加载。Hydra 自动保存本次运行配置。
- `python src/train.py experiment=example` 使用实验预设。执行 `pip install -e '.[search]'` 后可用 `python src/train.py -m hparams_search=mnist_optuna infer=false` 搜索验证准确率。多组实验请使用独立输出目录。

## 验证

```bash
python -m pytest -q
python -m pytest -q -m 'not slow'
```

测试使用离线数据，覆盖配置组合、权重恢复、独立评估和两进程 CPU 训练。

## 旧版本与许可

[上一版分类模板](https://github.com/jermmy19998/grayai_hydra_template/tree/1f0377b4f66b029cb31674571a9409d1b059f487) 保留了 `source/` 入口、自动分折、OOF 与 ONNX 导出。当前版本以 `src/` 为入口，使用独立的 Trainer、模型和数据模块。

项目结构参考 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)，保留原作者的 [MIT 许可](LICENSE)。
