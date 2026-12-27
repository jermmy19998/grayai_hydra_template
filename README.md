<h1 align="center">GrayAI Hydra Template</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="setup.py"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="requirements.txt"><img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://pypi.org/project/grayai/0.14.0/"><img alt="GrayAI 0.14.0" src="https://img.shields.io/badge/GrayAI-0.14.0-52525b"></a>
  <a href="https://github.com/jermmy19998/grayai_hydra_template/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/jermmy19998/grayai_hydra_template/actions/workflows/test.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-22863a"></a>
</p>

Train an image classifier with native PyTorch. Hydra composes the experiment, Hugging Face Accelerate handles device placement and distributed training, and [GrayAI](https://graymedicalcomputinglaboratory.github.io/Gray/) provides checkpoints, early stopping, logging and runtime tools. The template uses a Trainer, a model module and a data module without a Lightning dependency.

## Quick start

Run these commands in Bash on Linux or WSL. Python 3.12 is recommended. For GPU runs, install a compatible PyTorch and torchvision pair first. The requirements file includes `hydra-core`.

```bash
git clone https://github.com/jermmy19998/grayai_hydra_template.git
cd grayai_hydra_template
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py data=synthetic trainer=cpu trainer.max_epochs=1 logger=csv hydra.run.dir=logs/demo
```

This runs one CPU epoch on synthetic data without downloading a dataset. Inspect `logs/demo/metrics.json` for the final metrics, `metrics.csv` for training and validation history, and `infer.csv` for the labeled test split.

Evaluate the best checkpoint, then resume from the last checkpoint through epoch 2.

```bash
python src/eval.py data=synthetic ckpt_path=logs/demo/checkpoints/best.ckpt
python src/train.py data=synthetic trainer.max_epochs=2 ckpt_path=logs/demo/checkpoints/last.ckpt
```

Run `python src/train.py` for MNIST. The first run downloads it to `data/`. The training, validation and test splits contain 55,000, 5,000 and 10,000 samples respectively. Reuse the same model, data configuration and seed for evaluation and resume.

## Trainer API

In [train.py](src/train.py), Hydra builds `cfg` from [train.yaml](configs/train.yaml). Create the Trainer before the model and data module so it can initialize the device and random seed.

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

`fit()` runs validation on schedule. For full validation outputs or per-sample predictions, call the relevant method after `fit()` inside the `try` block. The `finally` block closes loggers and releases Accelerate resources even if training fails.

| Method | Purpose | Result |
| --- | --- | --- |
| `fit()` | Train, validate and save checkpoints | Training and validation metrics |
| `trainer.validate(ckpt_path="best")` | Evaluate the best checkpoint on the validation split | `score, loss, logits, targets` |
| `infer()` | Evaluate a labeled test split | `infer/acc`, `infer/loss`, `infer/samples` |
| `trainer.predict(ckpt_path="best")` | Collect predictions in dataset order | Raw logits in this example |

Set `infer=false` to skip post-training evaluation. The `"best"` option requires a checkpoint saved by the current run. Omitting `ckpt_path` keeps the currently loaded weights. The sample `predict_step` unpacks images and labels. Adjust it for an image-only dataset.

## Adapt the template

1. Point `_target_` in [configs/data](configs/data/) at your data module. Implement `setup(stage)` and the stage loaders as in [MNISTDataModule](src/data/mnist_datamodule.py).
2. Configure the network, loss, optimizer and scheduler in [configs/model/mnist.yaml](configs/model/mnist.yaml). Adapt the batch hooks in [MNISTModule](src/models/mnist_module.py). This example computes per-sample losses and scores for single-label classification.
3. [Trainer](src/engine/trainer.py) manages gradient updates, distributed reduction and callbacks. Adjust the metric names, monitor direction and output shapes when changing tasks.

## Runtime and logging

- GrayAI's `activate_env()` loads an optional root `.env` before Hydra composes the configuration. Existing environment variables take precedence. Set variables needed at PyTorch import time in the shell before launch.
- Only the main process prints the environment table and configuration tree. Disable them independently with `extras.print_environment=false` and `extras.print_config=false`.
- Use `logger=csv` locally. Other [logger presets](configs/logger/) require their respective SDKs. SwanLab and W&B default to offline mode. Set `extras.snapshot=true` to capture source and configuration files. Keep secrets out of configuration files.

## Single GPU, two GPUs and two CPU processes

```bash
python src/train.py trainer=gpu
accelerate launch --multi_gpu --num_processes 2 src/train.py trainer=ddp logger=csv
python -m torch.distributed.run --standalone --nproc_per_node=2 src/train.py trainer=ddp_sim data=synthetic trainer.max_epochs=1
```

`data.batch_size` is global and must be divisible by the number of processes. The default BatchNorm model needs at least two training examples per process. All processes need access to the output directory. Only the main process writes logs and weights. Choose `trainer.mixed_precision=bf16` or `fp16` on supported hardware.

## Checkpoints and experiments

- By default, the highest validation accuracy wins. Use `monitor.metric=val/loss monitor.mode=min` to minimize validation loss. Early stopping and checkpoint selection share the same direction and threshold.
- Keep `checkpoints/best.ckpt`, `last.ckpt` and their `.stop.pt` files together when resuming. Set `trainer.max_epochs` above the completed epoch. Only load trusted checkpoints.
- Set `callbacks.model_checkpoint.save_strategy=all` to save each epoch. The `pt` and `pkl` formats store weights only. With `callbacks=none`, inference uses the current weights.
- Try `python src/train.py experiment=example` for a preset. For Optuna, install `python -m pip install -e '.[search]'` and run `python src/train.py -m hparams_search=mnist_optuna infer=false`.

## Tests

```bash
python -m pytest -q
python -m pytest -q -m 'not slow'
```

The offline suite covers Hydra composition, checkpoint resume, standalone evaluation and two-process CPU training.

## Previous version and license

The [previous classification template](https://github.com/jermmy19998/grayai_hydra_template/tree/1f0377b4f66b029cb31674571a9409d1b059f487) contains the `source/` entry points, fold generation, OOF and ONNX export. This version uses the `src/` layout.

Based on [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template). The original [MIT license](LICENSE) is retained.
