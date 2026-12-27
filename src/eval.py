"""Hydra eval entry point."""

import sys
from pathlib import Path

import hydra
from grayai.utils import activate_env, get_environment_info
from hydra.utils import instantiate
from omegaconf import DictConfig

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine import Trainer
from src.utils.runtime import bootstrap, print_environment


def evaluate(cfg: DictConfig):
    """Evaluate an explicit checkpoint without constructing an optimizer."""
    if not cfg.ckpt_path:
        raise ValueError("Evaluation requires ckpt_path")

    trainer = Trainer(cfg)
    try:
        if trainer.is_main and cfg.extras.print_environment:
            print_environment(get_environment_info(), trainer.accelerator)
        datamodule = instantiate(cfg.data)
        model = instantiate(cfg.model)
        metrics = trainer.infer(model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)
        return metrics, trainer.objects
    finally:
        trainer.close()


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval")
def _main(cfg: DictConfig):
    metrics, _ = evaluate(cfg)
    if cfg.get("optimized_metric"):
        return metrics[cfg.optimized_metric]


def main():
    with bootstrap() as env_file:
        if env_file is not None:
            activate_env(env_file)
    return _main()


if __name__ == "__main__":
    main()
