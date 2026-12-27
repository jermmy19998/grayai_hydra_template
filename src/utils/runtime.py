"""Launch and process boundaries shared by train and eval."""

import logging
import os
import sys
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from shutil import copytree

from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import broadcast_object_list
from grayai.callbacks import print_config
from grayai.utils import seed_everything, snapshot
from omegaconf import OmegaConf
from rich.console import Console
from rich.table import Table


@contextmanager
def bootstrap():
    """Yield the optional .env path and silence worker logs before Hydra starts."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".project-root").exists():
        root = Path.cwd()
    worker = int(os.environ.get("RANK", "0")) != 0
    path = root / ".env"
    env_file = path if path.is_file() else None
    if worker and env_file is not None:
        logger = logging.getLogger("grayai.env")
        handler = logging.NullHandler()
        propagate = logger.propagate
        logger.addHandler(handler)
        logger.propagate = False
        try:
            yield env_file
        finally:
            logger.removeHandler(handler)
            logger.propagate = propagate
    else:
        yield env_file

    os.environ.setdefault("PROJECT_ROOT", str(root))
    if worker:
        sys.argv.extend(
            [
                "hydra/job_logging=disabled",
                "hydra.output_subdir=null",
                "hydra.run.dir=.",
            ]
        )


def print_environment(info, accelerator):
    """Display GrayAI hardware information and the active Accelerate runtime only."""
    rows = [
        (
            "System",
            f"{info['os']} {info['os_release']} · {info['architecture']} · {info['cpu_count']} CPUs",
        ),
        (
            "Software",
            f"Python {info['python']} · PyTorch {info['torch']} · GrayAI {info['grayai']}",
        ),
        (
            "Accelerate",
            f"{version('accelerate')} · {accelerator.device} · {accelerator.num_processes} process(es)",
        ),
        ("Mixed precision", accelerator.mixed_precision),
        ("CUDA build", str(info["cuda"] or "CPU only")),
        ("CUDA available", "yes" if info["cuda_available"] else "no"),
    ]
    if info["cudnn"]:
        rows.append(("cuDNN", str(info["cudnn"])))
    for index, gpu in enumerate(info["gpus"]):
        rows.append((f"GPU {index}", f"{gpu['name']} · {gpu['memory_bytes'] / 2**30:.1f} GiB"))
    table = Table(
        title="🖥️  Environment", title_style="bold cyan", show_header=False, border_style="dim"
    )
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column(style="bright_white")
    for row in rows:
        table.add_row(*row)
    Console().print(table)


def initialize(cfg):
    """Prepare a shared run directory and one independent global batch per step."""
    options = cfg.trainer
    accelerator = Accelerator(
        cpu=options.accelerator == "cpu",
        mixed_precision=options.mixed_precision,
        dataloader_config=DataLoaderConfiguration(
            split_batches=True, use_seedable_sampler=True, data_seed=cfg.seed
        ),
    )
    if options.require_distributed and accelerator.num_processes < 2:
        raise ValueError(
            "Launch this preset with multiple processes. See the DDP commands in README.md"
        )
    if options.accelerator == "gpu" and accelerator.device.type != "cuda":
        raise RuntimeError("CUDA is unavailable. Use trainer=cpu or trainer=ddp_sim")
    if options.accelerator == "mps" and accelerator.device.type != "mps":
        raise RuntimeError("MPS is unavailable")
    if cfg.extras.ignore_warnings:
        warnings.filterwarnings("ignore")
    if cfg.extras.enforce_tags and not cfg.tags:
        raise ValueError("Set at least one experiment tag")
    output = [cfg.paths.output_dir if accelerator.is_main_process else None]
    cfg.paths.output_dir = broadcast_object_list(output)[0]
    seed_everything(cfg.seed, deterministic=options.deterministic)
    if accelerator.is_main_process:
        if cfg.extras.print_config:
            print_config(OmegaConf.to_container(cfg, resolve=False))
        if cfg.extras.snapshot:
            root = Path(cfg.paths.root_dir)
            captured = snapshot(root / "src", cfg.paths.output_dir)
            copytree(
                root / "configs",
                captured / "configs",
                ignore=lambda path, names: [
                    name
                    for name in names
                    if name.startswith(".")
                    or name in {"local", "__pycache__"}
                    or (Path(path) / name).is_symlink()
                ],
            )
    return accelerator
