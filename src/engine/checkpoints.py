"""Keep checkpoint I/O on the primary rank. All ranks restore shared weights."""

from pathlib import Path
from shutil import copyfile

import torch
from grayai.checkpoint import resume_training
from hydra.utils import instantiate


def callback(cfg, key):
    """Construct only enabled components."""
    spec = (cfg.get("callbacks") or {}).get(key)
    return instantiate(spec) if spec else None


def restore(path, model, components, saver, stop):
    """Resume training state. Carry the prior best into a fresh output directory."""
    if not path:
        return 1
    source = Path(path)
    if saver and saver.format != "ckpt":
        raise ValueError("Use format=ckpt for continued training")
    start = resume_training(model, source, checkpoint=saver, **components)
    if saver:
        previous = source if saver.best_epoch == start - 1 else source.with_name("best.ckpt")
        if not previous.is_file():
            raise FileNotFoundError(f"Missing best weights for this run: {previous}")
        if previous != source:
            best = torch.load(previous, map_location="cpu", weights_only=True)
            if best["epoch"] != saver.best_epoch or best["score"] != saver.best_score:
                raise ValueError("Sibling best.ckpt does not match the resumed checkpoint")
        destination = saver.directory / "best.ckpt"
        if previous.resolve() != destination.resolve():
            saver.directory.mkdir(parents=True, exist_ok=True)
            copyfile(previous, destination)
            previous_stop = previous.with_suffix(".stop.pt")
            if stop and previous_stop.exists():
                copyfile(previous_stop, destination.with_suffix(".stop.pt"))
    extra = source.with_suffix(".stop.pt")
    if stop and extra.exists():
        state = torch.load(extra, map_location="cpu", weights_only=True)
        if state["epoch"] != start - 1:
            raise ValueError("Early stopping state does not match checkpoint epoch")
        stop.load_state_dict(state["stop"])
    return start


def save_epoch(saver, stop, model, components, epoch, metric):
    """Write stats alongside resumable weights and return whether the best changed."""
    if not saver:
        return False
    extra = components if saver.format == "ckpt" else {}
    paths = saver.save(model, epoch=epoch, score=metric, **extra)
    if stop and extra:
        for path in paths.values():
            torch.save(
                {"epoch": epoch, "stop": stop.state_dict()},
                path.with_suffix(".stop.pt"),
            )
    return "best" in paths
