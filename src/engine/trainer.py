"""One Hydra experiment managed by a native PyTorch Trainer."""

import json
from contextlib import ExitStack, nullcontext
from itertools import islice
from math import ceil
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import torch
from accelerate.utils import broadcast_object_list
from grayai.callbacks import CSVLogger
from grayai.checkpoint import load_weights, resume_training
from hydra.utils import instantiate
from omegaconf import DictConfig

from src.utils.logging_utils import log_epoch, open_loggers
from src.utils.runtime import initialize


class _StepDispatcher(torch.nn.Module):
    """Route task hooks through the prepared forward so DDP can track gradients."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, hook, batch, batch_idx):
        return getattr(self.module, hook)(batch, batch_idx)


class Trainer:
    """Manage one experiment. Use as a context manager to close loggers and Accelerate."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.options = cfg.trainer
        self.accelerator = initialize(cfg)
        self.is_main = self.accelerator.is_main_process
        self.output_dir = Path(cfg.paths.output_dir)
        self.current_epoch = 0
        self.best_model_path: Path | None = None
        self.metrics = {}
        self.bar = None
        self._closed = False
        with ExitStack() as stack:
            stack.callback(self.accelerator.end_training)
            if self.is_main:
                self.output_dir.mkdir(parents=True, exist_ok=True)
            self.loaders = {}
            self.model = self.datamodule = self._prepared = None
            self.loggers = stack.enter_context(
                open_loggers(cfg.get("logger") if self.is_main else None)
            )
            self._resources = stack.pop_all()

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Close this experiment exactly once, including when a training step fails."""
        if not self._closed:
            self._closed = True
            self._resources.close()

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("Trainer is closed")

    def _attach(self, model, datamodule, stage):
        """Prepare the task once and request only loaders needed by the current stage."""
        self._ensure_open()
        if self.model is None:
            if model is None or datamodule is None:
                raise ValueError("Supply model and datamodule on the first Trainer call")
            if self.options.sync_batchnorm:
                if self.accelerator.device.type != "cuda" or self.accelerator.num_processes < 2:
                    raise ValueError("SyncBatchNorm needs multi-GPU DDP")
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            self.model = model
            self.datamodule = datamodule
            dispatch = _StepDispatcher(model)
            if getattr(model, "compile_model", False):
                dispatch = torch.compile(dispatch)
            self._prepared = self.accelerator.prepare(dispatch)
            if self.is_main:
                datamodule.prepare_data()
            self.accelerator.wait_for_everyone()
        elif (model is not None and model is not self.model) or (
            datamodule is not None and datamodule is not self.datamodule
        ):
            raise ValueError("Use a new Trainer to change model or datamodule")

        names = {
            "fit": ("train", "val"),
            "validate": ("val",),
            "infer": ("infer",),
            "predict": ("predict",),
        }[stage]
        if all(name in self.loaders for name in names):
            return
        self.datamodule.setup(stage)
        for name in names:
            if name in self.loaders:
                continue
            loader = getattr(self.datamodule, f"{name}_dataloader")()
            size = loader.batch_size
            if not size or size % self.accelerator.num_processes:
                raise ValueError(
                    "Global batch_size must be positive and divisible by the number of ranks"
                )
            if (
                name == "train"
                and size // self.accelerator.num_processes < 2
                and any(
                    isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)
                    for layer in self.model.modules()
                )
            ):
                raise ValueError("BatchNorm requires at least two training samples per rank")
            self.loaders[name] = self.accelerator.prepare(loader)

    @property
    def raw_model(self):
        """Network used for portable state dictionaries, without the DDP wrapper."""
        return getattr(self.model, "checkpoint_model", self.model)

    def _setup_fit(self, ckpt_path):
        cfg = self.cfg
        optim = self.model.configure_optimizers()
        if isinstance(optim, torch.optim.Optimizer):
            optim = {"optimizer": optim}
        schedule = optim.get("lr_scheduler", {})
        self.scheduler = schedule.get("scheduler")
        self.scheduler_monitor = schedule.get("monitor", "val/loss")
        self.optimizer = self.accelerator.prepare(optim["optimizer"])
        self.components = {
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "scaler": self.accelerator.scaler,
        }
        callbacks = (cfg.get("callbacks") or {}) if self.is_main else {}
        self.saver = instantiate(callbacks.get("model_checkpoint"))
        self.stop = instantiate(callbacks.get("early_stopping"))
        self.bar = instantiate(callbacks.get("progress_bar"))
        summary = instantiate(callbacks.get("model_summary"))
        if self.saver and self.saver.format not in {"pt", "pkl", "ckpt"}:
            raise ValueError("Choose pt, pkl or ckpt for training and reloading the best model")
        if summary:
            summary.show(self.raw_model)
        start = self._resume(Path(ckpt_path)) if ckpt_path else 1
        best = self.saver.best_score if self.saver and cfg.monitor.metric == "val/acc" else None
        self.best_acc = broadcast_object_list([best if best is not None else float("-inf")])[0]
        return start

    def _resume(self, source):
        """Restore GrayAI state and carry the best weights into the new run."""
        saver = self.saver
        if saver and saver.format != "ckpt":
            raise ValueError("Use format=ckpt for continued training")
        start = resume_training(self.raw_model, source, checkpoint=saver, **self.components)
        if self.stop and (extra := source.with_suffix(".stop.pt")).exists():
            state = torch.load(extra, map_location="cpu", weights_only=True)
            if state["epoch"] != start - 1:
                raise ValueError("Early stopping state does not match checkpoint epoch")
            self.stop.load_state_dict(state["stop"])
        if not saver:
            return start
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
            if self.stop and previous_stop.exists():
                copyfile(previous_stop, destination.with_suffix(".stop.pt"))
        return start

    def fit(self, model, *, datamodule, ckpt_path: str | Path | None = None) -> dict:
        """Train once, optionally resuming from a full checkpoint. Return final epoch metrics."""
        self._ensure_open()
        if self.current_epoch:
            raise RuntimeError("Use a new Trainer to start another fit")
        options = self.options
        epochs = 1 if options.fast_dev_run else options.max_epochs
        if not 1 <= options.min_epochs <= epochs or options.check_val_every_n_epoch < 1:
            raise ValueError("Check min_epochs, max_epochs and validation frequency")
        if self.cfg.monitor.metric not in ("val/acc", "val/loss"):
            raise ValueError("Select val/acc or val/loss as the monitor")
        self._attach(model, datamodule, "fit")
        start = self._setup_fit(ckpt_path)
        if start > epochs:
            raise ValueError("max_epochs must exceed the resumed epoch")
        with (
            torch.autograd.set_detect_anomaly(options.detect_anomaly),
            self.bar.display() if self.bar else nullcontext(),
        ):
            for epoch in range(start, epochs + 1):
                self.current_epoch = epoch
                if self._run_epoch(epochs):
                    break
        path = self.saver.directory / f"best.{self.saver.format}" if self.saver else None
        self.best_model_path = broadcast_object_list([path])[0]
        self._write_metrics()
        return self.metrics.copy()

    def _batches(self, stage):
        loader = self.loaders[stage]
        count = len(loader)
        limit = 1 if self.options.fast_dev_run else self.options[f"limit_{stage}_batches"]
        if isinstance(limit, float) and 0 < limit <= 1:
            count = ceil(count * limit)
        elif isinstance(limit, int) and limit > 0:
            count = min(limit, count)
        elif limit is not None:
            raise ValueError("Batch limits must be positive integers or fractions in (0, 1]")
        if not count:
            raise ValueError(f"{stage} has no batches")
        batches = islice(loader, count)
        if self.bar and stage in ("train", "val"):
            batches = self.bar.wrap(batches, count, stage)
        return enumerate(batches)

    def _train_batches(self):
        """Apply automatic optimization and reduce sample-weighted statistics."""
        self._prepared.train()
        device = self.accelerator.device
        dtype = torch.float32 if device.type == "mps" else torch.float64
        totals = torch.zeros(3, device=device, dtype=dtype)
        for idx, batch in self._batches("train"):
            self.optimizer.zero_grad(set_to_none=True)
            with self.accelerator.autocast():
                result = self._prepared("training_step", batch, idx)
            self.accelerator.backward(result["loss"])
            if self.options.gradient_clip_val is not None:
                self.accelerator.clip_grad_norm_(
                    self.model.parameters(), self.options.gradient_clip_val
                )
            self.optimizer.step()
            scores = result["score"].detach()
            totals[0] += scores.sum()
            totals[1] += result["loss"].detach() * scores.numel()
            totals[2] += scores.numel()
        score, loss, count = self.accelerator.reduce(totals, reduction="sum").tolist()
        return score / count, loss / count

    def _run_epoch(self, epochs):
        epoch = self.current_epoch
        started = perf_counter()
        self.loaders["train"].set_epoch(epoch - 1)
        lr = self.optimizer.param_groups[0]["lr"]
        if self.bar:
            self.bar.begin_epoch(epoch, epochs, lr)
        score, loss = self._train_batches()
        self.metrics = {"train/acc": score, "train/loss": loss, "lr": lr}
        if self.bar:
            self.bar.record("train", {"acc": score, "loss": loss})
        if epoch % self.options.check_val_every_n_epoch == 0 or epoch == epochs:
            score, loss, count = self._evaluate("val", None)
            self.best_acc = max(self.best_acc, score)
            self.metrics.update(
                {
                    "val/acc": score,
                    "val/loss": loss,
                    "val/acc_best": self.best_acc,
                    "val/samples": count,
                }
            )
            if self.bar:
                self.bar.record("val", {"acc": score, "loss": loss})
        self._step_scheduler()
        should_stop = self._finish_epoch(perf_counter() - started) if self.is_main else False
        return broadcast_object_list([should_stop])[0]

    def _step_scheduler(self):
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if self.scheduler_monitor in self.metrics:
                self.scheduler.step(self.metrics[self.scheduler_monitor])
        elif self.scheduler is not None:
            self.scheduler.step()

    def _finish_epoch(self, seconds):
        epoch = self.current_epoch
        best = should_stop = False
        if self.cfg.monitor.metric in self.metrics:
            metric = self.metrics[self.cfg.monitor.metric]
            if self.stop and epoch >= self.options.min_epochs:
                should_stop = self.stop.step(metric)
            if self.saver:
                extra = self.components if self.saver.format == "ckpt" else {}
                paths = self.saver.save(self.raw_model, epoch=epoch, score=metric, **extra)
                best = "best" in paths
                if self.stop and extra:
                    state = {"epoch": epoch, "stop": self.stop.state_dict()}
                    for path in paths.values():
                        torch.save(state, path.with_suffix(".stop.pt"))
        if self.bar:
            self.bar.end_epoch(seconds, best=best)
        row = self.metrics.copy()
        for key in ("val/acc", "val/loss", "val/acc_best", "val/samples"):
            row.setdefault(key, float("nan"))
        log_epoch(self.loggers, epoch, row)
        return should_stop

    def _load_weights(self, ckpt_path):
        self._ensure_open()
        if ckpt_path == "best":
            if self.best_model_path is None:
                raise ValueError(
                    "No best model available. Run fit with checkpointing or pass a file path"
                )
            ckpt_path = self.best_model_path
        if ckpt_path is not None:
            load_weights(self.raw_model, ckpt_path)

    @torch.no_grad()
    def _evaluate(self, stage, ckpt_path, *, collect=False):
        """Gather per-sample values before reduction to remove distributed padding."""
        self._load_weights(ckpt_path)
        self._prepared.eval()
        hook = "validation_step" if stage == "val" else "infer_step"
        score = loss = 0.0
        count = 0
        outputs, labels = [], []
        for idx, batch in self._batches(stage):
            with self.accelerator.autocast():
                result = self._prepared(hook, batch, idx)
            if not collect:
                result = {"score": result["score"], "loss": result["loss"]}
            values = self.accelerator.gather_for_metrics(result)
            score += values["score"].float().sum().item()
            loss += values["loss"].float().sum().item()
            count += len(values["score"])
            if collect:
                outputs.append(values["logits"].cpu())
                labels.append(values["targets"].cpu())
        if collect:
            return score / count, loss / count, torch.cat(outputs), torch.cat(labels)
        return score / count, loss / count, count

    def validate(self, model=None, *, datamodule=None, ckpt_path: str | Path | None = None):
        """Return validation score, mean loss, logits and targets for the selected weights."""
        self._attach(model, datamodule, "validate")
        return self._evaluate("val", ckpt_path, collect=True)

    def infer(self, model=None, *, datamodule=None, ckpt_path: str | Path | None = None) -> dict:
        """Evaluate current weights, an explicit file or 'best'. Return metrics for labeled data."""
        self._attach(model, datamodule, "infer")
        score, loss, count = self._evaluate("infer", ckpt_path)
        metrics = {"infer/acc": score, "infer/loss": loss, "infer/samples": count}
        self.metrics.update(metrics)
        if self.is_main:
            loggers = dict(self.loggers)
            if self.current_epoch and "csv" in loggers:
                loggers.pop("csv")
                CSVLogger(self.output_dir / "infer.csv").log(self.current_epoch, metrics)
            log_epoch(loggers, self.current_epoch + 1, metrics)
        self._write_metrics()
        return metrics

    @torch.no_grad()
    def predict(self, model=None, *, datamodule=None, ckpt_path=None):
        """Return concatenated predictions in global dataset order without DDP padding."""
        self._attach(model, datamodule, "predict")
        self._load_weights(ckpt_path)
        self._prepared.eval()
        outputs = []
        for idx, batch in enumerate(self.loaders["predict"]):
            with self.accelerator.autocast():
                preds = self._prepared("predict_step", batch, idx)
            outputs.append(self.accelerator.gather_for_metrics(preds).cpu())
        if not outputs:
            raise ValueError("Prediction dataloader is empty")
        return torch.cat(outputs)

    def _write_metrics(self):
        if self.is_main:
            (self.output_dir / "metrics.json").write_text(
                json.dumps(self.metrics, indent=2) + "\n", encoding="utf-8"
            )
            self.accelerator.print(f"Processes={self.accelerator.num_processes} | {self.metrics}")
        self.accelerator.wait_for_everyone()

    @property
    def objects(self):
        """Objects for programmatic callers of train() and evaluate()."""
        return {
            "trainer": self,
            "model": self.model,
            "datamodule": self.datamodule,
            "loaders": self.loaders,
            "accelerator": self.accelerator,
            "cfg": self.cfg,
        }
