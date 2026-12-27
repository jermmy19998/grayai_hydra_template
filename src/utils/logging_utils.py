"""Only rank zero creates experiment loggers."""

from contextlib import contextmanager

from hydra.utils import instantiate


@contextmanager
def open_loggers(config):
    """Close each run even on early exit or during failed initialization."""
    active = {}
    try:
        for name, spec in (config or {}).items():
            active[name] = instantiate(spec)
        yield active
    finally:
        for name, logger in reversed(active.items()):
            if name == "wandb":
                logger.run.finish()
            elif name == "mlflow":
                logger.end_run()
            elif name == "comet":
                logger.end()
            elif name == "neptune":
                logger.stop()
            elif hasattr(logger, "close"):
                logger.close()


def log_epoch(loggers, epoch, metrics):
    """Write one consistent row per epoch to each selected backend."""
    for name, logger in loggers.items():
        if name == "aim":
            for key, value in metrics.items():
                logger.track(value, name=key, step=epoch)
        elif name == "neptune":
            for key, value in metrics.items():
                logger[key].append(value, step=epoch)
        elif name in ("comet", "mlflow"):
            logger.log_metrics(metrics, step=epoch)
        else:
            logger.log(epoch, metrics)
