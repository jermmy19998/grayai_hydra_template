"""Hydra loads this backend only when MLflow logging is selected."""

from pathlib import Path

import mlflow


def start_mlflow(directory):
    """Start a local MLflow run and return the tracking API."""
    mlflow.set_tracking_uri(Path(directory).resolve().as_uri())
    mlflow.set_experiment("grayai")
    mlflow.start_run()
    return mlflow
