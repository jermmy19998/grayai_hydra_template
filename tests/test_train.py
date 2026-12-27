import csv
import json

import pytest
import torch


def test_training_resume(launch):
    first = launch("logger=csv", "monitor.min_delta=1.0")
    last = first / "checkpoints/last.ckpt"
    assert last.is_file()
    resumed = launch(
        "logger=csv",
        "monitor.min_delta=1.0",
        f"ckpt_path={last}",
        "trainer.max_epochs=2",
        name="resumed",
    )
    state = torch.load(resumed / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
    assert state["epoch"] == 2 and state["scheduler"]["last_epoch"] == 2
    assert state["best_epoch"] == 1
    for filename in ("best.ckpt", "best.stop.pt"):
        original, restored = [
            torch.load(directory / "checkpoints" / filename, map_location="cpu", weights_only=True)
            for directory in (first, resumed)
        ]
        if filename == "best.stop.pt":
            assert original == restored
        else:
            assert original["mode"] == restored["mode"]
            assert original["best_epoch"] == restored["best_epoch"]
            assert original["best_score"] == restored["best_score"]
            torch.testing.assert_close(original["model"], restored["model"])
    last_stop = torch.load(resumed / "checkpoints/last.stop.pt", weights_only=True)
    assert last_stop["stop"]["num_bad_steps"] == 1
    assert json.loads((resumed / "metrics.json").read_text())["infer/samples"] == 23


@pytest.mark.slow
def test_two_process_cpu(launch):
    out = launch(
        "trainer=ddp_sim",
        "logger=csv",
        "trainer.max_epochs=4",
        "monitor.min_delta=1.0",
        "callbacks.early_stopping.patience=0",
        distributed=True,
    )
    assert (out / "train.log").is_file()
    assert (out / "infer.csv").is_file()
    with (out / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["step"]) for r in rows] == [1, 2]
    assert all(int(r["val/samples"]) == 19 for r in rows)
    state = torch.load(out / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
    assert state["epoch"] == 2 and state["best_epoch"] == 1
    assert not any(key.startswith("module.") for key in state["model"])
    assert json.loads((out / "metrics.json").read_text())["infer/samples"] == 23
