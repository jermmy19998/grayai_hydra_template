import json


def test_best_checkpoint_eval(launch):
    out = launch("callbacks.model_checkpoint.format=pt")
    path = out / "checkpoints/best.pt"
    result = launch(f"ckpt_path={path}", evaluation=True, name="eval")
    metrics = json.loads((out / "metrics.json").read_text())
    actual = json.loads((result / "metrics.json").read_text())
    assert actual["infer/acc"] == metrics["infer/acc"]
    assert actual["infer/loss"] == metrics["infer/loss"]
