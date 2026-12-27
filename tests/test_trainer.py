import pytest
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from src.engine import Trainer


def test_trainer_lifecycle(tmp_path):
    with initialize_config_module(config_module="configs", version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "data=synthetic",
                "trainer.max_epochs=1",
                "extras.print_config=false",
                f"paths.output_dir={tmp_path}",
            ],
        )
    with Trainer(cfg) as trainer:
        model = instantiate(cfg.model)
        datamodule = instantiate(cfg.data)
        with pytest.raises(ValueError, match="No best model"):
            trainer.infer(model, datamodule=datamodule, ckpt_path="best")
        train_metrics = trainer.fit(model, datamodule=datamodule)
        assert trainer.current_epoch == 1
        assert trainer.best_model_path == tmp_path / "checkpoints/best.ckpt"
        score, loss, logits, targets = trainer.validate(ckpt_path="best")
        assert score == train_metrics["val/acc"]
        assert loss == pytest.approx(train_metrics["val/loss"])
        assert logits.shape == (19, 10) and targets.shape == (19,)
        results = trainer.infer(ckpt_path="best")
        assert set(results) == {"infer/acc", "infer/loss", "infer/samples"}
        assert results["infer/samples"] == 23
        assert trainer.predict().shape == (23, 10)
        assert "infer/acc" not in train_metrics
        with pytest.raises(RuntimeError, match="new Trainer"):
            trainer.fit(model, datamodule=datamodule)
    trainer.close()
    with pytest.raises(RuntimeError, match="closed"):
        trainer.validate()


def test_standalone_infer_needs_no_optimizer_or_train_split(tmp_path, monkeypatch):
    with initialize_config_module(config_module="configs", version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "data=synthetic",
                "extras.print_config=false",
                "extras.print_environment=false",
                f"paths.output_dir={tmp_path}",
            ],
        )
    with Trainer(cfg) as trainer:
        model = instantiate(cfg.model)
        data = instantiate(cfg.data)
        monkeypatch.setattr(
            model,
            "configure_optimizers",
            lambda: pytest.fail("optimizer created during evaluation"),
        )
        assert trainer.infer(model, datamodule=data)["infer/samples"] == 23
        assert data.data_train is None and data.data_val is None
        assert set(trainer.loaders) == {"infer"}
