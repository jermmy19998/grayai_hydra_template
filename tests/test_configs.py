import pytest
from hydra import compose, initialize_config_module
from hydra.utils import instantiate


@pytest.mark.parametrize("preset", ["cpu", "gpu", "mps", "ddp", "ddp_sim"])
def test_compose(preset):
    with initialize_config_module(config_module="configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"trainer={preset}"])
    assert instantiate(cfg.model).net.model[-1].out_features == 10
    assert cfg.trainer.require_distributed == preset.startswith("ddp")
    assert instantiate(cfg.callbacks.early_stopping).mode == "max"
