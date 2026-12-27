from hydra import compose, initialize_config_module


def test_overrides():
    with initialize_config_module(config_module="configs", version_base="1.3"):
        for lr in (0.01, 0.001):
            cfg = compose(
                config_name="train",
                overrides=["experiment=example", f"model.optimizer.lr={lr}"],
            )
            assert cfg.model.optimizer.lr == lr
            assert cfg.model.net.lin1_size == 128
