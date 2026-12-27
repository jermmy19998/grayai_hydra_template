import torch
from torchvision import datasets

from src.data.mnist_datamodule import MNISTDataModule, SyntheticDataModule


def test_seeded_splits():
    sets = [
        SyntheticDataModule(train_val_test_split=[32, 7, 9], batch_size=4, seed=3)
        for _ in range(2)
    ]
    for data in sets:
        data.setup("fit")
        assert data.data_test is None
        assert len(data.data_train) == 32 and len(data.data_val) == 7
    torch.testing.assert_close(sets[0].data_train[0], sets[1].data_train[0])


def test_official_test_set_is_never_used_for_training(monkeypatch, tmp_path):
    def fake_mnist(root, train, **kwargs):
        return list(range(8)) if train else [100, 101]

    monkeypatch.setattr(datasets, "MNIST", fake_mnist)
    data = MNISTDataModule(tmp_path, [5, 3, 2], batch_size=2, seed=13, download=False)
    data.setup("infer")
    assert data.data_test == [100, 101] and data.data_train is None
    data.setup("fit")
    assert sorted(list(data.data_train) + list(data.data_val)) == list(range(8))
