"""Stage-specific MNIST and deterministic offline data modules."""

import torch
from grayai.utils import seed_worker
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import datasets, transforms


class MNISTDataModule:
    """Download on the primary process and build only the splits needed by each stage."""

    def __init__(
        self,
        data_dir,
        train_val_test_split,
        batch_size,
        seed=42,
        download=True,
        num_workers=0,
        pin_memory=False,
        overfit_batches=0,
    ):
        self.data_dir = data_dir
        self.sizes = tuple(train_val_test_split)
        if len(self.sizes) != 3 or min(self.sizes) < 1:
            raise ValueError("Expected three positive split sizes")
        self.batch_size = batch_size
        self.seed = seed
        self.download = download
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.overfit_batches = overfit_batches
        self.data_train = self.data_val = self.data_test = None

    def prepare_data(self):
        if self.download:
            for train in (True, False):
                datasets.MNIST(self.data_dir, train=train, download=True)

    def _dataset(self, train):
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
        return datasets.MNIST(self.data_dir, train=train, transform=transform)

    def setup(self, stage=None):
        """Use only the training pool for validation. Never resplit the official test set."""
        if stage not in (None, "fit", "validate", "infer", "predict"):
            raise ValueError(f"Unknown stage: {stage}")
        if stage in (None, "fit", "validate") and self.data_val is None:
            pool = self._dataset(True)
            if sum(self.sizes[:2]) != len(pool):
                raise ValueError("Train and validation sizes must partition the training set")
            self.data_train, self.data_val = random_split(
                pool, self.sizes[:2], generator=torch.Generator().manual_seed(self.seed)
            )
            if self.overfit_batches:
                size = min(len(self.data_train), self.batch_size * self.overfit_batches)
                self.data_train = self.data_val = Subset(self.data_train, range(size))
        if stage in (None, "infer", "predict") and self.data_test is None:
            test = self._dataset(False)
            if len(test) != self.sizes[2]:
                raise ValueError("Use the full official test split")
            self.data_test = test

    def _loader(self, dataset, training=False):
        if dataset is None:
            raise RuntimeError("Call setup(stage) before requesting a dataloader")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            worker_init_fn=seed_worker,
            shuffle=training and not self.overfit_batches,
            drop_last=training,
        )

    def train_dataloader(self):
        return self._loader(self.data_train, training=True)

    def val_dataloader(self):
        return self._loader(self.data_val)

    def infer_dataloader(self):
        return self._loader(self.data_test)

    def predict_dataloader(self):
        return self.infer_dataloader()


class SyntheticDataModule(MNISTDataModule):
    """Small deterministic datasets for offline tests with the same loader policy."""

    def __init__(self, **kwargs):
        super().__init__(data_dir=None, download=False, **kwargs)

    def _dataset(self, train):
        count = sum(self.sizes[:2]) if train else self.sizes[2]
        rng = torch.Generator().manual_seed(self.seed if train else self.seed + 1)
        return TensorDataset(
            torch.randn(count, 1, 28, 28, generator=rng),
            torch.randint(10, (count,), generator=rng),
        )
