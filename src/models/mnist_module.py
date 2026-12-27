"""MNIST classification task. Own the network, loss and optimizer policy."""

from torch import nn


class MNISTModule(nn.Module):
    """Use Hydra's optimizer and scheduler factories only when fitting."""

    def __init__(self, net, loss, optimizer, scheduler=None, compile=False):
        super().__init__()
        self.net = net
        self.loss_fn = loss
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.compile_model = compile

    @property
    def checkpoint_model(self):
        """Keep weights portable to a standalone SimpleDenseNet."""
        return self.net

    def forward(self, images):
        return self.net(images)

    def model_step(self, batch):
        """Compute one loss and correctness value per sample for distributed reduction."""
        images, targets = batch
        logits = self(images)
        losses = self.loss_fn(logits, targets)
        if losses.shape != (len(targets),):
            raise ValueError("Use reduction='none' to provide one loss per sample")
        return {
            "loss": losses,
            "score": (logits.argmax(dim=1) == targets).float(),
            "logits": logits,
            "targets": targets,
        }

    def training_step(self, batch, batch_idx):
        output = self.model_step(batch)
        return {"loss": output["loss"].mean(), "score": output["score"]}

    def validation_step(self, batch, batch_idx):
        return self.model_step(batch)

    def infer_step(self, batch, batch_idx):
        return self.model_step(batch)

    def predict_step(self, batch, batch_idx):
        """Return unnormalized logits in sample order."""
        images, _ = batch
        return self(images)

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(params=self.parameters())
        if self.scheduler_factory is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": self.scheduler_factory(optimizer=optimizer),
                "monitor": "val/loss",
            },
        }
