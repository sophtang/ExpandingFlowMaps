"""Train or resume the EFM graph student."""

import hydra
import lightning as L

from graphs import train
from graphs.algo import EFMGraph


class ResumeProgressBar(L.pytorch.callbacks.RichProgressBar):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Lightning may resume within an epoch without calling its start hook.
        if self.train_progress_bar_id is None:
            self.on_train_epoch_start(trainer, pl_module)
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(config):
    if config.algo.name != "efm":
        raise ValueError("Select algo=efm for EFM graph training.")
    L.seed_everything(config.seed)
    train._print_config(config, resolve=True)
    train.train_model(config, train.flm_utils.get_logger(__name__), EFMGraph, ResumeProgressBar())


if __name__ == "__main__":
    main()
