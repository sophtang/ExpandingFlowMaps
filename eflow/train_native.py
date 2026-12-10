"""Train native EFlow with the released FLM EMA initialization."""
import os
from unittest.mock import patch

import hydra
import torch
from omegaconf import OmegaConf
from eflow import train
from eflow.algo import EFlow
from flm.models.ema import ExponentialMovingAverage

from .checkpoint import CHECKPOINT_GLOBALS
from .initialization import warm_start


def warm_start_native(model, path, logger, source="FLM"):
    if source != "EFlow":
        warm_start(model, path, logger, source)
        return

    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    source_config = payload["hyper_parameters"]["config"]
    if source_config.algo.name not in ("eflow", "bflm"):
        raise ValueError("Expected an EFlow warm-start checkpoint.")
    OmegaConf.set_struct(source_config, False)
    source_config.training.ema = 0.0
    tokenizer = train.flm_dataloader.get_tokenizer(source_config)
    if tokenizer.get_vocab() != model.tokenizer.get_vocab():
        raise ValueError("Native EFlow tokenizer differs from the target tokenizer.")
    # Instantiating on CPU keeps the source spline and its lookup grid together.
    source_model = EFlow(source_config, tokenizer)
    modules = [("backbone", source_model.backbone, model.backbone)]
    if model.config.training.get("warmstart_eflow_gap_head", False):
        if source_model.insertion_head is None or model.insertion_head is None:
            raise ValueError("Copying the donor gap head requires an insertion head on both models.")
        modules.append(("insertion head", source_model.insertion_head, model.insertion_head))
    source_params = (param for param in source_model._get_parameters() if param.requires_grad)
    ema_by_parameter = {}
    for param, shadow in zip(source_params, payload["ema"]["shadow_params"], strict=True):
        if param.shape != shadow.shape:
            raise ValueError("Native EFlow EMA parameter order differs from the source model.")
        ema_by_parameter[id(param)] = shadow

    for label, source_module, target_module in modules:
        target_params = dict(target_module.named_parameters())
        copied = {}
        saved_frozen = 0
        for name, param in source_module.named_parameters():
            shadow = ema_by_parameter.get(id(param))
            if shadow is None and not param.requires_grad:
                # Frozen donor parameters are stored in state_dict outside EMA.
                prefix = "backbone" if label == "backbone" else "insertion_head"
                shadow = payload["state_dict"].get(f"{prefix}.{name}")
                saved_frozen += int(shadow is not None)
            if shadow is None:
                continue
            name = name.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
            if name not in target_params or shadow.shape != target_params[name].shape:
                raise ValueError(f"Native EFlow {label} tensor differs from the target: {name}")
            copied[name] = shadow
        missing = target_params.keys() - copied.keys()
        if (label == "backbone" and model.backbone.learnable_loss_weighting is not None
                and source_model.backbone.learnable_loss_weighting is None):
            # This module weights the training loss only. Keep its standard
            # initialization when enabling it for a continuation.
            missing = {name for name in missing if not name.startswith("learnable_loss_weighting.")}
        if missing:
            raise ValueError(f"Native EFlow EMA omits {label} tensors: {missing}")
        target_module.load_state_dict(copied, strict=False)
        logger.info("Initialized %d EMA and %d frozen native EFlow %s tensors from %s",
                    len(copied) - saved_frozen, saved_frozen, label, path)

    if model.ema is not None:
        model.ema = ExponentialMovingAverage(model._get_parameters(), decay=model.config.training.ema)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config):
    with patch.object(train, "_warmstart_partial", warm_start_native):
        train.main.__wrapped__(config)


def offloaded_training_step(self, *args, **kwargs):
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        return _training_step(self, *args, **kwargs)


_training_step = EFlow.training_step


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("EFLOW_TRAIN_MEMORY_FRACTION", "0.55")))
    if os.environ.get("EFLOW_OFFLOAD_ACTIVATIONS") == "1":
        EFlow.training_step = offloaded_training_step
    with torch.serialization.safe_globals(CHECKPOINT_GLOBALS):
        main()
