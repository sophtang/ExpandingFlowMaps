"""Transfer released FLM and FMLM EMA weights by parameter name."""
from pathlib import Path

import torch
from omegaconf import OmegaConf

from eflow import train as eflow_train
from flm.algo import FLM, FMLM
from flm.models.ema import ExponentialMovingAverage


def source_backbone(path):
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    cfg = payload["hyper_parameters"]["config"]
    OmegaConf.set_struct(cfg, False)
    cfg.training.ema = 0.
    if "learnable_loss_weighting" not in cfg.algo:
        cfg.algo.learnable_loss_weighting = False
    tokenizer = eflow_train.flm_dataloader.get_tokenizer(cfg)
    cls = {"flm": FLM, "fmlm": FMLM}[Path(path).stem.rsplit("_", 1)[-1]]
    # Instantiate on meta to get the exact EMA parameter order without allocating a second model.
    with torch.device("meta"):
        source = cls(cfg, tokenizer=tokenizer)
    names = {id(value): name for name, value in source.backbone.named_parameters()}
    out = {}
    for param, shadow in zip((p for p in source._get_parameters() if p.requires_grad),
                             payload["ema"]["shadow_params"], strict=True):
        if param.shape != shadow.shape:
            raise ValueError("Released EMA shape mismatch.")
        name = names.get(id(param))
        if name is not None:
            out[name.replace("._orig_mod.", ".").removeprefix("_orig_mod.")] = shadow
    return tokenizer, out


def copy_backbone(model, path, *, target_time_only=False):
    tokenizer, source = source_backbone(path)
    old_vocab, new_vocab = tokenizer.get_vocab(), model.tokenizer.get_vocab()
    if any(new_vocab.get(token) != token_id for token, token_id in old_vocab.items()):
        raise ValueError("Released token IDs do not match the target tokenizer.")
    target = dict(model.backbone.named_parameters())
    filtered = {name: value for name, value in source.items()
                if name in target and value.shape == target[name].shape
                and (not target_time_only or name.startswith("sigma_map_prime."))}
    required = {"sigma_map_prime.mlp.2.weight"} if target_time_only else {
        "vocab_embed.embedding", "output_layer.linear.weight", "blocks.0.attn_qkv.weight",
    }
    if not required <= filtered.keys():
        raise ValueError(f"Required backbone weights did not transfer: {required - filtered.keys()}")
    model.backbone.load_state_dict(filtered, strict=False)
    if not target_time_only and len(filtered) < 120:
        raise ValueError(f"Transferred only {len(filtered)} backbone tensors.")
    print(f"Copied {len(filtered)} EMA backbone tensors from {path}", flush=True)


def warm_start(model, path, logger, source="FLM"):
    copy_backbone(model, path)
    if model.ema is not None:
        model.ema = ExponentialMovingAverage(model._get_parameters(), decay=model.config.training.ema)
