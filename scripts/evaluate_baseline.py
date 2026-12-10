"""Replay released FLM or FMLM at the standardized packing and call budgets."""
import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from eflow import train as _register_resolvers
from eflow.checkpoint import CHECKPOINT_GLOBALS
from flm import dataloader
from flm.algo import FLM, FMLM
from .metrics import DEVICE, ContentJudge, release_score, score


@torch.inference_mode()
def evaluate(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(0.26)
    payload = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    config = payload["hyper_parameters"]["config"]
    ema = payload["ema"]
    tokenizer = dataloader.get_tokenizer(config)
    OmegaConf.set_struct(config, False)
    config.training.ema = ema["decay"]
    config.mode = "sample_eval"
    config.eval.checkpoint_path = str(args.checkpoint)
    config.eval.disable_ema = False
    config.sampling.gamma = 1.0 if args.method == "fmlm" else 0.0
    if "learnable_loss_weighting" not in config.algo:
        config.algo.learnable_loss_weighting = False
    model_class = {"flm": FLM, "fmlm": FMLM}[args.method]
    model = model_class(config, tokenizer=tokenizer)
    model.on_load_checkpoint(payload)
    model.load_state_dict(payload["state_dict"])
    model.to(DEVICE).eval()
    model.ema.load_state_dict(ema)
    model.ema.move_shadow_params_to_device(DEVICE)
    model._eval_mode()
    del payload

    width = config.model.length
    strip_cls = getattr(args, "strip_cls", False) or tokenizer.cls_token_id is None
    blocks, batch = {128: (200, 16), 1024: (64, 4)}[width]
    blocks = args.blocks or blocks
    judge = ContentJudge("gpt2-large", batch, DEVICE)
    report = {"checkpoint": str(args.checkpoint.resolve()), "seed": args.seed,
              "kind": args.method, "gamma": config.sampling.gamma, "strip_cls": strip_cls,
              "settings": {}}
    calls = 0

    def count(*_):
        nonlocal calls
        calls += 1

    def generate(size, budget):
        nonlocal calls
        calls = 0
        generated = model.generate_samples(size, budget).cpu()
        if calls != budget:
            raise RuntimeError(f"Expected {budget} backbone calls, counted {calls}.")
        return generated

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with model.backbone.register_forward_hook(count):
        for budget in args.steps:
            torch.manual_seed(args.seed)
            rows = torch.cat([generate(min(batch, blocks - start), budget)
                              for start in range(0, blocks, batch)])
            # The archived run also scored the initial fixed-width samples.
            # Keep the same judge initialization before scoring the repacked stream.
            release_score(rows, tokenizer, model.metrics, width, skip_special_tokens=True)
            for _ in range(blocks):
                result = score(rows, tokenizer, judge, width, blocks, budget,
                               token_positions=[width * budget] * len(rows),
                               release_metrics=model.metrics, strip_cls=strip_cls)
                if result.get("packed_blocks") == blocks:
                    break
                rows = torch.cat((rows, generate(batch, budget)))
            else:
                raise RuntimeError(f"Unable to pack {blocks} blocks at budget {budget}.")
            report["settings"][str(budget)] = {"same_packing": result}
            pending = args.output.with_suffix(".json.tmp")
            pending.write_text(json.dumps(report, indent=2) + "\n")
            pending.replace(args.output)
            release = result["release_score"]
            print(f"{budget} backbone calls, Gen-PPL {release['ppl']:.2f}, "
                  f"entropy {release['entropy']:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("flm", "fmlm"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--strip-cls", action="store_true")
    args = parser.parse_args()
    if (args.blocks is not None and args.blocks <= 0) or min(args.steps) <= 0:
        parser.error("Block and step counts must be positive.")
    with torch.serialization.safe_globals(CHECKPOINT_GLOBALS):
        evaluate(args)
