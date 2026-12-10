"""Pack raw free-growth samples and score both perplexity protocols."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import pad
from omegaconf import OmegaConf

from eflow.algo import EFlow
from eflow.checkpoint import CHECKPOINT_GLOBALS
from efm.distill_paired import InsertionAlignedStudent
from flm import dataloader as flm_dataloader
from .metrics import DEVICE, ContentJudge, packing_token_ids, score


def load_native(config, tokenizer, device, *, integrate_hazard=False, balanced_grid=False,
                growth_fraction=None):
    model = EFlow(config, tokenizer)
    checkpoint = torch.load(config.eval.checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.on_load_checkpoint(checkpoint)
    model._pending_ema_state = checkpoint["ema"]
    schedule = model.augmentation.insertion_schedule
    if (model.length_head is not None or not model.learned_insertion
            or model.insertion_head_mode != "rate" or model.insertion_interval_law != "binomial"
            or config.algo.insertion_schedule != "early_beta" or schedule.insert_end != 0.5):
        raise ValueError("Expected the native free-growth EFlow with the fitted insertion schedule.")
    if config.sampling.get("commit", False) or model.insert_content_head is not None:
        raise ValueError("Native EFlow uses final argmax and independent Gaussian insertions.")
    model.to(device).eval()
    shadow = model._pending_ema_state["shadow_params"]
    trained = [param for param in model._get_parameters() if param.requires_grad]
    if [param.shape for param in trained] != [param.shape for param in shadow]:
        raise ValueError("Checkpoint EMA does not match the trainable EFlow parameters.")
    model.ema.load_state_dict(model._pending_ema_state)
    model.ema.move_shadow_params_to_device(model.device)
    model._pending_ema_state = None
    if integrate_hazard:
        OmegaConf.update(config, "sampling.integrate_insertion_hazard", True, force_add=True)
    if balanced_grid:
        OmegaConf.update(config, "sampling.balanced_eflow_grid", True, force_add=True)
    if growth_fraction is not None:
        OmegaConf.update(config, "sampling.eflow_growth_grid_fraction", growth_fraction, force_add=True)
    print(f"Native rate head, Binomial growth, cutoff {schedule.insert_end}, "
          f"beta shape {schedule.base.shape}, uniform mass {schedule.base.uniform_mass}, "
          f"integrated schedule hazard {integrate_hazard}, balanced grid {balanced_grid}, "
          f"growth grid fraction {growth_fraction or schedule.insert_end}.", flush=True)
    return model


def load_student(checkpoint, device=DEVICE):
    path = str(checkpoint)
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    cfg = saved["hyper_parameters"]["config"]
    cfg.mode = "sample_eval"
    cfg.eval.checkpoint_path = path
    tok = flm_dataloader.get_tokenizer(cfg)
    model = InsertionAlignedStudent(cfg, tok)
    torch.nn.Module.load_state_dict(model, saved["state_dict"], strict=True)
    with torch.no_grad():
        for p, shadow in zip(model._get_parameters(), saved["ema"]["shadow_params"], strict=True):
            assert p.shape == shadow.shape
            p.copy_(shadow)
    return model.to(device).eval(), tok



def exact_width_content(model):
    """Use the same per-document content width as exact-width training."""
    original = model.forward

    def forward(latent, source, noise, target=None, **kwargs):
        active = kwargs.get("active_mask")
        if active is None or kwargs.get("return_hidden", False):
            return original(latent, source, noise, target, **kwargs)
        width = max(1, int(active.sum()))
        if width >= latent.shape[1]:
            return original(latent, source, noise, target, **kwargs)
        kwargs["active_mask"] = active[:, :width]
        logits = original(latent[:, :width].contiguous(), source, noise[:, :width],
                          target, **kwargs)
        return pad(logits, (0, 0, 0, latent.shape[1] - width))

    return patch.object(model, "forward", forward)


def native_boundary_stats(rows, tokenizer):
    active = rows.ne(tokenizer.pad_token_id)
    positions = torch.arange(rows.shape[1]).expand_as(rows)
    nonempty = active.any(dim=-1, keepdim=True)
    first = active & positions.eq(positions.masked_fill(~active, rows.shape[1]).amin(-1, keepdim=True))
    last = active & positions.eq(positions.masked_fill(~active, -1).amax(-1, keepdim=True))
    bos = active & rows.eq(tokenizer.bos_token_id)
    eos = active & rows.eq(tokenizer.eos_token_id)
    return {
        "source_rows": rows.shape[0],
        "nonempty_rows": int(nonempty.sum()),
        "rows_starting_with_bos": int((bos & first).sum()),
        "rows_ending_with_eos": int((eos & last).sum()),
        "bos_outside_start": int((bos & ~first).sum()),
        "eos_outside_end": int((eos & ~last).sum()),
    }


def restore_completed(output, report, *, resume):
    if not resume or not output.exists():
        return
    recorded = json.loads(output.read_text())
    # Older reports predate the protocol field and always stripped native CLS.
    recorded.get("protocol", {}).setdefault("strip_cls", True)
    if any(recorded.get(key) != value for key, value in report.items() if key != "settings"):
        raise ValueError(f"Cannot resume with different evaluation settings in {output}.")
    for budget, result in recorded["settings"].items():
        if result["packed_blocks"] != report["protocol"]["blocks"]:
            raise ValueError(f"Budget {budget} in {output} has an incomplete score.")
    report["settings"].update(recorded["settings"])


@torch.inference_mode()
def evaluate(args):
    if args.resume and args.save_drafts:
        raise ValueError("Resume applies to score reports only.")
    if args.save_drafts and len(args.steps) != 1:
        raise ValueError("A saved draft stream must come from one sampling budget.")
    torch.backends.cuda.matmul.allow_tf32 = True
    memory_fraction = float(os.environ.get("EFLOW_EVAL_MEMORY_FRACTION", "0.28"))
    if not 0 < memory_fraction <= 1:
        raise ValueError("EFLOW_EVAL_MEMORY_FRACTION must be in (0, 1].")
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    if args.stage == "teacher":
        payload = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
        cfg = payload["hyper_parameters"]["config"]
        del payload
        cfg.eval.checkpoint_path = str(args.checkpoint)
        tokenizer = flm_dataloader.get_tokenizer(cfg)
        model = load_native(cfg, tokenizer, DEVICE, integrate_hazard=args.conditional_hazard,
                            balanced_grid=args.growth_grid_fraction is not None,
                            growth_fraction=args.growth_grid_fraction)
        model.ema.copy_to(model._get_parameters())
    else:
        model, tokenizer = load_student(checkpoint=args.checkpoint)
    if args.native_stochastic and args.stage != "student":
        raise ValueError("Native stochastic transport requires a EFM student.")
    model.config.sampling.gamma = float(args.native_stochastic)
    if args.native_stochastic:
        OmegaConf.update(model.config, "sampling.per_position_stochastic", True, force_add=True)
    model.config.sampling.noise_removal = "none"
    model.config.sampling.refinement_rounds = 0
    sampling = model.config.sampling
    strip_cls = getattr(args, "strip_cls", False) or tokenizer.cls_token_id is None
    propensity = getattr(args, "shared_insertion_propensity", None)
    if propensity is not None:
        if args.stage != "student" or not all(math.isfinite(x) and x > 0 for x in propensity):
            raise ValueError("Shared insertion propensity requires a student and two positive finite beta shapes.")
        OmegaConf.update(sampling, "shared_insertion_propensity", list(propensity), force_add=True)
    if model.config.data.wrap or sampling.fixed_length:
        raise ValueError("Expected an unpacked checkpoint with learned free growth.")
    if (sampling.get("use_gumbel_argmax", False)
            or sampling.get("ban_anchor_tokens_at_tail", False)
            or getattr(model.augmentation, "anchor_mode", "none") != "none"):
        raise ValueError("Raw evaluations require native argmax without token constraints.")
    transport_overrides = (
        "t_denoise_min", "experimental_transport_grid", "experimental_transport_gamma_decay",
        "force_insert_substeps", "insert_substeps",
    )
    enabled_overrides = [name for name in transport_overrides if sampling.get(name)]
    if enabled_overrides:
        raise ValueError(f"Raw evaluations require the native schedule. Enabled overrides: {enabled_overrides}")
    verify_elision = args.verify_empty_growth_elision
    if verify_elision is not None and (args.stage != "student" or verify_elision < 0):
        raise ValueError("Empty-state elision needs a student and a nonnegative replay count.")
    width = int(model.config.model.length)
    blocks = args.blocks if args.blocks is not None else {128: 200, 1024: 64}[width]
    exact_width = model.config.algo.get("released_exact_active_width", False)
    if args.match_training_width and (
        not exact_width or not model.config.sampling.get("expose_content_active_mask", False)
        or model.insert_content_head is not None
    ):
        raise ValueError("Matching training width requires an exact-width student with separate growth.")
    batch_size = 1 if exact_width else {128: 16, 1024: 2}[width]
    entropy_floor = {128: 4.0, 1024: 5.2}[width]
    report = {"checkpoint": str(args.checkpoint), "stage": args.stage, "seed": args.seed,
              "gamma": model.config.sampling.gamma, "entropy_floor": entropy_floor,
              "generation_batch_size": batch_size, "settings": {},
              "readout": "native_argmax", "learned_free_growth": True,
              "refinement_rounds": sampling.refinement_rounds,
              "noise_removal": sampling.noise_removal}
    if sampling.get("shared_insertion_propensity") is not None:
        report["shared_insertion_propensity"] = list(sampling.shared_insertion_propensity)
        report["shared_insertion_time_power"] = float(sampling.get("shared_insertion_time_power", 1.))
    if args.stage == "student" and (
        sampling.get("posterior_refresh") is not None or sampling.get("stochastic_endpoint_transport", False)
    ):
        refresh = model._posterior_refresh_rate()
        report["posterior_refresh"] = refresh
        report["stochastic_endpoint_transport"] = refresh == 1.0
        report["gamma"] = refresh
        if model.config.algo.get("condition_reset_on_destination", False):
            report["reset_content_conditioning"] = "destination"
    if args.native_stochastic:
        report["per_position_stochastic"] = True
    if args.fingerprint_cutoff:
        report["fingerprint_cutoff"] = True
    if args.diagnostic_readout_time is not None:
        if args.stage != "teacher" or not args.fingerprint_cutoff:
            raise ValueError("A fixed readout time is only available in the native EFlow diagnostic.")
        OmegaConf.update(model.config, "sampling.diagnostic_readout_time",
                         args.diagnostic_readout_time, force_add=True)
        report["diagnostic_readout_time"] = args.diagnostic_readout_time
    work = []
    cutoff_call = None
    cutoff_inputs = []

    def count(_module, inputs, _result):
        if cutoff_call == len(work) and len(cutoff_inputs) < 4:
            # Take the same latent slice from the first tail input of four batches.
            cutoff_inputs.append(inputs[0][:, :16, :32].detach().float().cpu())
        work.append(inputs[0].shape[1])

    width_forward = exact_width_content(model) if args.match_training_width else nullcontext()
    if args.match_training_width:
        report["matched_training_width"] = True
    direct_counts = (
        args.stage == "student"
        and model.config.algo.get("insertion_head_mode") == "integrated"
        and model.config.algo.get("scale_integrated_gap_means", False)
    )
    if direct_counts and (
        not model.learned_insertion or model.insertion_head is None
        or model.config.algo.get("insertion_head_warmup_steps", 0) > 0
    ):
        raise ValueError("Direct-count evaluation requires an active learned insertion head.")
    initial_length = args.stage == "student" and sampling.get("length_draw") == "initial"
    if initial_length:
        report["length_draw"] = "initial"

    if args.measure_growth:
        report["measure_growth"] = True
        if (model.config.algo.get("insertion_head_mode") == "integrated"
                and model.config.algo.get("scale_integrated_gap_means", False)):
            report["growth_sampler"] = {
                "head": "direct_per_gap_count",
                "law": model.insertion_interval_law,
                "cutoff": float(model.augmentation.insertion_schedule.insert_end),
            }
            growth_fraction = sampling.get("efm_growth_grid_fraction")
            if growth_fraction is None:
                report["growth_sampler"]["max_intervals"] = int(model.config.algo.get("max_growth_intervals", 0))
            else:
                report["growth_sampler"]["growth_grid_fraction"] = float(growth_fraction)
            if spread := model.config.algo.get("shared_gap_rate_spread", 0.0):
                report["growth_sampler"]["shared_gap_rate_spread"] = float(spread)
            first_mass = model.config.algo.get("first_of_two_growth_mass")
            if first_mass is not None:
                report["growth_sampler"]["first_of_two_growth_mass"] = float(first_mass)
            if model.config.algo.get("insertion_schedule") == "early_beta":
                schedule = model.augmentation.insertion_schedule
                report["growth_sampler"].update(
                    schedule="early_beta", beta_shape=schedule.base.shape,
                    uniform_mass=schedule.base.uniform_mass,
                    first_of_two_growth_mass=schedule.base.at(torch.tensor(0.5)).item(),
                )
            if model.config.algo.get("insertion_schedule") == "piecewise_linear":
                report["growth_sampler"]["schedule"] = "piecewise_linear"
                report["growth_sampler"]["schedule_midpoint_mass"] = float(
                    model.config.algo.schedule_midpoint_mass
                )
    checkpoint = args.checkpoint.resolve(strict=True)
    info = checkpoint.stat()
    report["checkpoint"] = str(checkpoint)
    report["protocol"] = {
        "blocks": blocks, "boundary_losses": args.boundary_losses,
        "strip_cls": strip_cls,
        "verify_empty_growth_elision": verify_elision,
        "checkpoint_bytes": info.st_size, "checkpoint_modified_ns": info.st_mtime_ns,
    }
    restore_completed(args.output, report, resume=args.resume)
    measure_interval_lengths = args.measure_growth and direct_counts
    remaining = [steps for steps in args.steps if str(steps) not in report["settings"]]
    if not remaining:
        return
    judge = ContentJudge("gpt2-large", 16 if width == 128 else 1, DEVICE)
    model.metrics.eval_ppl_batch_size = 1

    def reject_length_head(_module, _inputs):
        raise RuntimeError("Direct-count evaluation called the total-length head.")

    length_guard = (model.length_head.register_forward_pre_hook(reject_length_head)
                    if direct_counts and not initial_length and model.length_head is not None else nullcontext())
    with width_forward, length_guard, model.backbone.register_forward_hook(count):
        for steps in remaining:
            print(f"Generating {blocks} packed blocks at {steps} intervals", flush=True)
            torch.manual_seed(args.seed)
            if args.fingerprint_cutoff:
                if args.stage != "teacher" or not sampling.get("balanced_eflow_grid", False):
                    raise ValueError("Cutoff fingerprinting requires the native EFlow split grid.")
                cutoff_call = 2 * round(steps * sampling.eflow_growth_grid_fraction)
                cutoff_inputs.clear()
            batches, positions = [], []
            tokens = 0
            calls = None
            verified_sequences = 0
            growth_intervals, growth_lengths, interval_counts = [], [], []
            first_interval_lengths = []
            required_tokens = blocks * (width - 2) + 2
            next_quarter = 1
            for _ in range(max(256, (required_tokens + batch_size - 1) // batch_size)):
                work.clear()
                if verify_elision is not None and (verify_elision == 0 or verified_sequences < verify_elision):
                    cpu_rng = torch.get_rng_state()
                    gpu_rng = torch.cuda.get_rng_state(DEVICE)
                    OmegaConf.update(model.config, "sampling.skip_empty_growth_backbone", False, force_add=True)
                    reference = model.generate_samples(batch_size, steps)
                    reference_calls = len(work)
                    reference_cpu_rng = torch.get_rng_state()
                    reference_gpu_rng = torch.cuda.get_rng_state(DEVICE)
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(gpu_rng, DEVICE)
                    work.clear()
                    OmegaConf.update(model.config, "sampling.skip_empty_growth_backbone", True, force_add=True)
                    rows = model.generate_samples(batch_size, steps)
                    if (not torch.equal(rows, reference) or len(work) != reference_calls - 1
                            or not torch.equal(torch.get_rng_state(), reference_cpu_rng)
                            or not torch.equal(torch.cuda.get_rng_state(DEVICE), reference_gpu_rng)):
                        raise ValueError("Empty-state elision failed full-sample parity.")
                    verified_sequences += len(rows)
                else:
                    rows = model.generate_samples(batch_size, steps)
                rows = rows.cpu()
                if args.measure_growth:
                    times = model._last_sample_ins_times
                    if not torch.equal(times < 2, rows.ne(tokenizer.pad_token_id)):
                        raise ValueError("Token and insertion-time masks disagree.")
                    ordered = times.sort(dim=1).values
                    active = ordered < 2
                    later = active[:, 1:] & (ordered[:, 1:] > ordered[:, :-1])
                    growth_intervals.append(active[:, 0].long() + later.sum(dim=1))
                    growth_lengths.append(active.sum(dim=1))
                    interval_counts.append(model._last_ins_diag["inserted_mean"])
                    if measure_interval_lengths:
                        # Record the count inserted at the left endpoint of the first interval.
                        first_interval_lengths.append(times.abs().le(1e-6).sum(dim=1))
                if calls is None:
                    calls = len(work)
                elif calls != len(work):
                    raise ValueError("Content/growth call count changed between batches.")
                batches.append(rows)
                positions.extend([sum(work)] * len(rows))
                ids = packing_token_ids(rows.tolist(), tokenizer, strip_cls=strip_cls)
                tokens += sum(len(row) + 1 for row in ids)
                if (steps >= 256 or args.measure_growth) and tokens * 4 >= required_tokens * next_quarter:
                    completed_quarters = min(4, tokens * 4 // required_tokens)
                    print(f"At {steps} intervals: collected {tokens:,}/{required_tokens:,} "
                          f"repacking tokens from {len(positions):,} samples.", flush=True)
                    next_quarter = completed_quarters + 1
                if tokens >= required_tokens:
                    break
            drafts = torch.cat(batches)
            result = score(drafts, tokenizer, judge, width, blocks, calls,
                           token_positions=positions, release_metrics=model.metrics,
                           boundary_losses=args.boundary_losses, strip_cls=strip_cls)
            result["backbone_calls_per_native_batch"] = calls
            result["generated_source_documents"] = drafts.shape[0]
            result["generated_calls_per_block"] = calls * drafts.shape[0] / blocks
            if args.fingerprint_cutoff:
                if len(cutoff_inputs) != 4:
                    raise ValueError("Expected four first-tail backbone inputs.")
                result["cutoff_input_sha256"] = hashlib.sha256(
                    torch.cat(cutoff_inputs).numpy().tobytes()).hexdigest()
            schedule = model.augmentation.insertion_schedule
            if (args.stage == "teacher" and args.measure_growth
                    and model.insertion_head_mode == "rate"
                    and model.config.algo.get("insertion_schedule") == "early_beta"):
                cutoff = float(getattr(schedule, "insert_end", 1.0))
                beta_schedule = getattr(schedule, "base", schedule)
                result["native_growth_sampler"] = {
                    "schedule": "early_beta",
                    "cutoff": cutoff,
                    "beta_shape": float(beta_schedule.shape),
                    "uniform_mass": float(beta_schedule.uniform_mass),
                    "law": model.insertion_interval_law,
                    "mixing_schedule": model.config.algo.mixing_schedule,
                    "integrate_hazard": bool(sampling.get("integrate_insertion_hazard", False)),
                    "balanced_grid": bool(sampling.get("balanced_eflow_grid", False)),
                    "growth_grid_fraction": float(sampling.get("eflow_growth_grid_fraction", cutoff)),
                    "early_token_commit": bool(sampling.get("commit", False)),
                    "learned_insertion_prior": model.insert_content_head is not None,
                    "active_only_attention": bool(getattr(model.backbone, "active_only_attention", False)),
                    "capacity_scaled_rate": bool(model.config.algo.get("scale_rate_gap_means", False)),
                }
                if model.config.algo.mixing_schedule == "argmax_quadratic":
                    right_width = model.config.algo.get("argmax_quadratic_right_eps")
                    result["native_growth_sampler"]["terminal_patch_width"] = float(
                        model.config.algo.get("argmax_quadratic_eps", 0.05)
                        if right_width is None else right_width)
            if args.measure_growth:
                intervals = torch.cat(growth_intervals)
                lengths = torch.cat(growth_lengths)
                result["growth"] = {
                    "source_samples": int(lengths.numel()),
                    "empty_samples": int(lengths.eq(0).sum()),
                    "multi_interval_fraction": intervals.ge(2).float().mean().item(),
                    "mean_occupied_intervals": intervals.float().mean().item(),
                    "final_length_mean": lengths.float().mean().item(),
                    "final_length_std": lengths.float().std(unbiased=False).item(),
                    "length_histogram": lengths.bincount(minlength=width + 1).tolist(),
                    "inserted_tokens_mean_by_interval": torch.tensor(interval_counts).mean(dim=0).tolist(),
                }
                quantiles = torch.tensor([0.1, 0.5, 0.9])
                result["growth"]["length_quantiles_10_50_90"] = lengths.float().quantile(quantiles).tolist()
                if measure_interval_lengths:
                    first = torch.cat(first_interval_lengths).float()
                    later = lengths.float() - first
                    result["growth"]["first_interval_length_quantiles_10_50_90"] = first.quantile(quantiles).tolist()
                    result["growth"]["first_interval_length_std"] = first.std(unbiased=False).item()
                    result["growth"]["later_insertions_length_quantiles_10_50_90"] = later.quantile(quantiles).tolist()
                    result["growth"]["later_insertions_length_std"] = later.std(unbiased=False).item()
            if width == 128:
                result["native_boundaries"] = native_boundary_stats(drafts, tokenizer)
            if result.get("packed_blocks") != blocks:
                raise RuntimeError(f"Insufficient generated text for {blocks} complete packed blocks.")
            if verify_elision is not None:
                result["empty_growth_elision_verified_sequences"] = verified_sequences
            report["settings"][str(steps)] = result
            pending = args.output.with_suffix(".json.tmp")
            pending.write_text(json.dumps(report, indent=2) + "\n")
            pending.replace(args.output)
            if args.save_drafts:
                provenance = {
                    "dataset": {128: "lm1b", 1024: "owt"}[width],
                    "checkpoint": str(args.checkpoint), "seed": args.seed,
                    "steps": steps, "gamma": model.config.sampling.gamma,
                    "strip_cls": strip_cls,
                }
                torch.save({"provenance": provenance, "samples": [drafts]}, args.save_drafts)
            release = result["release_score"]
            print(f"{steps} intervals, {calls} native backbone calls, "
                  f"Gen-PPL {release['ppl']:.2f}, entropy {release['entropy']:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("teacher", "student"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--strip-cls", action="store_true")
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--resume", action="store_true", help="Keep completed, matching score rows.")
    parser.add_argument("--measure-growth", action="store_true",
                        help="Measure distinct occupied insertion intervals per generated document.")
    parser.add_argument("--shared-insertion-propensity", type=float, nargs=2, metavar=("ALPHA", "BETA"),
                        help="Use a shared per-document Beta propensity for binomial growth.")
    parser.add_argument("--boundary-losses", action="store_true")
    parser.add_argument("--fingerprint-cutoff", action="store_true")
    parser.add_argument("--diagnostic-readout-time", type=float)
    parser.add_argument("--save-drafts", type=Path)
    parser.add_argument("--verify-empty-growth-elision", nargs="?", type=int, const=0,
                        help="Verify the first N source samples per budget, or all if omitted.")
    parser.add_argument("--match-training-width", action="store_true",
                        help="Match exact-width content forwards throughout growth and denoising.")
    parser.add_argument("--native-stochastic", action="store_true",
                        help="Use the native per-position Gaussian transport with full noise refresh.")
    parser.add_argument("--conditional-hazard", action="store_true")
    parser.add_argument("--growth-grid-fraction", type=float)
    args = parser.parse_args()
    if args.growth_grid_fraction is not None and not 0 < args.growth_grid_fraction < 1:
        parser.error("--growth-grid-fraction must be in (0, 1)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.serialization.safe_globals(CHECKPOINT_GLOBALS):
        evaluate(args)
