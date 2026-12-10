"""Train or evaluate EFlow and EFM language models.

usage:
    python -m eflow.train                       # train EFlow
    python -m eflow.train algo=efm              # train EFM
    python -m eflow.train mode=sample_eval      # generate samples
    python -m eflow.train algo.num_branches=2   # override branching factor
"""

import collections
import functools
import inspect
import json
import os
import sys
import uuid

import fsspec
import hydra
import lightning as L
import omegaconf
import rich.syntax
import rich.tree
import torch

omegaconf.OmegaConf.register_new_resolver('cwd', os.getcwd)
omegaconf.OmegaConf.register_new_resolver(
    'device_count', torch.cuda.device_count)
omegaconf.OmegaConf.register_new_resolver('eval', eval)
omegaconf.OmegaConf.register_new_resolver(
    'div_up', lambda x, y: (x + y - 1) // y)

from flm import dataloader as flm_dataloader
from flm import metrics as flm_metrics
from flm import utils as flm_utils

from eflow.algo import EFlow, EFM


# -- helpers --

@L.pytorch.utilities.rank_zero_only
def _print_config(config, resolve=True, save_cfg=True):
    style = 'dim'
    tree = rich.tree.Tree('CONFIG', style=style, guide_style=style)
    for field in config.keys():
        branch = tree.add(field, style=style, guide_style=style)
        section = config.get(field)
        content = str(section)
        if isinstance(section, omegaconf.DictConfig):
            content = omegaconf.OmegaConf.to_yaml(section, resolve=resolve)
        branch.add(rich.syntax.Syntax(content, 'yaml'))
    rich.print(tree)
    if save_cfg:
        with fsspec.open(
                f'{config.checkpointing.save_dir}/config_tree.txt', 'w') as f:
            rich.print(tree, file=f)


@L.pytorch.utilities.rank_zero_only
def _print_batch(train_ds, valid_ds, tokenizer, k=64):
    for dl_type, dl in [('train', train_ds), ('valid', valid_ds)]:
        print(f'Printing {dl_type} dataloader batch.')
        batch = next(iter(dl))
        print('Batch input_ids.shape', batch['input_ids'].shape)
        first = batch['input_ids'][0, :k]
        last = batch['input_ids'][0, -k:]
        print(f'First {k} tokens:', tokenizer.decode(first))
        print(f'Last {k} tokens:', tokenizer.decode(last))


def _get_model_class(config):
    name = config.algo.name
    if name == 'eflow':
        return EFlow
    elif name == 'efm':
        return EFM
    else:
        raise ValueError(f'unknown algo: {name}. use eflow or efm.')


def _load_from_checkpoint(model_cls, config, tokenizer):
    # guard: the sampling insertion schedule is built from config.algo.insert_end, so
    # eval MUST use the same insert_end the checkpoint was trained with -- otherwise
    # the sampling grid mismatches the insertion head (silent quality loss). read the
    # trained value from the ckpt and force the eval config to match.
    hp = {}
    try:
        hp = torch.load(config.eval.checkpoint_path, map_location='cpu',
                        weights_only=False, mmap=True).get('hyper_parameters', {})
        trained_ie = float(hp['config']['algo']['insert_end'])
    except Exception as e:
        trained_ie = None
        print(f"[insert_end guard] could not read trained insert_end ({e}); "
              f"eval uses config value {config.algo.insert_end}", flush=True)
    if trained_ie is not None and float(config.algo.insert_end) != trained_ie:
        print(f"[insert_end guard] eval insert_end={config.algo.insert_end} != "
              f"trained {trained_ie}; forcing eval to match training.", flush=True)
        config.algo.insert_end = trained_ie
    # time_reparam guard: ckpts predating the knob trained with the warp
    # unconditionally ON (absent key => legacy True). force eval to the trained
    # convention so the 'auto' default can't silently flip the time geometry.
    try:
        trained_tr = hp['config']['algo'].get('time_reparam', True)
    except Exception:
        trained_tr = None
    if trained_tr is not None:
        cur_tr = getattr(config.algo, 'time_reparam', 'auto')
        if str(cur_tr).lower() != str(trained_tr).lower():
            print(f"[time_reparam guard] eval time_reparam={cur_tr} != "
                  f"trained {trained_tr}; forcing eval to match training.",
                  flush=True)
            config.algo.time_reparam = trained_tr
    return model_cls.load_from_checkpoint(
        config.eval.checkpoint_path,
        tokenizer=tokenizer,
        config=config,
        weights_only=False)


def _warmstart_partial(model, ckpt_path, logger, source='FLM'):
    """non-strict name+shape-matched load of a checkpoint into ExpandingDiT.

    works for two sources:
      - FLM ('FLM'): flm's dit shares submodule names with ExpandingDiT; ExpandingDiT's
        noise_embed and optional active_embed stay at random init. note the
        flm dit has no sphere_embed, so spherical ExpandingDiT's sphere_embed stays
        random — use a EFlow source for spherical warm-starts.
      - EFlow ('EFlow'): a prior ExpandingDiT checkpoint with identical architecture, so
        every matching param transfers (incl. sphere_embed in spherical mode).
    ema is reinitialized so its shadow params start at the warm-started weights.
    """
    assert flm_utils.fsspec_exists(ckpt_path), \
        f'pretrained_{source.lower()}_path not found: {ckpt_path}'
    logger.info(
        f'Warm-starting the backbone from {source} ckpt: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('state_dict', ckpt)

    target_sd = model.backbone.state_dict()
    filtered = collections.OrderedDict()
    skipped = []
    for k, v in state_dict.items():
        k_clean = k.replace('._orig_mod.', '.')
        if not k_clean.startswith('backbone.'):
            continue
        k_clean = k_clean[len('backbone.'):]
        if k_clean not in target_sd:
            skipped.append(k_clean)
            continue
        if target_sd[k_clean].shape != v.shape:
            skipped.append(
                f'{k_clean} (shape {tuple(v.shape)} vs '
                f'{tuple(target_sd[k_clean].shape)})')
            continue
        filtered[k_clean] = v
    missing, _ = model.backbone.load_state_dict(filtered, strict=False)
    logger.info(f'  loaded {len(filtered)} tensors into ExpandingDiT')
    if missing:
        logger.info(
            f'  ExpandingDiT keys kept at random init: {len(missing)} '
            f'(e.g. {missing[:5]})')
    if skipped:
        logger.info(
            f'  {source} ckpt keys skipped: {len(skipped)} '
            f'(e.g. {skipped[:5]})')

    if getattr(model, 'ema', None) is not None:
        from flm.models import ema as _ema
        model.ema = _ema.ExponentialMovingAverage(
            list(model._get_parameters()),
            decay=model.config.training.ema)
        logger.info('  re-initialized EMA from warm-started weights')


# -- training --

def _train(model_cls, config, logger, tokenizer):
    logger.info('Starting %s language training.', config.algo.name)
    wandb_logger = None
    if config.get('wandb', None) is not None:
        wid = config.wandb.get('id')
        if not wid or len(str(wid)) > 16:
            wid = str(uuid.uuid4().hex[:8])
        config.wandb.id = wid
        if config.wandb.get('name'):
            config.wandb.name = f'{config.wandb.name}_{wid}'
        wandb_logger = L.pytorch.loggers.WandbLogger(
            config=omegaconf.OmegaConf.to_object(config),
            **config.wandb)

    ckpt_path = None
    if (config.checkpointing.resume_from_ckpt
            and config.checkpointing.resume_ckpt_path is not None
            and flm_utils.fsspec_exists(
                config.checkpointing.resume_ckpt_path)):
        ckpt_path = config.checkpointing.resume_ckpt_path

    callbacks = []
    if 'callbacks' in config:
        for _, cb in config.callbacks.items():
            callbacks.append(hydra.utils.instantiate(cb))

    # flm data loading (expanding language model augments inside the model)
    train_ds, valid_ds = flm_dataloader.get_dataloaders(config, tokenizer)
    _print_batch(train_ds, valid_ds, tokenizer)

    if config.training.finetune_path != '':
        assert flm_utils.fsspec_exists(config.training.finetune_path)
        model = model_cls.load_from_checkpoint(
            config.training.finetune_path,
            tokenizer=tokenizer, config=config, weights_only=False)
    else:
        model = model_cls(config, tokenizer=tokenizer)

    # warm-start the backbone from a prior checkpoint. spherical runs must use
    # pretrained_eflow_path (a EFlow ckpt with a matching sphere_embed); the FLM
    # path has no sphere_embed so it would leave it at random init.
    pretrained_flm_path = config.training.get('pretrained_flm_path', '')
    pretrained_eflow_path = config.training.get('pretrained_eflow_path', '')
    if pretrained_flm_path and pretrained_eflow_path:
        raise ValueError(
            'Set only one of pretrained_flm_path / pretrained_eflow_path.')
    if model.interpolant_type == 'spherical' and pretrained_flm_path:
        raise ValueError(
            'Spherical interpolant cannot warm-start from an FLM ckpt '
            '(no sphere_embed). Use training.pretrained_eflow_path instead.')
    if pretrained_flm_path:
        if config.training.finetune_path != '':
            logger.warning(
                'Both finetune_path and pretrained_flm_path are set; '
                'pretrained_flm_path will overwrite the ExpandingDiT backbone.')
        _warmstart_partial(model, pretrained_flm_path, logger, source='FLM')
    elif pretrained_eflow_path:
        if config.training.finetune_path != '':
            logger.warning(
                'Both finetune_path and pretrained_eflow_path are set; '
                'pretrained_eflow_path will overwrite the ExpandingDiT backbone.')
        _warmstart_partial(model, pretrained_eflow_path, logger, source='EFlow')

    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy),
        logger=wandb_logger)
    # torch 2.6+ defaults weights_only=True, which chokes on the omegaconf/typing.Any
    # globals pickled into our own full-state resume ckpts. safe to disable: trusted source.
    # the kwarg only exists on lightning >= 2.5.3; on older installs a fresh run is
    # unaffected (nothing is loaded), but a resume there would hit the torch default.
    fit_kwargs = {}
    if ckpt_path is not None:
        if 'weights_only' in inspect.signature(trainer.fit).parameters:
            fit_kwargs['weights_only'] = False
        else:
            logger.warning(
                'lightning is too old for Trainer.fit(weights_only=); a resume '
                'may fail under torch>=2.6. upgrade lightning to >=2.5.3.')
    trainer.fit(model, train_ds, valid_ds, ckpt_path=ckpt_path, **fit_kwargs)


# -- sample evaluation --

def _generate_samples(model_cls, config, logger, tokenizer):
    logger.info('Generating samples with %s.', config.algo.name)
    model = _load_from_checkpoint(model_cls, config, tokenizer)

    # on_load_checkpoint defers ema to on_train_start, which never fires in
    # sample_eval; apply the pending ema here so _eval_mode swaps in trained
    # ema weights rather than random-init shadow_params
    if (model.ema is not None
            and getattr(model, '_pending_ema_state', None) is not None):
        model.ema.load_state_dict(model._pending_ema_state)
        model._pending_ema_state = None
    if model.ema is not None:
        model.ema.move_shadow_params_to_device(model.device)

    # full eval model (gpt2-large) for final sample evaluation
    final_eval_model = getattr(
        config.eval, 'gen_ppl_eval_model_name_or_path', 'gpt2-large')
    model.metrics = flm_metrics.Metrics(
        gen_ppl_eval_model_name_or_path=final_eval_model,
        eval_ppl_batch_size=getattr(
            config.eval, 'perplexity_batch_size', 8))

    model.metrics.gen_ppl.reset()
    model.metrics.sample_entropy.reset()
    if config.eval.disable_ema:
        model.ema = None

    all_samples = []
    ins_diags = []
    all_token_ids = []
    all_ins_times = []
    for _ in range(config.sampling.num_sample_batches):
        samples = model.restore_model_and_sample(
            num_steps=config.sampling.steps)
        d = getattr(model, '_last_ins_diag', None)
        if d is not None:
            ins_diags.append(d)
        # token-aligned per-position insertion times (2.0 = pad sentinel)
        lt = getattr(model, '_last_sample_tokens', None)
        li = getattr(model, '_last_sample_ins_times', None)
        if lt is not None and li is not None:
            all_token_ids.extend(lt.tolist())
            all_ins_times.extend(li.tolist())
        model.metrics.record_entropy(model._strip_pad(samples))
        text_samples = model.tokenizer.batch_decode(samples)
        # gen_ppl comparability with fmlm: truncate each sample at its first
        # pad so the trailing pad region doesn't enter the per-token ppl
        ppl_text = model._decode_until_pad(samples)
        model.metrics.record_generative_perplexity(
            ppl_text, config.model.length,
            retokenize=True, device=model.device)
        all_samples.extend(list(text_samples))

    gen_ppl = model.metrics.gen_ppl.compute().item()
    entropy = model.metrics.sample_entropy.compute().item()
    print(f'Generative perplexity: {gen_ppl}')
    print(f'Sample entropy: {entropy}')

    # insertion diagnostics: how many / when tokens were inserted, averaged
    # over the sample batches (trajectory from the last batch)
    if ins_diags:
        def _avg(key):
            return sum(d[key] for d in ins_diags) / len(ins_diags)
        print(f'Insertion diag: '
              f'final_len={_avg("final_len_mean"):.1f}'
              f'±{_avg("final_len_std"):.1f} '
              f'frac_full={_avg("final_len_frac_full"):.2f} '
              f'inserted_batch_std={_avg("inserted_batch_std"):.2f} '
              f'commit_frac={_avg("commit_frac") if "commit_frac" in ins_diags[0] else 0.0:.2f} '
              f'ins_t(q10/50/90)={_avg("ins_time_q10"):.2f}/'
              f'{_avg("ins_time_q50"):.2f}/{_avg("ins_time_q90"):.2f}')
        print(f'Insertion diag: len_traj={ins_diags[-1]["traj"]} '
              f'inserted_per_step={ins_diags[-1]["inserted_mean"]}')

    out_path = config.eval.generated_samples_path
    dump = {
        'generative_ppl': gen_ppl,
        'entropy': entropy,
        'generated_seqs': all_samples,
    }
    if all_token_ids:
        dump['token_ids'] = all_token_ids
        dump['ins_times'] = all_ins_times
    with fsspec.open(out_path, 'w') as f:
        json.dump(dump, f, indent=4)
    print(f'Samples saved at: {out_path}')

    # eval is done and results are flushed to disk. skip interpreter
    # teardown: cuda context destroy can hang uninterruptibly here (even
    # SIGKILL won't reap it), which stalls any harness that runs several
    # sample_evals in sequence. os._exit bypasses teardown entirely.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


# -- ppl evaluation --

def _eval_ppl(model_cls, config, logger, tokenizer):
    logger.info('Evaluating %s perplexity.', config.algo.name)
    model = _load_from_checkpoint(model_cls, config, tokenizer)
    if config.eval.disable_ema:
        model.ema = None
    wandb_logger = None
    if config.get('wandb', None) is not None:
        wandb_logger = L.pytorch.loggers.WandbLogger(
            config=omegaconf.OmegaConf.to_object(config),
            **config.wandb)
    callbacks = []
    if 'callbacks' in config:
        for _, cb in config.callbacks.items():
            callbacks.append(hydra.utils.instantiate(cb))
    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy),
        logger=wandb_logger)
    _, valid_ds = flm_dataloader.get_dataloaders(
        config, tokenizer, skip_train=True, valid_seed=config.seed)
    trainer.validate(model, valid_ds)


# -- entry point --

@hydra.main(version_base=None,
            config_path='../configs', config_name='config')
def main(config):
    L.seed_everything(config.seed)
    _print_config(config, resolve=True, save_cfg=True)

    logger = flm_utils.get_logger(__name__)
    tokenizer = flm_dataloader.get_tokenizer(config)
    model_cls = _get_model_class(config)

    kwargs = dict(model_cls=model_cls, config=config,
                  tokenizer=tokenizer, logger=logger)

    if config.mode == 'sample_eval':
        _generate_samples(**kwargs)
    elif config.mode == 'ppl_eval':
        _eval_ppl(**kwargs)
    else:
        _train(**kwargs)


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
