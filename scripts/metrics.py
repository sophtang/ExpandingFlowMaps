"""Native-sample packing and GPT-2 Large release scoring."""
from collections import Counter, defaultdict
from math import exp, log
import math
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from flm import dataloader as flm_dataloader
from flm.hub import REVISIONS

DEVICE = torch.device("cuda")


def sentence_stats(rows, pad_id):
    lengths, entropies = [], []
    for row in rows:
        counts = Counter(token for token in row if token != pad_id)
        length = sum(counts.values())
        lengths.append(length)
        entropies.append(-sum((n / length) * log(n / length) for n in counts.values()))
    return np.asarray(lengths), np.asarray(entropies)


class ContentJudge:
    def __init__(self, name, batch_size, device):
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISIONS.get(name))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'right'
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=REVISIONS.get(name)
        ).to(device).eval()
        self.batch_size = batch_size
        self.device = device

    def score(self, text, lengths, bands):
        sums = []
        for start in range(0, len(text), self.batch_size):
            batch = self.tokenizer(text[start:start + self.batch_size],
                                   padding=True, truncation=True,
                                   return_tensors='pt').to(self.device)
            valid = batch.attention_mask[:, 1:].bool()
            if not valid.any():
                sums.extend((0.0, 0) for _ in valid)
                continue
            logits = self.model(**batch).logits[:, :-1].float().transpose(1, 2)
            loss = F.cross_entropy(logits, batch.input_ids[:, 1:], reduction='none')
            nlls = (loss * valid).sum(1, dtype=torch.float64).tolist()
            sums.extend(zip(nlls, valid.sum(1).tolist()))
        nll, tokens = np.asarray(sums).T
        scores = {}
        bands = ((0, None), *bands)
        for lo, hi in bands:
            mask = lengths >= lo
            if hi is not None:
                mask &= lengths <= hi
            count = int(tokens[mask].sum())
            label = 'all' if (lo, hi) == (0, None) else f'{lo}-{hi or "max"}'
            scores[label] = {'ppl': exp(nll[mask].sum() / count) if count else None,
                             'judge_tokens': count, 'sentences': int(mask.sum())}
        return scores


def release_score(rows, tok, metrics, width, *, boundary_losses=False, skip_special_tokens=False):
    """Score packed token IDs using the FMLM release's text and entropy protocol."""
    metrics.gen_ppl.reset()
    metrics.sample_entropy.reset()
    samples = torch.as_tensor(rows, dtype=torch.long)
    metrics.record_entropy(samples)
    texts = tok.batch_decode(samples, skip_special_tokens=skip_special_tokens)
    if boundary_losses:
        tokenizer_ids, _, context = metrics._eval_retokenize(texts, width, DEVICE)
        if tokenizer_ids.shape[1] > context:
            raise ValueError("Boundary-loss accounting requires a single evaluation context")
        separator_ids = {(metrics.tokenizer.eos_token_id,)}
        if tok.eos_token:
            separator_ids.update(tuple(metrics.tokenizer.encode(prefix + tok.eos_token, add_special_tokens=False))
                                 for prefix in ("", " "))
        separator = torch.zeros_like(tokenizer_ids, dtype=torch.bool)
        after_separator = torch.zeros_like(separator)
        for phrase in separator_ids:
            length = len(phrase)
            if not 0 < length <= tokenizer_ids.shape[1] or None in phrase:
                continue
            matches = tokenizer_ids.unfold(1, length, 1).eq(tokenizer_ids.new_tensor(phrase)).all(-1)
            for offset in range(length):
                separator[:, offset:offset + matches.shape[1]] |= matches
            after_separator[:, length:] |= matches[:, :-1]
        after_separator &= ~separator
        n = min(metrics.eval_ppl_batch_size, len(texts))
        offsets = iter(range(0, len(texts) // n * n, n))
        update = metrics.gen_ppl.update
        groups = {}

        def collect(nll, valid):
            start = next(offsets)
            sep = separator[start:start + n, 1:]
            after_sep = after_separator[start:start + n, 1:]
            for name, mask in (("separator", sep), ("after_separator", after_sep),
                               ("other", ~(sep | after_sep))):
                weight = (valid * mask).sum().item()
                total = (nll * mask).sum().item()
                previous = groups.get(name, (0., 0.))
                groups[name] = previous[0] + total, previous[1] + weight
            return update(nll, valid)

        with patch.object(metrics.gen_ppl, "update", side_effect=collect):
            metrics.record_generative_perplexity(texts, width, device=DEVICE)
    else:
        metrics.record_generative_perplexity(texts, width, device=DEVICE)
    result = {
        "ppl": metrics.gen_ppl.compute().item(),
        "judge_tokens": int(metrics.gen_ppl.weight.item()),
        "entropy": metrics.sample_entropy.compute().item(),
    }
    if boundary_losses:
        loss, count = map(sum, zip(*groups.values(), strict=True))
        if count != result["judge_tokens"] or not math.isclose(loss / count, math.log(result["ppl"]), abs_tol=1e-5):
            raise RuntimeError("Boundary loss groups do not recover the release score")
        result["boundary_losses"] = {name: {"nll_sum": total, "tokens": int(weight)}
                                     for name, (total, weight) in groups.items()}
    return result


def decode_for_packing(rows, tok, *, strip_cls=False):
    """Decode native generations, keeping CLS when the tokenizer defines it."""
    if strip_cls or tok.cls_token_id is None:
        return tok.batch_decode(rows, skip_special_tokens=True)
    excluded = set(tok.all_special_ids) - {tok.cls_token_id}
    filtered = [[token for token in row if token not in excluded] for row in rows]
    return tok.batch_decode(filtered, skip_special_tokens=False)


def packing_token_ids(rows, tok, *, strip_cls=False):
    text = decode_for_packing(rows, tok, strip_cls=strip_cls)
    return tok(text, add_special_tokens=False)["input_ids"]


def score(rows, tok, judge, width, count, calls, entropy_floor=None, token_positions=None,
          release_metrics=None, boundary_losses=False, strip_cls=False):
    ids = packing_token_ids(rows.tolist(), tok, strip_cls=strip_cls)
    stream=[r+[tok.eos_token_id] for r in ids]
    packed=flm_dataloader._group_texts({"input_ids":stream},width,tok.bos_token_id,tok.eos_token_id)["input_ids"][:count]
    if len(packed) != count:
        return {"available_blocks":len(packed)}
    length,h=sentence_stats(packed,tok.pad_token_id)
    source=int(np.searchsorted(np.cumsum(list(map(len,stream))),(width-2)*count)+1)
    entropy = float(h.mean())
    result = {"entropy": entropy, "calls_per_block": calls * source / count,
              "native_length_mean": float(rows.ne(tok.pad_token_id).sum(-1).float().mean()), "packed_blocks": count}
    if token_positions is not None:
        if len(token_positions) != len(rows):
            raise ValueError("Token-position counts must match the generated source sequences.")
        result["backbone_token_positions_per_packed_block"] = sum(token_positions[:source]) / count
        result["backbone_token_positions_in_fixed_width_calls"] = sum(token_positions[:source]) / (width * count)
    if entropy_floor is None or entropy > entropy_floor:
        result["ppl"] = judge.score(tok.batch_decode(packed, skip_special_tokens=True), length, ())["all"]["ppl"]
        if release_metrics is not None:
            result["release_score"] = release_score(packed, tok, release_metrics, width,
                                                    boundary_losses=boundary_losses)
    return result
