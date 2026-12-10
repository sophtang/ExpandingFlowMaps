"""Build the unpacked LM1B or OpenWebText cache used in training."""
import argparse
from pathlib import Path

import datasets
from omegaconf import OmegaConf
from transformers import GPT2TokenizerFast

from flm import dataloader
from flm.hub import REVISIONS

BLOCK = 1024
MIN_LEN = 50
PAD_ID = 50257
EOS_ID = 50256
DELIM = 628  # GPT-2 token for a double newline.
OWT_REVISION = "b4325f019c648b1641a1784748667e8b74e5e064"


def split_ids(ids, maxlen, delim=DELIM):
    """recursively split at the delimiter nearest the midpoint until <= maxlen.

    the delimiter token itself is dropped at the split point (it separates
    paragraphs and belongs to neither side). falls back to a hard midpoint split
    when an over-length run contains no delimiter.
    """
    out, stack = [], [ids]
    while stack:
        cur = stack.pop()
        if len(cur) <= maxlen:
            out.append(cur)
            continue
        mid = len(cur) // 2
        best, bestd = -1, None
        for i, t in enumerate(cur):
            if t == delim:
                d = abs(i - mid)
                if bestd is None or d < bestd:
                    best, bestd = i, d
        if best <= 0 or best >= len(cur) - 1:
            left, right = cur[:mid], cur[mid:]          # no usable delimiter
        else:
            left, right = cur[:best], cur[best + 1:]    # drop the delimiter
        stack.append(right)
        stack.append(left)
    return out


def make_batch_fn(tok, keep_eos):
    room = BLOCK - (1 if keep_eos else 0)   # leave room for the appended eos

    def fn(batch):
        enc = tok(batch["text"], truncation=False, add_special_tokens=False)
        ids_out, am_out = [], []
        for ids in enc["input_ids"]:
            for chunk in split_ids(ids, room):
                if len(chunk) < MIN_LEN:
                    continue
                seq = chunk + [EOS_ID] if keep_eos else list(chunk)
                n = len(seq)
                ids_out.append(seq + [PAD_ID] * (BLOCK - n))
                am_out.append([1] * n + [0] * (BLOCK - n))
        return {"input_ids": ids_out, "attention_mask": am_out}

    return fn



def prepare_lm1b(cache, workers):
    config = OmegaConf.create({"data": {"tokenizer_name_or_path": "bert-base-uncased"}})
    tokenizer = dataloader.get_tokenizer(config)
    for split, expected in (("train", 30_301_028), ("test", 306_688)):
        ds = dataloader.get_dataset("lm1b", tokenizer, False, split, str(cache),
                                    block_size=128, num_proc=workers)
        if len(ds) != expected:
            raise ValueError(f"Expected {expected} LM1B {split} sequences, found {len(ds)}.")


def prepare_owt(cache, workers):
    destinations = {
        "train": cache / "openwebtext-paragraph-train_train_bs1024_unwrapped.dat",
        "test": cache / "openwebtext-paragraph-valid_validation_bs1024_unwrapped.dat",
    }
    if all(path.exists() for path in destinations.values()):
        for path in destinations.values():
            print(f"Using {path}")
        return
    if any(path.exists() for path in destinations.values()):
        raise FileExistsError("Found an incomplete OWT cache. Choose a fresh cache directory.")

    shards = sorted(cache.glob(f"openwebtext/plain_text/*/{OWT_REVISION}/openwebtext-train-*.arrow"))
    if shards:
        documents = datasets.concatenate_datasets([datasets.Dataset.from_file(str(path)) for path in shards])
    else:
        documents = datasets.load_dataset("Skylion007/openwebtext", "plain_text",
                                          revision=OWT_REVISION, split="train", cache_dir=str(cache))
    if len(documents) != 8_013_769:
        raise ValueError(f"Expected 8,013,769 OpenWebText documents, found {len(documents)}.")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", revision=REVISIONS["gpt2"])
    if tokenizer.encode("\n\n", add_special_tokens=False) != [DELIM]:
        raise ValueError("Unexpected GPT-2 paragraph delimiter.")
    features = datasets.Features({
        "input_ids": datasets.Sequence(datasets.Value("int32")),
        "attention_mask": datasets.Sequence(datasets.Value("int8")),
    })
    # Split documents before chunking so chunks from one document stay together.
    split = documents.train_test_split(test_size=round(len(documents) * 0.001), seed=42)
    for part, target in destinations.items():
        selected = split[part]
        tokenized = selected.map(make_batch_fn(tokenizer, keep_eos=True), batched=True,
                                 batch_size=1000, num_proc=workers, features=features,
                                 remove_columns=selected.column_names)
        tokenized.save_to_disk(str(target))
        print(f"{len(tokenized):,} sequences cached in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("lm1b", "owt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data_cache"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    {"lm1b": prepare_lm1b, "owt": prepare_owt}[args.corpus](args.data_dir, args.workers)
