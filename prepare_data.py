"""
prepare_data.py — build the token streams train.py expects.

Produces data/train_tokens.npy and data/val_tokens.npy (flat int64 token-id
arrays, 80/20 split).

Two sources:
  1. --input PATH (a plain-text corpus, e.g. enwik8 decoded).
     Tokenization is byte-pair encoding (BPE) via HuggingFace `tokenizers`
     — the repo always uses subword tokenization, never character-level.
  2. No --input: generates a synthetic Markov-chain token stream so the repo
     runs end-to-end out of the box (smoke tests only; results are not
     comparable to published language-modeling numbers).
"""
import argparse
import os
import urllib.request
import zipfile

import numpy as np

ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"


def load_text(path: str) -> str:
    if path.endswith(".zip"):
        tmp = path + ".extracted"
        if not os.path.exists(tmp):
            with zipfile.ZipFile(path) as z:
                z.extractall(tmp)
        path = os.path.join(tmp, "enwik8")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def bpe_tokenize(text: str, vocab_size: int, save_dir: str):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    os.makedirs(save_dir, exist_ok=True)
    tok_path = os.path.join(save_dir, f"bpe_{vocab_size}.json")
    corpus = os.path.join(save_dir, "corpus.txt")
    if not os.path.exists(corpus):
        with open(corpus, "w", encoding="utf-8") as f:
            f.write(text)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_file(corpus, trainers.BpeTrainer(vocab_size=vocab_size,
                                                    special_tokens=[]))
    tok.save(tok_path)
    ids = tok.encode(text).ids
    return np.array(ids, dtype=np.int64)


def synthetic_stream(n_tokens: int, vocab: int, seed: int = 0):
    """A 4-state Markov chain over `vocab` tokens: learnable structure, zero setup."""
    rng = np.random.default_rng(seed)
    states = rng.integers(0, 8, size=n_tokens)
    centers = rng.integers(0, vocab, size=8)
    offsets = rng.integers(-4, 5, size=n_tokens)
    toks = (centers[states] + offsets) % vocab
    return toks.astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="", help="plain-text corpus (.txt) or enwik8 .zip")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--synthetic-tokens", type=int, default=2_000_000,
                    help="used only when --input is empty")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    if args.input:
        if args.input.startswith("http"):
            raw = os.path.join(args.data_dir, "enwik8.zip")
            print(f"downloading {ENWIK8_URL} ...")
            urllib.request.urlretrieve(ENWIK8_URL, raw)
            args.input = raw
        text = load_text(args.input)
        print(f"corpus: {len(text):,} chars; training BPE (vocab={args.vocab}) ...")
        ids = bpe_tokenize(text, args.vocab, args.data_dir)
    else:
        print(f"no --input given: generating synthetic Markov stream "
              f"({args.synthetic_tokens:,} tokens, vocab={args.vocab})")
        ids = synthetic_stream(args.synthetic_tokens, args.vocab, args.seed)

    split = int(len(ids) * 0.8)
    np.save(os.path.join(args.data_dir, "train_tokens.npy"), ids[:split])
    np.save(os.path.join(args.data_dir, "val_tokens.npy"), ids[split:])
    print(f"saved: train {split:,} tokens, val {len(ids)-split:,} tokens -> {args.data_dir}/")


if __name__ == "__main__":
    main()
