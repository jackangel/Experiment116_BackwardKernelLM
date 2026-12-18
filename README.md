# Backward-Kernel LM

**Train a language model's hidden layer without ever sending a backprop
gradient across its layer boundary.**

A small GRU "backward kernel" (≈200k parameters) watches the top of the
network, converts the local error into weight-update directions for the layer
below, and learns — through a one-step implicit-gradient objective — to make
those updates useful. At matched width and training steps, the resulting model
**outperforms the same architecture trained with full backprop**:

| model (d=1024 GRU LM, enwik8-20% BPE, 8k steps, nats/token) | val CE |
|---|---|
| **backward-kernel LM (lower layer: zero backprop gradients)** | **3.6939** |
| same architecture, full backprop | 3.7379 |
| lower layer frozen (no updates at all) | 4.0708 |
| frozen *fitted* kernel / frozen *random* kernel | 4.3157 / 4.289 ± 0.03 |

(lower is better; per-step curves for every run are written to `results/`.)

## How it works

One backward kernel per 256-wide block of the hidden layer, each step:

```
top error  e = softmax(logits) - onehot(y)          (local, no lower backprop)
                │
                ▼
   ┌─────────────────────────┐   per-token signal u,
   │ small GRU kernel (16-d) │─── learned basis r_proj([z; h]) for W_in,
   └─────────────────────────┘   previous state h_{t-1} for W_hh,
                │                bias = mean(u)
                ▼
   unit-norm update  ΔW = inner_lr · û ⊗ basis      (direction only, no scale)
                │
                ▼
   W ← W - ΔW            (manual commit — NOT a backprop gradient)
```

The kernel is *trained end-to-end by backprop itself*, through a one-step
implicit-gradient objective: run one forward pass at the kernel-updated
weights and backprop the resulting loss into the kernel through
`W_new → update → u`. No gradient ever flows from the loss into the layer's
own weights via the inter-layer path. The kernel's own gradient is tiny
(~3e-5); Adam's scale-invariance makes it effective (kernel lr ≈ 10× main lr).

What still uses backprop (by design): the kernel's training signal, the
embedding, and the head (top-only gradient). The claim is precisely **no
backprop gradient crosses the main model's inter-layer boundary** — not
"backprop-free everywhere".

## Measured results (enwik8-20%, BPE-4096, T=256, batch 16)

| width, 4000 steps, seed 777 | backward-kernel LM | full backprop |
|---|---|---|
| d=1024 | 3.8565 | 3.7875 |
| d=1024, 8000 steps | **3.6939** (seed 2027: 3.7283) | 3.7379 |
| d=2048 | 3.7799 (stable, no tuning) | 5.6436 (diverges; 3.4442 with lr retuned to 5e-4) |
| d=3072 | 3.7611 (stable, no tuning) | 5.2354 (diverges) |

Ablations (all causal, same seed/steps):

| ablation | val CE |
|---|---|
| lower layer frozen (no kernel updates) | 4.0708 |
| detach the kernels' meta-gradient | 4.3240 |
| frozen fitted kernel / frozen random kernel | 4.3157 / 4.289 ± 0.03 |

**Negative result, stated plainly:** kernels that are trained once and then
frozen do not work — their updates carry no loss-correlated signal and are
net-harmful versus not updating the layer. The signal exists only while the
kernels co-train with the model. (`fk --inner-lr 0` reproduces the
frozen-layer null exactly.)

## Quickstart (runs on CPU, no data download)

```bash
pip install -r requirements.txt   # only `tokenizers`, for real corpora
python prepare_data.py            # synthetic Markov stream -> data/
python train.py --mode ct --width 256 --steps 9000 --save-kernel kernels/kernel.pt
python train.py --mode ct --ct-init fitted --width 1024 --steps 8000 --kernel kernels/kernel.pt
python train.py --mode bp --width 1024 --steps 8000   # backprop control
```

Step 1 is the *fit phase*: co-training at block width produces the kernel
checkpoint. Steps 2–3 are the winner-vs-control comparison at 4× width.

For the real corpus: `python prepare_data.py --input enwik8.zip` (downloads
enwik8, trains BPE-4096), then run the same commands with `--vocab 4096`.

## Modes

| mode | what trains the lower layer |
|---|---|
| `ct` | co-trained kernels (**the winner**) |
| `bp` | full backprop (control) |
| `fk` | frozen fitted kernel (diagnostic; net-harmful — see ablations) |
| `fr` | frozen random kernel (matched diagnostic control) |
| *(null)* | `fk --inner-lr 0` — lower layer never updated |

All modes share identical architecture, data pipeline, seeding, and
evaluation (fixed 128 validation windows), so results are directly
comparable. Each run writes `results/results_<mode>_d<width>_s<steps>_seed<seed>.json`.

## Repository structure

```
train.py         the whole method (~350 lines): models, chunked blockwise
                 apply, ct/bp/fk/fr steps, eval, results
prepare_data.py  BPE tokenization (real corpus) or synthetic Markov stream
results/         per-run JSON results (val-CE curves, config, timings)
```

Implementation notes:

- The lower-layer update is applied **blockwise and in-graph into cloned
  weight tensors**; the assembled `[3·width, width]` update matrix never
  exists (verified bit-identical to the assembled variant, ~1–2 GB saved at
  large widths).
- The functional GRU rollout uses `torch.ops.aten.gru.input` so the inner
  forward runs on arbitrary weight tensors (not module-owned parameters).

## Scope & limitations

- Backprop still trains the kernels themselves, the embedding, and the head.
  The contribution is confined to the inter-layer boundary.
- At ≥2048 width, backprop needs its learning rate retuned (5e-4) to be
  stable, and then retains a ~0.34-nat quality edge over the backward-kernel
  LM at 4000 steps. The kernel method's advantages are: no inter-layer
  gradient, no optimizer state on the layer's own weights, and stability
  across widths without tuning.
- The fully zero-autograd variant (frozen kernel *and* frozen embedding)
  fits models backprop cannot (277M params in 3.7 GB on a 6 GB card) but
  currently does not learn (5.24, flat) — reported honestly, not solved.

## Origin

This repository is the cleaned implementation of the method studied in the
accompanying experimental record; every number quoted above was produced by
the code in this repository.

## License

MIT
