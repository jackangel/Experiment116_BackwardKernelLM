"""
train.py — self-contained implementation of **blockwise co-trained backward
kernels**: training a language model's hidden layer without ever sending a
backprop gradient across its layer boundary.

A small GRU "backward kernel" (default ~200k params) replaces backprop across
the language model's inter-layer boundary. The main model's lower layer NEVER
receives a backprop gradient; its weights move only by unit-norm update
directions emitted by the kernel, and the kernel itself learns those updates
through a one-step implicit-gradient (meta) objective.

Modes
-----
  ct   co-trained kernels (the winner). Kernel checkpoints from the fit phase
       are loaded with --kernel and continue training inside the large model.
  bp   full-backprop control at the same width (the floor to compare against).
  fk   FROZEN kernel (never trains; diagnostic — measured net-harmful).
  fr   frozen RANDOM kernel (matched control — also measured net-harmful).

The fit phase ("train a kernel once at block width") is simply `ct` at
--width equal to --block with --save-kernel; one code path, no special casing.

Example
-------
  # 1. fit a kernel at block width (d=256)
  python train.py --mode ct --width 256 --steps 9000 --save-kernel kernels/kernel.pt

  # 2. co-train it inside a 4x wider layer
  python train.py --mode ct --width 1024 --steps 8000 --kernel kernels/kernel.pt

  # 3. backprop control at the same width
  python train.py --mode bp --width 1024 --steps 8000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_streams(data_dir: str):
    """Load flat token-id streams. prepare_data.py creates them."""
    tr = np.load(os.path.join(data_dir, "train_tokens.npy"))
    va = np.load(os.path.join(data_dir, "val_tokens.npy"))
    return tr.astype(np.int64), va.astype(np.int64)


def random_batch(stream: np.ndarray, batch: int, seq_len: int, rng: np.random.Generator):
    """Random contiguous windows; inputs x[t], targets x[t+1]."""
    starts = rng.integers(0, len(stream) - seq_len - 1, size=batch)
    x = np.stack([stream[s:s + seq_len] for s in starts])
    y = np.stack([stream[s + 1:s + seq_len + 1] for s in starts])
    return (torch.from_numpy(x).long(), torch.from_numpy(y).long())


def val_windows(stream: np.ndarray, seq_len: int, max_windows: int):
    """Fixed non-overlapping windows from the head of the validation stream."""
    n = min(max_windows, len(stream) // seq_len - 1)
    x = np.stack([stream[i * seq_len:(i + 1) * seq_len] for i in range(n)])
    y = np.stack([stream[i * seq_len + 1:(i + 1) * seq_len + 1] for i in range(n)])
    return (torch.from_numpy(x).long(), torch.from_numpy(y).long())


@torch.no_grad()
def evaluate(model, vocab, windows, batch):
    """Validation CE in nats/token."""
    tot, n = 0.0, 0
    for i in range(0, windows[0].shape[0], batch):
        x = windows[0][i:i + batch].to(next(model.parameters()).device)
        y = windows[1][i:i + batch].to(x.device)
        _, _, logits = model.forward_states(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), reduction="sum")
        tot += loss.item()
        n += y.numel()
    return tot / n


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class BackwardKernel(nn.Module):
    """One block-wide backward kernel: error (+ state) -> update direction.

    Inputs : e      [B,T,vocab]  local top error softmax(logits) - onehot(y)
             h      [B,T,block]  the block's recurrent state (h_t)
             z      [B,T,block]  the block's input embedding slice
    Outputs: u      [B,T,6*block] per-token update signal (w_ih half + w_hh half)
             basis  [B,T,block]  LEARNED projection basis r_proj([z; h])
    """

    def __init__(self, vocab: int, block: int, hidden: int, gates: int = 3):
        super().__init__()
        self.block, self.gates = block, gates
        self.n_sig = gates * block
        self.e_proj = nn.Linear(vocab, hidden)
        self.gru = nn.GRU(hidden + block, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 2 * self.n_sig)      # w_ih block | w_hh block
        self.r_proj = nn.Linear(2 * block, block)

    def forward(self, e, h, z):
        out, _ = self.gru(torch.cat([self.e_proj(e), h], dim=-1))
        u = self.out(out)
        basis = self.r_proj(torch.cat([z, h], dim=-1))
        return u, basis

    def updates(self, u, basis, h_prev):
        """Unit-norm update directions.

        true dL/dW_ih ~ g_t (x) z_t   -> u_ih projected onto the LEARNED basis
        true dL/dW_hh ~ g_t (x) h_prev-> u_hh projected onto h_{t-1} itself
        true dL/dbias ~ sum_t g_t     -> time/batch mean of the u block
        Unit norm makes the step SIZE an explicit hyper-parameter (inner_lr)
        instead of whatever scale the kernel happens to output.
        """
        u_ih, u_hh = u[..., :self.n_sig], u[..., self.n_sig:2 * self.n_sig]
        uw_ih = torch.einsum("bti,btj->ij", u_ih, basis) / (u.shape[0] * u.shape[1])
        uw_hh = torch.einsum("bti,btj->ij", u_hh, h_prev) / (u.shape[0] * u.shape[1])
        ub_ih, ub_hh = u_ih.mean(dim=(0, 1)), u_hh.mean(dim=(0, 1))
        unit = lambda t: t / (t.norm() + 1e-8)
        return unit(uw_ih), unit(uw_hh), unit(ub_ih), unit(ub_hh)


class LM(nn.Module):
    """The language model whose lower layer is trained by the kernels."""

    def __init__(self, vocab: int, width: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, vocab)

    def forward_states(self, x):
        z = self.emb(x)
        h, _ = self.gru(z)
        return z, h, self.head(h)


# --------------------------------------------------------------------------- #
# Chunked blockwise apply — the [width*3, width] update never materializes
# --------------------------------------------------------------------------- #
def chunked_apply(kernels, e, h, z, h_prev, weights, inner_lr, detach):
    """Apply each block's update in-graph into cloned weight tensors.

    Returns (w_ih_new, w_hh_new, b_ih_new, b_hh_new). Committing is then just
    `param.data.copy_(new.detach())` — mathematically identical to
    `param -= inner_lr * update`, but the assembled update matrix never exists.
    """
    w_ih = weights["w_ih"].clone()
    w_hh = weights["w_hh"].clone()
    b_ih = weights["b_ih"].clone()
    b_hh = weights["b_hh"].clone()
    width, block = w_ih.shape[1], kernels[0].block
    m = width // block
    for j in range(m):
        sl = slice(j * block, (j + 1) * block)
        u_j, basis_j = kernels[j](e, h[..., sl], z[..., sl])
        wi, wh, bi, bh = kernels[j].updates(u_j, basis_j, h_prev[..., sl])
        if detach:
            wi, wh, bi, bh = wi.detach(), wh.detach(), bi.detach(), bh.detach()
        for g in range(3):
            w_ih[g * width + j * block: g * width + (j + 1) * block, sl] -= inner_lr * wi[g * block:(g + 1) * block]
            w_hh[g * width + j * block: g * width + (j + 1) * block, sl] -= inner_lr * wh[g * block:(g + 1) * block]
            b_ih[g * width + j * block: g * width + (j + 1) * block] -= inner_lr * bi[g * block:(g + 1) * block]
            b_hh[g * width + j * block: g * width + (j + 1) * block] -= inner_lr * bh[g * block:(g + 1) * block]
    return w_ih, w_hh, b_ih, b_hh


# --------------------------------------------------------------------------- #
# Training steps
# --------------------------------------------------------------------------- #
def bp_step(model, vocab, opt_main, xb, yb):
    """Control: full backprop through the whole model (embedding + lower GRU + head)."""
    opt_main.zero_grad()
    _, _, logits = model.forward_states(xb)
    F.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1)).backward()
    opt_main.step()


def kernel_step(args, model, kernels, opt_head, opt_emb, opt_k, weights, xb, yb):
    """One step for ct/fk/fr: local error -> chunked kernel updates -> commit.

    The lower layer's weights change ONLY through the committed copies. The
    only backprop gradients inside are (a) into the kernels themselves via the
    one-step meta-objective and (b) into the embedding/head (not inter-layer).
    """
    dev = next(model.parameters()).device
    frozen = args.mode in ("fk", "fr")
    with torch.no_grad():
        _, h, logits = model.forward_states(xb)
        e = (F.softmax(logits, -1) - F.one_hot(yb, args.vocab).float()).detach()
    h_prev = torch.cat([torch.zeros(xb.shape[0], 1, args.width, device=dev),
                        h.detach()[:, :-1]], dim=1)
    if not frozen:
        opt_k.zero_grad()
        opt_emb.zero_grad()
    z2 = model.emb(xb)          # needed by every mode's kernel forward; requires grad only in ct
    w_ih, w_hh, b_ih, b_hh = chunked_apply(
        kernels, e, h.detach(),
        z2.detach() if z2 is not None else None,
        h_prev, weights, args.inner_lr, detach=(args.mode != "ct"))

    if args.mode == "ct":
        # one-step implicit gradient: forward at the kernel-updated weights,
        # backprop into the kernels through w_new -> update -> u; the
        # embedding's gradient rides the same rollout through z2.
        h_new, _ = torch.ops.aten.gru.input(
            z2, torch.zeros(1, xb.shape[0], args.width, device=dev),
            [w_ih, w_hh, b_ih, b_hh], True, 1, 0.0, True, False, True)
        F.cross_entropy(model.head(h_new).reshape(-1, args.vocab), yb.reshape(-1)).backward()
        opt_k.step()
        opt_emb.step()

    # commit the kernel-driven weights (a copy, NOT a backprop gradient)
    with torch.no_grad():
        weights["w_ih"].copy_(w_ih)
        weights["w_hh"].copy_(w_hh)
        weights["b_ih"].copy_(b_ih)
        weights["b_hh"].copy_(b_hh)

    # head: top-only gradient (lower states detached — no lower backprop)
    opt_head.zero_grad()
    F.cross_entropy(model.head(h.detach()).reshape(-1, args.vocab), yb.reshape(-1)).backward()
    opt_head.step()


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="ct", choices=["ct", "bp", "fk", "fr"])
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--width", type=int, default=1024, help="lower-layer width; multiple of --block")
    p.add_argument("--block", type=int, default=256, help="kernel block width")
    p.add_argument("--kernel-hidden", type=int, default=16)
    p.add_argument("--kernel", default="", help="kernel checkpoint (.pt) for ct/fk")
    p.add_argument("--save-kernel", default="", help="save co-trained kernels here (fit phase)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3, help="embedding + head + (bp) full-model lr")
    p.add_argument("--kernel-lr", type=float, default=0.015, help="kernel optimizer lr (needs ~10x main lr)")
    p.add_argument("--inner-lr", type=float, default=0.01, help="scale of each kernel-driven update")
    p.add_argument("--ct-init", default="random", choices=["fitted", "random"],
                   help="kernel init for ct; 'fitted' loads --kernel, 'random' starts fresh (fit phase)")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-windows", type=int, default=128)
    p.add_argument("--tag", default="", help="extra suffix for the results file")
    args = p.parse_args()

    assert args.width % args.block == 0, "--width must be a multiple of --block"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr, va = load_streams(args.data_dir)
    val = val_windows(va, args.seq_len, args.eval_windows)
    m = args.width // args.block

    print(f"[bklm] mode={args.mode} width={args.width} blocks={m} steps={args.steps} "
          f"seed={args.seed} lr={args.lr} kernel_lr={args.kernel_lr} inner_lr={args.inner_lr}")

    model = LM(args.vocab, args.width).to(dev)

    # --- kernels -----------------------------------------------------------
    kinfo = {}
    kernels = None
    if args.mode in ("ct", "fk", "fr"):
        needs_ckpt = args.mode == "fk" or (args.mode == "ct" and args.ct_init == "fitted")
        if needs_ckpt:
            assert args.kernel, f"--kernel checkpoint required for mode={args.mode}" \
                                + (" with --ct-init fitted" if args.mode == "ct" else "")
            ck = torch.load(args.kernel, map_location=dev, weights_only=False)
        else:
            ck = None
        kernels = nn.ModuleList([BackwardKernel(args.vocab, args.block, args.kernel_hidden) for _ in range(m)]).to(dev)
        if ck is not None:
            sd = ck["kernels"] if "kernels" in ck else ck
            # checkpoints saved from a ModuleList carry a "0."/"1."/... block prefix
            prefix = "0." if any(k.startswith("0.") for k in sd) else ""
            for i, k in enumerate(kernels):
                k.load_state_dict({key[len(prefix):] if key.startswith(prefix) else key: v
                                   for key, v in sd.items()})
        if args.mode == "fr":
            g = torch.Generator().manual_seed(args.seed + 1)
            for k in kernels:
                for q in k.parameters():
                    q.data = torch.empty(q.shape, dtype=q.dtype).normal_(0, 0.05, generator=g).to(dev)
        kinfo = {"source": "random" if args.mode == "fr" else (args.kernel or "random-init"),
                 "fit_val_ce": ck.get("val_ce") if ck else None}
        for k in kernels:
            k.train(args.mode == "ct")          # frozen in fk/fr

    # --- optimizers --------------------------------------------------------
    if args.mode == "bp":
        opt_main = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    else:
        opt_head = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-2)
        opt_emb = (torch.optim.AdamW(model.emb.parameters(), lr=args.lr, weight_decay=1e-2)
                   if args.mode == "ct" else None)
        opt_k = (torch.optim.AdamW(kernels.parameters(), lr=args.kernel_lr, weight_decay=1e-2)
                 if args.mode == "ct" else None)
        if args.mode != "ct":
            model.emb.weight.requires_grad_(False)   # fk/fr: zero-autograd variant

    # --- train loop --------------------------------------------------------
    peak, curve, t0 = 0.0, [], time.time()
    for step in range(args.steps):
        xb, yb = random_batch(tr, args.batch, args.seq_len, rng)
        xb, yb = xb.to(dev), yb.to(dev)
        weights = {"w_ih": model.gru.weight_ih_l0, "w_hh": model.gru.weight_hh_l0,
                   "b_ih": model.gru.bias_ih_l0, "b_hh": model.gru.bias_hh_l0}

        if args.mode == "bp":
            bp_step(model, args.vocab, opt_main, xb, yb)
        else:
            kernel_step(args, model, kernels, opt_head, opt_emb, opt_k, weights, xb, yb)

        if (step + 1) % 50 == 0 and dev == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 20)
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            ce = evaluate(model, args.vocab, val, args.batch)
            curve.append({"step": step + 1, "val_ce": round(ce, 4), "train_s": round(time.time() - t0, 1)})
            print(f"  step {step+1}: val_ce {ce:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # --- results -----------------------------------------------------------
    final = curve[-1]["val_ce"] if curve else None
    res = {"mode": args.mode, "width": args.width, "block": args.block, "steps": args.steps,
           "seed": args.seed, "lr": args.lr, "kernel_lr": args.kernel_lr,
           "inner_lr": args.inner_lr, "kernel": kinfo, "curve": curve,
           "final_val_ce": final, "peak_mib": round(peak, 1),
           "train_s": round(time.time() - t0, 1),
           "kill_bar": 4.291, "strong_bar": 3.910,
           "kill": bool(final is not None and final > 4.291),
           "strong": bool(final is not None and final <= 3.910)}
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or ""
    path = os.path.join(args.out, f"results_{args.mode}_d{args.width}_s{args.steps}_seed{args.seed}{tag}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    if args.save_kernel and kernels is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_kernel)), exist_ok=True)
        torch.save({"kernels": kernels.state_dict(), "block": args.block,
                    "kernel_hidden": args.kernel_hidden, "vocab": args.vocab,
                    "val_ce": final, "seed": args.seed}, args.save_kernel)
        print(f"[bklm] saved kernels -> {args.save_kernel}")
    print(json.dumps(res))
    print("[bklm] done")


if __name__ == "__main__":
    main()
