"""Train the policy-value network on self-play data (see chuying/net.py).

Loss as in AlphaGo Zero: cross-entropy between the network's move probabilities and
the search's visit distribution, plus squared error between the value and the game
result; plus KataGo's ownership loss (weight 1.5, mean squared error per point).

Details that matter:
* Train/validation split by GAME, not by position: positions of one game share the
  same result, so a position-level split would leak (AlphaGo observed strong
  overfitting of the value network on correlated positions).
* Each sample gets a random one of the 8 board symmetries (rotations/reflections),
  as in AlphaGo Zero; the policy and ownership targets are transformed with it.
* The model with the lowest validation loss is saved. A full checkpoint (model,
  optimizer, schedule) is also written after every epoch, so --resume can continue
  an interrupted run.

Example (from the repository root):
    python scripts/train.py --data data/selfplay/gen0 --out data/weights/gen1.pt --epochs 8
"""
import argparse
import glob
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402

from chuying.fast_go import FastBoard                     # noqa: E402
from chuying.net import PolicyValueNet, liberty_counts, planes_from_arrays, save_net  # noqa: E402

SIZE = 9
N = SIZE * SIZE


def symmetry_permutations(size: int = SIZE) -> np.ndarray:
    """(8, size*size) index arrays: transformed[q] = original[perm[q]]."""
    grid = np.arange(size * size).reshape(size, size)
    perms = []
    for flip in (False, True):
        g = grid.T if flip else grid
        for k in range(4):
            perms.append(np.rot90(g, k).flatten())
    return np.array(perms)


def load_data(dirs):
    parts, n_files = [], 0
    for d_no, d in enumerate(dirs):
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            part = dict(np.load(f))
            # Game ids are only unique within one directory; make them unique overall.
            part["game"] = part["game"].astype(np.int64) + d_no * 10 ** 9
            parts.append(part)
            n_files += 1
    if not parts:
        raise SystemExit(f"no .npz files in {dirs}")
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print(f"loaded {n_files} files, {len(data['value'])} positions, "
          f"{len(np.unique(data['game']))} games", flush=True)
    return data


def prepare(data):
    """Liberty counts, captured-stone difference and ownership from the mover's view."""
    t = time.time()
    fb = FastBoard(SIZE)
    libs = np.empty_like(data["board"])
    for i, cells in enumerate(data["board"]):
        fb.board = cells.tolist()
        libs[i] = liberty_counts(fb)
    black_to_move = data["to_play"] == 0
    cap_b, cap_w = data["captured"][:, 0].astype(np.int32), data["captured"][:, 1].astype(np.int32)
    data["libs"] = libs
    data["cap_diff"] = np.where(black_to_move, cap_w - cap_b, cap_b - cap_w)
    data["own_target"] = data["ownership"] * np.where(black_to_move, 1, -1)[:, None]
    data["stones"] = (data["board"] != 0).sum(1)
    print(f"features prepared in {time.time() - t:.0f} s", flush=True)


def make_batch(data, idx, perms, rng, augment: bool):
    x = planes_from_arrays(data["board"][idx], data["libs"][idx], data["to_play"][idx],
                           data["ko"][idx], data["passes"][idx], data["cap_diff"][idx]).reshape(len(idx), -1, N)
    policy = data["policy"][idx].copy()
    own = data["own_target"][idx].astype(np.float32)
    valid = data["ownership_valid"][idx].astype(np.float32)   # games stopped by the ply cap have no final ownership
    if augment:
        perm = perms[rng.integers(0, len(perms), len(idx))]            # (B, N)
        x = np.take_along_axis(x, perm[:, None, :], axis=2)
        policy[:, :N] = np.take_along_axis(policy[:, :N], perm, axis=1)
        own = np.take_along_axis(own, perm, axis=1)
    return (torch.from_numpy(x.reshape(len(idx), -1, SIZE, SIZE)), torch.from_numpy(policy),
            torch.from_numpy(data["value"][idx].astype(np.float32)), torch.from_numpy(own), torch.from_numpy(valid))


def losses(net, batch, device, own_weight):
    x, policy, value, own, valid = (t.to(device) for t in batch)
    logits, v, o = net(x)
    policy_loss = -(policy * torch.log_softmax(logits, 1)).sum(1).mean()
    value_loss = ((v - value) ** 2).mean()
    own_loss = (((o - own) ** 2).mean(1) * valid).sum() / valid.sum().clamp(min=1)
    return policy_loss, value_loss, own_loss, policy_loss + value_loss + own_weight * own_loss, (logits, v, o)


@torch.no_grad()
def evaluate(net, data, idx, perms, device, own_weight, batch_size=1024):
    net.eval()
    totals = np.zeros(4)
    hits = dict(policy=0, value=0, own=0)
    phase_hits = {}
    for start in range(0, len(idx), batch_size):
        b = idx[start:start + batch_size]
        batch = make_batch(data, b, perms, None, augment=False)
        pl, vl, ol, tl, (logits, v, o) = losses(net, batch, device, own_weight)
        totals += np.array([pl.item(), vl.item(), ol.item(), tl.item()]) * len(b)
        _, policy, value, own, _ = batch
        hits["policy"] += (logits.argmax(1).cpu() == policy.argmax(1)).sum().item()
        correct = (torch.sign(v.cpu()) == value).numpy()
        hits["value"] += correct.sum()
        mask = (own != 0) & (batch[4] > 0)[:, None]   # finished games only, as in the loss
        hits["own"] += ((torch.sign(o.cpu()) == own) & mask).sum().item() / max(1, mask.sum().item()) * len(b)
        for phase, ok in zip(np.minimum(data["stones"][b] // 20, 3), correct):
            phase_hits.setdefault(phase, [0, 0])
            phase_hits[phase][0] += ok
            phase_hits[phase][1] += 1
    n = len(idx)
    net.train()
    by_phase = {f"{20 * k}-{20 * k + 19 if k < 3 else '+'} stones": round(float(h / c), 3)
                for k, (h, c) in sorted(phase_hits.items())}
    return dict(policy_loss=totals[0] / n, value_mse=totals[1] / n, own_loss=totals[2] / n, total=totals[3] / n,
                policy_top1=hits["policy"] / n, value_acc=hits["value"] / n, own_acc=hits["own"] / n,
                value_acc_by_phase=by_phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", nargs="+", default=["data/selfplay/gen0"])
    parser.add_argument("--out", default="data/weights/gen1.pt")
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--own-weight", type=float, default=1.5)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", default=None, help="CSV file for the training curve")
    parser.add_argument("--resume", action="store_true", help="continue from <out>.ckpt")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_data(args.data)
    prepare(data)
    games = np.unique(data["game"])
    rng.shuffle(games)
    val_games = set(games[:max(1, int(len(games) * args.val_fraction))].tolist())
    is_val = np.array([g in val_games for g in data["game"]])
    train_idx, val_idx = np.nonzero(~is_val)[0], np.nonzero(is_val)[0]
    print(f"train {len(train_idx)} positions, validation {len(val_idx)} positions "
          f"({len(val_games)} games), device {device}", flush=True)

    perms = symmetry_permutations()
    net = PolicyValueNet(args.channels, args.blocks, SIZE).to(device)
    print(f"network {args.blocks} blocks x {args.channels} channels, "
          f"{sum(p.numel() for p in net.parameters()) / 1e3:.0f}k parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)

    best, first_epoch = float("inf"), 1
    ckpt_path = args.out + ".ckpt"
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        rng = ckpt["rng"]
        best, first_epoch = ckpt["best"], ckpt["epoch"] + 1
        print(f"resumed after epoch {ckpt['epoch']} (best validation loss {best:.3f})", flush=True)
    if args.log:
        os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    log = open(args.log, "a" if args.resume else "w") if args.log else None
    if log and not args.resume:
        log.write("epoch,train_loss,val_total,val_policy_loss,val_value_mse,val_own_loss,"
                  "val_policy_top1,val_value_acc,val_own_acc\n")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for epoch in range(first_epoch, args.epochs + 1):
        t = time.time()
        rng.shuffle(train_idx)
        running = 0.0
        for step in range(steps_per_epoch):
            b = train_idx[step * args.batch_size:(step + 1) * args.batch_size]
            *_, total, _ = losses(net, make_batch(data, b, perms, rng, augment=True), device, args.own_weight)
            opt.zero_grad()
            total.backward()
            opt.step()
            sched.step()
            running += total.item()
        m = evaluate(net, data, val_idx, perms, device, args.own_weight)
        print(f"epoch {epoch}: train {running / steps_per_epoch:.3f} | val total {m['total']:.3f} "
              f"policy {m['policy_loss']:.3f} (top-1 {m['policy_top1']:.1%}) value mse {m['value_mse']:.3f} "
              f"(acc {m['value_acc']:.1%}) ownership {m['own_loss']:.3f} (acc {m['own_acc']:.1%}) "
              f"| value acc by phase {m['value_acc_by_phase']} | {time.time() - t:.0f} s", flush=True)
        if log:
            log.write(f"{epoch},{running / steps_per_epoch:.4f},{m['total']:.4f},{m['policy_loss']:.4f},"
                      f"{m['value_mse']:.4f},{m['own_loss']:.4f},{m['policy_top1']:.4f},"
                      f"{m['value_acc']:.4f},{m['own_acc']:.4f}\n")
            log.flush()
        if m["total"] < best:
            best = m["total"]
            save_net(net.to("cpu"), args.out)
            net.to(device)
            print(f"  saved {args.out}", flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": rng, "best": best, "epoch": epoch}, ckpt_path)


if __name__ == "__main__":
    main()
