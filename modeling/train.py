import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch

import wm_data as D
from wm_model import WorldModel, masked_mse

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True, choices=["mimic", "eicu"])
ap.add_argument("--archs", default="gru,transformer")
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=None, help="只为试跑：每个划分最多取多少次住院")
ap.add_argument("--out", default="runs")
args = ap.parse_args()

OUT = Path(__file__).resolve().parent / args.out / args.db; OUT.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
t0 = time.time()
stays = D.sample_stays(args.db, {"train": args.limit, "val": args.limit}, seed=args.seed)
d = D.build(args.db, stays)
tr = np.flatnonzero(d["split"] == "train"); va = np.flatnonzero(d["split"] == "val")
lens = d["ends"] - d["starts"]
R, Din = d["X"].shape; K = d["Y"].shape[1]; Ds = d["STATIC"].shape[1]
print(f"{args.db}：训练 {len(tr):,} 次 / 验证 {len(va):,} 次住院，小时行 {R:,}，整理用时 {time.time()-t0:.0f}s，设备 {dev}", flush=True)
assert all(np.isfinite(d[k]).all() for k in ("X", "Y", "YM", "P", "STATIC"))

def batches(pool, bs, rng):
    p = rng.permutation(pool); out = []
    for i in range(0, len(p), bs * 50):
        c = p[i:i + bs * 50]; c = c[np.argsort(lens[c], kind="stable")]
        out += [c[j:j + bs] for j in range(0, len(c), bs)]
    return [out[i] for i in rng.permutation(len(out))]

@torch.no_grad()
def evaluate(model, which):
    model.eval()
    se = np.zeros((3, K)); n = np.zeros(K)
    order = which[np.argsort(lens[which], kind="stable")]
    for i in range(0, len(order), 512):
        b, _ = D.batch(d, order[i:i + 512], dev)
        pred = model(b["X"], b["S"], b["P"])
        for r, p in enumerate((pred, b["P"], torch.zeros_like(pred))):
            se[r] += (((p - b["Y"]) ** 2) * b["YM"]).sum((0, 1)).cpu().double().numpy()
        n += b["YM"].sum((0, 1)).cpu().double().numpy()
    mse = se / np.maximum(n, 1)
    return {"model": mse[0].tolist(), "persist": mse[1].tolist(), "mean": mse[2].tolist(), "n": n.tolist(),
            "model_avg": float(mse[0].mean()), "persist_avg": float(mse[1].mean()), "mean_avg": float(mse[2].mean())}

for arch in args.archs.split(","):
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    model = WorldModel(Din, Ds, K, arch=arch, hidden=args.hidden, layers=args.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = math.ceil(len(tr) / args.bs); total = steps_per_epoch * args.epochs; warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    log = open(OUT / f"{arch}_log.jsonl", "w")
    best, bad, t_arch = float("inf"), 0, time.time()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"-- {arch}：参数量 {n_par:,}，每轮 {steps_per_epoch} 步，最多 {args.epochs} 轮", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train(); te = time.time(); losses = []
        for which in batches(tr, args.bs, rng):
            b, _ = D.batch(d, which, dev)
            loss = masked_mse(model(b["X"], b["S"], b["P"]), b["Y"], b["YM"])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); losses.append(loss.item())
            if not math.isfinite(losses[-1]): raise SystemExit(f"{arch} 第 {ep} 轮损失出现 NaN")
        ev = evaluate(model, va)
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)), "val": ev["model_avg"], "persist": ev["persist_avg"],
               "lr": sched.get_last_lr()[0], "sec": time.time() - te}
        log.write(json.dumps(rec) + "\n"); log.flush()
        star = ""
        if ev["model_avg"] < best - 1e-5:
            best, bad, star = ev["model_avg"], 0, " *"
            torch.save({"state_dict": model.state_dict(), "stats": d["stats"], "dims": (Din, Ds, K), "targets": D.TARGETS,
                        "arch": arch, "hidden": args.hidden, "layers": args.layers, "epoch": ep, "args": vars(args)}, OUT / f"{arch}_best.pt")
            json.dump({"arch": arch, "epoch": ep, "params": n_par, "n_train": int(len(tr)), "n_val": int(len(va)),
                       "targets": D.TARGETS, "val": ev}, open(OUT / f"{arch}_val_metrics.json", "w"), ensure_ascii=False, indent=1)
        else:
            bad += 1
        print(f"   第 {ep:2d} 轮  训练 {rec['train_loss']:.4f}  验证 {ev['model_avg']:.4f}（沿用最近值 {ev['persist_avg']:.4f}）  {rec['sec']:.0f}s{star}", flush=True)
        if bad >= args.patience:
            print(f"   验证误差连续 {args.patience} 轮没有改善，提前停止", flush=True); break
    print(f"   {arch} 最好验证误差 {best:.4f}，总用时 {(time.time()-t_arch)/60:.1f} 分钟", flush=True)
print("完成", flush=True)
