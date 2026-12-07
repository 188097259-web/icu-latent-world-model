import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import wm_data as D
from wm_full import HORIZONS, DirectModel, LatentWM, gauss_nll_sums

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True, choices=["mimic", "eicu"])
ap.add_argument("--model", required=True)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--stoch", type=int, default=32)
ap.add_argument("--kmax", type=int, default=48, help="训练时往后推几步")
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--stride", type=int, default=2, help="训练时每隔几小时取一个推演起点")
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--w_meas", type=float, default=0.2)
ap.add_argument("--w_d24", type=float, default=0.2)
ap.add_argument("--w_term", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--samples", type=int, default=8, help="最终评估时每个起点抽几条潜变量轨迹")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", default="runs_full")
args = ap.parse_args()

OUT = Path(__file__).resolve().parent / args.out / args.db; OUT.mkdir(parents=True, exist_ok=True)
tag = args.model if args.seed == 0 else f"{args.model}_s{args.seed}"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
is_wm = args.model.startswith("wm")
t0 = time.time()
stays = D.sample_stays(args.db, {"train": args.limit, "val": args.limit}, seed=0)
d = D.build(args.db, stays)
tr = np.flatnonzero(d["split"] == "train"); va = np.flatnonzero(d["split"] == "val")
lens = d["ends"] - d["starts"]
Din = d["X"].shape[1]; K = d["SV"].shape[1]; Ds = d["STATIC"].shape[1]; DO = D.D_OBS; DA = Din - DO
print(f"{args.db} / {tag}：训练 {len(tr):,} 次 / 验证 {len(va):,} 次住院，整理用时 {time.time()-t0:.0f}s，设备 {dev}", flush=True)

mu = torch.tensor([d["stats"][c][0] for c in D.TARGETS], device=dev); sd = torch.tensor([d["stats"][c][1] for c in D.TARGETS], device=dev)
islog = torch.tensor([c in D.LOG_VARS for c in D.TARGETS], device=dev)
def orig(z):
    v = z * sd + mu
    return torch.where(islog, torch.expm1(v.clamp(max=20)), v)

torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
if is_wm:
    model = LatentWM(DO, DA, Ds, K, hidden=args.hidden, stoch=args.stoch, deterministic=(args.model == "wm_det")).to(dev)
else:
    _, arch, *fa = args.model.split("_")
    model = DirectModel(Din, DA, Ds, K, arch={"gru": "gru", "tf": "transformer"}[arch], hidden=args.hidden, future_act=bool(fa)).to(dev)
n_par = sum(p.numel() for p in model.parameters())

def batches(pool, bs):
    p = rng.permutation(pool); out = []
    for i in range(0, len(p), bs * 50):
        c = p[i:i + bs * 50]; c = c[np.argsort(lens[c], kind="stable")]
        out += [c[j:j + bs] for j in range(0, len(c), bs)]
    return [out[i] for i in rng.permutation(len(out))]

def vb_mean(s, n):
    ok = n > 0
    return (s[ok] / n[ok]).mean()

def predictions(b, sample, decode_at, starts=None):
    if is_wm:
        f = model.filter(b["X"], b["S"], DO, sample=sample)
        hz = torch.cat([f["h"], f["z"]], -1)
        term0 = model.heads.term(model.heads.body(hz))
        kl = None
        if not model.det:
            kl = (torch.log(f["ps"] / f["qs"]) + (f["qs"] ** 2 + (f["qm"] - f["pm"]) ** 2) / (2 * f["ps"] ** 2) - 0.5).sum(-1)
        gen = ((k, o, ix) for k, o, ix in model.rollout(f, b["P"], max(decode_at), sample=sample, starts=starts) if k in decode_at)
        return gen, model.d24(hz).squeeze(-1), term0, kl
    h = model.encode(b["X"], b["S"])
    return model.predict(h, b["X"], b["P"], DO), model.d24(h).squeeze(-1), None, None

def loss_fn(b):
    T = b["X"].shape[1]; valid = (b["D24"] >= 0) | (b["TERM"] >= 0) | (b["SM"].sum(-1) > 0)
    rowmask = (torch.arange(T, device=dev)[None] < b["L"][:, None]).float()
    if is_wm:
        extra = rng.choice(np.arange(1, args.kmax + 1), 6, replace=False).tolist()
        decode_at = sorted(set(k for k in HORIZONS if k <= args.kmax) | set(extra))
        starts = torch.arange(int(rng.integers(args.stride)), T, args.stride, device=dev)
    else:
        decode_at, starts = HORIZONS, None
    gen, d24, term0, kl = predictions(b, True, decode_at, starts)
    nlls, meas, terms = [], [], []
    for k, o, ix in gen:
        sm, tm = b["SM"][:, ix + k], b["TERM"][:, ix + k]
        s, n = gauss_nll_sums(o, b["SV"][:, ix + k], sm)
        if (n > 0).any():
            nlls.append(vb_mean(s, n))
        rm = rowmask[:, ix + k, None]
        meas.append((F.binary_cross_entropy_with_logits(o["meas"], sm, reduction="none") * rm).sum() / (rm.sum() * K).clamp(min=1))
        if is_wm and (tm >= 0).any():
            terms.append(F.cross_entropy(o["term"].reshape(-1, 3), tm.reshape(-1), ignore_index=-1))
    loss = torch.stack(nlls).mean() + args.w_meas * torch.stack(meas).mean()
    m24 = b["D24"] >= 0
    loss = loss + args.w_d24 * F.binary_cross_entropy_with_logits(d24[m24], b["D24"][m24].float())
    if is_wm:
        terms.append(F.cross_entropy(term0.reshape(-1, 3), b["TERM"].reshape(-1), ignore_index=-1))
        loss = loss + args.w_term * torch.stack(terms).mean()
        if kl is not None:
            loss = loss + args.beta * (kl.clamp(min=1.0) * rowmask).sum() / rowmask.sum()
    return loss, torch.stack(nlls).mean().item()

def get_batch(which):
    b, L = D.batch(d, which, dev)
    b["L"] = torch.as_tensor(L, device=dev)
    return b

@torch.no_grad()
def evaluate(which, samples=1):
    model.eval()
    nH = len(HORIZONS); keys = ("n", "se", "ae", "cov", "nll", "se_p", "ae_p", "se_m", "ae_m")
    acc = {k: np.zeros((nH, K)) for k in keys}
    lg, lb = [], []
    order = which[np.argsort(lens[which], kind="stable")]
    S_ = samples if (is_wm and not model.det) else 1
    for i in range(0, len(order), 256):
        b = get_batch(order[i:i + 256])
        m1 = {}; m2 = {}; d24s = 0
        for s in range(S_):
            gen, d24, _, _ = predictions(b, S_ > 1, HORIZONS)
            d24s = d24s + torch.sigmoid(d24) / S_
            for k, o, _ in gen:
                var = (2 * o["logstd"]).exp()
                m1[k] = m1.get(k, 0) + o["mean"] / S_; m2[k] = m2.get(k, 0) + (var + o["mean"] ** 2) / S_
        for hi, k in enumerate(HORIZONS):
            if k not in m1:
                continue
            y, m = b["SV"][:, k:], b["SM"][:, k:]; n = y.shape[1]
            mean = m1[k]; std = (m2[k] - mean ** 2).clamp(min=1e-8).sqrt(); P = b["P"][:, :n]
            yo = orig(y)
            vals = {"n": m, "se": (mean - y) ** 2 * m, "ae": (orig(mean) - yo).abs() * m,
                    "cov": (((y - mean).abs() <= 1.645 * std).float()) * m,
                    "nll": (0.5 * ((y - mean) / std) ** 2 + std.log()) * m,
                    "se_p": (P - y) ** 2 * m, "ae_p": (orig(P) - yo).abs() * m,
                    "se_m": y ** 2 * m, "ae_m": (orig(torch.zeros_like(y)) - yo).abs() * m}
            for kk, v in vals.items():
                acc[kk][hi] += v.sum((0, 1)).cpu().double().numpy()
        m24 = b["D24"] >= 0
        lg.append(d24s[m24].cpu().numpy()); lb.append(b["D24"][m24].cpu().numpy())
    n = np.maximum(acc["n"], 1)
    res = {k: (acc[k] / n).tolist() for k in keys if k != "n"}; res["n"] = acc["n"].tolist()
    res["horizons"] = list(HORIZONS); res["targets"] = D.TARGETS
    has = acc["n"] > 0
    for k in ("se", "se_p", "se_m"):
        res[k + "_by_h"] = [float((acc[k][h] / n[h])[has[h]].mean()) for h in range(nH)]
    res["score"] = float(np.mean(res["se_by_h"]))
    lg, lb = np.concatenate(lg), np.concatenate(lb)
    res["d24"] = {"auroc": float(roc_auc_score(lb, lg)), "auprc": float(average_precision_score(lb, lg)), "n": int(len(lb)), "pos": int(lb.sum())}
    return res

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
spe = math.ceil(len(tr) / args.bs); total = spe * args.epochs; warm = min(500, max(1, total // 10))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
print(f"   参数量 {n_par:,}，每轮 {spe} 步，最多 {args.epochs} 轮", flush=True)
log = open(OUT / f"{tag}_log.jsonl", "w"); best, bad, t_all = float("inf"), 0, time.time()
fmt = lambda xs: " ".join(f"{x:.3f}" for x in xs)
for ep in range(1, args.epochs + 1):
    model.train(); te = time.time(); ls = []; gns = []
    for which in batches(tr, args.bs):
        loss, nll = loss_fn(get_batch(which))
        if not torch.isfinite(loss): raise SystemExit(f"第 {ep} 轮损失出现 NaN")
        opt.zero_grad(); loss.backward()
        gns.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)))
        opt.step(); sched.step(); ls.append(nll)
    ev = evaluate(va)
    rec = {"epoch": ep, "train_nll": float(np.mean(ls)), "val_score": ev["score"], "val_se_by_h": ev["se_by_h"], "d24_auroc": ev["d24"]["auroc"], "sec": time.time() - te}
    log.write(json.dumps(rec) + "\n"); log.flush(); star = ""
    if ev["score"] < best - 1e-5:
        best, bad, star = ev["score"], 0, " *"
        torch.save({"state_dict": model.state_dict(), "stats": d["stats"], "args": vars(args), "epoch": ep, "targets": D.TARGETS}, OUT / f"{tag}_best.pt")
    else:
        bad += 1
    print(f"   第 {ep:2d} 轮  训练损失 {rec['train_nll']:.3f}  验证MSE[各时长] {fmt(ev['se_by_h'])}  平均 {ev['score']:.4f}  死亡AUROC {ev['d24']['auroc']:.3f}  梯度 {np.median(gns):.1f}  {rec['sec']:.0f}s{star}", flush=True)
    if bad >= args.patience:
        print("   验证误差连续没有改善，提前停止", flush=True); break

model.load_state_dict(torch.load(OUT / f"{tag}_best.pt", map_location=dev, weights_only=False)["state_dict"])
ev = evaluate(va, samples=args.samples)
ev.update({"model": tag, "params": n_par, "n_train": int(len(tr)), "n_val": int(len(va)), "minutes": (time.time() - t_all) / 60})
json.dump(ev, open(OUT / f"{tag}_val_metrics.json", "w"), ensure_ascii=False, indent=1)
print(f"   最终（最好一轮）验证MSE[各时长] {fmt(ev['se_by_h'])}；沿用最近值 {fmt(ev['se_p_by_h'])}；只猜均值 {fmt(ev['se_m_by_h'])}")
print(f"   90% 区间实际覆盖率（各时长，变量平均）{fmt(np.array(ev['cov']).mean(1))}；24 小时内死亡 AUROC {ev['d24']['auroc']:.3f}")
print(f"完成，用时 {ev['minutes']:.1f} 分钟", flush=True)
