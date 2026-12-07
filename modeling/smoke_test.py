import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import wm_data as D
from wm_model import WorldModel, masked_mse

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True, choices=["mimic", "eicu"])
ap.add_argument("--n_train", type=int, default=3000)
ap.add_argument("--n_val", type=int, default=800)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

OUT = Path(__file__).resolve().parent / "smoke_out"; OUT.mkdir(exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
checks, res = [], {"db": args.db, "device": dev, "args": vars(args)}
def check(name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"[{'通过' if ok else '失败'}] {name}  {detail}", flush=True)

t0 = time.time()
stays = D.sample_stays(args.db, {"train": args.n_train, "val": args.n_val}, seed=args.seed)
d = D.build(args.db, stays)
tr = np.flatnonzero(d["split"] == "train"); va = np.flatnonzero(d["split"] == "val")
R, Din = d["X"].shape; K = d["Y"].shape[1]; Ds = d["STATIC"].shape[1]
lens = d["ends"] - d["starts"]
print(f"数据：住院 {len(stays)}（训练 {len(tr)} / 验证 {len(va)}），小时行 {R:,}，输入 {Din}+{Ds} 维，目标 {K} 个，用时 {time.time()-t0:.1f}s")
check("数据里没有 NaN 或无穷大", all(np.isfinite(d[k]).all() for k in ("X", "Y", "YM", "P", "STATIC")))
check("序列长度在 2–168 小时之间", lens.min() >= 2 and lens.max() <= 168, f"最短 {lens.min()}，中位数 {int(np.median(lens))}，最长 {lens.max()}")
check("每次住院最后一行没有目标", d["YM"][d["ends"] - 1].sum() == 0)
check("训练集和验证集没有重复的住院", len(set(d["stay_id"][tr]) & set(d["stay_id"][va])) == 0)
obs_rate = d["YM"].mean(0)
res["target_obs_rate"] = {c: round(float(r), 4) for c, r in zip(D.TARGETS, obs_rate)}
check("每个目标变量都有测量值", (d["YM"][np.concatenate([np.arange(d['starts'][i], d['ends'][i]) for i in tr])].sum(0) > 0).all(),
      f"生命体征平均 {obs_rate[:7].mean()*100:.0f}% 的格子有值，化验平均 {obs_rate[12:].mean()*100:.1f}%")

import duckdb
con = duckdb.connect(); con.register("ids", stays)
ref = con.execute(f"""select st.stay_id, st.hour, lead(st.hr) over w as hr1, lead(st.creat) over w as creat1
    from {D._pq(args.db, 'state_hourly')} st join ids using (stay_id)
    where st.hour between ids.seq_start_hour and ids.seq_end_hour
    window w as (partition by st.stay_id order by st.hour) order by st.stay_id, st.hour""").df()
bad = 0
for name, col in (("hr", "hr1"), ("creat", "creat1")):
    j = D.TARGETS.index(name); m, s = d["stats"][name]
    v = ref[col].to_numpy(dtype="float64"); has = ~np.isnan(v)
    zt = np.clip(((np.log1p(v) if name in D.LOG_VARS else v) - m) / s, -10, 10)
    bad += int((has != (d["YM"][:, j] == 1)).sum()) + int((np.abs(zt[has] - d["Y"][has, j]) > 1e-4).sum())
check("目标确实是下一小时的状态（心率、肌酐逐格核对）", bad == 0, f"不一致 {bad} 格，共核对 {2*R:,} 格")

jc = D.IN_VARS.index("creat") * 4
la = con.execute(f"""select la.stay_id, la.hour, la.creat from {D._pq(args.db, 'lab_hourly_avail')} la join ids using (stay_id)
    where la.hour between ids.seq_start_hour and ids.seq_end_hour order by la.stay_id, la.hour""").df()
m, s = d["stats"]["creat"]; v = la.creat.to_numpy(dtype="float64"); has = ~np.isnan(v)
zin = np.clip((np.log1p(v) - m) / s, -10, 10)
check("输入的化验取自“按可得时间”的表", (has == (d["X"][:, jc + 1] == 1)).all() and (np.abs(zin[has] - d["X"][has, jc]) < 1e-4).all())

def make(arch):
    torch.manual_seed(args.seed)
    return WorldModel(Din, Ds, K, arch=arch)

@torch.no_grad()
def evaluate(model, which, device):
    model.eval()
    se = np.zeros((3, K)); n = np.zeros(K)
    for i in range(0, len(which), 256):
        b, _ = D.batch(d, which[i:i + 256], device)
        pred = model(b["X"], b["S"], b["P"])
        for r, p in enumerate((pred, b["P"], torch.zeros_like(pred))):
            se[r] += (((p - b["Y"]) ** 2) * b["YM"]).sum((0, 1)).cpu().numpy()
        n += b["YM"].sum((0, 1)).cpu().numpy()
    mse = se / np.maximum(n, 1)
    ok = n > 0
    return {"model": mse[0], "persist": mse[1], "mean": mse[2], "n": n,
            "model_avg": float(mse[0][ok].mean()), "persist_avg": float(mse[1][ok].mean()), "mean_avg": float(mse[2][ok].mean())}

for arch in ("gru", "transformer"):
    m_ = make(arch).eval()
    with torch.no_grad():
        for p_ in m_.head[-1].parameters(): p_.normal_(0, 0.1)
        b, L = D.batch(d, tr[:8], "cpu"); T = b["X"].shape[1]; cut = T // 2
        y1 = m_(b["X"], b["S"], b["P"])
        X2, P2 = b["X"].clone(), b["P"].clone()
        X2[:, cut:] = torch.randn_like(X2[:, cut:]) * 5; P2[:, cut:] = torch.randn_like(P2[:, cut:]) * 5
        y2 = m_(X2, b["S"], P2)
        before = (y1[:, :cut] - y2[:, :cut]).abs().max().item(); after = (y1[:, cut:] - y2[:, cut:]).abs().max().item()
    check(f"{arch}：改动之后小时的输入，之前小时的预测不变", before < 1e-4 and after > 1e-2, f"之前最大差 {before:.1e}，之后最大差 {after:.2f}")

def train(model, which_pool, steps, bs, lr, fixed=None, log_every=0):
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    hist, t_start = [], None
    for step in range(steps):
        if step == 5:
            if dev == "mps": torch.mps.synchronize()
            t_start = time.time()
        which = fixed if fixed is not None else rng.choice(which_pool, bs, replace=False)
        b, _ = D.batch(d, which, dev)
        loss = masked_mse(model(b["X"], b["S"], b["P"]), b["Y"], b["YM"])
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); hist.append(loss.item())
        if not np.isfinite(hist[-1]): break
        if log_every and (step + 1) % log_every == 0:
            print(f"   step {step+1:4d}  训练损失 {np.mean(hist[-log_every:]):.4f}  梯度范数 {gn.item():.2f}", flush=True)
    if dev == "mps": torch.mps.synchronize()
    sps = (len(hist) - 5) / (time.time() - t_start) if t_start and len(hist) > 5 else float("nan")
    return hist, sps

for arch in ("gru", "transformer"):
    h, _ = train(make(arch), None, 200, 16, 3e-3, fixed=tr[:16])
    check(f"{arch}：能把 16 条序列背下来（损失大幅下降）", np.isfinite(h).all() and h[-1] < 0.5 * h[0], f"损失 {h[0]:.3f} → {h[-1]:.3f}")
    res[f"overfit_{arch}"] = [h[0], h[-1]]

for arch, steps in (("gru", args.steps), ("transformer", args.steps)):
    model = make(arch)
    e0 = evaluate(model.to(dev), va, dev)
    print(f"-- {arch}：训练 {steps} 步，批大小 {args.bs}")
    h, sps = train(model, tr, steps, args.bs, 1e-3, log_every=100)
    e1 = evaluate(model, va, dev)
    check(f"{arch}：训练过程损失没有出现 NaN", np.isfinite(h).all())
    check(f"{arch}：未训练时等于“沿用最近值”基线", abs(e0["model_avg"] - e0["persist_avg"]) < 1e-5)
    check(f"{arch}：训练后验证误差低于“沿用最近值”基线", e1["model_avg"] < e1["persist_avg"],
          f"模型 {e1['model_avg']:.4f}，沿用最近值 {e1['persist_avg']:.4f}，只猜均值 {e1['mean_avg']:.4f}")
    n_par = sum(p.numel() for p in model.parameters())
    res[arch] = {"params": n_par, "steps_per_sec": sps, "stays_per_sec": sps * args.bs,
                 "val": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in e1.items()},
                 "train_loss_first50": float(np.mean(h[:50])), "train_loss_last50": float(np.mean(h[-50:]))}
    print(f"   参数量 {n_par:,}；速度 {sps:.1f} 步/秒（约 {sps*args.bs:.0f} 次住院/秒）")
    if arch == "gru":
        gru, gru_eval = model, e1

ck = OUT / f"smoke_{args.db}_gru.pt"
torch.save({"state_dict": gru.state_dict(), "stats": d["stats"], "dims": (Din, Ds, K), "targets": D.TARGETS}, ck)
z = torch.load(ck, map_location="cpu", weights_only=False)
g2 = WorldModel(*z["dims"], arch="gru"); g2.load_state_dict(z["state_dict"]); g2.eval(); gru.eval()
with torch.no_grad():
    bc, _ = D.batch(d, va[:32], "cpu"); bm, _ = D.batch(d, va[:32], dev)
    y_cpu = g2(bc["X"], bc["S"], bc["P"]); y_dev = gru(bm["X"], bm["S"], bm["P"]).cpu()
diff = (y_cpu - y_dev).abs().max().item()
check("模型存盘后重新读入，CPU 与 GPU 的预测一致", diff < 1e-3, f"最大差 {diff:.1e}")

import lightgbm as lgb
def rows_of(which):
    return np.concatenate([np.arange(d["starts"][i], d["ends"][i]) for i in which])
def tab(which):
    r = rows_of(which); s = np.repeat(d["STATIC"][which], (d["ends"] - d["starts"])[which], 0)
    return np.hstack([d["X"][r], s]), r
Xtr, rtr = tab(tr); Xva, rva = tab(va)
t0 = time.time(); lgb_mse = {}
for j, c in enumerate(D.VITALS):
    mt, mv = d["YM"][rtr, j] == 1, d["YM"][rva, j] == 1
    g = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.08, num_leaves=31, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, verbose=-1, n_jobs=8).fit(Xtr[mt], d["Y"][rtr, j][mt])
    lgb_mse[c] = float(((g.predict(Xva[mv]) - d["Y"][rva, j][mv]) ** 2).mean())
res["lightgbm_vitals"] = lgb_mse
pv = float(np.mean([gru_eval["persist"][j] for j in range(7)])); gv = float(np.mean([gru_eval["model"][j] for j in range(7)])); lv = float(np.mean(list(lgb_mse.values())))
check("LightGBM 对照能跑通并优于“沿用最近值”", lv < pv, f"7 项生命体征平均：LightGBM {lv:.4f}，GRU {gv:.4f}，沿用最近值 {pv:.4f}（用时 {time.time()-t0:.0f}s）")

print("\n各目标变量的验证误差（标准化后的均方误差，越小越好；1.0 约等于只猜均值）")
print(f"{'变量':<12}{'有值格子数':>10}{'GRU':>9}{'沿用最近值':>10}{'只猜均值':>9}")
for j, c in enumerate(D.TARGETS):
    print(f"{c:<12}{int(gru_eval['n'][j]):>14,}{gru_eval['model'][j]:>9.3f}{gru_eval['persist'][j]:>12.3f}{gru_eval['mean'][j]:>11.3f}")
res["checks"] = checks; res["n_rows"] = int(R); res["n_stays"] = int(len(stays))
(OUT / f"smoke_{args.db}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
n_ok = sum(c["ok"] for c in checks)
print(f"\n{args.db}：{n_ok}/{len(checks)} 项通过" + ("" if n_ok == len(checks) else "；失败：" + "、".join(c["name"] for c in checks if not c["ok"])))
