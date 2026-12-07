import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--db", required=True, choices=["mimic", "eicu"]); ap.add_argument("--family", required=True, choices=["seq", "xgb"])
a0 = ap.parse_args()
ROLL_EVENTS = ["aki_creat", "icu_death", "vaso", "vent", "rrt"]
src = open(HERE / "tune_events.py", encoding="utf-8").read()
pre = src[:src.index("# ---------------------------------------------------------------- 随机搜索 / 最终重训")]
for old, new in (('np.save(OUT / "yval.npy", yv)', 'pass'), ('; d["X"] = None', '')):
    assert pre.count(old) == 1, old; pre = pre.replace(old, new)
sys.argv = ["tune_events.py", "--db", a0.db, "--family", "wm" if a0.family == "seq" else "xgb", "--posthoc"]
g = {"__name__": "tune_events_prefix", "__file__": str(HERE / "tune_events.py")}
exec(compile(pre, str(HERE / "tune_events.py"), "exec"), g)
np_, torch = g["np"], g["torch"]
d, keep, EV, starts, ends, hour, E, EVENTS, FIN, OUT = (g[k] for k in ("d", "keep", "EV", "starts", "ends", "hour", "E", "EVENTS", "FIN", "OUT"))
JE = [EVENTS.index(e) for e in ROLL_EVENTS]
RO = HERE / "runs_roll" / a0.db; RO.mkdir(parents=True, exist_ok=True); t0 = time.time()

sp = d["split"]; stays = keep[np.isin(sp[keep], ["val", "test"])]
h0 = hour[starts[stays]]; first = starts[stays] + (23 - h0); last = ends[stays]
assert (first < last).all() and (first >= starts[stays]).all()
nrow = last - first; pos = np.r_[0, np.cumsum(nrow)][:-1]; NR = int(nrow.sum())
rows = np.concatenate([np.arange(a, b) for a, b in zip(first, last)])
idx = dict(stay_id=np.repeat(d["stay_id"][stays], nrow), hour=hour[rows].astype("int16"), split=np.repeat(sp[stays], nrow), ev=EV[rows][:, JE], events=np.array(ROLL_EVENTS))
ip = RO / "roll_index.npz"
if ip.exists():
    o = np.load(ip, allow_pickle=True); assert all((o[k] == idx[k]).all() for k in ("stay_id", "hour", "ev")), "两次运行的行对不上"
else:
    np.savez(ip, **idx)
print(f"{a0.db}：评估 {len(stays):,} 例（验证 {int((sp[stays] == 'val').sum()):,} / 测试 {int((sp[stays] == 'test').sum()):,}），{NR:,} 个病人小时", flush=True)
te_mask = idx["split"] == "test"; lm_rows = pos[sp[stays] == "test"]

if a0.family == "seq":
    get_train, Dense, dev = g["get_train"], g["Dense"], g["dev"]
    lens = ends - starts
    for fam in ("wm", "tcn"):
        g["fam"] = fam
        meta = json.load(open(FIN / f"{fam}.json")); models = []
        for sd in meta["seeds"]:
            mm = Dense(meta["cfg"]).to(dev); mm.load_state_dict(torch.load(FIN / f"{fam}_s{sd}.pt", map_location=dev, weights_only=False)["state_dict"]); mm.eval(); models.append(mm)
        out = np.zeros((NR, len(JE)), "float32"); order = np.argsort(lens[stays], kind="stable")
        with torch.no_grad():
            for i in range(0, len(order), 128):
                w = order[i:i + 128]; b = get_train(stays[w]); acc = 0
                for mm in models:
                    lg, _ = mm(b); acc = acc + torch.sigmoid(lg[..., JE]).cpu().numpy()
                acc /= len(models)
                for a, k in enumerate(w):
                    o_ = 23 - h0[k]; out[pos[k]:pos[k] + nrow[k]] = acc[a, o_:o_ + nrow[k]]
                del b
        lock = np.load(OUT / "test" / f"pred_{fam}.npy")[:, JE]
        print(f"   {fam}：第 24 小时与锁定测试集预测最大差 {np.abs(out[lm_rows] - lock).max():.2e}（{(time.time()-t0)/60:.1f} 分钟）", flush=True)
        np.save(RO / f"roll_{fam}.npy", out); del models
        if dev == "mps": torch.mps.empty_cache()
else:
    import xgboost as xgb
    FT, FD, YD, Y, yv, k_tr, k_va, tab_features, window = (g[k] for k in ("FT", "FD", "YD", "Y", "yv", "k_tr", "k_va", "tab_features", "window"))
    cfg = json.load(open(FIN / "xgb.json"))["cfg"]; seeds = json.load(open(FIN / "xgb.json"))["seeds"]
    Ftr, Ytr = (FD, YD) if cfg.get("multi") else (FT[k_tr], Y[k_tr]); Fva = FT[k_va]
    hr = idx["hour"].astype(int); Frow = None
    for h in range(23, 168):
        sel = np.flatnonzero(hr == h)
        if not len(sel): continue
        k = np.searchsorted(pos, sel, side="right") - 1; s0 = h0[k]; lo = np.maximum(s0, h + 1 - 24); n_ = (h + 1 - lo).astype(int)
        st_ = starts[stays[k]] + (lo - s0)
        F = tab_features(window(d["X"], st_, n_, 24), n_, d["STATIC"][stays[k]], h + 1)
        if Frow is None: Frow = np.full((NR, F.shape[1]), np.nan, "float32")
        Frow[sel] = F
    print(f"   逐小时特征 {Frow.shape}（{(time.time()-t0)/60:.1f} 分钟）", flush=True)
    out = np.zeros((NR, len(JE)), "float32")
    for c, j in enumerate(JE):
        m = Ytr[:, j] >= 0; vm = yv[:, j] >= 0
        for sd in seeds:
            mod = xgb.XGBClassifier(n_estimators=4000, learning_rate=cfg["lr"], max_depth=cfg["max_depth"], subsample=cfg["subsample"], colsample_bytree=cfg["colsample"],
                                    min_child_weight=cfg["min_child_weight"], reg_lambda=cfg["reg_lambda"], gamma=cfg["gamma"], tree_method="hist", n_jobs=8,
                                    eval_metric="auc", early_stopping_rounds=100, random_state=sd)
            mod.fit(Ftr[m], Ytr[m, j], eval_set=[(Fva[vm], yv[vm, j])], verbose=False)
            out[:, c] += mod.predict_proba(Frow)[:, 1] / len(seeds)
        lock = np.load(OUT / "test" / "pred_xgb.npy")[:, j]; a_, b_ = out[lm_rows, c], lock
        print(f"   xgb {EVENTS[j]}：重新拟合后第 24 小时测试集预测与锁定预测 相关 {np.corrcoef(a_, b_)[0, 1]:.4f}、平均绝对差 {np.abs(a_ - b_).mean():.4f}（{(time.time()-t0)/60:.1f} 分钟）", flush=True)
    np.save(RO / "roll_xgb.npy", out)
print(f"完成（{(time.time()-t0)/60:.1f} 分钟）", flush=True)
