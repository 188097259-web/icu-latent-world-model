import argparse, json, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import wm_data as D
from wm_full import HORIZONS

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True, choices=["mimic", "eicu"])
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--trees", type=int, default=400)
ap.add_argument("--out", default="runs_full")
args = ap.parse_args()
OUT = Path(__file__).resolve().parent / args.out / args.db; OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()
stays = D.sample_stays(args.db, {"train": args.limit, "val": args.limit}, seed=0)
d = D.build(args.db, stays)
n_rows = d["ends"] - d["starts"]; R = len(d["X"]); K = len(D.TARGETS)
is_tr = np.repeat(d["split"] == "train", n_rows)
end_of_row = np.repeat(d["ends"], n_rows); rows = np.arange(R)
XS = np.hstack([d["X"], np.repeat(d["STATIC"], n_rows, 0)])
C = np.vstack([np.zeros((1, d["X"].shape[1] - D.D_OBS)), np.cumsum(d["X"][:, D.D_OBS:], 0, dtype="float64")])
del d["X"]
mu = np.array([d["stats"][c][0] for c in D.TARGETS]); sd = np.array([d["stats"][c][1] for c in D.TARGETS])
def orig(j, z):
    v = z * sd[j] + mu[j]
    return np.expm1(np.minimum(v, 20)) if D.TARGETS[j] in D.LOG_VARS else v
print(f"{args.db}：小时行 {R:,}，特征 {XS.shape[1]} 个，整理用时 {time.time()-t0:.0f}s", flush=True)
P = dict(learning_rate=0.08, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=8, random_state=0)
res = {"horizons": list(HORIZONS), "targets": D.TARGETS}
def save(): json.dump(res, open(OUT / "lgb_h_val_metrics.json", "w"), ensure_ascii=False, indent=1)

a, b = rows[is_tr & (d["D24"] >= 0)], rows[~is_tr & (d["D24"] >= 0)]
g = lgb.LGBMClassifier(n_estimators=args.trees, **P).fit(XS[a], d["D24"][a], eval_X=XS[b], eval_y=d["D24"][b], callbacks=[lgb.early_stopping(30, verbose=False)])
pr = g.predict_proba(XS[b])[:, 1]
res["d24"] = {"auroc": float(roc_auc_score(d["D24"][b], pr)), "auprc": float(average_precision_score(d["D24"][b], pr)), "n": int(len(b)), "pos": int(d["D24"][b].sum())}
print(f"   24 小时内死亡：AUROC {res['d24']['auroc']:.3f}，AUPRC {res['d24']['auprc']:.3f}（验证格 {len(b):,}，阳性 {res['d24']['pos']:,}）", flush=True); save()

for variant in ("noact", "fa"):
    res[variant] = {m: [] for m in ("se", "ae", "se_p", "ae_p", "n")}
    for k in HORIZONS:
        t1 = time.time()
        ok = rows + k < end_of_row
        F = (((C[np.minimum(rows + k, R)] - C[rows]) / k).astype("float32")) if variant == "fa" else None
        row = {m: [] for m in res[variant]}
        for j in range(K):
            has = ok.copy(); has[ok] = d["SM"][rows[ok] + k, j] == 1
            a, b = rows[has & is_tr], rows[has & ~is_tr]
            if len(a) < 200 or len(b) < 50:
                for m in row: row[m].append(None if m != "n" else int(len(b)))
                continue
            Xa, Xb = (XS[a], XS[b]) if F is None else (np.hstack([XS[a], F[a]]), np.hstack([XS[b], F[b]]))
            ya, yb = d["SV"][a + k, j], d["SV"][b + k, j]
            g = lgb.LGBMRegressor(n_estimators=args.trees, **P).fit(Xa, ya, eval_X=Xb, eval_y=yb, callbacks=[lgb.early_stopping(30, verbose=False)])
            pb = g.predict(Xb); pp = d["P"][b, j]
            for m, v in zip(row, (((pb - yb) ** 2).mean(), np.abs(orig(j, pb) - orig(j, yb)).mean(), ((pp - yb) ** 2).mean(), np.abs(orig(j, pp) - orig(j, yb)).mean(), len(b))):
                row[m].append(float(v))
        for m in row: res[variant][m].append(row[m])
        v = [x for x in row["se"] if x is not None]; p = [x for x in row["se_p"] if x is not None]
        print(f"   {variant:<5} {k:>2} 小时：LightGBM {np.mean(v):.4f}，沿用最近值 {np.mean(p):.4f}（{len(v)} 个变量，{(time.time()-t1)/60:.1f} 分钟）", flush=True); save()
print(f"完成，总用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
