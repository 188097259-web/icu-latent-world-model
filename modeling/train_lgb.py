import argparse, json, time
from pathlib import Path

import lightgbm as lgb
import numpy as np

import wm_data as D

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True, choices=["mimic", "eicu"])
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--trees", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="runs")
args = ap.parse_args()
OUT = Path(__file__).resolve().parent / args.out / args.db; OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()
stays = D.sample_stays(args.db, {"train": args.limit, "val": args.limit}, seed=args.seed)
d = D.build(args.db, stays)
n_rows = d["ends"] - d["starts"]
row_split = np.repeat(d["split"], n_rows)
XS = np.hstack([d["X"], np.repeat(d["STATIC"], n_rows, 0)]); del d["X"]
itr, iva = np.flatnonzero(row_split == "train"), np.flatnonzero(row_split == "val")
print(f"{args.db}：训练行 {len(itr):,} / 验证行 {len(iva):,}，特征 {XS.shape[1]} 个，整理用时 {time.time()-t0:.0f}s", flush=True)
res = {"targets": D.TARGETS, "model": [], "persist": [], "mean": [], "n": [], "best_iter": []}
for j, c in enumerate(D.TARGETS):
    t1 = time.time()
    a, b = itr[d["YM"][itr, j] == 1], iva[d["YM"][iva, j] == 1]
    g = lgb.LGBMRegressor(n_estimators=args.trees, learning_rate=0.08, num_leaves=63, min_child_samples=50, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=8, random_state=args.seed)
    g.fit(XS[a], d["Y"][a, j], eval_X=XS[b], eval_y=d["Y"][b, j], callbacks=[lgb.early_stopping(30, verbose=False)])
    yv = d["Y"][b, j]
    m = float(((g.predict(XS[b]) - yv) ** 2).mean()); p = float(((d["P"][b, j] - yv) ** 2).mean()); z = float((yv ** 2).mean())
    for k, v in zip(("model", "persist", "mean", "n", "best_iter"), (m, p, z, int(len(b)), int(g.best_iteration_ or args.trees))): res[k].append(v)
    print(f"   {c:<11} 训练格 {len(a):>9,}  LightGBM {m:.4f}  沿用最近值 {p:.4f}  树 {res['best_iter'][-1]:>3}  {time.time()-t1:.0f}s", flush=True)
    json.dump(res, open(OUT / "lgb_val_metrics.json", "w"), ensure_ascii=False, indent=1)
res["model_avg"] = float(np.mean(res["model"])); res["persist_avg"] = float(np.mean(res["persist"]))
json.dump(res, open(OUT / "lgb_val_metrics.json", "w"), ensure_ascii=False, indent=1)
print(f"完成：35 个变量平均 LightGBM {res['model_avg']:.4f}，沿用最近值 {res['persist_avg']:.4f}，总用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
