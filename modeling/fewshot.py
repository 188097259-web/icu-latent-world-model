import argparse, copy, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--scenario", required=True, choices=["x2e", "e2x"]); a0 = ap.parse_args()
SIZES, DRAWS, POOL = (100, 500, 2000), (0, 1, 2), 2000
SRC, TGT = {"x2e": ("mimic", "eicu"), "e2x": ("eicu", "mimic")}[a0.scenario]
FO = HERE / "runs_fewshot" / a0.scenario; FO.mkdir(parents=True, exist_ok=True); t0 = time.time()

sys.path.insert(0, str(HERE))
import duckdb
import wm_data_v2 as D
_orig = D.sample_stays
idx_t = duckdb.connect().execute(f"select stay_id from '{D.B.INDEX / (TGT + '_modeling_index.parquet')}' where main_analysis = 1 and split_main = 'train' order by stay_id").df().stay_id.to_numpy()
ORDER = {r: np.random.default_rng(r).permutation(idx_t)[:POOL] for r in DRAWS}
POOL_IDS = np.unique(np.concatenate(list(ORDER.values())))
def _patched(db, n_by_split, seed=0, split_col="split_main"):
    out = _orig(db, n_by_split, seed, split_col)
    if db == TGT and set(n_by_split) == {"test"}:
        tr = _orig(db, {"train": None}, seed, split_col); tr = tr[tr.stay_id.isin(POOL_IDS)].assign(split="pool")
        out = pd.concat([out, tr]).sort_values("stay_id").reset_index(drop=True)
    return out
D.sample_stays = _patched

src = open(HERE / "tune_events.py", encoding="utf-8").read()
pre = src[:src.index("# ---------------------------------------------------------------- 随机搜索 / 最终重训")]
assert pre.count('np.save(OUT / "yval.npy", yv)') == 1; pre = pre.replace('np.save(OUT / "yval.npy", yv)', 'pass')
sys.argv = ["tune_events.py", "--scenario", a0.scenario, "--family", "wm"]
g = {"__name__": "tune_events_prefix", "__file__": str(HERE / "tune_events.py")}
exec(compile(pre, str(HERE / "tune_events.py"), "exec"), g)
torch, F, nn = g["torch"], g["F"], g["nn"]
d, keep, EV, starts, ends, hour, Dense, dev, get_train, predict_lm = (g[k] for k in ("d", "keep", "EV", "starts", "ends", "hour", "Dense", "dev", "get_train", "predict_lm"))
XS, Ln, SS, Y, yv, k_va, k_te, TEST_DB, tab_features, window, ev, E, LM = (g[k] for k in ("XS", "Ln", "SS", "Y", "yv", "k_va", "k_te", "TEST_DB", "tab_features", "window", "ev", "E", "LM"))
EXT = HERE / "runs_ext" / a0.scenario
pos = {s: i for i, s in enumerate(d["stay_id"])}
ext_k = np.flatnonzero(k_te & (TEST_DB[keep] == TGT)); ext_sid = d["stay_id"][keep][ext_k]
ref_sid = np.load(EXT / "test" / "test_stay_id.npy"); ref_db = np.load(EXT / "test" / "test_db.npy"); ref_m = ref_db == TGT
assert (ref_sid[ref_m] == ext_sid).all(), "外部测试人群与外部验证对不上"
np.save(FO / "ytest.npy", Y[ext_k]); np.save(FO / "test_stay_id.npy", ext_sid)
print(f"{a0.scenario}：外部测试 {len(ext_k):,} 例；目标库适配候选 {len(POOL_IDS):,} 例（{(time.time()-t0)/60:.1f} 分钟）", flush=True)
LOG = {}

def run_batches(model, idx, fam_, w_dyn, train, opt=None, bs=64):
    g["fam"] = fam_; lens = ends - starts; tot = torch.zeros(E, device=dev); cnt = torch.zeros(E, device=dev)
    if train:
        model.train(); p = RNG.permutation(idx); bl = []
        for i in range(0, len(p), bs * 50):
            q = p[i:i + bs * 50]; q = q[np.argsort(lens[q], kind="stable")]; bl += [q[j:j + bs] for j in range(0, len(q), bs)]
        for bi in RNG.permutation(len(bl)):
            b = get_train(bl[bi]); lg, dyn = model(b, dyn=(fam_ == "wm" and w_dyn > 0)); m = (b["Y"] >= 0).float()
            l = F.binary_cross_entropy_with_logits(lg, b["Y"].clamp(min=0).float(), reduction="none") * m
            le = (l.sum((0, 1)) / m.sum((0, 1)).clamp(min=1)).mean(); loss = le + w_dyn * dyn
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); del b, lg, l, loss
        return None
    model.eval()
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            b = get_train(idx[i:i + 256]); lg, _ = model(b); m = (b["Y"] >= 0).float()
            tot += (F.binary_cross_entropy_with_logits(lg, b["Y"].clamp(min=0).float(), reduction="none") * m).sum((0, 1)); cnt += m.sum((0, 1))
    ok = cnt > 0; return float((tot[ok] / cnt[ok]).mean())

SEQ = {"wm": ("wm", EXT / "final" / "wm_s0.pt"), "wm_nodyn": ("wm", EXT / "final" / "wm_nodyn_s0.pt"), "tcn": ("tcn", EXT / "final" / "tcn_s0.pt")}
for name, (fam_, ck_path) in SEQ.items():
    g["fam"] = fam_; ck = torch.load(ck_path, map_location=dev, weights_only=False); cfg = ck["cfg"]; w_dyn = cfg.get("w_dyn", 0.0) if fam_ == "wm" else 0.0
    m0 = Dense(cfg).to(dev); m0.load_state_dict(ck["state_dict"]); P0 = predict_lm(m0, ext_k)
    old = np.load(EXT / "test" / f"pred_{name}_s0.npy")[ref_m]
    print(f"   {name}：零样本预测与外部验证保存的种子 0 预测最大差 {np.abs(P0 - old).max():.2e}", flush=True)
    np.save(FO / f"pred_{name}_zero.npy", P0.astype("float32")); del m0
    for r in DRAWS:
        for n in SIZES:
            ids = ORDER[r][:n]; ntr = int(round(0.8 * n)); tr_i = np.array([pos[s] for s in ids[:ntr]]); va_i = np.array([pos[s] for s in ids[ntr:]])
            torch.manual_seed(r); RNG = np.random.default_rng(1000 + r); t1 = time.time()
            g["fam"] = fam_; model = Dense(cfg).to(dev); model.load_state_dict(ck["state_dict"])
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"] / 3, weight_decay=cfg["wd"])
            best, best_state, ep_best, bad, hist = np.inf, None, 0, 0, [run_batches(model, va_i, fam_, w_dyn, False)]
            for ep in range(1, 11):
                run_batches(model, tr_i, fam_, w_dyn, True, opt, cfg["bs"]); vl = run_batches(model, va_i, fam_, w_dyn, False); hist.append(vl)
                if vl < best - 1e-6: best, best_state, ep_best, bad = vl, copy.deepcopy(model.state_dict()), ep, 0
                else:
                    bad += 1
                    if bad >= 2: break
            model.load_state_dict(best_state); g["fam"] = fam_; P = predict_lm(model, ext_k)
            np.save(FO / f"pred_{name}_n{n}_r{r}.npy", P.astype("float32")); LOG[f"{name}_n{n}_r{r}"] = {"best_epoch": ep_best, "val_loss": hist}
            print(f"   {name} n={n} 抽样 {r}：最好第 {ep_best} 轮，适配验证事件损失 {hist[0]:.4f} → {best:.4f}（{time.time()-t1:.0f}s）", flush=True)
            del model, opt, best_state
            if dev == "mps": torch.mps.empty_cache()
json.dump(LOG, open(FO / "log.json", "w"), ensure_ascii=False)

import xgboost as xgb
cfg = json.load(open(HERE / "runs_tune" / SRC / "final" / "xgb.json"))["cfg"]
FT = tab_features(XS, Ln, SS, LM); seq_end = ev["seq_end_hour"].to_numpy(); s0 = hour[starts]
def multi(stay_idx):
    Fs, Ys = [], []
    for lm in (12, 24, 36, 48, 72, 96):
        w = stay_idx[(s0[stay_idx] <= lm - 1) & (seq_end[stay_idx] >= lm)]
        if not len(w): continue
        lo = np.maximum(s0[w], lm - 24); st_ = starts[w] + (lo - s0[w]); n_ = lm - lo
        Fs.append(tab_features(window(d["X"], st_, n_, 24), n_, d["STATIC"][w], lm)); Ys.append(EV[st_ + n_ - 1].astype("int64"))
    return (np.concatenate(Fs), np.concatenate(Ys)) if Fs else (np.zeros((0, FT.shape[1]), "float32"), np.zeros((0, E), "int64"))
FD, YD = multi(np.flatnonzero(d["split"] == "train")) if cfg.get("multi") else (FT[g["k_tr"]], Y[g["k_tr"]])
Fva, Fext = FT[k_va], FT[ext_k]; dext = xgb.DMatrix(Fext)
PRM = {"objective": "binary:logistic", "eta": cfg["lr"], "max_depth": cfg["max_depth"], "subsample": cfg["subsample"], "colsample_bytree": cfg["colsample"],
       "min_child_weight": cfg["min_child_weight"], "lambda": cfg["reg_lambda"], "gamma": cfg["gamma"], "tree_method": "hist", "nthread": 8, "seed": 0, "eval_metric": "logloss"}
src_b, P0 = {}, np.zeros((len(ext_k), E))
for j in range(E):
    m = YD[:, j] >= 0; vm = yv[:, j] >= 0
    mod = xgb.XGBClassifier(n_estimators=4000, learning_rate=cfg["lr"], max_depth=cfg["max_depth"], subsample=cfg["subsample"], colsample_bytree=cfg["colsample"],
                            min_child_weight=cfg["min_child_weight"], reg_lambda=cfg["reg_lambda"], gamma=cfg["gamma"], tree_method="hist", n_jobs=8,
                            eval_metric="auc", early_stopping_rounds=100, random_state=0)
    mod.fit(FD[m], YD[m, j], eval_set=[(Fva[vm], yv[vm, j])], verbose=False)
    src_b[j] = mod.get_booster()[: mod.best_iteration + 1]; P0[:, j] = src_b[j].predict(dext)
old = np.load(EXT / "test" / "pred_xgb_s0.npy")[ref_m]
print(f"   xgb：源库重新拟合，零样本预测与外部验证保存的种子 0 预测 相关 {np.corrcoef(P0.ravel(), old.ravel())[0, 1]:.4f}（{(time.time()-t0)/60:.1f} 分钟）", flush=True)
np.save(FO / "pred_xgb_zero.npy", P0.astype("float32"))
for r in DRAWS:
    for n in SIZES:
        ids = ORDER[r][:n]; ntr = int(round(0.8 * n)); tr_i = np.array([pos[s] for s in ids[:ntr]]); va_i = np.array([pos[s] for s in ids[ntr:]])
        Fa, Ya = multi(tr_i); Fv, Yv_ = multi(va_i); Pc, Ps = P0.copy(), np.zeros_like(P0); t1 = time.time(); nt = []
        for j in range(E):
            m, vm = Ya[:, j] >= 0, Yv_[:, j] >= 0
            if m.sum() == 0 or vm.sum() == 0:
                Ps[:, j] = Ya[m, j].mean() if m.sum() else 0.0; nt.append(0); continue
            dtr, dva = xgb.DMatrix(Fa[m], label=Ya[m, j]), xgb.DMatrix(Fv[vm], label=Yv_[vm, j])
            bst = xgb.train(PRM, dtr, 1000, evals=[(dva, "v")], early_stopping_rounds=50, xgb_model=src_b[j], verbose_eval=False)
            Pc[:, j] = bst.predict(dext, iteration_range=(0, bst.best_iteration + 1)); nt.append(bst.best_iteration + 1 - src_b[j].num_boosted_rounds())
            bs_ = xgb.train(PRM, dtr, 4000, evals=[(dva, "v")], early_stopping_rounds=100, verbose_eval=False)
            Ps[:, j] = bs_.predict(dext, iteration_range=(0, bs_.best_iteration + 1))
        np.save(FO / f"pred_xgb_n{n}_r{r}.npy", Pc.astype("float32")); np.save(FO / f"pred_xgbscratch_n{n}_r{r}.npy", Ps.astype("float32"))
        LOG[f"xgb_n{n}_r{r}"] = {"new_trees": nt, "rows_train": int(len(Fa)), "rows_val": int(len(Fv))}
        print(f"   xgb n={n} 抽样 {r}：适配样本 {len(Fa):,} / {len(Fv):,} 行，新加树中位数 {int(np.median(nt))}（{time.time()-t1:.0f}s）", flush=True)
json.dump(LOG, open(FO / "log.json", "w"), ensure_ascii=False)
print(f"完成（{(time.time()-t0)/60:.1f} 分钟）", flush=True)
