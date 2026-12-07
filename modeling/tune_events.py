import argparse, json, math, time, warnings, zlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import wm_data_v2 as D
from wm_full import LatentWM, gauss_nll_sums, mlp

warnings.filterwarnings("ignore")
EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
E = len(EVENTS); LM, END = 24, 168
TAB, SEQ = ("lr", "rf", "xgb", "lgb", "mlp"), ("lstm", "gru", "tf", "tcn", "wm")

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=None, choices=["mimic", "eicu"])
ap.add_argument("--family", required=True, choices=TAB + SEQ)
ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--final", action="store_true")
ap.add_argument("--scenario", choices=["x2e", "e2x", "hosp", "time"], default=None, help="外部验证场景（见 10_事后分析/外部验证计划.md）；只配合 --final 使用")
ap.add_argument("--clipz", type=float, default=0, help="外部验证补做的敏感性分析：逻辑回归 / 随机森林 / 多层感知机的标准化值截断到 ±clipz（0 = 不截断，主分析）；结果写到 runs_ext_clip/")
ap.add_argument("--wdyn", default="", help="推演权重剂量反应实验（见 10_事后分析/推演权重剂量反应计划.md）：只配合 --scenario 和 --family wm；给定的每个推演权重（逗号分隔）各训练种子 0、1、2，其余设置不变；结果写到 runs_ext_dose/")
ap.add_argument("--posthoc", action="store_true", help="定稿后的可解释性分析（见 posthoc_explain.py）")
ap.add_argument("--test", action="store_true", help="定稿后只运行一次：用已选定的设置和已训练好的模型，在测试集上出预测")
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--max_epochs", type=int, default=20)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--max_new", type=int, default=10**6, help="本次进程最多新跑几组（或几个种子）就退出；序列模型每组换一个新进程，避免显存越用越碎")
ap.add_argument("--out", default="runs_tune")
args = ap.parse_args()
fam = args.family; HERE = Path(__file__).resolve().parent
if args.scenario:
    args.db = {"x2e": "mimic", "e2x": "eicu", "hosp": "eicu", "time": "mimic"}[args.scenario]; args.final = True
assert not args.wdyn or (args.scenario and fam == "wm" and not args.clipz), "--wdyn 只配合 --scenario 和 --family wm 使用"
OUT = (HERE / (("runs_ext_dose" if args.wdyn else "runs_ext_clip" if args.clipz else "runs_ext") + ("_dry" if args.limit else "")) / args.scenario) if args.scenario else (HERE / args.out / args.db); TR = OUT / "trials" / fam; FIN = OUT / "final"; TR.mkdir(parents=True, exist_ok=True); FIN.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

def sample(i):
    r = np.random.default_rng([zlib.crc32(fam.encode()), i])
    U = lambda a, b: float(r.uniform(a, b)); LU = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b)))); C = lambda xs: xs[int(r.integers(len(xs)))]
    z = i == 0
    if fam == "xgb":
        return dict(lr=.03 if z else LU(.01, .1), max_depth=5 if z else C([3, 4, 5, 6, 7, 8]), min_child_weight=5 if z else C([1, 2, 5, 10, 20]),
                    subsample=.8 if z else U(.6, 1), colsample=.6 if z else U(.3, 1), reg_lambda=1.0 if z else LU(.1, 10), gamma=0.0 if z else C([0, 0, .5, 1, 2]), multi=0 if z else C([0, 1]))
    if fam == "lgb":
        return dict(lr=.03 if z else LU(.01, .1), num_leaves=31 if z else C([7, 15, 31, 63, 127]), min_data_in_leaf=30 if z else C([10, 20, 30, 50, 100, 200]),
                    feature_fraction=.6 if z else U(.3, 1), bagging_fraction=.8 if z else U(.6, 1), lambda_l2=1.0 if z else LU(.1, 10), multi=0 if z else C([0, 1]))
    if fam == "rf":
        return dict(n_estimators=500 if z else C([300, 500, 1000]), max_features="sqrt" if z else C(["sqrt", 0.1, 0.2, 0.3]), min_samples_leaf=5 if z else C([1, 3, 5, 10, 20, 50]),
                    max_depth=None if z else C([None, None, 10, 20]), class_weight=None if z else C([None, "balanced_subsample"]), multi=0)
    if fam == "lr":
        return dict(C=.1 if z else LU(1e-3, 10), class_weight=None if z else C([None, "balanced"]), multi=0 if z else C([0, 1]))
    if fam == "mlp":
        return dict(hidden=256 if z else C([128, 256, 512]), layers=2 if z else C([2, 3]), dropout=.2 if z else C([0, .1, .2, .3, .5]), lr=1e-3 if z else LU(1e-4, 3e-3),
                    wd=1e-2 if z else C([1e-3, 1e-2, 1e-1]), bs=256 if z else C([128, 256, 512]), multi=0 if z else C([0, 1]))
    c = dict(hidden=256 if z else C([128, 256, 384]), layers=2 if z else C([1, 2, 3]), dropout=.1 if z else C([0, .1, .2, .3]), head_dropout=.1 if z else C([0, .1, .2, .3]),
             lr=(5e-4 if fam == "wm" else 1e-3) if z else LU(2e-4, 2e-3), wd=1e-2 if z else C([1e-3, 1e-2, 1e-1]), bs=128 if z else C([64, 128, 256]))
    if fam == "tcn": c["levels"] = 6 if z else C([5, 6, 7])
    if fam == "wm": c.update(stoch=32 if z else C([16, 32, 64]), w_dyn=1.0 if z else C([.1, .3, 1.0, 3.0]), kmax=24 if z else C([24, 48]))
    return c

t0 = time.time()
stats_path = OUT / "stats.json"
ST0 = json.load(open(stats_path)) if stats_path.exists() and not args.limit else None
def _events(db_): return pd.read_parquet(D.ROOT / "08_事件标签" / f"{db_}_events.parquet")
if args.scenario in ("x2e", "e2x"):
    TGT = "eicu" if args.db == "mimic" else "mimic"
    d1 = D.build(args.db, D.sample_stays(args.db, {"train": args.limit, "val": args.limit, "test": args.limit}, seed=0), stats=ST0, harmonize=True)
    d2 = D.build(TGT, D.sample_stays(TGT, {"test": args.limit}, seed=0), stats=d1["stats"], harmonize=True)
    off = len(d1["X"]); d = {"stats": d1["stats"], "targets": d1["targets"]}
    for k_ in ("X", "Y", "YM", "P", "SV", "SM", "TERM", "D24", "hour", "STATIC", "stay_id", "split"):
        d[k_] = np.concatenate([d1[k_], d2[k_]])
    d["starts"] = np.concatenate([d1["starts"], d2["starts"] + off]); d["ends"] = np.concatenate([d1["ends"], d2["ends"] + off])
    TEST_DB = np.array([args.db] * len(d1["stay_id"]) + [TGT] * len(d2["stay_id"])); del d1, d2
    ev = pd.concat([_events(args.db), _events(TGT)]).set_index("stay_id").loc[d["stay_id"]]
else:
    if args.scenario == "hosp":
        stays = D.sample_stays("eicu", {"train": args.limit, "val": args.limit, "test": args.limit}, seed=0, split_col="split_hospital")
    elif args.scenario == "time":
        _c = duckdb.connect()
        stays = _c.execute(f"""select i.stay_id, s.split_time, i.seq_start_hour, i.seq_end_hour, i.last_row_minutes
            from read_parquet('{D.ROOT / "06_建模用索引表" / "mimic_modeling_index.parquet"}') i join read_parquet('{D.ROOT / "01_数据" / "mimic" / "static.parquet"}') s using (stay_id)
            where i.main_analysis = 1 and s.split_time in ('train', 'test') order by i.stay_id""").df()
        _r = np.random.default_rng(0).random(len(stays))
        stays["split"] = np.where(stays.split_time == "test", "test", np.where(_r < 0.85, "train", "val")); stays = stays.drop(columns="split_time")
        if args.limit:
            stays = pd.concat([g.iloc[np.sort(np.random.default_rng(0).choice(len(g), min(args.limit, len(g)), replace=False))] for _, g in stays.groupby("split")]).sort_values("stay_id").reset_index(drop=True)
    else:
        stays = D.sample_stays(args.db, {"train": args.limit, "val": args.limit, **({"test": args.limit} if (args.test or args.posthoc) else {})}, seed=0)
    d = D.build(args.db, stays, stats=ST0)
    TEST_DB = np.array([args.db] * len(d["stay_id"]))
    ev = _events(args.db).set_index("stay_id").loc[d["stay_id"]]
if not stats_path.exists() and not args.limit:
    json.dump(d["stats"], open(stats_path, "w"), ensure_ascii=False)
N = len(d["stay_id"]); starts, ends = d["starts"], d["ends"]; lens = ends - starts; R = len(d["X"])
Din = d["X"].shape[1]; DO, CONT = D.DO, D.CONT; DA = Din - DO; Ds = d["STATIC"].shape[1]; K = len(D.TARGETS); NV = len(D.IN_VARS)
row_stay = np.repeat(np.arange(N), lens); hour = d["hour"]

def c(name): return ev[name].to_numpy(dtype="float64")
dead = (c("hosp_death") == 1) | (c("icu_death") == 1)
dh = np.where(c("hosp_death") == 1, c("hosp_death_hour"), np.nan); dh = np.where(np.isnan(dh) & (c("icu_death") == 1), c("death_hour"), dh)
okd = ~np.isnan(c("hosp_death")) & ~(dead & np.isnan(dh)); nodial = (np.nan_to_num(c("chronic_dialysis")) != 1) & (c("rrt_pre") == 0)
EV = np.full((R, E), -1, "int8")
for j, e in enumerate(EVENTS):
    fixed = None
    if e.startswith("death_"): ok, fixed = okd, dead & (dh <= int(e[6:-1]) * 24)
    elif e == "icu_death": ok, fixed = ~np.isnan(c("icu_death")), c("icu_death") == 1
    elif e == "aki_creat": ok, on, risk = nodial & (c("creat_n_pre") > 0), c("aki1_hour"), c("aki1_hour")
    elif e == "aki_creat_s2": ok, on, risk = nodial & (c("creat_n_pre") > 0), c("aki2_hour"), np.fmin(c("aki1_hour"), c("aki2_hour"))
    elif f"{e}_npre" in ev: ok, on, risk = c(f"{e}_npre") > 0, c(f"{e}_hour"), c(f"{e}_hour")
    else:
        ok, on, risk = (c(f"{e}_kpre") > 0) & (c(f"{e}_kpost") > 0), c(f"{e}_hour"), c(f"{e}_hour")
        if e == "rrt": ok = ok & (np.nan_to_num(c("chronic_dialysis")) != 1)
    if fixed is not None:
        EV[:, j] = np.where(ok[row_stay], fixed[row_stay], -1)
    else:
        EV[:, j] = np.where(ok[row_stay] & ~(risk[row_stay] <= hour), (on[row_stay] > hour) & (on[row_stay] < END), -1)

def window(arr, st_, n_, T):
    o = np.zeros((len(st_), T, arr.shape[1]), "float32")
    for i, (s, n) in enumerate(zip(st_, n_)):
        o[i, :n] = arr[s:s + n]
    return o

keep = np.flatnonzero(ev["seq_end_hour"].to_numpy() >= LM); st = starts[keep]; Ln = (LM - hour[st]).astype(int); NK = len(keep)
XS = window(d["X"], st, Ln, LM); SS = d["STATIC"][keep]
Y = ev[[f"y_{e}" for e in EVENTS]].to_numpy()[keep].astype("int64")
assert (EV[st + Ln - 1] == Y).all(), "逐小时标签在第 24 小时处和原标签不一致"
k_tr = d["split"][keep] == "train"; k_va = d["split"][keep] == "val"; tr_all = np.flatnonzero(d["split"] == "train"); yv = Y[k_va]; k_te = d["split"][keep] == "test"
np.save(OUT / "yval.npy", yv)

def aucs(P):
    return [float(roc_auc_score(yv[:, j][yv[:, j] >= 0], P[yv[:, j] >= 0, j])) if (yv[:, j] == 1).sum() >= 10 else float("nan") for j in range(E)]

def tab_features(XW, L, SW, lm):
    n = len(XW); ar = np.arange(n); last = L - 1; M = np.arange(XW.shape[1])[None] < L[:, None]; f = []
    for j in range(NV):
        zv, ob, ag, has = (XW[:, :, 4 * j + q] for q in range(4))
        mm = (ob == 1) & M; cnt = mm.sum(1)
        lastv = np.where(has[ar, last] == 1, zv[ar, last], np.nan)
        mean = np.where(cnt > 0, (zv * mm).sum(1) / np.maximum(cnt, 1), np.nan)
        mn = np.where(cnt > 0, np.where(mm, zv, np.inf).min(1), np.nan); mx = np.where(cnt > 0, np.where(mm, zv, -np.inf).max(1), np.nan)
        first = np.where(cnt > 0, zv[ar, mm.argmax(1)], np.nan)
        f += [lastv, mean, mn, mx, cnt.astype(float), ag[ar, last], lastv - first]
    f += [XW[ar, last, DO + q] for q in range(12)]
    for k in range(len(D.ACT_FLAGS)):
        on, unk = XW[:, :, DO + 12 + 3 * k + 1], XW[:, :, DO + 12 + 3 * k + 2]
        f += [(on * M).sum(1) / L, on[ar, last], (unk * M).sum(1) / L]
    b = DO + 12 + 3 * len(D.ACT_FLAGS)
    f += [XW[ar, last, b + q] for q in range(4)]
    for q in list(range(CONT, DO)) + list(range(DO + D.ACT_OLD, XW.shape[2])):
        v = XW[:, :, q]; f += [v[ar, last], (v * M).sum(1) / L, np.where(M, v, -np.inf).max(1)]
    f += [L.astype(float), np.full(n, float(lm))]
    return np.concatenate([np.stack(f, 1), SW], 1).astype("float32")

if fam in TAB:
    FT = tab_features(XS, Ln, SS, LM); Fs, Ys = [], []
    for lm in (12, 24, 36, 48, 72, 96):
        s0 = hour[starts]; ok = (d["split"] == "train") & (s0 <= lm - 1) & (ev["seq_end_hour"].to_numpy() >= lm)
        w = np.flatnonzero(ok); lo = np.maximum(s0[w], lm - 24); st_ = starts[w] + (lo - s0[w]); n_ = lm - lo
        Fs.append(tab_features(window(d["X"], st_, n_, 24), n_, d["STATIC"][w], lm)); Ys.append(EV[st_ + n_ - 1].astype("int64"))
    FD, YD = np.concatenate(Fs), np.concatenate(Ys); del Fs, Ys, XS; d["X"] = None
    def prep(Ftr):
        med = np.nan_to_num(np.nanmedian(Ftr, 0)); A = np.where(np.isnan(Ftr), med, Ftr); mu, sd = A.mean(0), A.std(0) + 1e-6
        if args.clipz:
            return lambda Fx: np.clip((np.where(np.isnan(Fx), med, Fx) - mu) / sd, -args.clipz, args.clipz).astype("float32")
        return lambda Fx: ((np.where(np.isnan(Fx), med, Fx) - mu) / sd).astype("float32")
else:
    SUM = np.zeros((R, NV * 4), "float32"); order = np.argsort(lens, kind="stable"); BIG = 1e4
    for i in range(0, N, 4096):
        w = order[i:i + 4096]; T = int(lens[w].max()); v = np.zeros((len(w), T, NV), "float32"); has = np.zeros_like(v); ob = np.zeros_like(v)
        for a, (s, n) in enumerate(zip(starts[w], lens[w])):
            v[a, :n] = d["X"][s:s + n, 0:CONT:4]; ob[a, :n] = d["X"][s:s + n, 1:CONT:4]; has[a, :n] = d["X"][s:s + n, 3:CONT:4]
        mx = np.maximum.accumulate(np.where(has > 0, v, -BIG), 1); mx[mx <= -BIG + 1] = 0
        mn = np.minimum.accumulate(np.where(has > 0, v, BIG), 1); mn[mn >= BIG - 1] = 0
        cn = has.cumsum(1); S4 = np.concatenate([mx, mn, (v * has).cumsum(1) / np.maximum(cn, 1), np.log1p(ob.cumsum(1)) / 3], -1)
        for a, (s, n) in enumerate(zip(starts[w], lens[w])):
            SUM[s:s + n] = S4[a, :n]
    US = window(SUM, st, Ln, LM)
print(f"{args.db} / {fam}：训练 {len(tr_all):,} 次住院；评估用满 24 小时的训练 {int(k_tr.sum()):,} / 验证 {int(k_va.sum()):,} 例；输入 {Din} 列、静态 {Ds} 列"
      + (f"；表格特征 {FT.shape[1]} 个，多时点样本 {len(FD):,} 行" if fam in TAB else "") + f"；整理用时 {time.time()-t0:.0f}s，设备 {dev}", flush=True)

def fit_tab(cfg, seed):
    Ftr, Ytr = (FD, YD) if cfg.get("multi") else (FT[k_tr], Y[k_tr]); Fva = FT[k_va]; P = np.zeros((len(Fva), E)); info = {}
    Fte = FT[k_te]; Pte = np.zeros((len(Fte), E)); info["Pte"] = Pte
    if fam in ("lr", "rf", "mlp"):
        pp = prep(Ftr); Itr, Iva = pp(Ftr), pp(Fva); Ite = pp(Fte) if len(Fte) else Fte
    if fam == "mlp":
        return fit_mlp(cfg, seed, Itr, Ytr, Iva, Ite)
    for j in range(E):
        m = Ytr[:, j] >= 0; vm = yv[:, j] >= 0
        if Ytr[m, j].sum() < 10: continue
        if fam == "lr":
            from sklearn.linear_model import LogisticRegression
            mod = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"], max_iter=3000, random_state=seed).fit(Itr[m], Ytr[m, j]); P[:, j] = mod.predict_proba(Iva)[:, 1]
            if len(Fte): Pte[:, j] = mod.predict_proba(Ite)[:, 1]
        elif fam == "rf":
            from sklearn.ensemble import RandomForestClassifier
            mod = RandomForestClassifier(cfg["n_estimators"], max_features=cfg["max_features"], min_samples_leaf=cfg["min_samples_leaf"], max_depth=cfg["max_depth"],
                                         class_weight=cfg["class_weight"], n_jobs=8, random_state=seed).fit(Itr[m], Ytr[m, j]); P[:, j] = mod.predict_proba(Iva)[:, 1]
            if len(Fte): Pte[:, j] = mod.predict_proba(Ite)[:, 1]
        elif fam == "xgb":
            import xgboost as xgb
            mod = xgb.XGBClassifier(n_estimators=4000, learning_rate=cfg["lr"], max_depth=cfg["max_depth"], subsample=cfg["subsample"], colsample_bytree=cfg["colsample"],
                                    min_child_weight=cfg["min_child_weight"], reg_lambda=cfg["reg_lambda"], gamma=cfg["gamma"], tree_method="hist", n_jobs=8,
                                    eval_metric="auc", early_stopping_rounds=100, random_state=seed)
            mod.fit(Ftr[m], Ytr[m, j], eval_set=[(Fva[vm], yv[vm, j])], verbose=False); P[:, j] = mod.predict_proba(Fva)[:, 1]
            if len(Fte): Pte[:, j] = mod.predict_proba(Fte)[:, 1]
        else:
            import lightgbm as lgb
            pr = dict(objective="binary", learning_rate=cfg["lr"], num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data_in_leaf"], feature_fraction=cfg["feature_fraction"],
                      bagging_fraction=cfg["bagging_fraction"], bagging_freq=1, lambda_l2=cfg["lambda_l2"], verbose=-1, num_threads=8, seed=seed, metric="auc")
            mod = lgb.train(pr, lgb.Dataset(Ftr[m], Ytr[m, j]), 4000, valid_sets=[lgb.Dataset(Fva[vm], yv[vm, j])], callbacks=[lgb.early_stopping(100, verbose=False)])
            P[:, j] = mod.predict(Fva, num_iteration=mod.best_iteration)
            if len(Fte): Pte[:, j] = mod.predict(Fte, num_iteration=mod.best_iteration)
    return P, info

def fit_mlp(cfg, seed, Itr, Ytr, Iva, Ite):
    torch.manual_seed(seed); r = np.random.default_rng(seed); h = cfg["hidden"]; layers = []; i_ = Itr.shape[1]
    for _ in range(cfg["layers"]):
        layers += [nn.Linear(i_, h), nn.GELU(), nn.Dropout(cfg["dropout"])]; i_ = h
    model = nn.Sequential(*layers, nn.Linear(h, E)).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    Xt, Yt, Xv = torch.from_numpy(Itr).to(dev), torch.from_numpy(Ytr).to(dev), torch.from_numpy(Iva).to(dev); best, bad, bestP, ep_best = -1, 0, None, 0
    for ep in range(1, 61):
        model.train(); p = torch.from_numpy(r.permutation(len(Xt))).to(dev)
        for i in range(0, len(p), cfg["bs"]):
            q = p[i:i + cfg["bs"]]; lg = model(Xt[q]); m = (Yt[q] >= 0).float()
            l = F.binary_cross_entropy_with_logits(lg, Yt[q].clamp(min=0).float(), reduction="none") * m
            loss = (l.sum(0) / m.sum(0).clamp(min=1)).mean(); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): P = torch.sigmoid(model(Xv)).cpu().numpy()
        a = float(np.nanmean(aucs(P)))
        if a > best + 1e-4:
            best, bad, bestP, ep_best = a, 0, P, ep
            if len(Ite):
                with torch.no_grad(): bestTe = torch.sigmoid(model(torch.from_numpy(Ite).to(dev))).cpu().numpy()
        else:
            bad += 1
            if bad >= 6: break
    return bestP, {"epochs": ep, "best_epoch": ep_best, "Pte": bestTe if len(Ite) else None}

class Dense(nn.Module):
    def __init__(s, cfg):
        super().__init__(); h = cfg["hidden"]; s.cfg = cfg
        if fam == "wm":
            s.wm = LatentWM(DO, DA, Ds, K, hidden=h, stoch=cfg["stoch"], deterministic=True); f = h + cfg["stoch"]
            s.hz = (1, 6, 24) if cfg["kmax"] == 24 else (1, 6, 24, 48)
        else:
            s.inp = mlp(Din + Ds, h, h); f = h; nl = cfg["layers"]
            if fam in ("lstm", "gru"):
                s.core = (nn.LSTM if fam == "lstm" else nn.GRU)(h, h, num_layers=nl, batch_first=True, dropout=cfg["dropout"] if nl > 1 else 0.0)
            elif fam == "tf":
                s.pos = nn.Embedding(END, h)
                s.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, h * 4, dropout=cfg["dropout"], batch_first=True, norm_first=True), nl, enable_nested_tensor=False)
            else:
                s.dils = [2 ** i for i in range(cfg["levels"])]; s.convs = nn.ModuleList([nn.Conv1d(h, h, 3, dilation=dl) for dl in s.dils]); s.drop = nn.Dropout(cfg["dropout"])
        fin = f + DO + NV * 4 + Ds; hd = cfg["head_dropout"]
        s.head = nn.Sequential(nn.Linear(fin, 384), nn.GELU(), nn.LayerNorm(384), nn.Dropout(hd), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, E))
    def forward(s, b, dyn=False):
        X, S = b["X"], b["S"]; B, T, _ = X.shape; Se = S[:, None].expand(B, T, -1); loss = X.new_zeros(())
        if fam == "wm":
            f = s.wm.filter(X, S, DO, sample=False); H = f["h"].shape[-1]
            hn = s.wm.cell(torch.cat([f["z"], f["A"]], -1).reshape(B * T, -1), f["h"].reshape(B * T, H)).view(B, T, H)
            feat = torch.cat([hn, f["z"]], -1)
            if dyn:
                stt = torch.arange(int(torch.randint(3, (1,))), T, 3, device=X.device); terms = []
                for k, o, ix in s.wm.rollout(f, b["P"], s.cfg["kmax"], sample=False, starts=stt):
                    if k in s.hz:
                        sm, n = gauss_nll_sums(o, b["SV"][:, ix + k], b["SM"][:, ix + k])
                        if (n > 0).any(): terms.append((sm[n > 0] / n[n > 0]).mean())
                if terms: loss = torch.stack(terms).mean()
        else:
            hh = s.inp(torch.cat([X, Se], -1))
            if fam in ("lstm", "gru"): feat = s.core(hh)[0]
            elif fam == "tf":
                hh = hh + s.pos(torch.arange(T, device=X.device))[None]
                feat = s.core(hh, mask=torch.triu(torch.ones(T, T, dtype=torch.bool, device=X.device), 1))
            else:
                hh = hh.transpose(1, 2)
                for cv, dl in zip(s.convs, s.dils):
                    hh = hh + s.drop(F.gelu(cv(F.pad(hh, (2 * dl, 0)))))
                feat = hh.transpose(1, 2)
        return s.head(torch.cat([feat, X[..., :DO], b["U"], Se], -1)), loss

def get_train(which):
    L = lens[which]; T = int(L.max()); B = len(which)
    if fam in ("lstm", "tf", "tcn", "wm"):
        T = END if fam == "lstm" else min(END, -(-T // 24) * 24)
    o = {"X": np.zeros((B, T, Din), "float32"), "U": np.zeros((B, T, NV * 4), "float32"), "P": np.zeros((B, T, K), "float32"),
         "SV": np.zeros((B, T, K), "float32"), "SM": np.zeros((B, T, K), "float32")}; y = np.full((B, T, E), -1, "int8")
    for i, (s, n) in enumerate(zip(starts[which], L)):
        o["X"][i, :n] = d["X"][s:s + n]; o["U"][i, :n] = SUM[s:s + n]; o["P"][i, :n] = d["P"][s:s + n]
        o["SV"][i, :n] = d["SV"][s:s + n]; o["SM"][i, :n] = d["SM"][s:s + n]; y[i, :n] = EV[s:s + n]
    b = {k: torch.from_numpy(v).to(dev) for k, v in o.items()}; b["S"] = torch.from_numpy(d["STATIC"][which]).to(dev); b["Y"] = torch.from_numpy(y).to(dev)
    return b

@torch.no_grad()
def predict_lm(model, idx):
    model.eval(); out = []
    for i in range(0, len(idx), 1024):
        w = idx[i:i + 1024]; b = {"X": torch.from_numpy(XS[w]).to(dev), "U": torch.from_numpy(US[w]).to(dev), "S": torch.from_numpy(SS[w]).to(dev)}
        lg, _ = model(b); out.append(torch.sigmoid(lg[torch.arange(len(w), device=dev), torch.from_numpy(Ln[w]).to(dev) - 1]).cpu().numpy())
    return np.concatenate(out)

def fit_seq(cfg, seed, save=None, tag=""):
    torch.manual_seed(seed); r = np.random.default_rng(seed); model = Dense(cfg).to(dev); va = np.flatnonzero(k_va); bs = cfg["bs"]
    w_dyn = cfg.get("w_dyn", 0.0); spe = math.ceil(len(tr_all) / bs); total = spe * args.max_epochs; warm = min(300, total // 10 + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, bad, bestP, ep_best, log = -1, 0, None, 0, []
    for ep in range(1, args.max_epochs + 1):
        model.train(); p = r.permutation(tr_all); bl = []; t1 = time.time(); te = td = 0.0
        for i in range(0, len(p), bs * 50):
            q = p[i:i + bs * 50]; q = q[np.argsort(lens[q], kind="stable")]; bl += [q[j:j + bs] for j in range(0, len(q), bs)]
        for bi in r.permutation(len(bl)):
            sub = (64 if (cfg["hidden"] >= 384 and cfg["kmax"] == 48) else 128) if fam == "wm" else 10 ** 6
            idx = bl[bi]; parts = [idx[i:i + sub] for i in range(0, len(idx), sub)]
            opt.zero_grad()
            for sub in parts:
                b = get_train(sub); lg, dyn = model(b, dyn=(fam == "wm" and w_dyn > 0)); m = (b["Y"] >= 0).float()
                l = F.binary_cross_entropy_with_logits(lg, b["Y"].clamp(min=0).float(), reduction="none") * m
                le = (l.sum((0, 1)) / m.sum((0, 1)).clamp(min=1)).mean(); loss = (le + w_dyn * dyn) / len(parts)
                loss.backward(); te += le.item() / len(parts); td += float(dyn) / len(parts); del b, lg, l, loss
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        P = predict_lm(model, va); a = float(np.nanmean(aucs(P)))
        log.append({"epoch": ep, "event_loss": te / len(bl), "dyn_loss": td / len(bl), "val_mean_auroc": a, "sec": time.time() - t1})
        print(f"      {tag} 第 {ep} 轮：事件损失 {te/len(bl):.4f}，推演损失 {td/len(bl):.4f}，验证平均 AUROC {a:.4f}（{time.time()-t1:.0f}s）", flush=True)
        if not np.isfinite(te): break
        if a > best + 1e-4:
            best, bad, bestP, ep_best = a, 0, P, ep
            if save: torch.save({"state_dict": model.state_dict(), "cfg": cfg}, save)
        else:
            bad += 1
            if bad >= args.patience: break
    del model, opt
    if dev == "mps": torch.mps.empty_cache()
    return bestP, {"epochs": ep, "best_epoch": ep_best, "log": log}

def run(cfg, seed, save=None, tag=""):
    return fit_tab(cfg, seed) if fam in TAB else fit_seq(cfg, seed, save, tag)

new = 0
if args.posthoc:
    exec(open(HERE / "posthoc_explain.py", encoding="utf-8").read()); raise SystemExit(0)
if args.test:
    TE = OUT / "test"; TE.mkdir(exist_ok=True); np.save(TE / "ytest.npy", Y[k_te]); va_i, te_i = np.flatnonzero(k_va), np.flatnonzero(k_te)
    for name in [fam] + (["wm_nodyn"] if fam == "wm" else []):
        meta = json.load(open(FIN / f"{name}.json")); cf, Ps = meta["cfg"], []
        for sd in meta["seeds"]:
            if fam in TAB:
                P, info = fit_tab(cf, sd); Pte = info["Pte"]
            else:
                model = Dense(cf).to(dev); model.load_state_dict(torch.load(FIN / f"{name}_s{sd}.pt", map_location=dev, weights_only=False)["state_dict"])
                P, Pte = predict_lm(model, va_i), predict_lm(model, te_i); del model
            old = np.load(FIN / f"pred_{name}_s{sd}.npy"); dv = float(np.abs(P - old).max())
            print(f"      核对（只看验证集）：平均差 {np.abs(P - old).mean():.2e}，差超过 0.001 的格子占 {(np.abs(P - old) > 1e-3).mean():.4f}，验证平均 AUROC 现在 {np.nanmean(aucs(P)):.4f} / 定稿时 {np.nanmean(aucs(old)):.4f}", flush=True)
            np.save(TE / f"pred_{name}_s{sd}.npy", Pte.astype("float32")); Ps.append(Pte)
            print(f"   {name} 种子 {sd}：测试集 {len(Pte):,} 例的预测已保存；验证集预测与定稿时的最大差 {dv:.2e}", flush=True)
        np.save(TE / f"pred_{name}.npy", np.mean(Ps, 0).astype("float32"))
    print(f"完成，总用时 {(time.time()-t0)/60:.1f} 分钟", flush=True); raise SystemExit(0)
if not args.final:
    for i in range(args.trials):
        jp = TR / f"trial_{i:02d}.json"; retry = False
        if jp.exists():
            old = json.load(open(jp))
            if "error" not in old or old.get("retried"): continue
            retry = True
        if new >= args.max_new: break
        new += 1; cfg = sample(i); t = time.time()
        try:
            P, info = run(cfg, 0, tag=f"{fam} 第 {i} 组"); a = aucs(P); res = {"trial": i, "cfg": cfg, "val_mean_auroc": float(np.nanmean(a)), "auroc": dict(zip(EVENTS, a)), "minutes": (time.time() - t) / 60, **info}
            np.save(TR / f"pred_{i:02d}.npy", P.astype("float32"))
        except Exception as ex:
            res = {"trial": i, "cfg": cfg, "val_mean_auroc": float("nan"), "error": repr(ex)[:300], "minutes": (time.time() - t) / 60, "retried": retry}
            if dev == "mps": torch.mps.empty_cache()
        json.dump(res, open(jp, "w"), ensure_ascii=False)
        print(f"   {fam} 第 {i:2d} 组：验证平均 AUROC {res['val_mean_auroc']:.4f}（{res['minutes']:.1f} 分钟）{' 出错：' + res['error'] if 'error' in res else ''}  {cfg}", flush=True)
else:
    if args.scenario:
        cfg = json.load(open(HERE / "runs_tune" / args.db / "final" / f"{fam}.json"))["cfg"]; best = {"trial": "源库定稿", "val_mean_auroc": float("nan")}; rs = [best]
        TE = OUT / "test"; TE.mkdir(exist_ok=True); te_i = np.flatnonzero(k_te)
        np.save(TE / "ytest.npy", Y[k_te]); np.save(TE / "test_stay_id.npy", d["stay_id"][keep][k_te]); np.save(TE / "test_db.npy", TEST_DB[keep][k_te])
    else:
        rs = [json.load(open(p)) for p in sorted(TR.glob("trial_*.json"))]; rs = [r for r in rs if np.isfinite(r["val_mean_auroc"])]
        best = max(rs, key=lambda r: r["val_mean_auroc"]); cfg = best["cfg"]
    print(f"   {fam}：{len(rs)} 组里最好的是第 {best['trial']} 组（{best['val_mean_auroc']:.4f}；默认设置 {rs[0]['val_mean_auroc']:.4f}）  {cfg}", flush=True)
    variants = [(fam, cfg, [int(s) for s in args.seeds.split(",")])]
    if fam == "wm": variants.append(("wm_nodyn", {**cfg, "w_dyn": 0.0}, [0, 1, 2]))
    if args.wdyn:
        variants = [(f"wm_w{float(w):g}", {**cfg, "w_dyn": float(w)}, [0, 1, 2]) for w in args.wdyn.split(",")]
    for name, cf, seeds in variants:
        Ps, Pts = [], []
        for s in seeds:
            pp = FIN / f"pred_{name}_s{s}.npy"; tp = OUT / "test" / f"pred_{name}_s{s}.npy"
            if pp.exists() and (not args.scenario or tp.exists()):
                Ps.append(np.load(pp)); Pts += [np.load(tp)] if args.scenario else []; continue
            if new >= args.max_new: raise SystemExit(0)
            new += 1; t = time.time()
            if pp.exists() and fam in SEQ:
                P, info = np.load(pp), {}
            else:
                P, info = run(cf, s, save=(FIN / f"{name}_s{s}.pt") if fam in SEQ else None, tag=f"{name} 种子 {s}")
                np.save(pp, P.astype("float32"))
            Ps.append(P)
            if args.scenario:
                if fam in TAB:
                    Pte = info["Pte"]
                else:
                    mm_ = Dense(cf).to(dev); mm_.load_state_dict(torch.load(FIN / f"{name}_s{s}.pt", map_location=dev, weights_only=False)["state_dict"])
                    Pte = predict_lm(mm_, te_i); del mm_
                np.save(tp, np.asarray(Pte, "float32")); Pts.append(Pte)
            print(f"   {name} 种子 {s}：验证平均 AUROC {np.nanmean(aucs(P)):.4f}（{(time.time()-t)/60:.1f} 分钟）", flush=True)
        Pm = np.mean(Ps, 0); np.save(FIN / f"pred_{name}.npy", Pm.astype("float32"))
        if args.scenario: np.save(OUT / "test" / f"pred_{name}.npy", np.mean(Pts, 0).astype("float32"))
        json.dump({"cfg": cf, "trial": best["trial"], "seeds": seeds, "single": [float(np.nanmean(aucs(p))) for p in Ps], "ensemble": float(np.nanmean(aucs(Pm)))}, open(FIN / f"{name}.json", "w"), ensure_ascii=False)
        print(f"   {name}：{len(seeds)} 个种子合并后验证平均 AUROC {np.nanmean(aucs(Pm)):.4f}", flush=True)
print(f"完成，总用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
