import argparse, json, math, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import wm_data as D
from wm_full import LatentWM, gauss_nll_sums, mlp

warnings.filterwarnings("ignore")
EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
E = len(EVENTS); LM, END = 24, 168

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True, choices=["mimic", "eicu"])
ap.add_argument("--models", default="lgb_wmfeat,xgb_wmfeat,lgb_dense,gru_dense,wm_dense")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--w_dyn", type=float, default=1.0)
ap.add_argument("--out", default="runs_events")
args = ap.parse_args()
HERE = Path(__file__).resolve().parent
OUT = HERE / args.out / args.db; OUT.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

t0 = time.time()
ck = torch.load(HERE / "runs_full" / args.db / "wm_det_best.pt", map_location="cpu", weights_only=False)
stays = D.sample_stays(args.db, {"train": args.limit, "val": args.limit}, seed=0)
d = D.build(args.db, stays, stats=ck["stats"])
ev = pd.read_parquet(D.ROOT / "08_事件标签" / f"{args.db}_events.parquet").set_index("stay_id").loc[d["stay_id"]]
N = len(d["stay_id"]); starts, ends = d["starts"], d["ends"]; lens = ends - starts; R = len(d["X"])
Din = d["X"].shape[1]; DO = D.D_OBS; DA = Din - DO; Ds = d["STATIC"].shape[1]; K = len(D.TARGETS); NV = len(D.IN_VARS)
row_stay = np.repeat(np.arange(N), lens); hour = d["hour"]

def c(name): return ev[name].to_numpy(dtype="float64")
dead = (c("hosp_death") == 1) | (c("icu_death") == 1)
dh = np.where(c("hosp_death") == 1, c("hosp_death_hour"), np.nan); dh = np.where(np.isnan(dh) & (c("icu_death") == 1), c("death_hour"), dh)
okd = ~np.isnan(c("hosp_death")) & ~(dead & np.isnan(dh))
nodial = (np.nan_to_num(c("chronic_dialysis")) != 1) & (c("rrt_pre") == 0)
EV = np.full((R, E), -1, "int8")
for j, e in enumerate(EVENTS):
    if e.startswith("death_"):
        ok, fixed = okd, dead & (dh <= int(e[6:-1]) * 24)
    elif e == "icu_death":
        ok, fixed = ~np.isnan(c("icu_death")), c("icu_death") == 1
    else:
        fixed = None
        if e == "aki_creat": ok, on, risk = nodial & (c("creat_n_pre") > 0), c("aki1_hour"), c("aki1_hour")
        elif e == "aki_creat_s2": ok, on, risk = nodial & (c("creat_n_pre") > 0), c("aki2_hour"), np.fmin(c("aki1_hour"), c("aki2_hour"))
        elif f"{e}_npre" in ev: ok, on, risk = c(f"{e}_npre") > 0, c(f"{e}_hour"), c(f"{e}_hour")
        else:
            ok, on, risk = (c(f"{e}_kpre") > 0) & (c(f"{e}_kpost") > 0), c(f"{e}_hour"), c(f"{e}_hour")
            if e == "rrt": ok = ok & (np.nan_to_num(c("chronic_dialysis")) != 1)
    if fixed is not None:
        EV[:, j] = np.where(ok[row_stay], fixed[row_stay], -1)
    else:
        el = ok[row_stay] & ~(risk[row_stay] <= hour); y = (on[row_stay] > hour) & (on[row_stay] < END)
        EV[:, j] = np.where(el, y, -1)

SUM = np.zeros((R, NV * 4), "float32"); order = np.argsort(lens, kind="stable"); BIG = 1e4
for i in range(0, N, 4096):
    w = order[i:i + 4096]; T = int(lens[w].max()); v = np.zeros((len(w), T, NV), "float32"); has = np.zeros_like(v); ob = np.zeros_like(v)
    for a, (s, n) in enumerate(zip(starts[w], lens[w])):
        v[a, :n] = d["X"][s:s + n, 0:DO:4]; ob[a, :n] = d["X"][s:s + n, 1:DO:4]; has[a, :n] = d["X"][s:s + n, 3:DO:4]
    mx = np.maximum.accumulate(np.where(has > 0, v, -BIG), 1); mx[mx <= -BIG + 1] = 0
    mn = np.minimum.accumulate(np.where(has > 0, v, BIG), 1); mn[mn >= BIG - 1] = 0
    cn = has.cumsum(1); me = (v * has).cumsum(1) / np.maximum(cn, 1)
    S4 = np.concatenate([mx, mn, me, np.log1p(ob.cumsum(1)) / 3], -1)
    for a, (s, n) in enumerate(zip(starts[w], lens[w])):
        SUM[s:s + n] = S4[a, :n]

keep = np.flatnonzero(ev["seq_end_hour"].to_numpy() >= LM); st = starts[keep]; Ln = (LM - hour[st]).astype(int); NK = len(keep)
def window(arr, st_, n_, T):
    o = np.zeros((len(st_), T, arr.shape[1]), "float32")
    for i, (s, n) in enumerate(zip(st_, n_)):
        o[i, :n] = arr[s:s + n]
    return o
XS, US, PS = window(d["X"], st, Ln, LM), window(SUM, st, Ln, LM), window(d["P"], st, Ln, LM); SS = d["STATIC"][keep]
Y = ev[[f"y_{e}" for e in EVENTS]].to_numpy()[keep].astype("int64")
assert (EV[st + Ln - 1] == Y).all(), "逐小时标签在第 24 小时处和原标签不一致"
k_tr = d["split"][keep] == "train"; k_va = d["split"][keep] == "val"
tr_all = np.flatnonzero(d["split"] == "train")
np.save(OUT / "yval.npy", Y[k_va])
print(f"{args.db}：训练 {len(tr_all):,} 次住院、{int((d['split'][row_stay] == 'train').sum()):,} 个小时；评估用满 24 小时的训练 {int(k_tr.sum()):,} / 验证 {int(k_va.sum()):,} 例；"
      f"整理用时 {time.time()-t0:.0f}s，设备 {dev}", flush=True)

def mean_auc(P, yv):
    return float(np.mean([roc_auc_score(yv[:, j][yv[:, j] >= 0], P[yv[:, j] >= 0, j]) for j in range(E) if (yv[:, j] == 1).sum() >= 10]))

def done(name, P, t):
    np.save(OUT / f"pred_{name}.npy", P.astype("float32"))
    print(f"   {name:14s} 平均 AUROC {mean_auc(P, Y[k_va]):.4f}（{(time.time()-t)/60:.1f} 分钟）", flush=True)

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
    f += [XW[ar, last, b + q] for q in range(4)] + [L.astype(float), np.full(n, float(lm))]
    return np.concatenate([np.stack(f, 1), SW], 1).astype("float32")

FT = tab_features(XS, Ln, SS, LM)

def fit_trees(kind, Ftr, Ytr, Fva, seed=0):
    P = np.zeros((int(k_va.sum()), E)); yv = Y[k_va]
    for j in range(E):
        m = Ytr[:, j] >= 0; vm = yv[:, j] >= 0
        if Ytr[m, j].sum() < 10:
            continue
        if kind == "xgb":
            import xgboost as xgb
            mod = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.6, min_child_weight=5,
                                    tree_method="hist", n_jobs=10, eval_metric="auc", early_stopping_rounds=100, random_state=seed)
            mod.fit(Ftr[m], Ytr[m, j], eval_set=[(Fva[vm], yv[vm, j])], verbose=False); P[:, j] = mod.predict_proba(Fva)[:, 1]
        else:
            import lightgbm as lgb
            pr = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=30, feature_fraction=0.6, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=10, seed=seed, metric="auc")
            mod = lgb.train(pr, lgb.Dataset(Ftr[m], Ytr[m, j]), 3000, valid_sets=[lgb.Dataset(Fva[vm], yv[vm, j])], callbacks=[lgb.early_stopping(100, verbose=False)])
            P[:, j] = mod.predict(Fva, num_iteration=mod.best_iteration)
    return P

@torch.no_grad()
def wm_features():
    a = ck["args"]; wm = LatentWM(DO, DA, Ds, K, hidden=a["hidden"], stoch=a["stoch"], deterministic=True).to(dev); wm.load_state_dict(ck["state_dict"]); wm.eval()
    out = []
    for i in range(0, NK, 1024):
        X = torch.from_numpy(XS[i:i + 1024]).to(dev); S = torch.from_numpy(SS[i:i + 1024]).to(dev); L = torch.from_numpy(Ln[i:i + 1024]).to(dev)
        bi = torch.arange(len(X), device=dev); P = torch.from_numpy(PS[i:i + 1024]).to(dev)[bi, L - 1]
        f = wm.filter(X, S, DO, sample=False); h, z, A = f["h"][bi, L - 1], f["z"][bi, L - 1], f["A"][bi, L - 1]
        feats = []
        for k in range(1, 49):
            h = wm.cell(torch.cat([z, A], -1), h); z = wm._stats(wm.prior(h))[0]
            if k == 1: feats.append(torch.cat([h, z], -1))
            if k in (1, 6, 12, 24, 48): feats.append(wm.decode(h, z, P)["mean"] - P)
        out.append(torch.cat(feats, -1).cpu().numpy())
    return np.concatenate(out)

class Dense(nn.Module):
    def __init__(s, kind, h=256):
        super().__init__(); s.kind = kind
        if kind == "gru":
            s.inp = mlp(Din + Ds, h, h); s.core = nn.GRU(h, h, num_layers=2, batch_first=True, dropout=0.1); f = h
        else:
            a = ck["args"]; s.wm = LatentWM(DO, DA, Ds, K, hidden=a["hidden"], stoch=a["stoch"], deterministic=True); s.wm.load_state_dict(ck["state_dict"]); f = a["hidden"] + a["stoch"]
        fin = f + DO + NV * 4 + Ds
        s.head = nn.Sequential(nn.Linear(fin, 384), nn.GELU(), nn.LayerNorm(384), nn.Dropout(0.1), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, E))
    def forward(s, b, dyn=False):
        X, S = b["X"], b["S"]; B, T, _ = X.shape; Se = S[:, None].expand(B, T, -1); loss = X.new_zeros(())
        if s.kind == "gru":
            feat = s.core(s.inp(torch.cat([X, Se], -1)))[0]
        else:
            f = s.wm.filter(X, S, DO, sample=False); H = f["h"].shape[-1]
            hn = s.wm.cell(torch.cat([f["z"], f["A"]], -1).reshape(B * T, -1), f["h"].reshape(B * T, H)).view(B, T, H)
            feat = torch.cat([hn, f["z"]], -1)
            if dyn:
                stt = torch.arange(int(torch.randint(3, (1,))), T, 3, device=X.device); terms = []
                for k, o, ix in s.wm.rollout(f, b["P"], 24, sample=False, starts=stt):
                    if k in (1, 6, 24):
                        sm, n = gauss_nll_sums(o, b["SV"][:, ix + k], b["SM"][:, ix + k])
                        if (n > 0).any(): terms.append((sm[n > 0] / n[n > 0]).mean())
                if terms: loss = torch.stack(terms).mean()
        return s.head(torch.cat([feat, X[..., :DO], b["U"], Se], -1)), loss

def get_train(which):
    L = lens[which]; T = int(L.max()); B = len(which)
    o = {"X": np.zeros((B, T, Din), "float32"), "U": np.zeros((B, T, NV * 4), "float32"), "P": np.zeros((B, T, K), "float32"),
         "SV": np.zeros((B, T, K), "float32"), "SM": np.zeros((B, T, K), "float32")}
    y = np.full((B, T, E), -1, "int8")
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

def fit_dense(kind, seed):
    t = time.time(); torch.manual_seed(seed); r = np.random.default_rng(seed); name = f"{kind}_dense_s{seed}"
    model = Dense(kind).to(dev); va = np.flatnonzero(k_va); yv = Y[k_va]
    spe = math.ceil(len(tr_all) / args.bs); total = spe * args.epochs; warm = min(300, total // 10 + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if kind == "gru" else 5e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, bad, bestP, log = -1, 0, None, []
    for ep in range(1, args.epochs + 1):
        model.train(); p = r.permutation(tr_all); bl = []
        for i in range(0, len(p), args.bs * 50):
            q = p[i:i + args.bs * 50]; q = q[np.argsort(lens[q], kind="stable")]; bl += [q[j:j + args.bs] for j in range(0, len(q), args.bs)]
        te = td = 0.0; t1 = time.time()
        for bi in r.permutation(len(bl)):
            b = get_train(bl[bi]); lg, dyn = model(b, dyn=(kind == "wm" and args.w_dyn > 0)); m = (b["Y"] >= 0).float()
            l = F.binary_cross_entropy_with_logits(lg, b["Y"].clamp(min=0).float(), reduction="none") * m
            le = (l.sum((0, 1)) / m.sum((0, 1)).clamp(min=1)).mean(); loss = le + args.w_dyn * dyn
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); te += le.item(); td += float(dyn)
        P = predict_lm(model, va); a = mean_auc(P, yv)
        log.append({"epoch": ep, "event_loss": te / len(bl), "dyn_loss": td / len(bl), "val_mean_auroc": a, "sec": time.time() - t1})
        print(f"      {name} 第 {ep} 轮：事件损失 {te/len(bl):.4f}，推演损失 {td/len(bl):.4f}，验证平均 AUROC {a:.4f}（{time.time()-t1:.0f}s）", flush=True)
        if a > best + 1e-4:
            best, bad, bestP = a, 0, P; torch.save(model.state_dict(), OUT / f"{name}_best.pt")
        else:
            bad += 1
            if bad >= args.patience: break
    json.dump(log, open(OUT / f"{name}_log.json", "w")); done(name, bestP, t)

seeds = [int(s) for s in args.seeds.split(",")]
for name in args.models.split(","):
    t = time.time()
    if name in ("lgb_wmfeat", "xgb_wmfeat"):
        WF = wm_features(); F2 = np.concatenate([FT, WF], 1)
        done(name, fit_trees(name[:3], F2[k_tr], Y[k_tr], F2[k_va]), t)
    elif name == "lgb_dense":
        Fs, Ys = [], []
        for lm in (12, 24, 36, 48, 72, 96):
            s0 = hour[starts]; ok = (d["split"] == "train") & (s0 <= lm - 1) & (ev["seq_end_hour"].to_numpy() >= lm)
            w = np.flatnonzero(ok); lo = np.maximum(s0[w], lm - 24); st_ = starts[w] + (lo - s0[w]); n_ = lm - lo
            Fs.append(tab_features(window(d["X"], st_, n_, 24), n_, d["STATIC"][w], lm)); Ys.append(EV[st_ + n_ - 1].astype("int64"))
        Fd, Yd = np.concatenate(Fs), np.concatenate(Ys); print(f"      多时点训练样本 {len(Fd):,} 行", flush=True)
        done(name, fit_trees("lgb", Fd, Yd, FT[k_va]), t)
    elif name in ("gru_dense", "wm_dense"):
        for s in seeds:
            fit_dense(name[:-6], s)
        P = np.mean([np.load(OUT / f"pred_{name}_s{s}.npy") for s in seeds], 0); done(f"{name}_ens", P, t)
print(f"完成，总用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
