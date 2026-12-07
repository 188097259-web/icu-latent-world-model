import argparse, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import wm_data as D
from wm_full import LatentWM, mlp

warnings.filterwarnings("ignore")
EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
ALL = ["lr", "rf", "xgb", "lgb", "mlp", "lstm", "gru", "tf", "tcn", "wm_frozen", "wm_scratch", "wm"]
LM = 24

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True, choices=["mimic", "eicu"])
ap.add_argument("--models", default=",".join(ALL))
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--boot", type=int, default=200)
ap.add_argument("--out", default="runs_events")
args = ap.parse_args()
HERE = Path(__file__).resolve().parent
OUT = HERE / args.out / args.db; OUT.mkdir(parents=True, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)

t0 = time.time()
ck = torch.load(HERE / "runs_full" / args.db / "wm_det_best.pt", map_location="cpu", weights_only=False)
stays = D.sample_stays(args.db, {"train": args.limit, "val": args.limit}, seed=0)
d = D.build(args.db, stays, stats=ck["stats"])
ev = pd.read_parquet(D.ROOT / "08_事件标签" / f"{args.db}_events.parquet").set_index("stay_id").loc[d["stay_id"]]
keep = np.flatnonzero(ev["seq_end_hour"].to_numpy() >= LM)
N = len(keep); Din = d["X"].shape[1]; DO = D.D_OBS; DA = Din - DO; Ds = d["STATIC"].shape[1]; K = len(D.TARGETS)
st = d["starts"][keep]; Ln = (LM - d["hour"][st]).astype(int)
assert (Ln >= 1).all() and (d["hour"][st + Ln - 1] == LM - 1).all()
XS = np.zeros((N, LM, Din), "float32")
for i, (s, n) in enumerate(zip(st, Ln)):
    XS[i, :n] = d["X"][s:s + n]
SS = d["STATIC"][keep]
Y = ev[[f"y_{e}" for e in EVENTS]].to_numpy()[keep].astype("int64")
is_tr = d["split"][keep] == "train"; is_va = d["split"][keep] == "val"
del d
M = np.arange(LM)[None] < Ln[:, None]; last = Ln - 1; ar = np.arange(N)

def tab_features():
    f = []
    for j in range(len(D.IN_VARS)):
        zv, ob, ag, has = (XS[:, :, 4 * j + c] for c in range(4))
        mm = (ob == 1) & M; cnt = mm.sum(1)
        lastv = np.where(has[ar, last] == 1, zv[ar, last], np.nan)
        mean = np.where(cnt > 0, (zv * mm).sum(1) / np.maximum(cnt, 1), np.nan)
        mn = np.where(cnt > 0, np.where(mm, zv, np.inf).min(1), np.nan); mx = np.where(cnt > 0, np.where(mm, zv, -np.inf).max(1), np.nan)
        first = np.where(cnt > 0, zv[ar, mm.argmax(1)], np.nan)
        f += [lastv, mean, mn, mx, cnt.astype(float), ag[ar, last], lastv - first]
    f += [XS[ar, last, DO + c] for c in range(12)]
    for k in range(len(D.ACT_FLAGS)):
        on, unk = XS[:, :, DO + 12 + 3 * k + 1], XS[:, :, DO + 12 + 3 * k + 2]
        f += [(on * M).sum(1) / Ln, on[ar, last], (unk * M).sum(1) / Ln]
    b = DO + 12 + 3 * len(D.ACT_FLAGS)
    f += [XS[ar, last, b + c] for c in range(4)] + [Ln.astype(float)]
    return np.concatenate([np.stack(f, 1), SS], 1).astype("float32")

FT = tab_features()
med = np.nan_to_num(np.nanmedian(FT[is_tr], 0)); FI = np.where(np.isnan(FT), med, FT)
mu_, sd_ = FI[is_tr].mean(0), FI[is_tr].std(0) + 1e-6; FI = ((FI - mu_) / sd_).astype("float32")
print(f"{args.db}：满 24 小时仍在 ICU 的训练 {int(is_tr.sum()):,} 例 / 验证 {int(is_va.sum()):,} 例，表格特征 {FT.shape[1]} 个，整理用时 {time.time()-t0:.0f}s，设备 {dev}", flush=True)

def metrics(y, p):
    out = {"n": int(len(y)), "pos": int(y.sum())}
    if y.sum() < 10 or y.sum() == len(y):
        return out
    out["auroc"] = roc_auc_score(y, p); out["auprc"] = average_precision_score(y, p); out["brier"] = float(np.mean((p - y) ** 2))
    bs = []
    for _ in range(args.boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(roc_auc_score(y[i], p[i]))
    out["auroc_lo"], out["auroc_hi"] = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    o = np.argsort(-p); tp = np.cumsum(y[o]); k = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (k + y.sum()); b = int(np.argmax(f1)); TP = tp[b]; FP = b + 1 - TP; FN = y.sum() - TP; TN = len(y) - b - 1 - FN
    out.update(thr=float(p[o][b]), sens=TP / (TP + FN), spec=TN / (TN + FP), ppv=TP / (TP + FP), npv=TN / max(TN + FN, 1), f1=float(f1[b]))
    return out

rows_path = OUT / "metrics.csv"
def report(name, P, minutes):
    yv = Y[is_va]; rows = []
    for j, e in enumerate(EVENTS):
        m = yv[:, j] >= 0
        rows.append({"db": args.db, "model": name, "event": e, **metrics(yv[m, j], P[m, j].astype("float64"))})
    r = pd.DataFrame(rows); r["minutes"] = round(minutes, 1)
    old = pd.read_csv(rows_path) if rows_path.exists() else None
    if old is not None:
        r = pd.concat([old[old.model != name], r])
    r.to_csv(rows_path, index=False)
    np.save(OUT / f"pred_{name}.npy", P.astype("float32"))
    a = r[r.model == name]
    print(f"   {name:10s} 平均 AUROC {a.auroc.mean():.4f}，平均 AUPRC {a.auprc.mean():.4f}；28 天死亡 {a.auroc.iloc[0]:.4f}，AKI {a.auroc.iloc[1]:.4f}（{minutes:.1f} 分钟）", flush=True)

def fit_tab(name):
    t = time.time(); P = np.zeros((int(is_va.sum()), len(EVENTS)))
    for j, e in enumerate(EVENTS):
        tr = is_tr & (Y[:, j] >= 0); va_m = Y[is_va, j] >= 0
        ytr = Y[tr, j]; yva = Y[is_va, j][va_m]
        if ytr.sum() < 10:
            continue
        if name == "lr":
            from sklearn.linear_model import LogisticRegression
            m = LogisticRegression(C=0.1, max_iter=2000).fit(FI[tr], ytr); p = m.predict_proba(FI[is_va])[:, 1]
        elif name == "rf":
            from sklearn.ensemble import RandomForestClassifier
            m = RandomForestClassifier(500, min_samples_leaf=5, max_features="sqrt", n_jobs=10, random_state=args.seed).fit(FI[tr], ytr)
            p = m.predict_proba(FI[is_va])[:, 1]
        elif name == "xgb":
            import xgboost as xgb
            m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.6, min_child_weight=5,
                                  tree_method="hist", n_jobs=10, eval_metric="auc", early_stopping_rounds=100, random_state=args.seed)
            m.fit(FT[tr], ytr, eval_set=[(FT[is_va][va_m], yva)], verbose=False); p = m.predict_proba(FT[is_va])[:, 1]
        elif name == "lgb":
            import lightgbm as lgb
            pr = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=30, feature_fraction=0.6, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=10, seed=args.seed, metric="auc")
            m = lgb.train(pr, lgb.Dataset(FT[tr], ytr), 3000, valid_sets=[lgb.Dataset(FT[is_va][va_m], yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
            p = m.predict(FT[is_va], num_iteration=m.best_iteration)
        P[:, j] = p
    report(name, P, (time.time() - t) / 60)

E = len(EVENTS)

class TabMLP(nn.Module):
    def __init__(s, h=256):
        super().__init__(); s.net = nn.Sequential(nn.Linear(FT.shape[1], h), nn.GELU(), nn.Dropout(0.2), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.2), nn.Linear(h, E))
    def forward(s, b): return s.net(b["F"])

class SeqNet(nn.Module):
    def __init__(s, arch, h=128):
        super().__init__(); s.arch = arch
        s.inp = mlp(Din + Ds, h, h)
        if arch in ("lstm", "gru"):
            s.core = (nn.LSTM if arch == "lstm" else nn.GRU)(h, h, num_layers=2, batch_first=True, dropout=0.1)
        elif arch == "tf":
            s.pos = nn.Embedding(LM, h)
            s.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, h * 4, dropout=0.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        else:
            s.convs = nn.ModuleList([nn.Conv1d(h, h, 3, dilation=dl) for dl in (1, 2, 4, 8)]); s.dils = (1, 2, 4, 8); s.drop = nn.Dropout(0.1)
        s.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, E))
    def forward(s, b):
        X, S, L = b["X"], b["S"], b["L"]; B, T, _ = X.shape
        h = s.inp(torch.cat([X, S[:, None].expand(B, T, -1)], -1))
        if s.arch in ("lstm", "gru"):
            h = s.core(h)[0]
        elif s.arch == "tf":
            h = h + s.pos(torch.arange(T, device=X.device))[None]
            h = s.core(h, mask=torch.triu(torch.ones(T, T, dtype=torch.bool, device=X.device), 1))
        else:
            h = h.transpose(1, 2)
            for c, dl in zip(s.convs, s.dils):
                h = h + s.drop(F.gelu(c(F.pad(h, (2 * dl, 0)))))
            h = h.transpose(1, 2)
        return s.head(h[torch.arange(B, device=X.device), L - 1])

class WMNet(nn.Module):
    def __init__(s, pretrained, frozen):
        super().__init__(); a = ck["args"]; s.frozen = frozen
        s.wm = LatentWM(DO, DA, Ds, K, hidden=a["hidden"], stoch=a["stoch"], deterministic=True)
        if pretrained:
            s.wm.load_state_dict(ck["state_dict"])
        f = a["hidden"] + a["stoch"]
        s.head = nn.Sequential(nn.LayerNorm(f), nn.Linear(f, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, E))
    def feat(s, b):
        X, S, L = b["X"], b["S"], b["L"]; i = torch.arange(X.shape[0], device=X.device)
        f = s.wm.filter(X, S, DO, sample=False)
        h, z, A = f["h"][i, L - 1], f["z"][i, L - 1], f["A"][i, L - 1]
        return torch.cat([s.wm.cell(torch.cat([z, A], -1), h), z], -1)
    def forward(s, b):
        if s.frozen:
            s.wm.eval()
            with torch.no_grad():
                f = s.feat(b)
        else:
            f = s.feat(b)
        return s.head(f)

def get(idx):
    return {"X": torch.from_numpy(XS[idx]).to(dev), "S": torch.from_numpy(SS[idx]).to(dev), "L": torch.from_numpy(Ln[idx]).to(dev),
            "F": torch.from_numpy(FI[idx]).to(dev), "Y": torch.from_numpy(Y[idx]).to(dev)}

@torch.no_grad()
def predict(model, idx):
    model.eval(); return np.concatenate([torch.sigmoid(model(get(idx[i:i + 1024]))).cpu().numpy() for i in range(0, len(idx), 1024)])

def mean_auc(P, yv):
    a = [roc_auc_score(yv[:, j][yv[:, j] >= 0], P[yv[:, j] >= 0, j]) for j in range(E) if 10 <= (yv[:, j] == 1).sum()]
    return float(np.mean(a))

def fit_nn(name):
    t = time.time(); torch.manual_seed(args.seed); r = np.random.default_rng(args.seed)
    if name == "mlp": model, lr = TabMLP(), 1e-3
    elif name in ("lstm", "gru", "tf", "tcn"): model, lr = SeqNet(name), 1e-3
    else: model, lr = WMNet(pretrained=(name != "wm_scratch"), frozen=(name == "wm_frozen")), (1e-3 if name != "wm" else 3e-4)
    model.to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    tr, va = np.flatnonzero(is_tr), np.flatnonzero(is_va); yv = Y[va]
    best, bad, bestP, log = -1, 0, None, []
    for ep in range(1, args.epochs + 1):
        model.train(); p = r.permutation(tr); tot = 0
        for i in range(0, len(p), 256):
            b = get(p[i:i + 256]); lg = model(b); m = (b["Y"] >= 0).float()
            l = F.binary_cross_entropy_with_logits(lg, b["Y"].clamp(min=0).float(), reduction="none") * m
            loss = (l.sum(0) / m.sum(0).clamp(min=1)).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item()
        P = predict(model, va); a = mean_auc(P, yv); log.append({"epoch": ep, "train_loss": tot / (len(p) / 256), "val_mean_auroc": a})
        if a > best + 1e-4:
            best, bad, bestP = a, 0, P; torch.save(model.state_dict(), OUT / f"{name}_best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break
    json.dump(log, open(OUT / f"{name}_log.json", "w"))
    report(name, bestP, (time.time() - t) / 60)

for name in args.models.split(","):
    (fit_tab if name in ("lr", "rf", "xgb", "lgb") else fit_nn)(name)
print(f"完成，总用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
