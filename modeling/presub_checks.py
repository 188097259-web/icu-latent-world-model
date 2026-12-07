from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent; HERE = ROOT / "modeling"; EXT = HERE / "runs_ext"; INT = HERE / "runs_tune"
TAB = ROOT / "10_事后分析" / "表格"
E = 17; NB = 2000; rng = np.random.default_rng(20261125)
FAMS = ["xgb", "lgb", "wm", "wm_nodyn", "tcn", "gru", "tf", "lstm", "mlp", "lr", "rf"]
NAME = {"xgb": "XGBoost", "lgb": "LightGBM", "wm": "世界模型", "wm_nodyn": "世界模型（不学推演）", "tcn": "时间卷积网络", "gru": "GRU", "tf": "Transformer",
        "lstm": "LSTM", "mlp": "多层感知机", "lr": "逻辑回归", "rf": "随机森林"}
SC = {"x2e": ("MIMIC → eICU", "mimic", "eicu"), "e2x": ("eICU → MIMIC", "eicu", "mimic"), "hosp": ("eICU 按医院", "eicu", "eicu"), "time": ("MIMIC 按年份", "mimic", "mimic")}


def auc(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ci(x): x = x[np.isfinite(x)]; return np.percentile(x, 2.5), np.percentile(x, 97.5)
def ok_events(Y): return [j for j in range(E) if (Y[:, j] == 1).sum() >= 10 and (Y[:, j] == 0).sum() >= 10]
def _prep(v, y):
    o = np.argsort(v, kind="mergesort"); vs = v[o]
    return o, y[o], np.r_[0, np.where(vs[1:] != vs[:-1])[0] + 1]
def _wauc(W, o, ys, starts):
    w = W[:, o]; Np = np.add.reduceat(w * ys, starts, axis=1); Nn = np.add.reduceat(w * ~ys, starts, axis=1)
    num = (Np * (np.cumsum(Nn, 1) - 0.5 * Nn)).sum(1); den = Np.sum(1) * Nn.sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
def mean_auc_boot(Y, preds, chunk=250):
    J = ok_events(Y); n = len(Y); r = np.random.default_rng(int(rng.integers(1 << 31))); prep = {}
    for j in J:
        ok = np.where(Y[:, j] >= 0)[0]; yj = Y[ok, j] == 1
        for m, p in preds.items():
            o, ys, st = _prep(p[ok, j], yj); prep[(m, j)] = (ok[o], ys, st)
    pt = {m: float(np.mean([_wauc(np.ones((1, n)), *prep[(m, j)])[0] for j in J])) for m in preds}
    bs = {m: np.empty(NB) for m in preds}
    for c0 in range(0, NB, chunk):
        c = min(chunk, NB - c0); s = r.integers(0, n, (c, n))
        W = np.bincount((s + np.arange(c)[:, None] * n).ravel(), minlength=c * n).reshape(c, n).astype(np.float64)
        for m in preds: bs[m][c0:c0 + c] = np.nanmean(np.stack([_wauc(W, *prep[(m, j)]) for j in J], 1), 1)
    return pt, bs, J


def mean_auc(Y, P, J):
    return float(np.mean([auc(Y[Y[:, j] >= 0, j] == 1, P[Y[:, j] >= 0, j]) for j in J]))
def fmt(v, lo, hi): return f"{v:+.4f}（{lo:+.4f} ~ {hi:+.4f}）"
load = lambda p: np.load(p).astype("float64")


rowsA = []
def seed_block(title, pop, T, mask):
    Y = np.load(T / "ytest.npy").astype(int)[mask]; J = ok_events(Y)
    wm = {s: load(T / f"pred_wm_s{s}.npy")[mask] for s in range(5)}; nd = {s: load(T / f"pred_wm_nodyn_s{s}.npy")[mask] for s in range(3)}
    a_wm = {s: mean_auc(Y, p, J) for s, p in wm.items()}; a_nd = {s: mean_auc(Y, p, J) for s, p in nd.items()}
    d15 = np.array([a_wm[i] - a_nd[k] for i in a_wm for k in a_nd]); d3 = [a_wm[s] - a_nd[s] for s in range(3)]
    ens = mean_auc(Y, np.mean([wm[s] for s in (0, 1, 2)], 0), J) - mean_auc(Y, np.mean([nd[s] for s in (0, 1, 2)], 0), J)
    ens5 = mean_auc(Y, np.mean([wm[s] for s in range(5)], 0), J)
    rowsA.append({"场景": title, "人群": pop, "人数": int(len(Y)), "纳入终点数": len(J),
                  "学推演 各种子平均 AUROC（0–4 号）": "、".join(f"{a_wm[s]:.4f}" for s in range(5)), "学推演 极差": max(a_wm.values()) - min(a_wm.values()),
                  "不学推演 各种子平均 AUROC（0–2 号）": "、".join(f"{a_nd[s]:.4f}" for s in range(3)), "不学推演 极差": max(a_nd.values()) - min(a_nd.values()),
                  "15 对单种子差值 最小": d15.min(), "中位数": float(np.median(d15)), "最大": d15.max(), "大于 0 的对数": int((d15 > 0).sum()),
                  "同号种子 3 对差值": "、".join(f"{x:+.4f}" for x in d3), "3 个种子集成之差（复算 H2）": ens,
                  "学推演 5 个种子集成": ens5, "学推演 单种子平均": float(np.mean(list(a_wm.values())))})
for sc, (title, src, tgt) in SC.items():
    T = EXT / sc / "test"; db = np.load(T / "test_db.npy")
    seed_block(title, "外部", T, (db == tgt) if sc in ("x2e", "e2x") else np.ones(len(db), bool))
for d, nm in (("mimic", "MIMIC 内部测试集"), ("eicu", "eICU 内部测试集")):
    T = INT / d / "test"; seed_block(nm, "内部（主分析锁定模型）", T, np.ones(len(np.load(T / "ytest.npy")), bool))
A = pd.DataFrame(rowsA); A.round(4).to_csv(TAB / "投稿前补充_A_单种子波动.csv", index=False, encoding="utf-8-sig")
print("== A 单个种子之间的波动 =="); print(A.round(4).to_string(index=False))

rowsB = []
for sc, rev in (("x2e", "e2x"), ("e2x", "x2e")):
    title, src, tgt = SC[sc]; T, R = EXT / sc / "test", EXT / rev / "test"
    db, sid, Y = np.load(T / "test_db.npy"), np.load(T / "test_stay_id.npy"), np.load(T / "ytest.npy").astype(int)
    db2, sid2, Y2 = np.load(R / "test_db.npy"), np.load(R / "test_stay_id.npy"), np.load(R / "ytest.npy").astype(int)
    m, m2 = db == tgt, db2 == tgt
    pos = {s: i for i, s in enumerate(sid2[m2])}
    assert len(pos) == m2.sum() and set(sid[m]) == set(pos), "两个场景里的目标库测试病人对不上"
    ix = np.array([pos[s] for s in sid[m]]); Ys = Y[m]
    assert (Y2[m2][ix] == Ys).all(), "两个场景里的结局对不上"
    Pe = {f: load(T / f"pred_{f}.npy")[m] for f in FAMS}; Ph = {f: load(R / f"pred_{f}.npy")[m2][ix] for f in FAMS}
    Pi = {f: load(INT / tgt / "test" / f"pred_{f}.npy") for f in FAMS}; Yi = np.load(INT / tgt / "test" / "ytest.npy").astype(int)
    assert (Yi == Ys).all(), "外部病人和目标库主分析测试集对不上"
    pt, bs, J = mean_auc_boot(Ys, {**{"e_" + f: Pe[f] for f in FAMS}, **{"h_" + f: Ph[f] for f in FAMS}, **{"i_" + f: Pi[f] for f in FAMS}})
    dh = {f: bs["e_" + f] - bs["h_" + f] for f in FAMS}; di = {f: bs["e_" + f] - bs["i_" + f] for f in FAMS}
    for f in FAMS:
        lh, li = pt["e_" + f] - pt["h_" + f], pt["e_" + f] - pt["i_" + f]
        rowsB.append({"场景": title, "模型": NAME[f], "人数": int(m.sum()), "纳入终点数": len(J), "外部（源库训练）": pt["e_" + f],
                      "目标库模型 协调输入": pt["h_" + f], "迁移损失′（协调输入作参照）": fmt(lh, *ci(dh[f])),
                      "H1′ 减 XGBoost 的迁移损失′": "" if f == "xgb" else fmt(lh - (pt["e_xgb"] - pt["h_xgb"]), *ci(dh[f] - dh["xgb"])),
                      "目标库模型 完整输入（主分析）": pt["i_" + f], "迁移损失（原口径二，本次自助样本）": fmt(li, *ci(di[f])),
                      "H1 减 XGBoost 的迁移损失（原口径二，本次自助样本）": "" if f == "xgb" else fmt(li - (pt["e_xgb"] - pt["i_xgb"]), *ci(di[f] - di["xgb"])),
                      "协调输入 减 完整输入（目标库模型）": fmt(pt["h_" + f] - pt["i_" + f], *ci(bs["h_" + f] - bs["i_" + f]))})
    print(f"{title}：两个场景的 {int(m.sum())} 位目标库测试病人和结局完全一致")
B = pd.DataFrame(rowsB); B.round(4).to_csv(TAB / "投稿前补充_B_迁移损失协调参照.csv", index=False, encoding="utf-8-sig")
print("\n== B 迁移损失（协调输入的目标库模型作参照）=="); print(B[B["模型"].isin(["XGBoost", "世界模型", "世界模型（不学推演）"])].round(4).to_string(index=False))

con = duckdb.connect(); rowsC = []
q = lambda x, p: float(np.percentile(x, p))
for d, nm in (("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")):
    ev = ROOT / "08_事件标签" / f"{d}_events.parquet"; lab = ROOT / "01_数据" / d / "lab_events.parquet"
    t = con.execute(f"""
        with c as (select stay_id, least(seq_end_hour, 167) as last_h from read_parquet('{ev}') where seq_end_hour >= 24),
             k as (select c.stay_id, count(l.stay_id) as n_creat from c left join read_parquet('{lab}') l
                   on l.stay_id = c.stay_id and l.variable = 'creat' and l.draw_min >= 24 * 60 and l.draw_min < (c.last_h + 1) * 60 group by 1)
        select c.stay_id, c.last_h - 24 + 1 as obs_h, k.n_creat from c join k using (stay_id)""").df()
    oh, nc = t.obs_h.to_numpy(float), t.n_creat.to_numpy(float); rate = nc / oh * 24
    rowsC.append({"数据库": nm, "人数": len(t), "观察小时数 中位数": q(oh, 50), "P25": q(oh, 25), "P75": q(oh, 75),
                  "观察不到 48 小时的比例": float((oh < 48).mean()), "观察满整个窗口的比例": float((oh >= 144).mean()),
                  "窗口内肌酐次数 中位数": q(nc, 50), "肌酐 P25": q(nc, 25), "肌酐 P75": q(nc, 75), "窗口内一次肌酐也没有的比例": float((nc == 0).mean()),
                  "每 24 观察小时肌酐次数 中位数": q(rate, 50), "次数率 P25": q(rate, 25), "次数率 P75": q(rate, 75)})
C = pd.DataFrame(rowsC); C.round(4).to_csv(TAB / "投稿前补充_C_观察时长与肌酐次数.csv", index=False, encoding="utf-8-sig")
print("\n== C 观察时长和肌酐测量次数 =="); print(C.round(4).T.to_string(header=False))
print("\n完成。")
