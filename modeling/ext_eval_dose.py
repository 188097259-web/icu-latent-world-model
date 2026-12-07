import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
_g = {"__file__": str(HERE / "ext_eval.py")}
exec(open(HERE / "ext_eval.py", encoding="utf-8").read().split("rows_all, h1_rows")[0], _g)
_g["rng"] = np.random.default_rng(20261118)
mean_auc_boot, ci, fmt, pboot, holm, cal, plt = (_g[k] for k in ("mean_auc_boot", "ci", "fmt", "pboot", "holm", "cal", "plt"))
SC, EXT, ROOT, NB = _g["SC"], _g["EXT"], _g["ROOT"], _g["NB"]
SURF, INK, INK2, GRID, ORANGE = (_g[k] for k in ("SURF", "INK", "INK2", "GRID", "ORANGE"))
DOSE = Path(os.environ.get("DOSE_DIR", HERE / "runs_ext_dose"))
TAB = Path(os.environ.get("DOSE_OUT", _g["TAB"])); FIGD = Path(os.environ.get("DOSE_OUT", _g["FIGD"]))

W = ["0", "0.1", "0.3", "1", "3"]
RC = np.arange(len(W)) - (len(W) - 1) / 2
def slope(v): return sum(RC[i] * v[i] for i in range(len(W))) / (RC ** 2).sum()

def level_preds(sc):
    T, Dt = EXT / sc / "test", DOSE / sc / "test"
    if not all((Dt / f"pred_wm_w{w}.npy").exists() for w in W[2:]): return None
    assert (np.load(Dt / "ytest.npy") == np.load(T / "ytest.npy")).all() and (np.load(Dt / "test_stay_id.npy") == np.load(T / "test_stay_id.npy")).all(), "测试人群对不上"
    P = {"0": np.load(T / "pred_wm_nodyn.npy"), "0.1": np.mean([np.load(T / f"pred_wm_s{s}.npy") for s in (0, 1, 2)], 0)}
    P.update({w: np.load(Dt / f"pred_wm_w{w}.npy") for w in W[2:]})
    return {k: v.astype("float64") for k, v in P.items()}

def val_single(sc, w):
    p = {"0": EXT / sc / "final" / "wm_nodyn.json", "0.1": EXT / sc / "final" / "wm.json"}.get(w, DOSE / sc / "final" / f"wm_w{w}.json")
    return float(np.mean(json.load(open(p))["single"][:3]))

rows, trend, figd, SL = [], [], {}, {}
con = duckdb.connect()
for sc, (title, src, tgt) in SC.items():
    P = level_preds(sc)
    if P is None:
        print(f"{title}：还没跑完，跳过"); continue
    T = EXT / sc / "test"; Y = np.load(T / "ytest.npy").astype(int); db = np.load(T / "test_db.npy"); sid = np.load(T / "test_stay_id.npy")
    sets = {"外部": db == tgt} if sc in ("x2e", "e2x") else {"外部": np.ones(len(Y), bool)}
    if sc in ("x2e", "e2x"): sets["内部对照（源库测试集）"] = db == src
    if sc == "time":
        yr = con.execute(f"select stay_id, stay_year_lo from read_parquet('{ROOT / '01_数据' / 'mimic' / 'static.parquet'}')").df().set_index("stay_id").loc[sid, "stay_year_lo"].to_numpy()
        sets["外部（排除 2020 年及以后）"] = yr < 2020
    for setname, m in sets.items():
        Ys = Y[m]; Ps = {w: P[w][m] for w in W}
        pt, bs, J = mean_auc_boot(Ys, Ps)
        s_pt, s_bs = slope([pt[w] for w in W]), slope([bs[w] for w in W]); SL[(sc, setname)] = (s_pt, s_bs)
        figd[(title, setname)] = [(pt[w] - pt["0"], *(ci(bs[w] - bs["0"]) if w != "0" else (0.0, 0.0))) for w in W]
        for w in W:
            r = {"场景": title, "评估人群": setname, "人数": int(m.sum()), "纳入终点数": len(J), "推演权重": w,
                 "平均 AUROC": pt[w], "下限": ci(bs[w])[0], "上限": ci(bs[w])[1],
                 "平均 AUPRC": float(np.mean([average_precision_score(Ys[Ys[:, j] >= 0, j] == 1, Ps[w][Ys[:, j] >= 0, j]) for j in J]))}
            if w != "0":
                d = bs[w] - bs["0"]; r["减 权重 0"] = fmt(pt[w] - pt["0"], *ci(d)); r["p 值（描述）"] = pboot(d)
            if setname == "外部":
                for j, nm in ((0, "28 天死亡"), (1, "AKI")):
                    okj = Ys[:, j] >= 0; a_, b_ = cal(Ps[w][okj, j], (Ys[okj, j] == 1).astype(float)); r[f"{nm} 校准截距"], r[f"{nm} 校准斜率"] = a_, b_
                r["源库验证集平均 AUROC（单个种子平均）"] = val_single(sc, w)
            rows.append(r)
        trend.append({"场景": title, "评估人群": setname, "人数": int(m.sum()), "斜率（每升一档，平均 AUROC）": fmt(s_pt, *ci(s_bs)), "p 值": pboot(s_bs),
                      "_s": s_pt, "_lo": ci(s_bs)[0], "_hi": ci(s_bs)[1]})
    if sc in ("x2e", "e2x"):
        (se, be), (si, bi) = SL[(sc, "外部")], SL[(sc, "内部对照（源库测试集）")]
        trend.append({"场景": title, "评估人群": "外部斜率 减 库内斜率", "人数": "", "斜率（每升一档，平均 AUROC）": fmt(se - si, *ci(be - bi)), "p 值": pboot(be - bi),
                      "_s": se - si, "_lo": ci(be - bi)[0], "_hi": ci(be - bi)[1]})
    print(f"{title}：完成", flush=True)

if rows:
    def pf(v): return f"{v:.4f}" if v > 1 / NB else f"<{2 / NB:.3f}"
    out = pd.DataFrame(rows)
    if "p 值（描述）" in out: out["p 值（描述）"] = [pf(v) if pd.notna(v) else "" for v in out["p 值（描述）"]]
    out.round(4).to_csv(TAB / "剂量反应_各档.csv", index=False, encoding="utf-8-sig")
    tr = pd.DataFrame(trend); ext_ = (tr["评估人群"] == "外部").to_numpy(); tr["Holm 校正后 p（4 个外部场景，H4）"] = ""
    if ext_.sum() == 4: tr.loc[ext_, "Holm 校正后 p（4 个外部场景，H4）"] = [pf(v) for v in holm(tr.loc[ext_, "p 值"])]
    tr["p 值"] = [pf(v) for v in tr["p 值"]]
    tr.drop(columns=[c for c in tr.columns if c.startswith("_")]).round(4).to_csv(TAB / "剂量反应_趋势检验.csv", index=False, encoding="utf-8-sig")
    titles = list(dict.fromkeys(t for t, _ in figd)); x = np.arange(len(W))
    f_, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharey=True, facecolor=SURF, squeeze=False)
    for ax, title in zip(axes.ravel(), titles):
        ax.set_facecolor(SURF); ax.axhline(0, color=INK2, lw=1, ls=(0, (4, 3)))
        for setname, c, ls, lab in (("外部", ORANGE, "-", "外部人群"), ("内部对照（源库测试集）", INK2, (0, (5, 3)), "源库测试集（库内参照）")):
            if (title, setname) not in figd: continue
            v = np.array(figd[(title, setname)]); dx = 0.06 if c == ORANGE else -0.06
            ax.plot(x + dx, v[:, 0], ls=ls, color=c, lw=2, marker="o", ms=6, label=lab)
            ax.vlines(x + dx, v[:, 1], v[:, 2], color=c, lw=1.6)
        t_ = next(r for r in trend if r["场景"] == title and r["评估人群"] == "外部")
        ax.text(0.0, 1.02, f"外部斜率 {t_['_s']:+.4f} / 档（{t_['_lo']:+.4f} ~ {t_['_hi']:+.4f}）", transform=ax.transAxes, va="bottom", fontsize=9, color=INK2)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=22); ax.set_xticks(x); ax.set_xticklabels(W, fontsize=9.5, color=INK)
        ax.grid(axis="y", color=GRID); ax.tick_params(length=0, colors=INK2)
        for s_ in ax.spines.values(): s_.set_visible(False)
    for ax in axes.ravel()[len(titles):]: ax.set_visible(False)
    for ax in axes[-1]: ax.set_xlabel("推演权重（0 = 不学推演；0.1 = 主分析选定值）", fontsize=9, color=INK2)
    for ax in axes[:, 0]: ax.set_ylabel("减 权重 0：17 个终点平均 AUROC 差", fontsize=9, color=INK2)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    f_.suptitle("推演权重剂量反应：各档减不学推演", fontsize=13, color=INK, x=0.012, ha="left", fontweight="bold")
    f_.text(0.012, 0.012, "每档 3 个种子的预测取平均；竖线为 95% 区间（配对自助法 2,000 次）。除推演权重外，模型设置、输入、种子全部相同。\n"
            "斜率：5 档按等距序号 0–4 做最小二乘直线（事先指定的 H4，4 个场景 Holm 校正，见 剂量反应_趋势检验.csv）。", fontsize=8, color=INK2)
    f_.tight_layout(rect=(0, 0.05, 1, 0.95)); f_.savefig(FIGD / "14_推演权重剂量反应.png", dpi=180, facecolor=SURF); plt.close(f_)
    print("已保存")
