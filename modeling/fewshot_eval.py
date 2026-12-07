from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_g = {"__file__": str(HERE / "ext_eval.py")}
exec(open(HERE / "ext_eval.py", encoding="utf-8").read().split("rows_all, h1_rows")[0], _g)
_g["rng"] = np.random.default_rng(20261118)
mean_auc_boot, ci, fmt, pboot, holm, cal, plt = (_g[k] for k in ("mean_auc_boot", "ci", "fmt", "pboot", "holm", "cal", "plt"))
SURF, INK, INK2, GRID, BLUE, ORANGE, AQUA, TAB, FIGD = (_g[k] for k in ("SURF", "INK", "INK2", "GRID", "BLUE", "ORANGE", "AQUA", "TAB", "FIGD"))
SIZES, DRAWS = (100, 500, 2000), (0, 1, 2)
MODELS = {"wm": "世界模型", "wm_nodyn": "世界模型（不学推演）", "tcn": "时间卷积网络", "xgb": "XGBoost", "xgbscratch": "XGBoost（只用适配样本从头训练）"}
SCN = {"x2e": ("MIMIC → eICU", "eicu"), "e2x": ("eICU → MIMIC", "mimic")}

rows, tests, fig = [], [], {}
for sc, (title, tgt) in SCN.items():
    FO = HERE / "runs_fewshot" / sc
    if not (FO / f"pred_xgbscratch_n2000_r2.npy").exists():
        print(f"{title}：还没跑完，跳过"); continue
    Y = np.load(FO / "ytest.npy").astype(int); P = {}
    for m in MODELS:
        if m != "xgbscratch": P[f"{m}|zero"] = np.load(FO / f"pred_{m}_zero.npy").astype("float64")
        for n in SIZES:
            for r in DRAWS: P[f"{m}|{n}|{r}"] = np.load(FO / f"pred_{m}_n{n}_r{r}.npy").astype("float64")
    yt_full = np.load(HERE / "runs_tune" / tgt / "test" / "ytest.npy").astype(int)
    if yt_full.shape == Y.shape and (yt_full == Y).all():
        for m in ("xgb", "wm"): P[f"{m}|full"] = np.load(HERE / "runs_tune" / tgt / "test" / f"pred_{m}.npy").astype("float64")
    pt, bs, J = mean_auc_boot(Y, P)
    def lvl(m, n):
        if n == 0: return pt[f"{m}|zero"], bs[f"{m}|zero"]
        if n == "full": return pt[f"{m}|full"], bs[f"{m}|full"]
        return float(np.mean([pt[f"{m}|{n}|{r}"] for r in DRAWS])), np.mean([bs[f"{m}|{n}|{r}"] for r in DRAWS], 0)
    for m, nm in MODELS.items():
        for n in ((0,) if m != "xgbscratch" else ()) + SIZES:
            v, b = lvl(m, n); r_ = {"场景": title, "模型": nm, "适配样本量": n, "纳入终点数": len(J), "17 个终点平均 AUROC": v, "下限": ci(b)[0], "上限": ci(b)[1]}
            if n and m != "xgbscratch":
                v0, b0 = lvl(m, 0); r_["适配收益（减 零样本）"] = fmt(v - v0, *ci(b - b0))
            if n:
                vx, bx = lvl("xgb", n); r_["减 同样本量的 XGBoost"] = fmt(v - vx, *ci(b - bx)) if m != "xgb" else ""
                for j, lab in ((0, "28 天死亡"), (1, "AKI")):
                    ok = Y[:, j] >= 0; cs = [cal(P[f"{m}|{n}|{r}"][ok, j], (Y[ok, j] == 1).astype(float)) for r in DRAWS]
                    r_[f"{lab} 校准截距"], r_[f"{lab} 校准斜率"] = float(np.mean([c[0] for c in cs])), float(np.mean([c[1] for c in cs]))
            else:
                for j, lab in ((0, "28 天死亡"), (1, "AKI")):
                    ok = Y[:, j] >= 0; r_[f"{lab} 校准截距"], r_[f"{lab} 校准斜率"] = cal(P[f"{m}|zero"][ok, j], (Y[ok, j] == 1).astype(float))
            rows.append(r_); fig.setdefault(sc, {}).setdefault(m, []).append((n, v, *ci(b)))
    for m in ("xgb", "wm"):
        if f"{m}|full" in P:
            v, b = lvl(m, "full"); rows.append({"场景": title, "模型": f"{MODELS[m]}（目标库全量训练，上限参照）", "适配样本量": "全部", "纳入终点数": len(J), "17 个终点平均 AUROC": v, "下限": ci(b)[0], "上限": ci(b)[1]})
            fig[sc].setdefault("full", {})[m] = v
    for n in SIZES:
        (vw, bw), (vw0, bw0), (vx, bx), (vx0, bx0), (vn, bn), (vn0, bn0) = lvl("wm", n), lvl("wm", 0), lvl("xgb", n), lvl("xgb", 0), lvl("wm_nodyn", n), lvl("wm_nodyn", 0)
        d5 = (bw - bw0) - (bx - bx0); d6 = (bw - bw0) - (bn - bn0)
        tests.append({"编号": "H5", "场景": title, "适配样本量": n, "比较": "世界模型适配收益 减 XGBoost 适配收益", "差": fmt((vw - vw0) - (vx - vx0), *ci(d5)), "p 值": pboot(d5), "_v": (vw - vw0) - (vx - vx0)})
        tests.append({"编号": "H6", "场景": title, "适配样本量": n, "比较": "世界模型适配收益 减 不学推演的世界模型适配收益", "差": fmt((vw - vw0) - (vn - vn0), *ci(d6)), "p 值": pboot(d6), "_v": (vw - vw0) - (vn - vn0)})
    print(f"{title}：完成", flush=True)

if rows:
    pd.DataFrame(rows).round(4).to_csv(TAB / "小样本迁移_各模型.csv", index=False, encoding="utf-8-sig")
    T = pd.DataFrame(tests); h5 = (T["编号"] == "H5").to_numpy(); T["Holm 校正后 p（H5，6 个检验）"] = ""
    if h5.sum() == 6:
        adj = holm(T.loc[h5, "p 值"]); T.loc[h5, "Holm 校正后 p（H5，6 个检验）"] = [f"{v:.4f}" for v in adj]
        nsig = int(((adj < 0.05) & (T.loc[h5, "_v"].to_numpy() > 0)).sum())
        verdict = "支持" if nsig >= 4 else ("部分支持" if nsig >= 1 else "不支持")
        T = pd.concat([T, pd.DataFrame([{"编号": "H5 判定", "比较": f"6 个检验中 {nsig} 个显著为正（Holm 校正后）→ {verdict}"}])])
    T["p 值"] = [f"{v:.4f}" if pd.notna(v) else "" for v in T["p 值"]]
    T.drop(columns="_v").to_csv(TAB / "小样本迁移_检验.csv", index=False, encoding="utf-8-sig"); print(T.drop(columns="_v").to_string(index=False))
    COL = {"wm": ORANGE, "wm_nodyn": "#f2a27f", "tcn": INK2, "xgb": BLUE, "xgbscratch": "#9cc0ec"}
    f_, axes = plt.subplots(1, len(fig), figsize=(6.6 * len(fig), 5.6), facecolor=SURF, squeeze=False)
    xs = {0: 0, 100: 1, 500: 2, 2000: 3}
    for ax, (sc, dd) in zip(axes[0], fig.items()):
        ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID); ax.tick_params(length=0, colors=INK2)
        for s_ in ax.spines.values(): s_.set_visible(False)
        for m, nm in MODELS.items():
            if m == "xgbscratch": continue
            v = np.array([(xs[n], a, lo, hi) for n, a, lo, hi in dd[m]]); dx = {"wm": 0.06, "wm_nodyn": 0.03, "tcn": 0, "xgb": -0.03, "xgbscratch": -0.06}[m]
            ax.plot(v[:, 0] + dx, v[:, 1], color=COL[m], lw=2, marker="o", ms=5, label=nm); ax.vlines(v[:, 0] + dx, v[:, 2], v[:, 3], color=COL[m], lw=1.3)
        for m, ls in (("xgb", (0, (5, 3))), ("wm", (0, (1, 2)))):
            if m in dd.get("full", {}): ax.axhline(dd["full"][m], color=COL[m], lw=1, ls=ls)
        if dd.get("full"):
            ax.text(3.2, max(dd["full"].values()) + 0.001, "目标库全量训练（上限参照）\n" + "\n".join(f"{MODELS[m]} {v:.3f}" for m, v in dd["full"].items()), fontsize=7.5, color=INK2, va="bottom")
        sc_ = [x for x in dd["xgbscratch"]]
        ax.text(0.0, 0.02, "只用适配样本从头训练的 XGBoost：" + "、".join(f"{n} 例 {a:.3f}" for n, a, *_ in sc_), transform=ax.transAxes, fontsize=7.5, color=INK2)
        ax.set_xticks(range(4)); ax.set_xticklabels(["不适配", "100 例", "500 例", "2,000 例"], fontsize=9.5, color=INK); ax.set_xlim(-0.3, 4.4)
        ax.set_title(SCN[sc][0], loc="left", fontsize=11.5, color=INK); ax.set_xlabel("用于适配的目标库病人数（80% 训练、20% 提前停止）", fontsize=9, color=INK2)
    axes[0, 0].set_ylabel("目标库测试集：17 个终点平均 AUROC", fontsize=9, color=INK2); axes[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
    f_.suptitle("小样本迁移：用目标库少量病人适配后的表现", fontsize=13, color=INK, x=0.012, ha="left", fontweight="bold")
    f_.text(0.012, 0.012, "每档 3 次随机抽样取平均；竖线为 95% 区间（目标库测试集配对自助法 2,000 次）。起点为源库种子 0 的模型。", fontsize=8, color=INK2)
    f_.tight_layout(rect=(0, 0.04, 1, 0.94)); f_.savefig(FIGD / "18_小样本迁移.png", dpi=170, facecolor=SURF); plt.close(f_)
    print("已保存")
