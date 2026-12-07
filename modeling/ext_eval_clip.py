from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_g = {"__file__": str(HERE / "ext_eval.py")}
exec(open(HERE / "ext_eval.py", encoding="utf-8").read().split("have = {f.name")[0], _g)
mean_auc_boot, ci, fmt, SC, EXT, TAB = _g["mean_auc_boot"], _g["ci"], _g["fmt"], _g["SC"], _g["EXT"], _g["TAB"]
CLIP = HERE / "runs_ext_clip"
rows = []
for sc, (title, src, tgt) in SC.items():
    T, C = EXT / sc / "test", CLIP / sc / "test"
    if not all((C / f"pred_{f}.npy").exists() for f in ("lr", "mlp")):
        print(f"{title}：截断版还没跑完，跳过"); continue
    Y = np.load(T / "ytest.npy").astype(int); db = np.load(T / "test_db.npy")
    assert (np.load(C / "ytest.npy").astype(int) == Y).all() and (np.load(C / "test_stay_id.npy") == np.load(T / "test_stay_id.npy")).all(), "测试人群对不上"
    P = {"XGBoost": np.load(T / "pred_xgb.npy")}
    for f, nm in (("lr", "逻辑回归"), ("mlp", "多层感知机")):
        P[nm + "（主分析）"] = np.load(T / f"pred_{f}.npy"); P[nm + "（截断 ±5）"] = np.load(C / f"pred_{f}.npy")
    P = {k: v.astype("float64") for k, v in P.items()}
    sets = {"外部": db == tgt, "内部对照（源库测试集）": db == src} if sc in ("x2e", "e2x") else {"外部": np.ones(len(Y), bool)}
    for setname, m in sets.items():
        pt, bs, J = mean_auc_boot(Y[m], {k: v[m] for k, v in P.items()})
        for k in P:
            rows.append({"场景": title, "评估人群": setname, "人数": int(m.sum()), "模型": k, "平均 AUROC": round(pt[k], 4),
                         "95% 区间": f"{ci(bs[k])[0]:.4f} ~ {ci(bs[k])[1]:.4f}",
                         "减 XGBoost": "" if k == "XGBoost" else fmt(pt[k] - pt["XGBoost"], *ci(bs[k] - bs["XGBoost"]))})
    print(f"{title}：完成", flush=True)
if rows:
    pd.DataFrame(rows).to_csv(TAB / "外部验证_敏感性_截断.csv", index=False, encoding="utf-8-sig"); print("已保存")
