from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent; HERE = ROOT / "modeling"; TAB = ROOT / "10_事后分析" / "表格"
SRC = Path.home() / "数据库" / "重症数据库" / "eicu_v2.duckdb"
NB = 2000; rng = np.random.default_rng(20261126)

def auc(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
fmt = lambda v, lo, hi, s="": f"{v:{s}.4f}（{lo:{s}.4f} ~ {hi:{s}.4f}）"
lt10 = lambda n: "<10" if n < 10 else int(n)

T = HERE / "runs_ext" / "x2e" / "test"; db = np.load(T / "test_db.npy"); sid = np.load(T / "test_stay_id.npy")[db == "eicu"]
I = HERE / "runs_tune" / "eicu" / "test"; Y = np.load(I / "ytest.npy").astype(int)
assert len(sid) == len(Y) == 8116 and (np.load(T / "ytest.npy").astype(int)[db == "eicu"] == Y).all(), "测试集病人或结局对不上"
y = Y[:, 0]; EV = y >= 0
P = {"XGBoost": np.load(I / "pred_xgb.npy").astype("float64")[:, 0], "世界模型": np.load(I / "pred_wm.npy").astype("float64")[:, 0]}

con = duckdb.connect(str(SRC), read_only=True)
con.register("ids", pd.DataFrame({"stay_id": sid.astype("int64")}))
in_patient = con.execute("select count(*) from ids join eicu.patient p on p.patientunitstayid = ids.stay_id").fetchone()[0]
assert in_patient == len(sid), f"有 {len(sid) - in_patient} 个测试集 stay_id 在 eicu.patient 里找不到"
vers = [r[0] for r in con.execute("select distinct apacheversion from eicu.apachepatientresult order by 1").fetchall()]; print("apacheversion 取值：", vers)
a = con.execute("""select ids.stay_id, r.predictedhospitalmortality as phm
                   from ids left join eicu.apachepatientresult r on r.patientunitstayid = ids.stay_id and cast(r.apacheversion as varchar) = 'IVa'""").df()
con.close()
assert a.stay_id.is_unique, "IVa 版本每次住院不止一行"
a = a.set_index("stay_id").loc[sid]; raw = a.phm.astype("string")
num = pd.to_numeric(raw, errors="coerce").to_numpy(float)
no_row = raw.isna().to_numpy(); not_comp = (~no_row) & ~(num >= 0); has = num >= 0; ok = has & EV
n_norow, n_notcomp = int((no_row & EV).sum()), int((not_comp & EV).sum())
print(f"测试集里 28 天死亡结局可评估的 {int(EV.sum())} 人：没有 IVa 记录 {n_norow}；预测值为 −1 或空 {n_notcomp}；可以比较 {int(ok.sum())}")

yy = y[ok] == 1; S = {"APACHE IVa": num[ok], **{k: v[ok] for k, v in P.items()}}; n = int(ok.sum())
pt = {k: auc(yy, v) for k, v in S.items()}; bs = {k: np.empty(NB) for k in S}
for b in range(NB):
    ix = rng.integers(0, n, n); yb = yy[ix]
    for k, v in S.items(): bs[k][b] = auc(yb, v[ix])
rows = [{"人群": "有 APACHE IVa 预测值", "人数": n, "28 天内住院死亡": lt10(int(yy.sum())), "模型": k, "AUROC": fmt(pt[k], *ci(bs[k])),
         "减 APACHE IVa": "" if k == "APACHE IVa" else fmt(pt[k] - pt["APACHE IVa"], *ci(bs[k] - bs["APACHE IVa"]), "+")} for k in S]
un = (~has) & EV; yu = y[un] == 1; nu, du = int(un.sum()), int(yu.sum())
for k, v in P.items():
    enough = du >= 10 and (nu - du) >= 10
    rows.append({"人群": "没有 APACHE IVa 预测值", "人数": lt10(nu), "28 天内住院死亡": lt10(du), "模型": k, "AUROC": f"{auc(yu, v[un]):.4f}" if enough else "", "减 APACHE IVa": ""})
rows.append({"人群": "测试集中结局可评估的全体（主分析）", "人数": int(EV.sum()), "28 天内住院死亡": int((y == 1).sum()), "模型": "XGBoost / 世界模型", "AUROC": f"{auc(y[EV] == 1, P['XGBoost'][EV]):.4f} / {auc(y[EV] == 1, P['世界模型'][EV]):.4f}", "减 APACHE IVa": ""})
D = pd.DataFrame(rows); D.insert(0, "可评估者中没有 IVa 记录", lt10(n_norow)); D.insert(1, "可评估者中预测值为 −1 或空", lt10(n_notcomp))
D.to_csv(TAB / "投稿前补充_D_APACHE对照.csv", index=False, encoding="utf-8-sig"); pd.set_option("display.width", 220)
print(D.to_string(index=False)); print("完成。")
