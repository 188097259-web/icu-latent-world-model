import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; FC = HERE / "runs_fc"; FC.mkdir(exist_ok=True)
TAB = HERE.parent / "10_事后分析" / "表格"
ap = argparse.ArgumentParser(); ap.add_argument("--db", choices=["mimic", "eicu"]); ap.add_argument("--dose", action="store_true"); ap.add_argument("--summary", action="store_true")
a0 = ap.parse_args()
KS = (1, 6, 12, 24); NB = 1000; SEED = 20261120
GROUPS = {"生命体征": ["hr", "sbp", "dbp", "map", "rr", "spo2", "temp"], "意识与镇静评分": ["gcs_eye", "gcs_verbal", "gcs_motor", "gcs", "rass"]}


def load(scenario_args):
    src = open(HERE / "tune_events.py", encoding="utf-8").read()
    pre = src[:src.index("# ---------------------------------------------------------------- 随机搜索 / 最终重训")]
    assert pre.count('np.save(OUT / "yval.npy", yv)') == 1; pre = pre.replace('np.save(OUT / "yval.npy", yv)', 'pass')
    sys.argv = ["tune_events.py", *scenario_args, "--family", "wm"] + ([] if "--scenario" in scenario_args else ["--posthoc"])
    g = {"__name__": "tune_events_prefix", "__file__": str(HERE / "tune_events.py")}
    exec(compile(pre, str(HERE / "tune_events.py"), "exec"), g)
    return g


def evaluate(g, te, model_sets, tag):
    torch, D, d, starts, ends, hour, Dense, dev, DO = (g[k] for k in ("torch", "D", "d", "starts", "ends", "hour", "Dense", "dev", "DO"))
    T_ = list(D.TARGETS); K = len(T_); n = len(te)
    h0 = hour[starts[te]].astype("int64"); t0 = 23 - h0; ln = (ends[te] - starts[te]).astype("int64"); need = t0 + 1 + max(KS)
    Tm = int(need.max())
    X = np.zeros((n, Tm, d["X"].shape[1]), "float32"); SV = np.zeros((n, Tm, K), "float32"); SM = np.zeros((n, Tm, K), "float32")
    for i, (s, l, nd) in enumerate(zip(starts[te], ln, need)):
        m = int(min(l, nd)); X[i, :m] = d["X"][s:s + m]; SV[i, :m] = d["SV"][s:s + m]; SM[i, :m] = d["SM"][s:s + m]
    S = d["STATIC"][te]; P0 = d["P"][starts[te] + t0]; ar_ = np.arange(n)
    Y = np.stack([SV[ar_, t0 + k] for k in KS], 1); M = np.stack([SM[ar_, t0 + k] for k in KS], 1)
    npat = [(M[:, j].sum(1) > 0).sum() for j in range(len(KS))]
    se_cf = (P0[:, None] - Y) ** 2 * M; se_mu = Y ** 2 * M
    rng = np.random.default_rng(SEED); boot = rng.integers(0, n, (NB, n))
    def nmse(se, m):
        num, den = se.sum(0), m.sum(0); ok = den > 0
        return np.array([(num[j][ok[j]] / den[j][ok[j]]).mean() for j in range(len(KS))]), num, den
    def boot_skill(se_a, se_b, m):
        out = np.empty((NB, len(KS)))
        for b in range(NB):
            w = np.bincount(boot[b], minlength=n).astype("float64")[:, None, None]
            den = (m * w).sum(0); ok = den > 0; na, nb_ = (se_a * w).sum(0), (se_b * w).sum(0)
            for j in range(len(KS)):
                out[b, j] = 1 - (na[j][ok[j]] / den[j][ok[j]]).mean() / (nb_[j][ok[j]] / den[j][ok[j]]).mean()
        return np.percentile(out, [2.5, 97.5], 0)
    res = {"tag": tag, "n": int(n), "horizons": list(KS), "targets": T_, "n_patients_by_h": [int(x) for x in npat], "cells_by_h": [int(M[:, j].sum()) for j in range(len(KS))],
           "nmse_cf": nmse(se_cf, M)[0].tolist(), "nmse_mean": nmse(se_mu, M)[0].tolist(), "models": {}}
    den = M.sum(0)
    for name, files in model_sets:
        preds, cover = [], []
        for fpath in files:
            ck = torch.load(fpath, map_location=dev, weights_only=False); mm = Dense(ck["cfg"]).to(dev); mm.load_state_dict(ck["state_dict"]); mm.eval(); wm = mm.wm
            mu, sd = [], []
            with torch.no_grad():
                for i in range(0, n, 512):
                    sl = slice(i, i + 512); Xb = torch.from_numpy(X[sl]).to(dev); Sb = torch.from_numpy(S[sl]).to(dev); B = Xb.shape[0]
                    f = wm.filter(Xb, Sb, DO, sample=False); ar = torch.arange(B, device=dev); tb = torch.from_numpy(t0[sl]).to(dev)
                    h, z = f["h"][ar, tb], f["z"][ar, tb]; Pb = torch.from_numpy(P0[sl]).to(dev); rec_m, rec_s = [], []
                    for k in range(1, max(KS) + 1):
                        h = wm.cell(torch.cat([z, f["A"][ar, tb + k - 1]], -1), h); pm, _ = wm._stats(wm.prior(h)); z = pm
                        if k in KS:
                            o = wm.decode(h, z, Pb); rec_m.append(o["mean"].cpu().numpy()); rec_s.append(o["logstd"].exp().cpu().numpy())
                    mu.append(np.stack(rec_m, 1)); sd.append(np.stack(rec_s, 1))
            mu, sd = np.concatenate(mu), np.concatenate(sd); preds.append(mu)
            cover.append([float((((np.abs(Y[:, j] - mu[:, j]) <= 1.645 * sd[:, j]) * M[:, j]).sum() / max(M[:, j].sum(), 1))) for j in range(len(KS))])
            del mm
        ens = np.mean(preds, 0); se = (ens - Y) ** 2 * M; nm, num, _ = nmse(se, M)
        single = np.array([nmse((p - Y) ** 2 * M, M)[0] for p in preds])
        lo, hi = boot_skill(se, se_cf, M); cf = np.array(res["nmse_cf"])
        per_var = {T_[v]: {"n": [int(den[j, v]) for j in range(len(KS))], "mse": [float(num[j, v] / den[j, v]) if den[j, v] > 0 else None for j in range(len(KS))],
                           "mse_cf": [float(se_cf.sum(0)[j, v] / den[j, v]) if den[j, v] > 0 else None for j in range(len(KS))]} for v in range(K)}
        res["models"][name] = {"n_models": len(files), "nmse": nm.tolist(), "skill": (1 - nm / cf).tolist(), "skill_lo": lo.tolist(), "skill_hi": hi.tolist(),
                               "nmse_single_min": single.min(0).tolist(), "nmse_single_max": single.max(0).tolist(), "coverage90": np.mean(cover, 0).tolist(), "per_var": per_var}
        print(f"   {tag} {name}（{len(files)} 个模型）：标准化 MSE {np.round(nm, 3).tolist()}；沿用最近值 {np.round(cf, 3).tolist()}；改善 {np.round(1 - nm / cf, 3).tolist()}", flush=True)
    json.dump(res, open(FC / f"forecast_{tag}.json", "w"), ensure_ascii=False)
    print(f"{tag}：{n:,} 例，各时长有测量值的病人 {[int(x) for x in npat]}，已保存", flush=True)


if a0.db:
    g = load(["--db", a0.db]); FIN = HERE / "runs_tune" / a0.db / "final"; meta = json.load(open(FIN / "wm.json"))
    keep, d = g["keep"], g["d"]; te = keep[d["split"][keep] == "test"]
    evaluate(g, te, [("wm", [FIN / f"wm_s{s}.pt" for s in meta["seeds"]])], a0.db)
elif a0.dose:
    g = load(["--scenario", "x2e"]); E_, Dd = HERE / "runs_ext" / "x2e" / "final", HERE / "runs_ext_dose" / "x2e" / "final"
    sets = [("w0.1", [E_ / f"wm_s{s}.pt" for s in (0, 1, 2)])] + [(f"w{w}", [Dd / f"wm_w{w}_s{s}.pt" for s in (0, 1, 2)]) for w in ("0.3", "1", "3")]
    keep, d = g["keep"], g["d"]; is_te = d["split"][keep] == "test"
    for dbn in ("mimic", "eicu"):
        evaluate(g, keep[is_te & (g["TEST_DB"][keep] == dbn)], sets, f"x2e_{dbn}")
elif a0.summary:
    import pandas as pd
    DBN = {"mimic": "MIMIC-IV", "eicu": "eICU-CRD"}; f3 = lambda x: f"{x:.3f}"
    rows, vrows, verdict = [], [], []
    for db in ("mimic", "eicu"):
        r = json.load(open(FC / f"forecast_{db}.json")); m = r["models"]["wm"]
        for j, k in enumerate(r["horizons"]):
            rows.append({"库": DBN[db], "推演时长（小时）": k, "训练时是否监督过": "是" if k in (1, 6, 24) else "否", "测试集人数": r["n"], "该时长有测量值的病人": r["n_patients_by_h"][j], "测量值格子数": r["cells_by_h"][j],
                         "世界模型 标准化 MSE（5 个种子合并）": f3(m["nmse"][j]), "单个种子的范围": f"{m['nmse_single_min'][j]:.3f} ~ {m['nmse_single_max'][j]:.3f}",
                         "沿用最近值 标准化 MSE": f3(r["nmse_cf"][j]), "训练集均值 标准化 MSE": f3(r["nmse_mean"][j]),
                         "相对沿用最近值的改善": f"{m['skill'][j]:+.3f}（{m['skill_lo'][j]:+.3f} ~ {m['skill_hi'][j]:+.3f}）", "优于沿用最近值（区间下限 > 0）": "是" if m["skill_lo"][j] > 0 else "否",
                         "90% 预测区间实际覆盖率": f3(m["coverage90"][j])})
            if k in (6, 24): verdict.append(m["skill_lo"][j] > 0)
        for v, pv in m["per_var"].items():
            grp = next((gname for gname, vs in GROUPS.items() if v in vs), "化验")
            for j, k in enumerate(r["horizons"]):
                nn = pv["n"][j]; ok = nn >= 10
                vrows.append({"库": DBN[db], "指标": v, "类别": grp, "推演时长（小时）": k, "测量值格子数": nn if ok else "<10", "世界模型 MSE": f3(pv["mse"][j]) if ok else "", "沿用最近值 MSE": f3(pv["mse_cf"][j]) if ok else "",
                              "改善": f"{1 - pv['mse'][j] / pv['mse_cf'][j]:+.3f}" if ok and pv["mse_cf"][j] > 0 else ""})
    t = pd.DataFrame(rows); nok = sum(verdict)
    t.loc[len(t)] = {"库": "判读", "世界模型 标准化 MSE（5 个种子合并）": f"两库 × 6、24 小时共 4 处，{nok} 处优于沿用最近值 → " + ("锁定模型学到了可用的推演" if nok == 4 else "部分" if nok else "没有")}
    t.to_csv(TAB / "推演误差_各时长.csv", index=False, encoding="utf-8-sig"); pd.DataFrame(vrows).to_csv(TAB / "推演误差_各指标.csv", index=False, encoding="utf-8-sig")
    print(t.fillna("").to_string(index=False))
    v = pd.DataFrame(vrows); v24 = v[(v["推演时长（小时）"] == 24) & (v["改善"] != "")]
    for db in DBN.values():
        x = v24[v24["库"] == db]; print(f"{db}：24 小时时 {len(x)} 个指标中改善为正的 {(x['改善'].astype(float) > 0).sum()} 个；按类别平均改善 " + "，".join(f"{gname} {x[x['类别'] == gname]['改善'].astype(float).mean():+.3f}" for gname in ("生命体征", "意识与镇静评分", "化验")))
    drows = []
    for dbn in ("mimic", "eicu"):
        p = FC / f"forecast_x2e_{dbn}.json"
        if not p.exists(): continue
        r = json.load(open(p))
        for name, m in r["models"].items():
            for j, k in enumerate(r["horizons"]):
                drows.append({"评估人群": ("MIMIC 测试集（源库）" if dbn == "mimic" else "eICU 测试集（外部）"), "人数": r["n"], "推演权重": name[1:], "推演时长（小时）": k, "世界模型 标准化 MSE（3 个种子合并）": f3(m["nmse"][j]),
                              "沿用最近值 标准化 MSE": f3(r["nmse_cf"][j]), "相对沿用最近值的改善": f"{m['skill'][j]:+.3f}（{m['skill_lo'][j]:+.3f} ~ {m['skill_hi'][j]:+.3f}）"})
    if drows:
        pd.DataFrame(drows).to_csv(TAB / "推演误差_推演权重.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(drows).to_string(index=False))
    print("已保存")
