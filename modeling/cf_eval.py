import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; CF = HERE / "runs_cf"; CF.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--db", choices=["mimic", "eicu"]); ap.add_argument("--dose", action="store_true"); ap.add_argument("--summary", action="store_true")
a0 = ap.parse_args()

CHECKS = [
    ("norepi_on", "map", +1, (5, 20), ("map", "<", 70), "去甲肾上腺素 → 平均动脉压"),
    ("antihtn_on", "map", -1, (-20, -5), ("sbp", ">", 160), "抗高血压药 → 平均动脉压"),
    ("insulin_on", "glucose", -1, (-80, -20), ("glucose", ">", 180), "胰岛素 → 血糖"),
    ("insulin_on", "k", -1, (-0.5, -0.1), ("glucose", ">", 180), "胰岛素 → 血钾"),
    ("k_repl_on", "k", +1, (0.1, 0.6), ("k", "<", 3.5), "补钾 → 血钾"),
    ("diuretic_on", "k", -1, (-0.5, -0.1), None, "利尿剂 → 血钾"),
    ("blood_on", "hgb", +1, (0.5, 2.0), ("hgb", "<", 8), "输血 → 血红蛋白"),
    ("bicarb_on", "hco3", +1, (1, 6), ("hco3", "<", 18), "碳酸氢钠 → 碳酸氢根"),
    ("mg_repl_on", "mg", +1, (0.1, 0.6), ("mg", "<", 1.8), "补镁 → 血镁"),
    ("rrt_on", "k", -1, (-1.5, -0.3), ("rrt_ind", None, None), "肾替代治疗 → 血钾"),
    ("rrt_on", "bun", -1, (-np.inf, 0), ("rrt_ind", None, None), "肾替代治疗 → 尿素氮"),
    ("rrt_on", "creat", -1, (-np.inf, 0), ("rrt_ind", None, None), "肾替代治疗 → 肌酐"),
    ("sedative_on", "rass", -1, (-3, -0.5), None, "镇静药 → RASS"),
    ("k_repl_on", "hgb", 0, None, None, "阴性对照：补钾 → 血红蛋白"),
    ("mg_repl_on", "glucose", 0, None, None, "阴性对照：补镁 → 血糖"),
    ("abx_start", "k", 0, None, None, "阴性对照：抗生素开始 → 血钾"),
]
ITEMS = ["去甲肾上腺素 → 平均动脉压", "抗高血压药 → 平均动脉压", "胰岛素 → 血糖", "胰岛素 → 血钾", "补钾 → 血钾", "利尿剂 → 血钾", "输血 → 血红蛋白",
         "碳酸氢钠 → 碳酸氢根", "补镁 → 血镁", "肾替代治疗（血钾、尿素氮、肌酐）", "镇静药 → RASS"]
TREATS = sorted({c[0] for c in CHECKS}); KS = (1, 6, 12, 24); NE_DOSE = 0.08


def compute(scenario_args, model_sets, tag, popfilter=None):
    src = open(HERE / "tune_events.py", encoding="utf-8").read()
    pre = src[:src.index("# ---------------------------------------------------------------- 随机搜索 / 最终重训")]
    assert pre.count('np.save(OUT / "yval.npy", yv)') == 1; pre = pre.replace('np.save(OUT / "yval.npy", yv)', 'pass')
    sys.argv = ["tune_events.py", *scenario_args, "--family", "wm"] + ([] if "--scenario" in scenario_args else ["--posthoc"])
    g = {"__name__": "tune_events_prefix", "__file__": str(HERE / "tune_events.py")}
    exec(compile(pre, str(HERE / "tune_events.py"), "exec"), g)
    torch, D, d, keep, starts, ends, hour, Dense, dev, DO, OUT = (g[k] for k in ("torch", "D", "d", "keep", "starts", "ends", "hour", "Dense", "dev", "DO", "OUT"))
    st = d["stats"]; T_ = list(D.TARGETS); IV = list(D.IN_VARS)
    te = keep[(d["split"][keep] == "test") & (hour[ends[keep] - 1] >= 47)]
    if popfilter is not None: te = te[popfilter(g, te)]
    h0 = hour[starts[te]].astype("int64"); t0 = 23 - h0; L = 48 - h0; Tm = int(L.max()); n = len(te)
    X = np.zeros((n, Tm, d["X"].shape[1]), "float32")
    for i, (s, l) in enumerate(zip(starts[te], L)): X[i, :l] = d["X"][s:s + l]
    S = d["STATIC"][te]; P0 = d["P"][starts[te] + t0]
    def last_val(v):
        j = IV.index(v); has = X[np.arange(n), t0, 4 * j + 3] > 0; z = X[np.arange(n), t0, 4 * j]; m_, s_ = st[v]; x = z * s_ + m_
        return np.where(has, np.expm1(x) if v in D.LOG_VARS else x, np.nan)
    base = {v: last_val(v) for v in ("map", "sbp", "glucose", "k", "hgb", "hco3", "mg", "creat")}
    cols = {}
    for a in TREATS:
        k = D.ACT_FLAGS.index(a); cols[a] = DO + 12 + 3 * k
    ne_z = DO + D.ACT_OLD + 2 * D.RATES.index("norepi_rate"); m_, s_ = st["norepi_rate"]
    ne_on, ne_off = float(np.clip((np.log1p(NE_DOSE) - m_) / s_, -10, 10)), float(np.clip((np.log1p(0.0) - m_) / s_, -10, 10))
    win = (np.arange(Tm)[None] >= t0[:, None]) & (np.arange(Tm)[None] < (t0 + 24)[:, None])

    def cf_X(Xs, ws, a, on):
        Xc = Xs.copy(); c = cols[a]; w = ws[..., None]; win = ws
        oh = np.array([0, 1, 0] if on else [1, 0, 0], "float32")
        Xc[:, :, c:c + 3] = np.where(w, oh, Xc[:, :, c:c + 3])
        if a == "norepi_on":
            Xc[:, :, ne_z] = np.where(win, ne_on if on else ne_off, Xc[:, :, ne_z]); Xc[:, :, ne_z + 1] = np.where(win, 1.0, Xc[:, :, ne_z + 1])
        return Xc

    tix = {v: T_.index(v) for v in {c[1] for c in CHECKS}}
    def phys(v, z):
        m_, s_ = st[v]; x = z * s_ + m_; return np.expm1(x) if v in D.LOG_VARS else x

    res = {}
    for name, files in model_sets:
        effs = {}
        for fpath in files:
            ck = torch.load(fpath, map_location=dev, weights_only=False); mm = Dense(ck["cfg"]).to(dev); mm.load_state_dict(ck["state_dict"]); mm.eval(); wm = mm.wm
            out = {}
            with torch.no_grad():
                for i in range(0, n, 512):
                    sl = slice(i, i + 512); Xb = torch.from_numpy(X[sl]).to(dev); Sb = torch.from_numpy(S[sl]).to(dev); B = Xb.shape[0]
                    f = wm.filter(Xb, Sb, DO, sample=False); ar = torch.arange(B, device=dev); tb = torch.from_numpy(t0[sl]).to(dev)
                    h_s, z_s = f["h"][ar, tb], f["z"][ar, tb]; Pb = torch.from_numpy(P0[sl]).to(dev)
                    Se = Sb[:, None].expand(B, Tm, -1)
                    for a in TREATS:
                        for on in (True, False):
                            Xc = torch.from_numpy(cf_X(X[sl], win[sl], a, on)).to(dev); A = wm.act(torch.cat([Xc[..., DO:], Se], -1))
                            h, z = h_s, z_s; rec = {}
                            for k in range(1, 25):
                                h = wm.cell(torch.cat([z, A[ar, tb + k - 1]], -1), h); pm, _ = wm._stats(wm.prior(h)); z = pm
                                if k in KS: rec[k] = wm.decode(h, z, Pb)["mean"].cpu().numpy()
                            for k in KS: out.setdefault((a, on, k), []).append(rec[k])
            for key in out: out[key] = np.concatenate(out[key])
            for (a, v, *_r) in CHECKS:
                for k in KS:
                    zon, zoff = out[(a, True, k)][:, tix[v]], out[(a, False, k)][:, tix[v]]
                    effs.setdefault((a, v, k), []).append((phys(v, zon) - phys(v, zoff), zon - zoff))
            del mm
        res[name] = {key: (np.mean([e[0] for e in lst], 0), np.mean([e[1] for e in lst], 0), np.array([e[0].mean() for e in lst])) for key, lst in effs.items()}
        print(f"   {tag} {name}：{len(files)} 个模型完成", flush=True)
    sav = {"n": n, "sd": {v: float(st[v][1]) for v in tix}}
    flat = {}
    for name, r in res.items():
        for (a, v, k), (ep, ez, seeds) in r.items():
            flat[f"{name}|{a}|{v}|{k}|phys"] = ep.astype("float32"); flat[f"{name}|{a}|{v}|{k}|z"] = ez.astype("float32"); flat[f"{name}|{a}|{v}|{k}|seeds"] = seeds
    for v, b in base.items(): flat[f"base|{v}"] = b.astype("float32")
    np.savez(CF / f"effects_{tag}.npz", **flat); json.dump(sav, open(CF / f"meta_{tag}.json", "w"))
    print(f"{tag}：{n:,} 例，已保存", flush=True)


if a0.db:
    t0_ = time.time(); FIN = HERE / "runs_tune" / a0.db / "final"; meta = json.load(open(FIN / "wm.json"))
    compute(["--db", a0.db], [("wm", [FIN / f"wm_s{s}.pt" for s in meta["seeds"]])], a0.db)
    print(f"用时 {(time.time()-t0_)/60:.1f} 分钟")
elif a0.dose:
    E_, Dd = HERE / "runs_ext" / "x2e" / "final", HERE / "runs_ext_dose" / "x2e" / "final"
    sets = [("w0.1", [E_ / f"wm_s{s}.pt" for s in (0, 1, 2)])] + [(f"w{w}", [Dd / f"wm_w{w}_s{s}.pt" for s in (0, 1, 2)]) for w in ("0.3", "1", "3")]
    assert all(p.exists() for _, fs in sets for p in fs), "剂量反应模型还没训练完"
    compute(["--scenario", "x2e"], sets, "x2e_dose", popfilter=lambda g, te: g["TEST_DB"][te] == "mimic")
elif a0.summary:
    import pandas as pd
    from post_common import TAB, FIGD, DBN, ci, sup, plt, SURF, INK, INK2, GRID, BLUE, ORANGE, AQUA, style
    rng = np.random.default_rng(20261118); NB = 1000
    UNIT = {"map": "mmHg", "glucose": "mg/dL", "k": "mmol/L", "hgb": "g/dL", "hco3": "mmol/L", "mg": "mg/dL", "bun": "mg/dL", "creat": "mg/dL", "rass": "分"}
    POSREF = {"hgb": ("blood_on", "hgb"), "glucose": ("insulin_on", "glucose"), "k": ("k_repl_on", "k")}

    def indic(base, ind):
        if ind is None: return None
        if ind[0] == "rrt_ind": return (base["k"] >= 5.5) | (base["creat"] >= 3)
        v, op, thr = ind; b = base[v]; return (b < thr) if op == "<" else (b > thr)

    def bmean(x):
        n = len(x); s = rng.integers(0, n, (NB, n)); return ci(x[s].mean(1))

    rows, keyres = [], {}
    for db in ("mimic", "eicu"):
        Z = np.load(CF / f"effects_{db}.npz"); meta = json.load(open(CF / f"meta_{db}.json")); base = {k.split("|")[1]: Z[k] for k in Z.files if k.startswith("base|")}
        for (a, v, sgn, rngx, ind, lab) in CHECKS:
            r = {"库": DBN[db], "检查项": lab, "预期方向": {1: "升高", -1: "降低", 0: "无"}[sgn], "合理范围（24 小时）": "" if rngx is None else f"{rngx[0]:g} ~ {rngx[1]:g}".replace("-inf", "任意负值"),
                 "单位": UNIT[v], "人数": meta["n"]}
            for k in KS:
                e = Z[f"wm|{a}|{v}|{k}|phys"]; lo, hi = bmean(e); r[f"第 {k} 小时 平均效应"] = float(e.mean()); r[f"第 {k} 小时 95% 区间"] = f"{lo:+.3f} ~ {hi:+.3f}"
            for k in (6, 24):
                s = Z[f"wm|{a}|{v}|{k}|seeds"]; r[f"第 {k} 小时 5 个种子的平均效应"] = " / ".join(f"{x:+.3f}" for x in s)
                keyres[(db, lab, k, "seeds")] = s
            ez = Z[f"wm|{a}|{v}|24|z"]; r["第 24 小时 平均效应（标准差单位）"] = float(ez.mean()); keyres[(db, lab, "z")] = (float(ez.mean()), *bmean(ez)); keyres[(db, lab, "phys24")] = float(Z[f"wm|{a}|{v}|24|phys"].mean())
            mk = indic(base, ind)
            if mk is not None:
                ok = mk & np.isfinite(Z[f"wm|{a}|{v}|24|phys"]); r["适应证亚组 人数"] = sup(int(ok.sum()))
                r["适应证亚组 第 24 小时平均效应"] = float(Z[f"wm|{a}|{v}|24|phys"][ok].mean()) if ok.sum() >= 10 else None
            rows.append(r)
    out = pd.DataFrame(rows)
    for db in ("mimic", "eicu"):
        out[out["库"] == DBN[db]].round(4).to_csv(TAB / f"反事实推演_{db}.csv", index=False, encoding="utf-8-sig")
    jrows = []; ndir = 0
    def dir_ok(lab, sgn): return all(np.all(np.sign(keyres[(db, lab, k, "seeds")]) == sgn) for db in ("mimic", "eicu") for k in (6, 24))
    def in_rng(lab, rngx): return [rngx[0] <= keyres[(db, lab, "phys24")] <= rngx[1] for db in ("mimic", "eicu")]
    for item in ITEMS:
        if item.startswith("肾替代"):
            subs = [c for c in CHECKS if c[0] == "rrt_on"]; d_ok = all(dir_ok(c[5], c[2]) for c in subs); r_ok = [all(x) for x in zip(*[in_rng(c[5], c[3]) for c in subs])]
        else:
            c = next(c for c in CHECKS if c[5] == item); d_ok = dir_ok(item, c[2]); r_ok = in_rng(item, c[3])
        ndir += d_ok
        jrows.append({"检查项": item, "方向正确（两库 × 5 个种子 × 第 6、24 小时全部同号）": "是" if d_ok else "否",
                      "大小合理：MIMIC": "是" if r_ok[0] else "否", "大小合理：eICU": "是" if r_ok[1] else "否",
                      "第 24 小时平均效应：MIMIC": round(keyres[("mimic", item if not item.startswith("肾替代") else "肾替代治疗 → 血钾", "phys24")], 3),
                      "第 24 小时平均效应：eICU": round(keyres[("eicu", item if not item.startswith("肾替代") else "肾替代治疗 → 血钾", "phys24")], 3)})
    npass = 0
    for c in [c for c in CHECKS if c[2] == 0]:
        lab, v = c[5], c[1]; pa, pv = POSREF[v]; plab = next(x[5] for x in CHECKS if x[0] == pa and x[1] == pv)
        oks = [abs(keyres[(db, lab, "z")][0]) < 0.05 and abs(keyres[(db, lab, "z")][0]) < abs(keyres[(db, plab, "z")][0]) / 4 for db in ("mimic", "eicu")]
        npass += all(oks)
        jrows.append({"检查项": lab, "阴性对照通过（|效应| < 0.05 个标准差且 < 同变量阳性检查的 1/4）": "是" if all(oks) else "否",
                      "MIMIC（标准差单位）": round(keyres[("mimic", lab, "z")][0], 4), "eICU（标准差单位）": round(keyres[("eicu", lab, "z")][0], 4),
                      "参照的阳性检查": plab})
    nneg = len([c for c in CHECKS if c[2] == 0])
    verdict = "推演对治疗的反应基本符合已知生理" if (ndir >= 9 and npass == nneg) else ("部分符合" if ndir >= 6 else "不符合")
    jrows.append({"检查项": "总判定", "方向正确（两库 × 5 个种子 × 第 6、24 小时全部同号）": f"{ndir} / {len(ITEMS)} 项方向正确；阴性对照 {npass} / {nneg} 项通过 → {verdict}"})
    pd.DataFrame(jrows).to_csv(TAB / "反事实推演_判定.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(jrows).to_string(index=False))
    f_, ax = plt.subplots(figsize=(11, 0.46 * len(CHECKS) + 2.2), facecolor=SURF); style(ax); ax.grid(axis="y", visible=False)
    y = np.arange(len(CHECKS))[::-1]
    for i, (a, v, sgn, rngx, ind, lab) in enumerate(CHECKS):
        for db, c, dy in (("mimic", BLUE, 0.15), ("eicu", ORANGE, -0.15)):
            m_, lo, hi = keyres[(db, lab, "z")]; s_ = sgn if sgn != 0 else 1
            lo2, hi2 = sorted((lo * s_, hi * s_)); ax.hlines(y[i] + dy, lo2, hi2, color=c, lw=2); ax.plot(m_ * s_, y[i] + dy, "o", color=c, ms=6, label=DBN[db] if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3))); ax.set_yticks(y); ax.set_yticklabels([c[5] for c in CHECKS], fontsize=9.5, color=INK)
    ax.set_xlabel("第 24 小时推演效应（\"在用\" 减 \"没用\"，以该变量标准差为单位）。阳性检查已乘以预期方向：右侧 = 方向正确；阴性对照为原值，应接近 0", fontsize=8.5, color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    f_.suptitle("反事实推演：把一种治疗打开或关闭 24 小时，世界模型推演出的生理变化", fontsize=12.5, color=INK, x=0.012, ha="left", fontweight="bold")
    f_.text(0.012, 0.012, "主分析锁定的世界模型（推演权重 0.1，5 个种子平均），两库测试集中满 48 小时仍在 ICU 的病人；横线为 95% 区间（病人层面自助法）。判定见 反事实推演_判定.csv。",
            fontsize=8, color=INK2)
    f_.tight_layout(rect=(0, 0.03, 1, 0.95)); f_.savefig(FIGD / "17_反事实推演.png", dpi=170, facecolor=SURF); plt.close(f_)
    dp = CF / "effects_x2e_dose.npz"
    if dp.exists():
        Z = np.load(dp); drows = []
        for (a, v, sgn, rngx, ind, lab) in CHECKS:
            r = {"检查项": lab, "预期方向": {1: "升高", -1: "降低", 0: "无"}[sgn]}
            for w in ("w0.1", "w0.3", "w1", "w3"):
                r[f"推演权重 {w[1:]}：第 24 小时平均效应"] = float(Z[f"{w}|{a}|{v}|24|phys"].mean()); r[f"推演权重 {w[1:]}：3 个种子"] = " / ".join(f"{x:+.3f}" for x in Z[f"{w}|{a}|{v}|24|seeds"])
                r[f"推演权重 {w[1:]}：方向正确"] = ("是" if np.all(np.sign(Z[f"{w}|{a}|{v}|24|seeds"]) == sgn) else "否") if sgn != 0 else ""
            drows.append(r)
        pd.DataFrame(drows).round(4).to_csv(TAB / "反事实推演_推演权重.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(drows)[[c for c in drows[0] if "方向" in c or c == "检查项"]].to_string(index=False))
    print("已保存")
