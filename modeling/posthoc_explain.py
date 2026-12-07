import json as _json

PH = OUT / ("posthoc" if not args.limit else "posthoc_dry"); PH.mkdir(exist_ok=True)
te_i, va_i = np.flatnonzero(k_te), np.flatnonzero(k_va); yt = Y[k_te]
MAIN = [EVENTS.index("death_28d"), EVENTS.index("aki_creat")]
NREP = 3
rs = np.random.default_rng(2026)

VG = {v: "生命体征" for v in D.B.VITALS} | {v: "意识与镇静评分" for v in D.B.NEURO} | {"urine_rate": "尿量"}
VG |= {v: "化验：肾功能与电解质" for v in ["creat", "bun", "na", "k", "cl", "hco3", "mg", "phos", "ica", "glucose"]}
VG |= {v: "化验：血气与乳酸" for v in ["lactate", "ph", "pao2", "paco2", "be"]}
VG |= {v: "化验：血液与凝血" for v in ["hgb", "wbc", "plt", "inr"]}
VG |= {v: "化验：肝功能" for v in ["bili", "alb", "ast", "alt"]}
AG = {a: "血管活性药" for a in ["norepi_on", "epi_on", "phenyl_on", "dopa_on", "vasopressin_on", "dobutamine_on", "milrinone_on", "antihtn_on"]}
AG |= {a: "镇静、镇痛与肌松" for a in ["sedative_on", "opioid_on", "nmb_on"]} | {"vent_on": "呼吸支持"}
AG |= {a: "肾替代、利尿与补液" for a in ["rrt_on", "diuretic_on"]}
AG |= {a: "其他治疗" for a in ["insulin_on", "blood_on", "steroid_on", "abx_start", "k_repl_on", "mg_repl_on", "bicarb_on"]}
assert set(AG) == set(D.ACT_FLAGS) and set(VG) == set(D.IN_VARS)
DEMO, FLAG, RESP, VASO, RENAL, LIMIT = "人口学与入科信息", "测量方式标记", "呼吸支持", "血管活性药", "肾替代、利尿与补液", "治疗限制"

seq_names, seq_groups = [], []
for v in D.IN_VARS:
    seq_names += [f"{v}", f"{v}_new", f"{v}_age", f"{v}_has"]; seq_groups += [VG[v]] * 4
for c in D.STATE_FLAGS:
    seq_names += [c, c + "_known"]; seq_groups += [FLAG] * 2
seq_names += ["urine_irrig", "urine_n"]; seq_groups += [FLAG] * 2
for c in D.VENT_SET:
    seq_names += [c, c + "_ok", c + "_age"]; seq_groups += [RESP] * 3
for a in D.ACT_FLAGS:
    seq_names += [a + "_no", a + "_yes", a + "_unknown"]; seq_groups += [AG[a]] * 3
seq_names += [f"care_limit_{k}" for k in range(4)] + ["hour"]; seq_groups += [LIMIT] * 4 + [None]
for c in D.RATES:
    seq_names += [c, c + "_known"]; seq_groups += [VASO] * 2
seq_names += ["fluid_ml", "fluid_known"] + [f"o2_support_{k}" for k in range(5)] + ["o2_flow", "o2_flow_ok", "o2_flow_age"]
seq_groups += [RENAL] * 2 + [RESP] * 8
assert len(seq_names) == Din, (len(seq_names), Din)
st_names = ["age", "sex", "weight", "weight_missing", "height", "height_missing", "pre_icu_hours", "surgical", "surgical_missing"]
st_names += [f"unit_{k}" for k in D.B.UNIT_TYPES] + [f"admit_{k}" for k in D.B.ADMIT_SRC]
st_names += ["elective", "elective_missing", "admit_hour_sin", "admit_hour_cos"] + [f"admit_cat:{k}" for k in d["stats"]["cat_vocab"]] + ["admit_cat_other", "admit_cat_missing"]
assert len(st_names) == Ds, (len(st_names), Ds)
GROUPS = sorted({g for g in seq_groups if g} | {DEMO})

def auc_vec(P):
    return np.array([roc_auc_score(yt[yt[:, j] >= 0, j], P[yt[:, j] >= 0, j]) if (yt[:, j] == 1).sum() >= 10 else np.nan for j in range(E)])

t_ph = time.time()
if fam == "xgb":
    import xgboost as xgb
    tab_names, tab_groups = [], []
    for v in D.IN_VARS:
        tab_names += [f"{v}|{s}" for s in ("最近值", "平均", "最低", "最高", "测量次数", "距上次测量", "变化量")]; tab_groups += [VG[v]] * 7
    for q in range(12):
        tab_names.append(seq_names[DO + q] + "|最后一小时"); tab_groups.append(RESP)
    for a in D.ACT_FLAGS:
        tab_names += [f"{a}|在用比例", f"{a}|最后一小时在用", f"{a}|未知比例"]; tab_groups += [AG[a]] * 3
    tab_names += [f"care_limit_{k}|最后一小时" for k in range(4)]; tab_groups += [LIMIT] * 4
    for q in list(range(CONT, DO)) + list(range(DO + D.ACT_OLD, Din)):
        tab_names += [f"{seq_names[q]}|{s}" for s in ("最后一小时", "平均", "最高")]; tab_groups += [seq_groups[q]] * 3
    tab_names += ["window_hours|窗口长度", "landmark|时点"]; tab_groups += [None, None]
    tab_names += [f"{n}|入科" for n in st_names]; tab_groups += [DEMO] * Ds
    assert len(tab_names) == FT.shape[1], (len(tab_names), FT.shape[1])
    cfg = _json.load(open(FIN / "xgb.json"))["cfg"]
    Ftr, Ytr = (FD, YD) if cfg.get("multi") else (FT[k_tr], Y[k_tr]); Fva, Fte = FT[k_va], FT[k_te]
    mods = {}
    for j in range(E):
        m = Ytr[:, j] >= 0; vm = yv[:, j] >= 0
        mod = xgb.XGBClassifier(n_estimators=4000, learning_rate=cfg["lr"], max_depth=cfg["max_depth"], subsample=cfg["subsample"], colsample_bytree=cfg["colsample"],
                                min_child_weight=cfg["min_child_weight"], reg_lambda=cfg["reg_lambda"], gamma=cfg["gamma"], tree_method="hist", n_jobs=8,
                                eval_metric="auc", early_stopping_rounds=100, random_state=0)
        mod.fit(Ftr[m], Ytr[m, j], eval_set=[(Fva[vm], yv[vm, j])], verbose=False); mods[j] = mod
    def pred(Fx): return np.stack([mods[j].predict_proba(Fx)[:, 1] for j in range(E)], 1)
    P0 = pred(Fte); base = auc_vec(P0)
    lock = np.load(OUT / "test" / "pred_xgb_s0.npy")
    if lock.shape == P0.shape: print(f"   重新拟合的 XGBoost 与锁定的种子 0 在测试集上的预测相关 {np.corrcoef(P0.ravel(), lock.ravel())[0, 1]:.4f}", flush=True)
    tg = np.array([g if g else "" for g in tab_groups]); imp = {}
    for g in GROUPS:
        cols = np.flatnonzero(tg == g); drops = []
        for r in range(NREP):
            Fp = Fte.copy(); Fp[:, cols] = Fte[rs.permutation(len(Fte))][:, cols]; drops.append(base - auc_vec(pred(Fp)))
        imp[g] = np.mean(drops, 0).tolist()
    mabs, direction = np.zeros((E, len(tab_names))), {}
    for j in range(E):
        bst = mods[j].get_booster(); it = (0, mods[j].best_iteration + 1)
        S = bst.predict(xgb.DMatrix(Fte), pred_contribs=True, iteration_range=it)[:, :-1]; mabs[j] = np.abs(S).mean(0)
        if j in MAIN:
            top = np.argsort(-mabs[j])[:20]; rows = []
            for f in top:
                x = Fte[:, f]; ok = ~np.isnan(x); q = np.full(len(x), -1)
                if ok.sum() > 50:
                    q[ok] = np.minimum((pd.Series(x[ok]).rank(method="first").to_numpy() - 1) * 5 // ok.sum(), 4).astype(int)
                rows.append({"feature": tab_names[f], "group": tab_groups[f], "mean_abs": float(mabs[j][f]),
                             "by_quintile": [float(S[q == k, f].mean()) if (q == k).sum() >= 10 else None for k in range(5)],
                             "missing": float(S[q == -1, f].mean()) if (q == -1).sum() >= 10 else None, "n_missing": int((q == -1).sum())})
            direction[EVENTS[j]] = rows
    gshare = {g: (mabs[:, tg == g].sum(1) / mabs.sum(1)).tolist() for g in GROUPS}
    _json.dump({"events": EVENTS, "base_auroc": base.tolist(), "perm_drop": imp, "shap_group_share": gshare, "shap_top": direction,
                "shap_top_all": [[tab_names[f], tab_groups[f], float(mabs[:, f].mean())] for f in np.argsort(-mabs.mean(0))[:30]]},
               open(PH / "xgb_explain.json", "w"), ensure_ascii=False)

if fam == "wm":
    meta = _json.load(open(FIN / "wm.json")); cf = meta["cfg"]; models = []
    for sd in meta["seeds"]:
        mm = Dense(cf).to(dev); mm.load_state_dict(torch.load(FIN / f"wm_s{sd}.pt", map_location=dev, weights_only=False)["state_dict"]); mm.eval(); models.append(mm)
    Xt, Ut, St, Lt = XS[te_i], US[te_i], SS[te_i], Ln[te_i]
    @torch.no_grad()
    def pred(Xa, Ua, Sa):
        out = []
        for mm in models:
            o = []
            for i in range(0, len(Xa), 1024):
                b = {"X": torch.from_numpy(Xa[i:i + 1024]).to(dev), "U": torch.from_numpy(Ua[i:i + 1024]).to(dev), "S": torch.from_numpy(Sa[i:i + 1024]).to(dev)}
                lg, _ = mm(b); o.append(torch.sigmoid(lg[torch.arange(len(b["X"]), device=dev), torch.from_numpy(Lt[i:i + 1024]).to(dev) - 1]).cpu().numpy())
            out.append(np.concatenate(o))
        return np.mean(out, 0)
    P0 = pred(Xt, Ut, St); base = auc_vec(P0)
    lock = np.load(OUT / "test" / "pred_wm.npy")
    if lock.shape == P0.shape: print(f"   世界模型与锁定的测试集预测最大差 {np.abs(P0 - lock).max():.2e}", flush=True)
    sg = np.array([g if g else "" for g in seq_groups]); ug = np.array([VG[v] for v in D.IN_VARS] * 4); imp = {}
    for g in GROUPS:
        xc, uc = np.flatnonzero(sg == g), np.flatnonzero(ug == g); drops = []
        for r in range(NREP):
            p = rs.permutation(len(Xt)); Xp, Up, Sp = Xt.copy(), Ut.copy(), St.copy()
            if len(xc): Xp[:, :, xc] = Xt[p][:, :, xc]
            if len(uc): Up[:, :, uc] = Ut[p][:, :, uc]
            if g == DEMO: Sp = St[p]
            drops.append(base - auc_vec(pred(Xp, Up, Sp)))
        imp[g] = np.mean(drops, 0).tolist()
        print(f"      置换 {g}：平均 AUROC 下降 {np.nanmean(imp[g]):.4f}", flush=True)
    _json.dump({"events": EVENTS, "groups": GROUPS, "base_auroc": base.tolist(), "perm_drop": imp}, open(PH / "wm_explain.json", "w"), ensure_ascii=False)
    gi = {g: i for i, g in enumerate(GROUPS)}; GX = np.zeros((Din, len(GROUPS)))
    for c, g in enumerate(seq_groups):
        if g: GX[c, gi[g]] = 1
    GU = np.zeros((NV * 4, len(GROUPS)))
    for c, g in enumerate(ug): GU[c, gi[g]] = 1
    tattr = {}
    for j in MAIN:
        heat = np.zeros((LM, len(GROUPS))); cum = np.zeros(len(GROUPS)); stat = 0.0; npat = 0
        for mm in models:
            for i in range(0, len(Xt), 512):
                X_ = torch.from_numpy(Xt[i:i + 512]).to(dev).requires_grad_(True); U_ = torch.from_numpy(Ut[i:i + 512]).to(dev).requires_grad_(True)
                S_ = torch.from_numpy(St[i:i + 512]).to(dev).requires_grad_(True); L_ = Lt[i:i + 512]
                lg, _ = mm({"X": X_, "U": U_, "S": S_}); lg[torch.arange(len(L_), device=dev), torch.from_numpy(L_).to(dev) - 1, j].sum().backward()
                ax = (X_.grad * X_).detach().abs().cpu().numpy(); au = (U_.grad * U_).detach().abs().cpu().numpy(); as_ = (S_.grad * S_).detach().abs().cpu().numpy()
                tmask = np.arange(LM)[None] < L_[:, None]; ax *= tmask[..., None]; au *= tmask[..., None]
                tot = ax.sum((1, 2)) + au.sum((1, 2)) + as_.sum(1) + 1e-12
                hx = (ax @ GX) / tot[:, None, None]
                for b_ in range(len(L_)):
                    n_ = L_[b_]; heat[LM - n_:] += hx[b_, :n_][::1]
                cum += ((au.sum(1) @ GU) / tot[:, None]).sum(0); stat += float((as_.sum(1) / tot).sum()); npat += len(L_)
        tattr[EVENTS[j]] = {"heat_rows_hour_index": list(range(LM)), "heat": (heat / npat).tolist(), "cumulative_by_group": (cum / npat).tolist(), "static_share": stat / npat}
    _json.dump({"events": EVENTS, "groups": GROUPS, "base_auroc": base.tolist(), "perm_drop": imp, "temporal": tattr},
               open(PH / "wm_explain.json", "w"), ensure_ascii=False)
print(f"   可解释性分析完成（{(time.time()-t_ph)/60:.1f} 分钟）", flush=True)
