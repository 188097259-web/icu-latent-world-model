import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ap = argparse.ArgumentParser()
for k in ("t1", "t2", "t3", "t4", "t5"): ap.add_argument("--" + k, action="store_true")
ap.add_argument("--db", choices=["mimic", "eicu"]); ap.add_argument("--family", default="wm"); ap.add_argument("--n", type=int, default=500)
a = ap.parse_args()
def sup(x): return "<10" if 0 < x < 10 else f"{x:,}"
PQ = lambda db, t: f"read_parquet('{ROOT / '01_数据' / db / (t + '.parquet')}')"
IX = lambda db: f"read_parquet('{ROOT / '06_建模用索引表' / (db + '_modeling_index.parquet')}')"

if a.t1:
    import duckdb
    con = duckdb.connect()
    for db in ("mimic", "eicu"):
        base = f"{IX(db)} i join {PQ(db, 'static')} s using (stay_id)"
        for name, cond in (("全部提取的住院", "true"), ("主分析人群", "i.main_analysis = 1"), ("满 24 小时的分析人群", "i.main_analysis = 1 and i.seq_end_hour >= 24")):
            n, npat, nsplitnull = con.execute(f"select count(*), count(distinct s.patient_id), count(*) filter (where i.split_main is null) from {base} where {cond}").fetchone()
            multi = con.execute(f"select count(*) from (select s.patient_id from {base} where {cond} group by 1 having count(distinct i.split_main) > 1)").fetchone()[0]
            dup = con.execute(f"select count(*) from (select i.stay_id from {base} where {cond} group by 1 having count(*) > 1)").fetchone()[0]
            print(f"T1 {db} {name}：住院 {n:,}，病人 {npat:,}，住院数 = 病人数：{'是' if n == npat else '否'}；同一病人落在多个划分：{multi}；住院编号重复：{dup}；划分为空：{nsplitnull}")
        if db == "eicu":
            h = con.execute(f"select count(*) from (select hospital_id from {IX(db)} where main_analysis = 1 group by 1 having count(distinct split_hospital) > 1)").fetchone()[0]
            hs = con.execute(f"select split_hospital, count(distinct hospital_id), count(*) from {IX(db)} where main_analysis = 1 and seq_end_hour >= 24 group by 1 order by 1").fetchall()
            print(f"T1 eicu 按医院划分：同一医院落在多个划分：{h}；满 24 小时的分析人群各划分的医院数和住院数：{[(r[0], r[1], r[2]) for r in hs]}")
        else:
            r = con.execute(f"""select s.split_time, count(*), min(s.stay_year_lo), max(s.stay_year_hi) from {base} where i.main_analysis = 1 and i.seq_end_hour >= 24 group by 1 order by 1""").fetchall()
            print("T1 mimic 按年份划分（满 24 小时的分析人群）：" + "；".join(f"{x[0]}：{x[1]:,} 例，年份下界最小 {x[2]}、上界最大 {x[3]}" for x in r))
            ov = con.execute(f"select count(*) from (select s.patient_id from {base} where i.main_analysis = 1 and s.split_time in ('train','test') group by 1 having count(distinct s.split_time) > 1)").fetchone()[0]
            print(f"T1 mimic 按年份划分：同一病人同时在训练和测试：{ov}")

if a.t2:
    import duckdb
    sys.path.insert(0, str(HERE)); import wm_data as B
    con = duckdb.connect(); con.execute("set threads=8")
    for db in ("mimic", "eicu"):
        st = json.load(open(HERE / "runs_tune" / db / "stats.json"))
        vars_ = [c for c in B.IN_VARS + B.VENT_SET if c != "urine_rate"]
        f = lambda c: f"ln(1 + s.{c})" if c in B.LOG_VARS else f"s.{c}"
        src = {c: ("ac" if c in B.VENT_SET else "s") for c in vars_}
        def q(where):
            sel = ", ".join(f"avg({f(c).replace('s.', src[c] + '.')}), stddev_pop({f(c).replace('s.', src[c] + '.')})" for c in vars_)
            return con.execute(f"""select {sel} from {PQ(db, 'state_hourly')} s join {PQ(db, 'action_hourly')} ac using (stay_id, hour) join {IX(db)} i using (stay_id)
                where i.main_analysis = 1 and s.hour between i.seq_start_hour and i.seq_end_hour and {where}""").fetchone()
        tr, al = q("i.split_main = 'train'"), q("true")
        rel_tr, rel_all = [], []
        for k, c in enumerate(vars_):
            m, s = st[c]; mt, sdt, ma, sda = tr[2 * k], tr[2 * k + 1], al[2 * k], al[2 * k + 1]
            rel_tr.append(max(abs(m - mt), abs(s - (sdt + 1e-6))) / max(abs(s), 1e-9)); rel_all.append(max(abs(m - ma), abs(s - (sda + 1e-6))) / max(abs(s), 1e-9))
        rel_tr, rel_all = np.array(rel_tr), np.array(rel_all)
        print(f"T2 {db}：{len(vars_)} 个连续变量。保存的参数与独立重算的训练集值相比，最大相对差（以标准差为单位）{rel_tr.max():.2e}；"
              f"与'全部划分的行'相比，最大相对差 {rel_all.max():.2e}，有 {(rel_all > 1e-6).sum()} / {len(vars_)} 个变量不同")
        sta = con.execute(f"select avg(s.weight_kg), stddev_samp(s.weight_kg), avg(s.height_cm), stddev_samp(s.height_cm), avg(ln(1 + s.pre_icu_hours)), stddev_samp(ln(1 + s.pre_icu_hours)) from {PQ(db, 'static')} s join {IX(db)} i using (stay_id) where i.main_analysis = 1 and i.split_main = 'train'").fetchone()
        d_ = max(abs(st["weight_kg"][0] - sta[0]) / sta[1], abs(st["weight_kg"][1] - sta[1]) / sta[1], abs(st["height_cm"][0] - sta[2]) / sta[3], abs(st["height_cm"][1] - sta[3]) / sta[3],
                 abs(st["pre_icu_hours"][0] - sta[4]) / sta[5], abs(st["pre_icu_hours"][1] - sta[5]) / sta[5])
        print(f"T2 {db}：体重、身高、入 ICU 前住院时长三个静态变量，保存值与训练集重算值的最大相对差 {d_:.2e}；类别词表 {len(st.get('cat_vocab', []))} 个类别")

if a.t3:
    sys.path.insert(0, str(HERE)); import wm_data_v2 as D
    db = a.db; st0 = json.load(open(HERE / "runs_tune" / db / "stats.json"))
    stays = D.sample_stays(db, {"val": None}, seed=0); stays = stays[stays.seq_end_hour >= 24]
    pick = np.sort(np.random.default_rng(20261120).choice(len(stays), min(a.n, len(stays)), replace=False)); stays = stays.iloc[pick].reset_index(drop=True)
    full = D.build(db, stays.copy(), stats=json.loads(json.dumps(st0)))
    cut = stays.copy(); cut["seq_end_hour"] = 23; cut["last_row_minutes"] = 60.0
    tr = D.build(db, cut, stats=json.loads(json.dumps(st0)))
    assert (full["stay_id"] == tr["stay_id"]).all()
    import duckdb
    con = duckdb.connect(); con.register("ids", stays)
    ties = con.execute(f"""with d as (select distinct stay_id, variable, draw_min, avail_min, value from {PQ(db, 'lab_events')} where stay_id in (select stay_id from ids)),
        j as (select d.*, ids.seq_start_hour s0 from d join ids using (stay_id) where avail_min is not null and avail_min < ids.seq_start_hour * 60 and draw_min >= -7 * 1440),
        m as (select stay_id, variable, max(draw_min) mx from j group by 1, 2)
        select j.stay_id, j.variable from j join m using (stay_id, variable) where j.draw_min = m.mx group by 1, 2 having count(distinct j.value) > 1""").df()
    tie = {}
    for sid_, v_ in zip(ties.stay_id, ties.variable): tie.setdefault(int(sid_), set()).add(v_)
    mx = {"X": 0.0, "P": 0.0}; ncell = nrow = ndiff = ndiff_tie = 0; mx_tie = 0.0
    for i in range(len(stays)):
        s, e = tr["starts"][i], tr["ends"][i]; n = e - s; fs = full["starts"][i]
        assert (full["hour"][fs:fs + n] == tr["hour"][s:e]).all() and tr["hour"][e - 1] == 23
        tv = tie.get(int(full["stay_id"][i]), set())
        xcols = [4 * D.IN_VARS.index(v) for v in tv]; pcols = [D.TARGETS.index(v) for v in tv if v in D.TARGETS]
        for k, tc in (("X", xcols), ("P", pcols)):
            dlt = np.abs(full[k][fs:fs + n].astype("float64") - tr[k][s:e].astype("float64"))
            if tc:
                if k == "X": ndiff_tie += int((dlt[:, tc] > 1e-6).sum()); mx_tie = max(mx_tie, float(dlt[:, tc].max()))
                dlt[:, tc] = 0
            mx[k] = max(mx[k], float(dlt.max()))
            if k == "X": ncell += dlt.size; nrow += n; ndiff += int((dlt > 1e-6).sum())
    ds = float(np.abs(full["STATIC"] - tr["STATIC"]).max())
    print(f"T3 {db}：{len(stays)} 例验证集病人，第 23 小时及以前共 {nrow:,} 行 × {full['X'].shape[1]} 列 = {ncell:,} 个输入格子。"
          f"完整序列与截断到第 23 小时后重新构造相比：除并列化验的沿用值通道外，输入 X 最大绝对差 {mx['X']:.1e}，不同的格子 {ndiff}；沿用值 P 最大差 {mx['P']:.1e}；静态列最大差 {ds:.1e}。"
          f"并列化验（{len(ties)} 个病人×项目组合）的沿用值通道：不同的格子 {ndiff_tie}，最大差 {mx_tie:.1e}（来自并列取值的不确定性，重复构造同样会出现）")

if a.t4:
    db, fam = a.db, a.family
    src = open(HERE / "tune_events.py", encoding="utf-8").read()
    pre = src[:src.index("# ---------------------------------------------------------------- 随机搜索 / 最终重训")]
    for old, new in (('np.save(OUT / "yval.npy", yv)', 'pass'),
                     ('ST0 = json.load(open(stats_path)) if stats_path.exists() and not args.limit else None', 'ST0 = json.load(open(stats_path))')):
        assert pre.count(old) == 1; pre = pre.replace(old, new)
    sys.argv = ["tune_events.py", "--db", db, "--family", fam, "--limit", "300"]
    g = {"__name__": "tune_events_prefix", "__file__": str(HERE / "tune_events.py")}
    exec(compile(pre, str(HERE / "tune_events.py"), "exec"), g)
    torch, dev = g["torch"], g["dev"]
    ck = torch.load(HERE / "runs_tune" / db / "final" / f"{fam}_s0.pt", map_location=dev, weights_only=False)
    model = g["Dense"](ck["cfg"]).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
    va = np.flatnonzero(g["k_va"])[:200]; which = g["keep"][va]; Ln = g["Ln"][va]
    torch.manual_seed(0)
    with torch.no_grad():
        b = g["get_train"](which); lg1 = torch.sigmoid(model(b)[0]).cpu().numpy()
        b2 = {k: v.clone() for k, v in b.items()}
        for i, n in enumerate(Ln):
            b2["X"][i, n:] = torch.randn_like(b2["X"][i, n:]) * 3; b2["U"][i, n:] = torch.randn_like(b2["U"][i, n:]) * 3
        lg2 = torch.sigmoid(model(b2)[0]).cpu().numpy()
        plm = g["predict_lm"](model, va)
    d_future = max(float(np.abs(lg1[i, :n] - lg2[i, :n]).max()) for i, n in enumerate(Ln))
    d_after = float(np.mean([np.abs(lg1[i, n:n + 12] - lg2[i, n:n + 12]).max() for i, n in enumerate(Ln) if lg1.shape[1] >= n + 12]))
    d_trunc = float(np.abs(np.stack([lg1[i, n - 1] for i, n in enumerate(Ln)]) - plm).max())
    print(f"T4 {db} {fam}（锁定模型，种子 0；{len(va)} 例验证集病人，序列长度 {lg1.shape[1]} 小时）：把第 24 小时之后的输入换成随机数，"
          f"第 24 小时及以前的输出最大变化 {d_future:.1e}（之后 12 小时的输出平均最大变化 {d_after:.2f}，说明扰动确实生效）；"
          f"与只给前 24 小时输入时的输出相比最大差 {d_trunc:.1e}")

if a.t5:
    for db in ("mimic", "eicu"):
        O = HERE / "runs_tune" / db; nv = np.load(O / "yval.npy", mmap_mode="r").shape[0]; nt = np.load(O / "test" / "ytest.npy", mmap_mode="r").shape[0]
        ok_sel = ok_shape = 0; fams = ("lr", "rf", "xgb", "lgb", "mlp", "lstm", "gru", "tf", "tcn", "wm"); bad = []
        t_sel, t_test = [], []
        for fam in fams:
            rs = [json.load(open(p)) for p in sorted((O / "trials" / fam).glob("trial_*.json"))]; rs = [r for r in rs if np.isfinite(r["val_mean_auroc"])]
            best = max(rs, key=lambda r: r["val_mean_auroc"]); meta = json.load(open(O / "final" / f"{fam}.json"))
            same = (meta["trial"] == best["trial"]) and (meta["cfg"] == best["cfg"]); ok_sel += same
            if not same: bad.append(fam)
            sv = np.load(O / "final" / f"pred_{fam}.npy", mmap_mode="r").shape[0]; stt = np.load(O / "test" / f"pred_{fam}.npy", mmap_mode="r").shape[0]
            ok_shape += (sv == nv and stt == nt)
            t_sel += [p.stat().st_mtime for p in (O / "trials" / fam).glob("trial_*.json")] + [(O / "final" / f"{fam}.json").stat().st_mtime]
            t_test += [p.stat().st_mtime for p in (O / "test").glob(f"pred_{fam}*.npy")]
        import datetime as dt
        f_ = lambda x: dt.datetime.fromtimestamp(x).strftime("%m-%d %H:%M")
        print(f"T5 {db}：10 类模型中，按调参记录重算的'验证集平均 AUROC 最高的一组'与定稿设置一致的有 {ok_sel} 类{('（不一致：' + '、'.join(bad) + '）') if bad else ''}；"
              f"final/ 预测行数 = 验证集人数（{nv:,}）且 test/ 预测行数 = 测试集人数（{nt:,}）的有 {ok_shape} 类；"
              f"调参和定稿文件最晚 {f_(max(t_sel))}，测试集预测文件最早 {f_(min(t_test))}，顺序{'正确' if max(t_sel) < min(t_test) else '有问题'}")
