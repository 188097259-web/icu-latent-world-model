import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
RUNS = ROOT / "modeling" / "runs_tune"
EN = {"人口学与入科信息": "Admission characteristics", "化验：肾功能与电解质": "Labs: renal and electrolytes", "化验：血液与凝血": "Labs: haematology and coagulation",
      "意识与镇静评分": "Neurological scores", "呼吸支持": "Respiratory support", "化验：肝功能": "Labs: liver", "生命体征": "Vital signs",
      "化验：血气与乳酸": "Labs: blood gas and lactate", "尿量": "Urine output", "治疗限制": "Care limitation", "血管活性药": "Vasoactive drugs",
      "肾替代、利尿与补液": "RRT, diuretics and fluids", "测量方式标记": "Documentation flags", "其他治疗": "Other treatments", "镇静、镇痛与肌松": "Sedation, analgesia and paralysis"}
STATIC = "人口学与入科信息"
DBS = [("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]
EVENTS = [("death_28d", "28-day in-hospital death"), ("aki_creat", "AKI stage ≥1")]

panels = {}
groups = None
for db, _ in DBS:
    d = json.loads((RUNS / db / "posthoc" / "wm_explain.json").read_text())
    groups = groups or d["groups"]
    assert d["groups"] == groups and set(groups) == set(EN)
    for ev, _ in EVENTS:
        t = d["temporal"][ev]
        heat = np.asarray(t["heat"], float)
        cum = np.asarray(t["cumulative_by_group"], float)
        assert heat.shape == (24, len(groups)) and t["heat_rows_hour_index"] == list(range(24))
        assert heat[:, groups.index(STATIC)].max() == 0 and cum[groups.index(STATIC)] == 0
        panels[db, ev] = dict(heat=heat, cum=cum, hourly=heat.sum(), summ=cum.sum(), static=float(t["static_share"]))

keep = [g for g in groups if g != STATIC]
idx = [groups.index(g) for g in keep]
tot = np.mean([p["heat"][:, idx].sum(0) + p["cum"][idx] for p in panels.values()], axis=0)
order = [idx[k] for k in np.argsort(-tot)]
vals = np.concatenate([p["heat"][:, order].ravel() for p in panels.values()] + [p["cum"][order] for p in panels.values()])
vmin, vmax = 1.5e-5, 0.105
assert vals[vals > 0].min() >= vmin and vals.max() <= vmax
cmap = LinearSegmentedColormap.from_list("wm_seq", ["#FFF8F1", "#FCDDBF", "#F5AD6E", S.WM, "#7A3200"])
norm = LogNorm(vmin=vmin, vmax=vmax)

W, H = 183.0, 130.0
LAB, PW, GAP = 41.5, 58.0, 7.0
CELL = PW / 26.2
ROW_TOP = [10.0, 72.5]; PH = 47.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
letters = iter("abcd")
for i, (ev, ev_name) in enumerate(EVENTS):
    for j, (db, db_name) in enumerate(DBS):
        p = panels[db, ev]
        ax = fig.add_axes([(LAB + j * (PW + GAP)) / W, 1 - (ROW_TOP[i] + PH) / H, PW / W, PH / H])
        n = len(order)
        ax.pcolormesh(np.arange(25), np.arange(n + 1), p["heat"][:, order].T, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.25, rasterized=False)
        cum = p["cum"][order]
        x0, x1 = 24.7, 26.2
        ax.pcolormesh([x0, x1], np.arange(n + 1), np.ma.masked_equal(cum, 0)[:, None], cmap=cmap, norm=norm, edgecolors="white", linewidth=0.25)
        for k in np.where(cum == 0)[0]:
            ax.plot([(x0 + x1) / 2 - 0.28, (x0 + x1) / 2 + 0.28], [k + 0.5, k + 0.5], color=S.GREY, lw=0.5)
        ax.set_xlim(0, x1); ax.set_ylim(n, 0)
        ax.set_xticks([0.5, 5.5, 11.5, 17.5, 23.5, (x0 + x1) / 2]); ax.set_xticklabels(["1", "6", "12", "18", "24", "RS"])
        ax.set_yticks(np.arange(n) + 0.5)
        ax.set_yticklabels([EN[groups[g]] for g in order] if j == 0 else [], fontsize=6.6)
        ax.tick_params(axis="both", length=0, pad=2.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 1:
            ax.set_xlabel("Hour since ICU admission (RS, running summaries)", labelpad=3)
        ax.text(0.0, 1.085, next(letters), transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="baseline")
        ax.text(0.07, 1.085, f"{ev_name} · {db_name}", transform=ax.transAxes, fontsize=7.2, fontweight="bold", ha="left", va="baseline")
        ax.text(0.0, 1.022, f"Hourly inputs {p['hourly']:.0%}, running summaries {p['summ']:.0%}, static inputs {p['static']:.0%}",
                transform=ax.transAxes, fontsize=6.3, color=S.MUTED, ha="left", va="baseline")
        print(f"{db_name:9s} {ev:10s} hourly {p['hourly']:.4f}  running summaries {p['summ']:.4f}  static {p['static']:.4f}  total {p['hourly'] + p['summ'] + p['static']:.4f}")

cax = fig.add_axes([(LAB + 2 * PW + GAP + 3.0) / W, 1 - (ROW_TOP[0] + PH) / H, 2.6 / W, PH / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.set_ticks([1e-4, 1e-3, 1e-2, 1e-1]); cb.set_ticklabels(["0.01", "0.1", "1", "10"])
cb.ax.minorticks_off(); cb.outline.set_visible(False); cb.ax.tick_params(length=2, width=0.5, labelsize=6.3, pad=1.5)
cb.set_label("Share of total attribution (%, log scale)", fontsize=6.8, labelpad=3)

S.save(fig, str(HERE.parent / "FigureS3_temporal_attribution"))
print("saved", HERE.parent / "FigureS3_temporal_attribution.png")
