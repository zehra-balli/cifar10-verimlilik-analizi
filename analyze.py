"""
Analysis of the CIFAR-10 DL benchmark results.

Usage:  python analyze.py results.csv                 (first run)
        python analyze.py results_v2.csv --out analysis_v2
        python analyze.py results_v3.csv --out analysis_v3   (recommended)
        python analyze.py results.csv results_v2.csv   (several files are concatenated;
                                                        later files win on duplicate runs)
Outputs (in --out, default ./analysis):
  tables/  summary_mean_std.csv   every metric, mean and std per model x fraction
           table_main.{md,tex}    train/inference cost + F1, "mean ± std"
           table_models.{md,tex}  params, FLOPs, cost at 100 % data, cost per sample
           scaling_fit.csv        linear (cost = a + b*N) and log-log fits vs. N
           warmup_check.csv       first measured run vs. the rest (warm-up effect)
           vram_note.txt          how the model-only VRAM was obtained
           table_resources.{md,tex} peak RAM, RAM increase, avg power, GPU util,
                                  measured vs theoretical VRAM (v3 columns if present)
  figures/ *.pdf (vector, for LaTeX) and *.png (300 dpi), IEEE single-column width

Works on the first results.csv (no FLOPs / model-only VRAM columns): FLOPs are
computed here, model-only VRAM is estimated from the logged numbers (see below).
"""
import argparse, os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

MODELS = ["mlp", "small_cnn", "medium_cnn", "deep_cnn"]
LABEL = {"mlp": "MLP", "small_cnn": "Small CNN", "medium_cnn": "Medium CNN", "deep_cnn": "Deep CNN"}
# fixed categorical order (colour follows the model in every figure) + marker as 2nd encoding
COLOR = {"mlp": "#257de0", "small_cnn": "#f47230", "medium_cnn": "#00b894", "deep_cnn": "#6a4ce2"}
MARKER = {"mlp": "o", "small_cnn": "s", "medium_cnn": "^", "deep_cnn": "D"}
TEST_N, IMG_BYTES, LABEL_BYTES = 10000, 3 * 32 * 32 * 4, 8   # float32 images, int64 labels

# Fallback if dl_benchmark.py / torch are not importable (values from count_macs()).
FALLBACK_INFO = {
    "mlp":        dict(n_params=3676682, macs_per_sample=3675136,
                       theory_train_vram_mb=61.98, theory_inf_vram_mb=39.28),
    "small_cnn":  dict(n_params=545290,  macs_per_sample=6128896,
                       theory_train_vram_mb=92.75, theory_inf_vram_mb=264.33),
    "medium_cnn": dict(n_params=1423114, macs_per_sample=40569344,
                       theory_train_vram_mb=215.98, theory_inf_vram_mb=529.98),
    "deep_cnn":   dict(n_params=5743434, macs_per_sample=210441216,
                       theory_train_vram_mb=486.69, theory_inf_vram_mb=547.26),
}
INFO_KEYS = ["n_params", "macs_per_sample", "theory_train_vram_mb", "theory_inf_vram_mb"]

IEEE_COL, IEEE_PAGE = 3.5, 7.16   # inches
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6,
    "xtick.color": "#444444", "ytick.color": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "lines.markersize": 4,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
})


# ------------------------------------------------------------------ loading
def model_info():
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from dl_benchmark import model_info as mi
        return {m: {k: d[k] for k in INFO_KEYS}
                for m, d in mi().items()}, "dl_benchmark.count_macs (forward hooks)"
    except Exception as e:  # torch missing etc.
        return FALLBACK_INFO, f"built-in table ({type(e).__name__})"


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df.drop_duplicates(["model", "fraction", "seed"], keep="last")
    df = df[df.model.isin(MODELS)].copy()
    df["model"] = pd.Categorical(df.model, MODELS, ordered=True)

    info, src = model_info()
    if "macs_per_sample" not in df or df.macs_per_sample.isna().any():
        df["macs_per_sample"] = df.model.astype(str).map(lambda m: info[m]["macs_per_sample"])
        df["flops_per_sample"] = 2 * df.macs_per_sample
    for k in ["theory_train_vram_mb", "theory_inf_vram_mb"]:
        fill = df.model.astype(str).map(lambda m: info[m][k])
        df[k] = df[k].fillna(fill) if k in df else fill
    df["gflops_fwd"] = df.flops_per_sample / 1e9
    # training work: fwd+bwd ~ 3x fwd FLOPs, per sample, per epoch
    df["train_pflops_total"] = 3 * df.flops_per_sample * df.n_train * df.epochs / 1e15

    param_mb = df.n_params * 4 / 1e6
    notes = [f"FLOPs source: {src}. FLOPs = 2 x MACs (Conv2d + Linear only)."]
    for c in ["train_vram_model_mb", "inf_vram_model_mb", "train_data_vram_mb", "test_data_vram_mb"]:
        if c not in df:
            df[c] = np.nan
    old = df.train_vram_model_mb.isna()          # rows from the first script only
    df["vram_source"] = np.where(old, "estimated", "measured")
    if (~old).any():
        notes.append("Model-only VRAM measured directly (v2/v3 script): peak - baseline - data on GPU.")
    if old.any():
        # First script: train subset + test set + model were all on the GPU before
        # training (= vram_base_mb). Everything resident except the weights is data/leftovers.
        o = df[old]
        resident_non_model = o.vram_base_mb - param_mb[old]
        df.loc[old, "train_data_vram_mb"] = o.n_train * (IMG_BYTES + LABEL_BYTES) / 1e6
        df.loc[old, "test_data_vram_mb"] = TEST_N * (IMG_BYTES + LABEL_BYTES) / 1e6
        df.loc[old, "train_vram_model_mb"] = o.train_vram_peak_mb - resident_non_model
        # during inference grads + 2 Adam moments (3 x params) were also still resident
        df.loc[old, "inf_vram_model_mb"] = o.inf_vram_peak_mb - resident_non_model - 3 * param_mb[old]
        notes.append(
            "Model-only VRAM ESTIMATED from the first run's logs:\n"
            "  train_vram_model = train_vram_peak - (vram_base - 4*n_params/1e6)\n"
            "  inf_vram_model   = inf_vram_peak - (vram_base - 4*n_params/1e6) - 3*4*n_params/1e6\n"
            "  (vram_base held train subset + test set + weights; during inference the\n"
            "   gradients and both Adam moment buffers were still allocated).\n"
            "Re-run dl_benchmark.py (v2) for directly measured values.")
    return df, notes


# ------------------------------------------------------------------- tables
def pm(m, s, fmt):
    return f"{m:{fmt}} ± {s:{fmt}}"


def tables(df, out):
    num = df.select_dtypes("number").columns.drop(["seed", "fraction"], errors="ignore")
    g = df.groupby(["model", "fraction"], observed=True)
    summ = g[list(num)].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.insert(0, "runs", g.size())
    summ.reset_index().to_csv(f"{out}/summary_mean_std.csv", index=False, float_format="%.6g")

    # main table
    spec = [("Train time (s)", "train_time_s", 1, ".1f"),
            ("Train energy (kJ)", "train_energy_j", 1e-3, ".2f"),
            ("Inf. time (ms)", "inf_time_s", 1e3, ".1f"),
            ("Inf. energy (J)", "inf_energy_j", 1, ".2f"),
            ("Train VRAM (MB)*", "train_vram_model_mb", 1, ".0f"),
            ("Macro F1", "f1", 1, ".3f")]
    rows = []
    for (m, f), d in g:
        r = {"Model": LABEL[m], "Data": f"{int(f * 100)}%"}
        for name, col, k, fmt in spec:
            r[name] = pm(d[col].mean() * k, d[col].std() * k, fmt)
        rows.append(r)
    main = pd.DataFrame(rows)
    write_table(main, f"{out}/table_main",
                caption=f"Mean $\\pm$ std over {g.size().min()} seeds. *Model-only VRAM (weights, gradients, "
                        "optimizer state, activations; data excluded).", label="tab:main")

    # per-model table at full data
    full = df[df.fraction == df.fraction.max()]
    rows = []
    for m, d in full.groupby("model", observed=True):
        per_sample_epoch = d.train_time_s / (d.n_train * d.epochs)
        rows.append({
            "Model": LABEL[m],
            "Params (M)": f"{d.n_params.iloc[0] / 1e6:.2f}",
            "GFLOPs/img": f"{d.gflops_fwd.iloc[0]:.4f}",
            "Train time (s)": pm(d.train_time_s.mean(), d.train_time_s.std(), ".1f"),
            "µs / img·epoch": f"{per_sample_epoch.mean() * 1e6:.1f}",
            "mJ / img·epoch": f"{(d.train_energy_j / (d.n_train * d.epochs)).mean() * 1e3:.2f}",
            "Inf. ms": f"{d.inf_time_s.mean() * 1e3:.1f}",
            "Macro F1": pm(d.f1.mean(), d.f1.std(), ".3f"),
        })
    write_table(pd.DataFrame(rows), f"{out}/table_models",
                caption=f"Model complexity and cost at {int(df.fraction.max() * 100)}\\% training data "
                        "(forward FLOPs per image; training $\\approx 3\\times$).",
                label="tab:models")

    # scaling fits vs N
    fits = []
    for m, d in df.groupby("model", observed=True):
        for col in ["train_time_s", "train_energy_j", "train_vram_model_mb", "inf_time_s"]:
            x, y = d.n_train.values.astype(float), d[col].values
            if len(np.unique(x)) < 2 or np.isnan(y).any():
                continue
            b, a = np.polyfit(x, y, 1)
            r2 = 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
            k = np.polyfit(np.log(x), np.log(np.clip(y, 1e-12, None)), 1)[0]
            fits.append(dict(model=m, metric=col, intercept=a, slope_per_sample=b,
                             r2_linear=r2, loglog_exponent=k))
    pd.DataFrame(fits).to_csv(f"{out}/scaling_fit.csv", index=False, float_format="%.6g")

    # warm-up check: run order is seed -> fraction -> model, so seed 0 is the earliest run
    rows = []
    for (m, f), d in g:
        first = d[d.seed == d.seed.min()].train_time_s
        rest = d[d.seed != d.seed.min()].train_time_s
        if len(first) and len(rest):
            rows.append(dict(model=m, fraction=f, first_run_s=first.iloc[0], others_mean_s=rest.mean(),
                             first_vs_others_pct=100 * (first.iloc[0] / rest.mean() - 1)))
    pd.DataFrame(rows).to_csv(f"{out}/warmup_check.csv", index=False, float_format="%.4g")
    resources_table(df, out)
    return main


def resources_table(df, out):
    """Space/energy details at full data: RAM, power, utilisation, VRAM theory vs measurement."""
    full = df[df.fraction == df.fraction.max()]
    has = lambda c: c in full and full[c].notna().any()
    rows = []
    for m, d in full.groupby("model", observed=True):
        r = {"Model": LABEL[m], "Peak RSS (MB)": pm(d.train_ram_mb.mean(), d.train_ram_mb.std(), ".0f")}
        if has("train_ram_delta_mb"):
            r["RSS increase train (MB)"] = pm(d.train_ram_delta_mb.mean(), d.train_ram_delta_mb.std(), ".0f")
            r["RSS increase inf. (MB)"] = pm(d.inf_ram_delta_mb.mean(), d.inf_ram_delta_mb.std(), ".0f")
        if has("train_power_w"):
            r["Avg. power train (W)"] = pm(d.train_power_w.mean(), d.train_power_w.std(), ".0f")
            r["Avg. power inf. (W)"] = pm(d.inf_power_w.mean(), d.inf_power_w.std(), ".0f")
        if has("train_gpu_util"):
            r["GPU util. train (%)"] = f"{d.train_gpu_util.mean():.0f}"
            r["GPU util. inf. (%)"] = f"{d.inf_gpu_util.mean():.0f}"
        r["VRAM train meas./theory (MB)"] = f"{d.train_vram_model_mb.mean():.0f} / {d.theory_train_vram_mb.iloc[0]:.0f}"
        r["VRAM inf. meas./theory (MB)"] = f"{d.inf_vram_model_mb.mean():.0f} / {d.theory_inf_vram_mb.iloc[0]:.0f}"
        rows.append(r)
    write_table(pd.DataFrame(rows), f"{out}/table_resources",
                caption=f"Memory, power and utilisation at {int(df.fraction.max() * 100)}\\% data "
                        f"(mean $\\pm$ std). Peak RSS is the whole process (CIFAR-10 arrays included); "
                        "RSS increase is the peak above the value just before the phase. "
                        f"VRAM is model-only ({df.vram_source.iloc[-1]}); theory = 4P (weights, "
                        "gradients, Adam $m$, $v$) + stored activations $\\times$ batch for training, "
                        "P + largest layer input/output $\\times$ 1000 for inference (float32, "
                        "cuDNN workspace and allocator overhead not included).",
                label="tab:resources")


def write_table(t, base, caption, label):
    with open(base + ".md", "w", encoding="utf-8") as f:
        try:
            f.write(t.to_markdown(index=False) + "\n")
        except ImportError:   # tabulate not installed (offline Kaggle)
            cols = [str(c) for c in t.columns]
            f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
            for _, r in t.iterrows():
                f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
    cols = list(t.columns)
    esc = lambda s: str(s).replace("%", "\\%").replace("±", "$\\pm$").replace("µ", "$\\mu$") \
                          .replace("·", "$\\cdot$").replace("*", "$^{*}$")
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\footnotesize", "\\begin{tabular}{ll" + "r" * (len(cols) - 2) + "}", "\\toprule",
             " & ".join(esc(c) for c in cols) + " \\\\", "\\midrule"]
    prev = None
    for _, r in t.iterrows():
        cells = [esc(v) for v in r.values]
        if prev is not None and cells[0] != prev and "Data" in cols:
            lines.append("\\midrule")
        prev = cells[0]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    with open(base + ".tex", "w", encoding="utf-8") as f:
        f.write("% needs \\usepackage{booktabs}\n" + "\n".join(lines) + "\n")


# ------------------------------------------------------------------ figures
def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/{name}.{ext}")
    plt.close(fig)


def agg(df, col):
    return df.groupby(["model", "n_train"], observed=True)[col].agg(["mean", "std"]).reset_index()


def legend_top(fig, ax, ncol=4):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=ncol, handlelength=1.6, columnspacing=1.0)


def line_vs_n(ax, df, col, k=1.0, ylabel="", log=False):
    a = agg(df, col)
    for m in MODELS:
        d = a[a.model == m]
        if d.empty:
            continue
        ax.errorbar(d.n_train / 1e3, d["mean"] * k, yerr=d["std"].fillna(0) * k, color=COLOR[m],
                    marker=MARKER[m], capsize=2, elinewidth=0.6, label=LABEL[m])
    ax.set_xlabel("Training samples $N$ (×10³)")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")


def fig_scaling(df, out):
    fig, ax = plt.subplots(2, 2, figsize=(IEEE_COL, 3.0), constrained_layout=True)
    line_vs_n(ax[0, 0], df, "train_time_s", ylabel="Training time (s)")
    line_vs_n(ax[0, 1], df, "train_energy_j", 1e-3, ylabel="Training energy (kJ)")
    line_vs_n(ax[1, 0], df, "train_vram_model_mb", ylabel="Model VRAM, train (MB)")
    line_vs_n(ax[1, 1], df, "f1", ylabel="Macro F1")
    for i, a in enumerate(ax.flat):
        a.set_title(f"({'abcd'[i]})", loc="left", pad=2)
    legend_top(fig, ax[0, 0])
    save(fig, out, "fig_scaling")
    # the same panels one by one (handy for slides / single-column use)
    for col, k, yl, name in [("train_time_s", 1, "Training time (s)", "fig_scaling_time"),
                             ("train_energy_j", 1e-3, "Training energy (kJ)", "fig_scaling_energy"),
                             ("f1", 1, "Macro F1", "fig_scaling_f1")]:
        fig, a = plt.subplots(figsize=(IEEE_COL, 2.2), constrained_layout=True)
        line_vs_n(a, df, col, k, yl)
        legend_top(fig, a)
        save(fig, out, name)


def fig_vram(df, out):
    fig, ax = plt.subplots(1, 2, figsize=(IEEE_COL, 1.9), constrained_layout=True, sharey=False)
    for a, raw, model, title in [(ax[0], "train_vram_peak_mb", "train_vram_model_mb", "(a) Training"),
                                 (ax[1], "inf_vram_peak_mb", "inf_vram_model_mb", "(b) Inference")]:
        r, m_ = agg(df, raw), agg(df, model)
        for m in MODELS:
            dr, dm = r[r.model == m], m_[m_.model == m]
            a.plot(dr.n_train / 1e3, dr["mean"], color=COLOR[m], ls="--", lw=0.9, marker=MARKER[m],
                   mfc="white", ms=3)
            a.plot(dm.n_train / 1e3, dm["mean"], color=COLOR[m], marker=MARKER[m], label=LABEL[m])
        a.set_title(title, loc="left", pad=2)
        a.set_xlabel("Training samples $N$ (×10³)")
    ax[0].set_ylabel("Peak VRAM (MB)")
    legend_top(fig, ax[0])
    src = df.vram_source.iloc[0]
    fig.text(0.5, -0.04, f"dashed: raw peak (includes data on GPU) · solid: model only ({src})",
             ha="center", fontsize=6.5, color="#666666")
    save(fig, out, "fig_vram")


def fig_vram_theory(df, out):
    full = df[df.fraction == df.fraction.max()]
    d = full.groupby("model", observed=True).agg(
        tm=("train_vram_model_mb", "mean"), tt=("theory_train_vram_mb", "first"),
        im=("inf_vram_model_mb", "mean"), it=("theory_inf_vram_mb", "first"))
    d = d.reindex([m for m in MODELS if m in d.index])
    fig, ax = plt.subplots(1, 2, figsize=(IEEE_COL, 1.9), constrained_layout=True)
    x, w = np.arange(len(d)), 0.38
    for a, meas, theo, title in [(ax[0], "tm", "tt", "(a) Training"), (ax[1], "im", "it", "(b) Inference")]:
        a.bar(x - w / 2, d[meas], w, color=[COLOR[m] for m in d.index], label="measured")
        a.bar(x + w / 2, d[theo], w, color="white", edgecolor=[COLOR[m] for m in d.index],
              hatch="////", linewidth=0.8, label="theory")
        a.set_xticks(x, [LABEL[m].replace(" ", "\n") for m in d.index])
        a.set_title(title, loc="left", pad=2)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Model-only VRAM (MB)")
    h = [plt.Rectangle((0, 0), 1, 1, color="#777777"),
         plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#777777", hatch="////")]
    src = "estimated from v1 logs" if (df.vram_source == "estimated").any() else "measured"
    fig.legend(h, [src, "theoretical"], loc="outside upper center", ncol=2)
    save(fig, out, "fig_vram_theory")


def fig_ram(df, out):
    col = "train_ram_delta_mb" if "train_ram_delta_mb" in df and df.train_ram_delta_mb.notna().any() \
        else "train_ram_mb"
    yl = "RSS increase, training (MB)" if col == "train_ram_delta_mb" else "Peak process RSS, training (MB)"
    fig, a = plt.subplots(figsize=(IEEE_COL, 2.2), constrained_layout=True)
    line_vs_n(a, df, col, ylabel=yl)
    legend_top(fig, a)
    save(fig, out, "fig_ram")


def fig_power(df, out):
    if "train_power_w" not in df or df.train_power_w.isna().all():
        return
    full = df[df.fraction == df.fraction.max()]
    d = full.groupby("model", observed=True)[["train_power_w", "inf_power_w", "train_gpu_util",
                                              "inf_gpu_util"]].mean()
    d = d.reindex([m for m in MODELS if m in d.index])
    fig, ax = plt.subplots(1, 2, figsize=(IEEE_COL, 1.8), constrained_layout=True)
    x, w = np.arange(len(d)), 0.38
    for a, c1, c2, yl in [(ax[0], "train_power_w", "inf_power_w", "Average GPU power (W)"),
                          (ax[1], "train_gpu_util", "inf_gpu_util", "Mean GPU utilisation (%)")]:
        a.bar(x - w / 2, d[c1], w, color=[COLOR[m] for m in d.index])
        a.bar(x + w / 2, d[c2], w, color="white", edgecolor=[COLOR[m] for m in d.index], hatch="////")
        a.set_xticks(x, [LABEL[m].replace(" ", "\n") for m in d.index])
        a.set_ylabel(yl)
        a.grid(axis="x", visible=False)
    idle = df.attrs.get("idle_power_w")
    if idle and np.isfinite(idle):
        ax[0].axhline(idle, color="#999999", lw=0.8, ls=":")
        ax[0].text(len(d) - 0.5, idle, f"idle {idle:.0f} W", ha="right", va="bottom", fontsize=6)
    h = [plt.Rectangle((0, 0), 1, 1, color="#777777"),
         plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#777777", hatch="////")]
    fig.legend(h, ["training", "inference"], loc="outside upper center", ncol=2)
    save(fig, out, "fig_power_util")


def fig_inference(df, out):
    d = df.groupby("model", observed=True).agg(t=("inf_time_s", "mean"), ts=("inf_time_s", "std"),
                                               e=("inf_energy_j", "mean"), es=("inf_energy_j", "std"))
    d = d.reindex([m for m in MODELS if m in d.index])
    fig, ax = plt.subplots(1, 2, figsize=(IEEE_COL, 1.7), constrained_layout=True)
    x = np.arange(len(d))
    for a, col, sd, k, yl, fmt in [(ax[0], "t", "ts", 1e3, "Time per 10k images (ms)", "{:.0f}"),
                                   (ax[1], "e", "es", 1, "Energy per 10k images (J)", "{:.1f}")]:
        vals = d[col] * k
        a.bar(x, vals, yerr=d[sd] * k, color=[COLOR[m] for m in d.index], width=0.65,
              edgecolor="white", linewidth=0.8, capsize=2, error_kw=dict(elinewidth=0.6))
        for xi, v, e in zip(x, vals, d[sd].fillna(0) * k):
            a.text(xi, v + e + vals.max() * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=6.5)
        a.set_xticks(x, [LABEL[m].replace(" ", "\n") for m in d.index])
        a.set_ylabel(yl)
        top = np.nanmax((vals + d[sd].fillna(0) * k).values)
        a.set_ylim(0, top * 1.15 if np.isfinite(top) and top > 0 else 1)
        a.grid(axis="x", visible=False)
    ax[0].set_title("(a)", loc="left", pad=2); ax[1].set_title("(b)", loc="left", pad=2)
    save(fig, out, "fig_inference")


def fig_complexity(df, out):
    full = df[df.fraction == df.fraction.max()]
    d = full.groupby("model", observed=True).agg(p=("n_params", "first"), g=("gflops_fwd", "first"),
                                                 t=("train_time_s", "mean"), ts=("train_time_s", "std"))
    fig, ax = plt.subplots(1, 2, figsize=(IEEE_COL, 1.9), constrained_layout=True, sharey=True)
    for a, col, k, xl, title in [(ax[0], "p", 1e-6, "Parameters (M)", "(a) Parameters"),
                                 (ax[1], "g", 1, "Forward GFLOPs / image", "(b) FLOPs")]:
        for m, r in d.iterrows():
            a.errorbar(r[col] * k, r.t, yerr=r.ts, color=COLOR[m], marker=MARKER[m], ms=5, capsize=2,
                       ls="none", label=LABEL[m])
        a.set_xscale("log"); a.set_yscale("log")
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_xlabel(xl)
        a.set_title(title, loc="left", pad=2)
    # FLOPs fit on log-log
    d["ts"] = d.ts.fillna(0)
    lx, ly = np.log10(d.g.values), np.log10(d.t.values)
    s, c = np.polyfit(lx, ly, 1)
    r = np.corrcoef(lx, ly)[0, 1]
    xs = np.logspace(lx.min() - 0.1, lx.max() + 0.1, 20)
    ax[0].set_xticks([0.5, 1, 2, 5])
    ax[1].plot(xs, 10 ** c * xs ** s, color="#999999", lw=0.8, ls=":", zorder=0)
    ax[1].text(0.04, 0.96, f"log-log slope {s:.2f}, $r$={r:.3f}", transform=ax[1].transAxes,
               va="top", fontsize=6.5, color="#444444")
    rp = np.corrcoef(np.log10(d.p.values), ly)[0, 1]
    ax[0].text(0.04, 0.96, f"$r$={rp:.3f}", transform=ax[0].transAxes, va="top", fontsize=6.5,
               color="#444444")
    ax[0].set_ylabel(f"Training time (s), {int(df.fraction.max() * 100)}% data")
    legend_top(fig, ax[0])
    save(fig, out, "fig_params_flops_vs_time")

    # measured time vs theoretical training work, all runs
    fig, a = plt.subplots(figsize=(IEEE_COL, 2.2), constrained_layout=True)
    for m in MODELS:
        dd = df[df.model == m]
        a.scatter(dd.train_pflops_total, dd.train_time_s, color=COLOR[m], marker=MARKER[m], s=12,
                  label=LABEL[m], edgecolor="white", linewidth=0.4)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("Theoretical training work  $3\\cdot$FLOPs$\\cdot N \\cdot$epochs  (PFLOP)")
    a.set_ylabel("Measured training time (s)")
    legend_top(fig, a)
    save(fig, out, "fig_time_vs_theoretical_flops")


def fig_tradeoff(df, out):
    if df.train_energy_j.isna().all():
        print("no energy values (CPU run?) - skipping F1-energy trade-off figure")
        return
    d = df.groupby(["model", "fraction"], observed=True).agg(
        e=("train_energy_j", "mean"), es=("train_energy_j", "std"),
        f=("f1", "mean"), fs=("f1", "std")).reset_index()
    fig, a = plt.subplots(figsize=(IEEE_COL, 2.4), constrained_layout=True)
    for m in MODELS:
        dd = d[d.model == m].sort_values("fraction")
        a.errorbar(dd.e / 1e3, dd.f, xerr=dd.es / 1e3, yerr=dd.fs, color=COLOR[m], marker=MARKER[m],
                   capsize=1.5, elinewidth=0.5, label=LABEL[m])
        for _, r in dd.iterrows():
            if m == "deep_cnn" or m == "mlp":
                a.annotate(f"{int(r.fraction * 100)}%", (r.e / 1e3, r.f), xytext=(3, -8 if m == "mlp" else 4),
                           textcoords="offset points", fontsize=6, color="#444444")
    # Pareto front over the configuration means (min energy, max F1)
    pts = d.sort_values("e")[["e", "f"]].values
    front, best = [], -1
    for e, f in pts:
        if f > best:
            front.append((e, f)); best = f
    front = np.array(front)
    a.plot(front[:, 0] / 1e3, front[:, 1], color="#191919", lw=0.7, ls=(0, (3, 2)), zorder=0,
           label="Pareto front")
    a.set_xscale("log")
    a.set_xlabel("Training energy, GPU (kJ, log scale)")
    a.set_ylabel("Macro F1 (test)")
    legend_top(fig, a, ncol=5)
    save(fig, out, "fig_f1_energy_tradeoff")


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--env", default="environment.json", help="for the idle GPU power line")
    a = ap.parse_args()
    tdir, fdir = f"{a.out}/tables", f"{a.out}/figures"
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)

    df, notes = load(a.csv)
    if os.path.exists(a.env):
        with open(a.env) as f:
            df.attrs["idle_power_w"] = json.load(f).get("idle_gpu_power_w")
    counts = df.groupby(["model", "fraction"], observed=True).size()
    print(f"{len(df)} runs, {counts.min()}-{counts.max()} seeds per configuration")
    with open(f"{tdir}/vram_note.txt", "w") as f:
        f.write("\n".join(notes) + "\n")
    print("\n".join(notes))

    main = tables(df, tdir)
    fig_scaling(df, fdir)
    fig_vram(df, fdir)
    fig_inference(df, fdir)
    fig_vram_theory(df, fdir)
    fig_ram(df, fdir)
    fig_power(df, fdir)
    fig_complexity(df, fdir)
    fig_tradeoff(df, fdir)
    print(main.to_string(index=False))
    print(f"\ntables -> {tdir}\nfigures -> {fdir}")
