"""Phase 3 — visualizations. Reads applicant_features (DuckDB) plus the
precomputed data/interim/phase3_eda_summary.json (from compute_eda.py, must
be run first) and saves the 9 required figure categories to
reports/phase_3/figures/. Every figure is generated from real data queried
in this script -- nothing is hand-drawn or mocked.

Run with: python -m src.eda.make_figures   (from the project root, after
python -m src.eda.compute_eda)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.ingestion.config import load_config
from src.ingestion.db_utils import get_duckdb_connection
from src.ingestion.logging_utils import get_logger

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 110

LABEL_COLUMN = "target"
SPLIT_COLUMN = "is_train"

CATEGORICAL_COLUMNS = [
    "name_contract_type", "code_gender", "flag_own_car", "flag_own_realty",
    "name_income_type", "name_education_type", "name_family_status", "name_housing_type",
]

BUREAU_BALANCE_PAIRS = [
    ("bb_months_observed_safe", "bb_months_observed_ablation"),
    ("bb_dpd_ratio_safe", "bb_dpd_ratio_ablation"),
]


def save(fig, out_dir, name):
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_target_distribution(df, out_dir):
    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    counts = train[LABEL_COLUMN].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(["0 (no difficulty)", "1 (difficulty)"], counts.values, color=["#4C72B0", "#C44E52"])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 3000, f"{v:,}\n({v/counts.sum()*100:.1f}%)", ha="center")
    axes[0].set_title("TARGET distribution (train, n=307,511)")
    axes[0].set_ylabel("Applicant count")

    axes[1].pie(counts.values, labels=["0", "1"], autopct="%1.1f%%", colors=["#4C72B0", "#C44E52"],
                explode=[0, 0.15])
    axes[1].set_title(f"Class imbalance ratio ≈ {counts[0]/counts[1]:.1f} : 1")
    fig.suptitle("Part 2 — Target distribution and class imbalance", y=1.08)
    fig.tight_layout()
    return save(fig, out_dir, "01_target_distribution")


def fig_missingness_ranking(missing_df, out_dir, top_n=25):
    top = missing_df.sort_values("missing_pct", ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.barh(top["column"][::-1], top["missing_pct"][::-1], color="#DD8452")
    ax.set_xlabel("Missing %")
    ax.set_title(f"Part 4 — Top {top_n} features by missingness")
    fig.tight_layout()
    return save(fig, out_dir, "02_missingness_ranking")


def fig_missingness_heatmap(df, missing_df, out_dir, n_cols=30, n_rows_sample=1500):
    top_cols = missing_df.sort_values("missing_pct", ascending=False).head(n_cols)["column"].tolist()
    sample = df[top_cols].sample(n=min(n_rows_sample, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(14, 9))
    sns.heatmap(sample.isna(), cbar=False, yticklabels=False, cmap=["#4C72B0", "#DD8452"], ax=ax)
    ax.set_title(f"Part 4 — Missingness pattern (sample of {n_rows_sample:,} applicants, top {n_cols} missing columns)\norange = missing, blue = present")
    ax.set_xlabel("Feature")
    fig.tight_layout()
    return save(fig, out_dir, "03_missingness_heatmap_sample")


def fig_financial_distributions(df, out_dir):
    cols = ["amt_income_total", "amt_credit", "amt_annuity", "age_years"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, col in zip(axes.flat, cols):
        data = df[col].dropna()
        if col in ("amt_income_total", "amt_credit"):
            data = data[data <= data.quantile(0.99)]  # display only, table not modified
            ax.set_xlabel(f"{col} (clipped at p99 for display only)")
        else:
            ax.set_xlabel(col)
        sns.histplot(data, bins=60, ax=ax, color="#4C72B0")
        ax.set_title(col)
    fig.suptitle("Part 3 — Distribution of major financial/demographic variables", y=1.02)
    fig.tight_layout()
    return save(fig, out_dir, "04_financial_variable_distributions")


def fig_target_vs_feature(df, out_dir):
    train = df[df[SPLIT_COLUMN] == True].copy()  # noqa: E712
    cols = ["ext_source_mean", "age_years", "cc_avg_utilization", "annuity_to_income_ratio"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    for ax, col in zip(axes, cols):
        plot_df = train[[col, LABEL_COLUMN]].dropna()
        plot_df[LABEL_COLUMN] = plot_df[LABEL_COLUMN].astype(int)
        sns.boxplot(data=plot_df, x=LABEL_COLUMN, y=col, ax=ax, showfliers=False,
                    hue=LABEL_COLUMN, palette=["#4C72B0", "#C44E52"], legend=False)
        ax.set_title(col)
        ax.set_xlabel("TARGET")
    fig.suptitle("Part 5 — TARGET=0 vs TARGET=1: strongest-association numeric features (outliers hidden for readability)", y=1.05)
    fig.tight_layout()
    return save(fig, out_dir, "05_target_vs_feature_boxplots")


def fig_categorical_default_rate(df, out_dir):
    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    overall = train[LABEL_COLUMN].mean() * 100
    cols = ["name_education_type", "name_income_type", "code_gender", "name_family_status"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    for ax, col in zip(axes.flat, cols):
        grp = train.groupby(col)[LABEL_COLUMN].agg(["count", "mean"])
        grp = grp[grp["count"] >= 30].sort_values("mean", ascending=False)
        rates = grp["mean"] * 100
        ax.barh(rates.index.astype(str), rates.values, color="#55A868")
        ax.axvline(overall, color="black", linestyle="--", label=f"overall {overall:.2f}%")
        ax.set_xlabel("Default rate (%)")
        ax.set_title(col)
        ax.legend(fontsize=9)
    fig.suptitle("Part 5 — Default rate by categorical variable (train only)", y=1.02)
    fig.tight_layout()
    return save(fig, out_dir, "06_categorical_default_rates")


def fig_correlation_heatmap(corr_matrix: pd.DataFrame, association_top, out_dir, top_n=30):
    top_cols = [r["column"] for r in association_top[:top_n]]
    top_cols = [c for c in top_cols if c in corr_matrix.columns]
    sub = corr_matrix.loc[top_cols, top_cols]
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(sub, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax,
                xticklabels=True, yticklabels=True, cbar_kws={"label": "Pearson r"})
    ax.set_title(f"Part 6 — Correlation heatmap: top {len(top_cols)} features by |association with TARGET|")
    fig.tight_layout()
    return save(fig, out_dir, "07_correlation_heatmap")


def fig_outlier_distributions(df, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    s = df["inst_payment_completion_ratio"].dropna()
    axes[0].hist(s.clip(upper=3), bins=80, color="#4C72B0")
    axes[0].axvline(1.0, color="red", linestyle="--", label="ratio = 1 (fully paid)")
    axes[0].set_title("inst_payment_completion_ratio\n(clipped at 3 for display; raw max=%.2f)" % s.max())
    axes[0].legend()

    s2 = df["cc_max_utilization"].dropna()
    axes[1].hist(s2.clip(upper=5), bins=80, color="#DD8452")
    axes[1].axvline(1.0, color="red", linestyle="--", label="utilization = 1 (at limit)")
    axes[1].set_title("cc_max_utilization\n(clipped at 5 for display; raw max=%.2f)" % s2.max())
    axes[1].legend()

    s3 = df["amt_income_total"].dropna()
    axes[2].hist(np.log1p(s3), bins=80, color="#55A868")
    axes[2].set_title("log1p(amt_income_total)\n(raw is heavily right-skewed, see OUTLIER_ANALYSIS.md)")

    fig.suptitle("Part 7 — Outlier / skew diagnostics (raw feature table NOT modified)", y=1.04)
    fig.tight_layout()
    return save(fig, out_dir, "08_outlier_distributions")


def fig_safe_vs_ablation(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (safe_col, abl_col) in zip(axes, BUREAU_BALANCE_PAIRS):
        both = df[[safe_col, abl_col]].dropna()
        sample = both.sample(n=min(20000, len(both)), random_state=42)
        ax.scatter(sample[safe_col], sample[abl_col], alpha=0.15, s=8, color="#4C72B0")
        lims = [min(sample[safe_col].min(), sample[abl_col].min()), max(sample[safe_col].max(), sample[abl_col].max())]
        ax.plot(lims, lims, color="red", linestyle="--", label="y = x (identical)")
        ax.set_xlabel(safe_col)
        ax.set_ylabel(abl_col)
        ax.legend()
        ax.set_title(f"{safe_col} vs {abl_col}")
    fig.suptitle("Part 9 — SAFE (MONTHS_BALANCE<0) vs ABLATION (<=0) bureau_balance features", y=1.03)
    fig.tight_layout()
    return save(fig, out_dir, "09_safe_vs_ablation")


def run():
    cfg = load_config()
    logger = get_logger(__name__, cfg.logs_dir)
    out_dir = cfg.reports_dir / "phase_3" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    con = get_duckdb_connection(cfg)
    df = con.execute("SELECT * FROM applicant_features").df()
    con.close()

    summary = json.loads((cfg.data_interim / "phase3_eda_summary.json").read_text())
    missing_df = pd.read_csv(cfg.data_interim / "missingness_summary.csv")
    corr_matrix = pd.read_csv(cfg.data_interim / "correlation_matrix.csv", index_col=0)

    figures = []
    figures.append(fig_target_distribution(df, out_dir)); logger.info("Saved figure 01")
    figures.append(fig_missingness_ranking(missing_df, out_dir)); logger.info("Saved figure 02")
    figures.append(fig_missingness_heatmap(df, missing_df, out_dir)); logger.info("Saved figure 03")
    figures.append(fig_financial_distributions(df, out_dir)); logger.info("Saved figure 04")
    figures.append(fig_target_vs_feature(df, out_dir)); logger.info("Saved figure 05")
    figures.append(fig_categorical_default_rate(df, out_dir)); logger.info("Saved figure 06")
    figures.append(fig_correlation_heatmap(corr_matrix, summary["association_top20_pointbiserial"], out_dir)); logger.info("Saved figure 07")
    figures.append(fig_outlier_distributions(df, out_dir)); logger.info("Saved figure 08")
    figures.append(fig_safe_vs_ablation(df, out_dir)); logger.info("Saved figure 09")

    logger.info("Wrote %d figures to %s", len(figures), out_dir)
    return [str(f) for f in figures]


if __name__ == "__main__":
    paths = run()
    for p in paths:
        print(p)
