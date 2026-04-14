"""
aviationEDA.py — Aviation Safety Exploratory Data Analysis
===========================================================
Reads all CSV files from extractedData/, merges, cleans, pre-processes,
produces three publication-grade visualizations, writes a text summary,
and saves the cleaned dataset to cleanedData/data.csv.

Outputs
-------
    edaVisuals/
    ├── fig02_phase_of_flight.png
    ├── fig09_narrative_length.png
    ├── fig14_wordcloud_all.png
    └── results.txt

    cleanedData/
    └── data.csv
"""

import os
import re
import warnings
import logging
import glob
from pathlib import Path
from io import StringIO

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from wordcloud import WordCloud, STOPWORDS

from config import EDA_CONFIG, VIZ_STYLE

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(
            Path(EDA_CONFIG["visuals_dir"]) / "eda.log", encoding="utf-8"
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Apply global matplotlib style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update(VIZ_STYLE["rc_params"])

PALETTE   = VIZ_STYLE["palette"]
ACCENT    = VIZ_STYLE["accent"]
WARN      = VIZ_STYLE["warn"]
NEUTRAL   = VIZ_STYLE["neutral"]
LIGHT_BG  = VIZ_STYLE["light_bg"]
DPI       = EDA_CONFIG["figure_dpi"]

VISUALS_DIR = Path(EDA_CONFIG["visuals_dir"])
VISUALS_DIR.mkdir(parents=True, exist_ok=True)


def savefig(name: str) -> None:
    path = VISUALS_DIR / name
    plt.savefig(path, dpi=DPI, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close("all")
    logger.info(f"  ✓ saved → {path.name}  ({path.stat().st_size // 1024} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD & MERGE
# ─────────────────────────────────────────────────────────────────────────────
def load_and_merge() -> pd.DataFrame:
    input_dir = Path(EDA_CONFIG["input_dir"])
    patterns  = [
        str(input_dir / "aviation_safety_*.csv"),
        str(input_dir / "labeled_aviation_reports_*.csv"),
        str(input_dir / "batch_*.csv"),
    ]

    files: list[Path] = []
    for pat in patterns:
        files.extend(Path(p) for p in sorted(glob.glob(pat)))

    # De-duplicate by name (prefer aviation_safety_YYYY over batch files)
    seen_names: set = set()
    unique_files: list[Path] = []
    for f in files:
        if f.name not in seen_names:
            seen_names.add(f.name)
            unique_files.append(f)

    if not unique_files:
        raise FileNotFoundError(
            f"No CSV files found in {input_dir}.\n"
            "Run reportScraper.py first or place source CSVs in extractedData/."
        )

    logger.info(f"Loading {len(unique_files)} file(s) from {input_dir} …")
    dfs = []
    for f in unique_files:
        try:
            tmp = pd.read_csv(f, encoding="utf-8", low_memory=False)
            dfs.append(tmp)
            logger.info(f"  {f.name}: {len(tmp):,} rows")
        except Exception as e:
            logger.warning(f"  Could not load {f.name}: {e}")

    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Merged shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  CLEAN & PRE-PROCESS
# ─────────────────────────────────────────────────────────────────────────────
def parse_fatalities(val) -> int:
    if pd.isna(val) or str(val).strip() in ("", "nan"):
        return 0
    return sum(int(n) for n in re.findall(r"\d+", str(val)))


def extract_country(loc: str) -> str:
    if pd.isna(loc) or " -" not in str(loc):
        return "Unknown"
    return str(loc).split(" -")[-1].strip()


def clean_and_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Cleaning and pre-processing …")

    # ── Drop duplicates ──────────────────────────────────────────────────
    before = len(df)
    df.drop_duplicates(
        subset=["Date", "Registration", "narrative"], keep="first", inplace=True
    )
    df.reset_index(drop=True, inplace=True)
    logger.info(f"  Duplicates removed: {before - len(df):,}")

    # ── Drop empty narratives ────────────────────────────────────────────
    df["narrative"] = df["narrative"].fillna("").astype(str).str.strip()
    min_words = EDA_CONFIG["min_words"]
    df = df[df["narrative"].str.split().str.len() >= min_words].copy()
    df.reset_index(drop=True, inplace=True)
    logger.info(f"  Rows after narrative filter (≥{min_words} words): {len(df):,}")

    # ── Parse date ───────────────────────────────────────────────────────
    df["date_parsed"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["year"]        = df["date_parsed"].dt.year
    df["month"]       = df["date_parsed"].dt.month

    # ── Fatalities ───────────────────────────────────────────────────────
    df["fatalities"] = df["Fat."].apply(parse_fatalities)
    df["fatal_flag"] = (df["fatalities"] > 0).astype(int)

    # ── Country ──────────────────────────────────────────────────────────
    if "location_detailed" in df.columns:
        df["country"] = df["location_detailed"].apply(extract_country)
    else:
        df["country"] = "Unknown"

    # ── Phase / Nature ───────────────────────────────────────────────────
    for col in ("phase", "nature"):
        if col in df.columns:
            df[col] = (
                df[col].fillna("Unknown").astype(str).str.strip()
                .replace("", "Unknown")
            )
        else:
            df[col] = "Unknown"

    # ── Narrative metrics ─────────────────────────────────────────────────
    df["word_count"]     = df["narrative"].str.split().str.len()
    df["char_count"]     = df["narrative"].str.len()
    df["sentence_count"] = df["narrative"].apply(
        lambda x: len(
            [s for s in re.split(r"(?<=[.!?])\s+", x.strip()) if s.strip()]
        )
    )
    df["token_est"] = (df["char_count"] / 4).astype(int)

    logger.info(f"  Final clean shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def fig02_phase_of_flight(df: pd.DataFrame) -> None:
    """Phase of Flight — 3-panel horizontal bar chart."""
    logger.info("[FIG 02] Phase of Flight …")

    phase_cnt   = df["phase"].value_counts()
    phase_fat   = df.groupby("phase")["fatalities"].sum().reindex(phase_cnt.index)
    phase_frate = df.groupby("phase")["fatal_flag"].mean().reindex(phase_cnt.index) * 100

    n = len(phase_cnt)
    fig, axes = plt.subplots(1, 3, figsize=(18, max(6, n * 0.55)))
    fig.suptitle(
        "Occurrence Distribution and Fatality Profile by Phase of Flight",
        fontsize=14, fontweight="bold", y=1.01,
    )

    panel_specs = [
        (axes[0], phase_cnt,   "A — Incident Count",        plt.cm.Blues_r,  "{:,}",   "Number of Reports"),
        (axes[1], phase_fat,   "B — Total Fatalities",       plt.cm.Reds_r,   "{:,.0f}","Total Fatalities"),
        (axes[2], phase_frate, "C — Fatal Incident Rate (%)",plt.cm.Oranges_r,"{:.1f}%","Fatal Incident Rate (%)"),
    ]

    for ax, series, title, cmap, fmt, xlabel in panel_specs:
        colors = cmap(np.linspace(0.2, 0.75, len(series)))
        bars   = ax.barh(series.index, series.values, color=colors,
                         edgecolor="white", linewidth=0.4, height=0.65)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=9)

        max_val = series.values.max() if len(series) > 0 else 1
        offset  = max_val * 0.01
        for bar, val in zip(bars, series.values):
            if val > 0:
                ax.text(
                    bar.get_width() + offset,
                    bar.get_y() + bar.get_height() / 2,
                    fmt.format(val),
                    va="center", fontsize=8,
                )
        ax.set_xlim(right=max_val * 1.18)
        ax.grid(axis="x", alpha=VIZ_STYLE["grid_alpha"], linestyle="--")

    plt.tight_layout()
    savefig("fig02_phase_of_flight.png")


def fig09_narrative_length(df: pd.DataFrame) -> None:
    """Narrative Length — 2×2 histogram + KDE panels."""
    logger.info("[FIG 09] Narrative Length Distributions …")

    metrics = [
        ("word_count",     "Word Count",       ACCENT,    "A"),
        ("sentence_count", "Sentence Count",   PALETTE[2],"B"),
        ("char_count",     "Character Count",  PALETTE[4],"C"),
        ("token_est",      "Estimated Tokens", PALETTE[3],"D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Narrative Length Distribution Analysis",
        fontsize=14, fontweight="bold",
    )

    for ax, (col, label, color, letter) in zip(axes.flat, metrics):
        data = df[col].dropna()
        clip = data.quantile(0.995)
        data_clipped = data.clip(upper=clip)

        ax.hist(
            data_clipped, bins=60, color=color, alpha=0.70,
            edgecolor="white", density=True, label="Density",
        )
        # KDE
        try:
            kde   = stats.gaussian_kde(data_clipped)
            kde_x = np.linspace(0, clip, 300)
            ax.plot(kde_x, kde(kde_x), color=NEUTRAL, lw=2, label="KDE")
        except np.linalg.LinAlgError:
            pass

        med = data.median()
        mn  = data.mean()
        ax.axvline(med, color=WARN,      ls="--", lw=1.5, label=f"Median = {med:.0f}")
        ax.axvline(mn,  color=PALETTE[8],ls="-.", lw=1.5, label=f"Mean = {mn:.0f}")

        ax.set_title(f"{letter} — {label}", fontsize=11, fontweight="bold")
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Density",         fontsize=10)
        ax.set_xlim(left=0, right=clip)
        ax.legend(fontsize=8)
        ax.grid(alpha=VIZ_STYLE["grid_alpha"], linestyle="--")

    plt.tight_layout()
    savefig("fig09_narrative_length.png")


def fig14_wordcloud(df: pd.DataFrame) -> None:
    """Word Cloud — all narrative text."""
    logger.info("[FIG 14] Word Cloud …")

    STOP = set(STOPWORDS) | {
        "aircraft", "flight", "plane", "airport", "the", "and", "of", "to",
        "in", "a", "was", "that", "were", "had", "for", "on", "at", "with",
        "as", "an", "from", "by", "it", "its", "be", "is", "or", "are",
        "not", "this", "which", "have", "has", "after", "also", "into",
        "during", "when", "would", "been", "one", "than", "about", "more",
        "but", "no", "so", "then", "time", "while", "did", "all", "their",
        "they", "he", "she", "we", "you", "will", "could", "upon", "there",
        "said", "other", "two", "three", "first", "both", "due",
        "crew", "pilot", "captain", "officer", "left", "right", "runway",
        "landing", "takeoff", "approach", "altitude", "speed", "engine",
        "gear", "airspeed",
    }

    text = " ".join(df["narrative"].dropna().str.lower().values)
    text = re.sub(r"[^a-z\s]", " ", text)

    cfg = EDA_CONFIG
    wc = WordCloud(
        width           = cfg["wordcloud_width"],
        height          = cfg["wordcloud_height"],
        background_color= "white",
        stopwords       = STOP,
        max_words       = cfg["wordcloud_max_words"],
        colormap        = cfg["wordcloud_colormap"],
        prefer_horizontal= 0.70,
        collocations    = False,
        min_font_size   = 8,
        max_font_size   = 180,
        random_state    = 42,
    ).generate(text)

    n = len(df)
    y_range = f"{int(df['year'].min())}–{int(df['year'].max())}" if "year" in df.columns else ""
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(
        f"Word Cloud — Aviation Incident Narratives {y_range}\n{n:,} Reports",
        fontsize=16, fontweight="bold", pad=15,
    )
    plt.tight_layout()
    savefig("fig14_wordcloud_all.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  RESULTS TEXT SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
def write_results_txt(df: pd.DataFrame) -> None:
    results_path = Path(EDA_CONFIG["results_file"])
    year_min = int(df["year"].min()) if "year" in df.columns else "N/A"
    year_max = int(df["year"].max()) if "year" in df.columns else "N/A"

    lines = [
        "=" * 70,
        "  AVIATION SAFETY DATASET — EDA RESULTS SUMMARY",
        "=" * 70,
        "",
        f"  Dataset span     : {year_min} – {year_max}",
        f"  Total records    : {len(df):,}",
        f"  Fatal incidents  : {df['fatal_flag'].sum():,}  "
        f"({df['fatal_flag'].mean()*100:.1f}%)",
        f"  Total fatalities : {df['fatalities'].sum():,}",
        f"  Max (1 event)    : {df['fatalities'].max():,}",
        "",
        "─" * 70,
        "  NARRATIVE STATISTICS",
        "─" * 70,
    ]

    for col, label in [
        ("word_count",     "Word count "),
        ("sentence_count", "Sentence ct"),
        ("char_count",     "Char count "),
        ("token_est",      "Token est  "),
    ]:
        s = df[col]
        lines.append(
            f"  {label}  mean={s.mean():>8.1f}  "
            f"median={s.median():>7.0f}  "
            f"min={s.min():>5.0f}  max={s.max():>7.0f}"
        )

    lines += [
        "",
        "─" * 70,
        "  PHASE OF FLIGHT (top 8)",
        "─" * 70,
    ]
    for ph, cnt in df["phase"].value_counts().head(8).items():
        lines.append(f"  {ph:<30} {cnt:>5,}")

    lines += [
        "",
        "─" * 70,
        "  NATURE OF OPERATION (top 8)",
        "─" * 70,
    ]
    for nat, cnt in df["nature"].value_counts().head(8).items():
        lines.append(f"  {nat:<45} {cnt:>5,}")

    lines += [
        "",
        "─" * 70,
        "  TOP 10 COUNTRIES BY INCIDENTS",
        "─" * 70,
    ]
    geo = df[df["country"] != "Unknown"]["country"].value_counts().head(10)
    for country, cnt in geo.items():
        lines.append(f"  {country:<40} {cnt:>5,}")

    lines += ["", "=" * 70]

    with open(results_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info(f"  ✓ results.txt → {results_path}")
    print("\n".join(lines))


# ─────────────────────────────────────────────────────────────────────────────
# 5.  SAVE CLEANED DATA
# ─────────────────────────────────────────────────────────────────────────────
def save_cleaned(df: pd.DataFrame) -> None:
    out_path = Path(EDA_CONFIG["output_data_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info(
        f"  ✓ Cleaned data → {out_path}  "
        f"({len(df):,} rows × {len(df.columns)} cols)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    logger.info("=" * 60)
    logger.info("  Aviation Safety EDA — start")
    logger.info("=" * 60)

    # 1. Load & merge
    df_raw = load_and_merge()

    # 2. Clean
    df = clean_and_preprocess(df_raw)

    # 3. Figures
    requested = set(EDA_CONFIG.get("figures", []))
    if "fig02_phase" in requested:
        fig02_phase_of_flight(df)
    if "fig09_narrative_length" in requested:
        fig09_narrative_length(df)
    if "fig14_wordcloud" in requested:
        fig14_wordcloud(df)

    # 4. Results summary
    write_results_txt(df)

    # 5. Save cleaned dataset
    save_cleaned(df)

    logger.info("=" * 60)
    logger.info("  EDA complete.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
