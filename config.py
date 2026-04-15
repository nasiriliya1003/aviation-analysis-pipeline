"""
config.py — Central Configuration for Aviation Safety Analysis Pipeline
========================================================================
All pipeline scripts import their settings from this single file.
Edit values here to configure the entire pipeline without touching
individual scripts.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# ROOT PATHS  (all paths are relative to the project root)
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR          = Path(__file__).parent.resolve()
EXTRACTED_DIR     = ROOT_DIR / "extractedData"
CLEANED_DIR       = ROOT_DIR / "cleanedData"
EDA_VISUALS_DIR   = ROOT_DIR / "edaVisuals"
MODEL_RESULTS_DIR = ROOT_DIR / "modelResults"

# Ensure directories exist on import
for _d in [EXTRACTED_DIR, CLEANED_DIR, EDA_VISUALS_DIR, MODEL_RESULTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. SCRAPER CONFIGURATION  (reportScraper.py)
# ─────────────────────────────────────────────────────────────────────────────
SCRAPER_CONFIG = {
    # Year range to scrape (inclusive). Override via CLI: --start 2010 --end 2020
    "start_year"      : 2000,
    "end_year"        : 2025,

    # Base URL for Aviation Safety Network database
    "base_url"        : "https://aviation-safety.net/database/",

    # Output directory for raw scraped files
    "output_dir"      : str(EXTRACTED_DIR),

    # Checkpointing: resume interrupted scrapes
    "checkpoint_file" : str(EXTRACTED_DIR / "scraper_checkpoint.json"),

    # Batch save settings: write a cumulative batch every N records
    "batch_size"      : 1000,

    # HTTP request settings
    "request_delay"   : 1.2,       # seconds between page requests (be polite)
    "timeout"         : 30,        # seconds per request
    "max_retries"     : 3,
    "user_agent"      : (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),

    # Minimum narrative length (chars) to keep a record
    "min_narrative_len": 20,
}

# ─────────────────────────────────────────────────────────────────────────────
# 2. EDA CONFIGURATION  (aviationEDA.py)
# ─────────────────────────────────────────────────────────────────────────────
EDA_CONFIG = {
    # Where to read raw yearly CSV files from
    "input_dir"       : str(EXTRACTED_DIR),

    # Where to write the cleaned, merged dataset
    "output_data_path": str(CLEANED_DIR / "data.csv"),

    # Where to save EDA visualizations and results.txt
    "visuals_dir"     : str(EDA_VISUALS_DIR),
    "results_file"    : str(EDA_VISUALS_DIR / "results.txt"),

    # Minimum narrative word count to retain a record
    "min_words"       : 5,

    # Figures to generate (subset of available)
    # Available: "fig02_phase", "fig09_narrative_length", "fig14_wordcloud"
    "figures"         : ["fig02_phase", "fig09_narrative_length", "fig14_wordcloud"],

    # Word cloud settings
    "wordcloud_max_words"   : 200,
    "wordcloud_width"       : 2400,
    "wordcloud_height"      : 1200,
    "wordcloud_colormap"    : "Blues",

    # Figure save settings
    "figure_dpi"      : 300,
    "figure_format"   : "png",
}

# ─────────────────────────────────────────────────────────────────────────────
# 3. LLM LABELER CONFIGURATION  (llmLabeler.py)
# ─────────────────────────────────────────────────────────────────────────────
LABELER_CONFIG = {
    # Input: cleaned data from EDA step
    "input_file"      : str(CLEANED_DIR / "data.csv"),

    # Output: labeled dataset (appended to; supports resume)
    "output_file"     : str(CLEANED_DIR / "aviaData.csv"),

    # Checkpoint file (tracks last labeled row index)
    "checkpoint_file" : str(CLEANED_DIR / "labeler_checkpoint.json"),

    # ICAO taxonomy file
    "taxonomy_file"   : str(ROOT_DIR / "icaoTaxonomy.json"),

    # OpenAI-compatible API settings
    # Set OPENAI_API_KEY and optionally OPENAI_BASE_URL as environment variables
    "model"           : "claude-3-7-sonnet-20250219-v1:0",
    "api_base_url"    : os.getenv("OPENAI_BASE_URL", "https://ai-gateway.andrew.cmu.edu/"),
    "api_key_env"     : "OPENAI_API_KEY",      # name of the env var holding the key

    # Labeling settings
    "batch_size"      : 50,                    # rows per checkpoint flush
    "temperature"     : 0.05,
    "max_tokens"      : 500,
    "request_timeout" : 180,
    "max_retries"     : 5,
    "retry_base_wait" : 2,                     # seconds (exponential back-off base)

    # Quality control
    "confidence_threshold": 0.60,              # discard classifications below this
    "rate_limit_delay"    : 0.3,               # seconds between API calls
}

# ─────────────────────────────────────────────────────────────────────────────
# 4. BERT EXPERIMENT CONFIGURATION  (bertsExperiment.py)
# ─────────────────────────────────────────────────────────────────────────────
BERT_CONFIG = {
    # Input: labeled data from LLM labeler
    "input_file"      : str(CLEANED_DIR / "aviaData.csv"),

    # Output directory for all model results
    "output_dir"      : str(MODEL_RESULTS_DIR),

    # Column names in aviaData.csv
    "text_column"     : "narrative",
    "label_column"    : "category_code",

    # Minimum samples per class (classes below this are dropped)
    "min_class_samples": 10,

    # Train / validation / test split ratios
    "train_ratio"     : 0.70,
    "val_ratio"       : 0.15,
    "test_ratio"      : 0.15,
    "random_seed"     : 42,

    # ── Shared hyperparameters (identical across all 4 models) ──
    "max_seq_len"     : 512,          # for BERT / RoBERTa / DistilBERT
    "longformer_seq_len": 1024,       # for Longformer (can use up to 4096)
    "batch_size"      : 16,
    "gradient_accumulation_steps": 2, # effective batch = 32
    "num_epochs"      : 5,
    "learning_rate"   : 2e-5,
    "warmup_ratio"    : 0.10,
    "weight_decay"    : 0.01,
    "fp16"            : True,         # set False if GPU does not support it
    "logging_steps"   : 50,
    "eval_steps"      : 100,
    "save_total_limit": 1,

    # ── Models to train (in order) ──
    "models": [
        {
            "id"          : "bert-base-uncased",
            "short_name"  : "BERT-base",
            "max_seq_len" : 512,
        },
        {
            "id"          : "roberta-base",
            "short_name"  : "RoBERTa-base",
            "max_seq_len" : 512,
        },
        {
            "id"          : "distilbert-base-uncased",
            "short_name"  : "DistilBERT",
            "max_seq_len" : 512,
        },
        {
            "id"          : "allenai/longformer-base-4096",
            "short_name"  : "Longformer",
            "max_seq_len" : 1024,
        },
    ],

    # Figure save settings
    "figure_dpi"      : 300,
}

# ─────────────────────────────────────────────────────────────────────────────
# 5. SHARED VISUAL STYLE  (used by aviationEDA.py and bertsExperiment.py)
# ─────────────────────────────────────────────────────────────────────────────
VIZ_STYLE = {
    "palette"    : ["#1B3A6B", "#2E86AB", "#A23B72", "#F18F01", "#C73E1D",
                    "#3B1F2B", "#44BBA4", "#E94F37", "#393E41", "#F5A623"],
    "accent"     : "#1B3A6B",
    "warn"       : "#C73E1D",
    "neutral"    : "#393E41",
    "light_bg"   : "#F7F9FC",
    "grid_alpha" : 0.25,
    "dpi"        : 300,

    # rc params applied globally
    "rc_params"  : {
        "font.family"       : "DejaVu Sans",
        "font.size"         : 11,
        "axes.titlesize"    : 13,
        "axes.titleweight"  : "bold",
        "axes.labelsize"    : 11,
        "axes.spines.top"   : False,
        "axes.spines.right" : False,
        "axes.facecolor"    : "#F7F9FC",
        "figure.facecolor"  : "white",
        "xtick.labelsize"   : 9,
        "ytick.labelsize"   : 9,
        "legend.fontsize"   : 9,
        "legend.framealpha" : 0.85,
        "savefig.dpi"       : 300,
    },
}
