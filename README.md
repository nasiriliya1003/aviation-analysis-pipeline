# Aviation Safety Analysis Pipeline

A fully reproducible, end-to-end pipeline for scraping, cleaning, labeling,
and classifying aviation accident narratives using the ICAO ADREP taxonomy
and four transformer models.

---

## Project Structure

```
aviation-analysis-pipeline/
│
├── config.py              ← Single configuration file for all scripts
├── reportScraper.py       ← Step 1 — Scrape Aviation Safety Network
├── aviationEDA.py         ← Step 2 — Merge, clean, EDA, save cleaned data
├── llmLabeler.py          ← Step 3 — LLM-based ICAO labeling (with resume)
├── bertsExperiment.py     ← Step 4 — Train & evaluate 4 BERT variants
├── icaoTaxonomy.json      ← ICAO ADREP occurrence category definitions
├── requirements.txt
│
├── extractedData/         ← Raw scraped CSVs (created by reportScraper.py)
├── cleanedData/
│   ├── data.csv           ← Cleaned merged dataset (aviationEDA.py output)
│   └── aviaData.csv       ← Labeled dataset (llmLabeler.py output)
├── edaVisuals/            ← EDA figures + results.txt (aviationEDA.py)
└── modelResults/          ← Per-model & comparison figures (bertsExperiment.py)
```

---

## Setup

```bash
# 1. Clone / download the repository
git clone <repo_url>
cd aviation-analysis-pipeline

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Set your OpenAI-compatible API key (required for Step 3):

```bash
export OPENAI_API_KEY="your-api-key-here"
# Optional: override base URL
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

---

## Running the Pipeline

### Step 1 — Scrape Data

```bash
# Use default years from config.py (2000–2025)
python reportScraper.py

# Override year range
python reportScraper.py --start 2015 --end 2023

# Force re-scrape completed years
python reportScraper.py --start 2015 --end 2023 --force
```

Outputs saved to `extractedData/`:
- `aviation_safety_YYYY.csv` — one file per year
- `batch_NNN.csv` — cumulative batches of 1000 records
- `scraper_checkpoint.json` — resume state

---

### Step 2 — EDA

```bash
python aviationEDA.py
```

Outputs:
- `edaVisuals/fig02_phase_of_flight.png`
- `edaVisuals/fig09_narrative_length.png`
- `edaVisuals/fig14_wordcloud_all.png`
- `edaVisuals/results.txt`
- `cleanedData/data.csv`

---

### Step 3 — LLM Labeling

```bash
python llmLabeler.py
```

- Reads `cleanedData/data.csv`
- Labels each row with an ICAO category using the configured LLM
- **Safe to interrupt** — resumes from last checkpoint on restart
- Appends results to `cleanedData/aviaData.csv`

---

### Step 4 — BERT Experiments

```bash
python bertsExperiment.py
```

Trains four models sequentially (requires GPU for practical speed):
1. `bert-base-uncased`
2. `roberta-base`
3. `distilbert-base-uncased`
4. `allenai/longformer-base-4096`

Per-model outputs in `modelResults/{model_name}/visualizations/`:
| File | Description |
|------|-------------|
| `fig_01_train_val_curves.png` | Loss & accuracy per epoch |
| `fig_02_correct_vs_incorrect.png` | Correct vs incorrect per class |
| `fig_03_accuracy_per_class.png` | Per-class accuracy (sorted) |
| `classification_report.txt` | Sklearn classification report |
| `metrics.json` | All numeric metrics |
| `predictions.csv` | Row-level predictions |

Comparison outputs in `modelResults/comparison/`:
| File | Description |
|------|-------------|
| `fig_cmp_01_metrics_table.png` | Summary table (all 6 metrics) |
| `fig_cmp_02_training_curves.png` | Training & validation loss overlay |
| `fig_cmp_03_metrics_bars.png` | Grouped bar chart |
| `comparison_results.csv` | Machine-readable comparison table |

---

## Configuration

All settings are centralized in **`config.py`** — edit once, affects all scripts:

| Section | Key settings |
|---------|-------------|
| `SCRAPER_CONFIG` | Year range, output dir, request delay |
| `EDA_CONFIG` | Input dir, output paths, min word count |
| `LABELER_CONFIG` | Model, API URL, confidence threshold, batch size |
| `BERT_CONFIG` | Models list, hyperparameters, split ratios |
| `VIZ_STYLE` | Color palette, DPI, font settings |

---

## Reproducibility

- All random seeds set via `BERT_CONFIG["random_seed"]` (default: 42)
- Same train/val/test split across all 4 models
- Identical hyperparameters for all models (configurable in `BERT_CONFIG`)
- LLM labeler checkpoint allows exact resume without re-labeling

---

## Citation

If you use this pipeline, please cite:

```
@misc{aviation_pipeline_2025,
  title  = {Aviation Safety Classification Pipeline},
  year   = {2025},
  note   = {Data sourced from Aviation Safety Network (aviation-safety.net)},
}
```
