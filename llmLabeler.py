"""
llmLabeler.py — ICAO Taxonomy LLM Labeler
==========================================
Reads cleanedData/data.csv, labels every row with an ICAO occurrence
category using the LLM API, and appends results to cleanedData/aviaData.csv.

Features
--------
- Full checkpoint support: safe to interrupt and resume at any time
- Batch flushing: writes to disk every BATCH_SIZE rows
- Structured JSON validation of LLM output
- Confidence filtering with fallback to OTHR
- Exponential back-off on API errors

Output columns added
--------------------
    category_code          : ICAO occurrence code  (e.g. "LOC-I")
    category_name          : Full ICAO name
    confidence_score       : 0.0–1.0 float
    classification_reason  : Free-text justification from model
"""

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, Optional

import httpx
import pandas as pd
from openai import OpenAI

from config import LABELER_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(
            Path(LABELER_CONFIG["output_file"]).parent / "labeler.log",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
INPUT_FILE   = Path(LABELER_CONFIG["input_file"])
OUTPUT_FILE  = Path(LABELER_CONFIG["output_file"])
CHKPT_FILE   = Path(LABELER_CONFIG["checkpoint_file"])
TAXONOMY_FILE= Path(LABELER_CONFIG["taxonomy_file"])

BATCH_SIZE   = LABELER_CONFIG["batch_size"]
CONF_THRESH  = LABELER_CONFIG["confidence_threshold"]
RATE_DELAY   = LABELER_CONFIG["rate_limit_delay"]
MAX_RETRIES  = LABELER_CONFIG["max_retries"]
BASE_WAIT    = LABELER_CONFIG["retry_base_wait"]

NEW_COLS = [
    "category_code",
    "category_name",
    "confidence_score",
    "classification_reason",
]


# ─────────────────────────────────────────────────────────────────────────────
# Taxonomy loader
# ─────────────────────────────────────────────────────────────────────────────
def load_taxonomy() -> Dict:
    if not TAXONOMY_FILE.exists():
        raise FileNotFoundError(f"Taxonomy file not found: {TAXONOMY_FILE}")
    with open(TAXONOMY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def build_category_list(taxonomy: Dict) -> list:
    cats = taxonomy.get("occurrence_categories", {})
    return [
        {
            "code"       : code,
            "name"       : info.get("name", ""),
            "definition" : info.get("definition", info.get("description", ""))[:200],
            "keywords"   : info.get("labeling_keywords", [])[:8],
        }
        for code, info in cats.items()
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_checkpoint() -> Dict:
    if CHKPT_FILE.exists():
        try:
            with open(CHKPT_FILE, "r") as f:
                chk = json.load(f)
            logger.info(
                f"Checkpoint loaded — last labeled index: {chk.get('last_index', -1)}"
            )
            return chk
        except json.JSONDecodeError:
            logger.warning("Corrupt checkpoint — starting from 0.")
    return {"last_index": -1, "total_labeled": 0}


def save_checkpoint(chk: Dict) -> None:
    with open(CHKPT_FILE, "w") as f:
        json.dump(chk, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI client factory
# ─────────────────────────────────────────────────────────────────────────────
def build_client() -> OpenAI:
    api_key = os.environ.get(LABELER_CONFIG["api_key_env"], "")
    if not api_key:
        raise EnvironmentError(
            f"API key environment variable '{LABELER_CONFIG['api_key_env']}' "
            "is not set."
        )
    return OpenAI(
        api_key     = api_key,
        base_url    = LABELER_CONFIG["api_base_url"],
        http_client = httpx.Client(timeout=LABELER_CONFIG["request_timeout"]),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = (
    "You are an ICAO-certified aviation safety analyst. "
    "Classify the supplied report into exactly ONE ICAO occurrence category. "
    "Return ONLY valid JSON — no preamble, no markdown, no code fences."
)

_RESPONSE_SCHEMA = """{
  "category_code": "<ICAO code>",
  "category_name": "<full name>",
  "confidence_score": <0.0–1.0>,
  "classification_reason": "<one sentence>"
}"""


def build_prompt(report_text: str, category_list: list) -> str:
    cats_json = json.dumps(category_list, ensure_ascii=False, indent=2)
    return (
        f"ICAO OCCURRENCE CATEGORIES:\n{cats_json}\n\n"
        f"REPORT:\n{report_text}\n\n"
        f"Return JSON matching this schema:\n{_RESPONSE_SCHEMA}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# LLM call with retry
# ─────────────────────────────────────────────────────────────────────────────
def call_llm(
    client: OpenAI,
    prompt: str,
    model: str,
) -> Optional[Dict]:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model       = model,
                messages    = [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature = LABELER_CONFIG["temperature"],
                max_tokens  = LABELER_CONFIG["max_tokens"],
            )
            raw = resp.choices[0].message.content.strip()

            # Strip markdown fences if present
            raw = re.sub(r"```(?:json)?\s*", "", raw, flags=re.IGNORECASE).strip("` \n")

            # Try to parse JSON
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    return json.loads(match.group())
                raise ValueError(f"No valid JSON in: {raw[:200]}")

        except Exception as exc:
            wait = BASE_WAIT ** attempt
            logger.warning(
                f"  API attempt {attempt}/{MAX_RETRIES} failed: {exc}  "
                f"(retry in {wait:.0f}s)"
            )
            time.sleep(wait)

    logger.error("  All retries exhausted — returning None")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Build report text from a DataFrame row
# ─────────────────────────────────────────────────────────────────────────────
def row_to_text(row: pd.Series) -> str:
    parts = []
    for field, prefix in [
        ("Type",      "AIRCRAFT"),
        ("phase",     "PHASE"),
        ("Location",  "LOCATION"),
        ("nature",    "NATURE"),
        ("narrative", "NARRATIVE"),
    ]:
        val = str(row.get(field, "")).strip()
        if val and val.lower() not in ("nan", "unknown", ""):
            parts.append(f"{prefix}: {val}")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Fallback label
# ─────────────────────────────────────────────────────────────────────────────
FALLBACK = {
    "category_code"         : "UNK",
    "category_name"         : "Unknown or undetermined",
    "confidence_score"      : 0.0,
    "classification_reason" : "Classification failed or confidence below threshold",
}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LABELER
# ─────────────────────────────────────────────────────────────────────────────
def run_labeler() -> None:
    logger.info("=" * 60)
    logger.info("  Aviation LLM Labeler — start")
    logger.info("=" * 60)

    # ── Setup ──────────────────────────────────────────────────────────────
    taxonomy      = load_taxonomy()
    category_list = build_category_list(taxonomy)
    client        = build_client()
    model         = LABELER_CONFIG["model"]

    logger.info(f"  Taxonomy categories: {len(category_list)}")
    logger.info(f"  Model             : {model}")

    # ── Load input data ────────────────────────────────────────────────────
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run aviationEDA.py first."
        )
    df = pd.read_csv(INPUT_FILE, encoding="utf-8", low_memory=False)
    df["narrative"] = df["narrative"].fillna("").astype(str).str.strip()
    df = df[df["narrative"].str.split().str.len() >= 5].reset_index(drop=True)
    logger.info(f"  Input records: {len(df):,}")

    # ── Determine start index ──────────────────────────────────────────────
    chk = load_checkpoint()
    start_idx = chk.get("last_index", -1) + 1

    # Initialise output file if starting fresh
    if start_idx == 0 and not OUTPUT_FILE.exists():
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        # Write header
        out_df = df.iloc[0:0].copy()
        for col in NEW_COLS:
            out_df[col] = None
        out_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
        logger.info(f"  Created output file: {OUTPUT_FILE.name}")
    elif start_idx > 0:
        logger.info(f"  Resuming from row {start_idx:,}")

    if start_idx >= len(df):
        logger.info("  All rows already labeled. Nothing to do.")
        return

    # ── Label loop ─────────────────────────────────────────────────────────
    batch_rows = []
    total_done = chk.get("total_labeled", 0)
    remaining  = len(df) - start_idx

    logger.info(f"  Rows to label: {remaining:,}")

    for idx in range(start_idx, len(df)):
        row     = df.iloc[idx]
        text    = row_to_text(row)
        prompt  = build_prompt(text, category_list)
        result  = call_llm(client, prompt, model)

        # Validate result
        if result is None:
            label = FALLBACK.copy()
        else:
            label = {
                "category_code"        : result.get("category_code", "UNK"),
                "category_name"        : result.get("category_name", "Unknown"),
                "confidence_score"     : float(result.get("confidence_score", 0.0)),
                "classification_reason": result.get("classification_reason", ""),
            }
            # Confidence gate
            if label["confidence_score"] < CONF_THRESH:
                label["category_code"] = "UNK"
                label["category_name"] = "Unknown or undetermined"
                label["classification_reason"] = (
                    f"[low confidence: {label['confidence_score']:.2f}] "
                    + label["classification_reason"]
                )

        # Build output row
        out_row = row.to_dict()
        out_row.update(label)
        batch_rows.append(out_row)

        total_done += 1

        # Progress log every 10 rows
        if (idx - start_idx + 1) % 10 == 0 or idx == len(df) - 1:
            logger.info(
                f"  [{idx + 1:>6,}/{len(df):,}]  "
                f"{label['category_code']:<10}  "
                f"conf={label['confidence_score']:.2f}"
            )

        # Flush batch to disk
        if len(batch_rows) >= BATCH_SIZE or idx == len(df) - 1:
            pd.DataFrame(batch_rows).to_csv(
                OUTPUT_FILE,
                mode    = "a",
                header  = False,
                index   = False,
                encoding= "utf-8",
            )
            logger.info(
                f"  ✓ Flushed {len(batch_rows)} rows → {OUTPUT_FILE.name}  "
                f"(total labeled: {total_done:,})"
            )
            batch_rows = []

            # Checkpoint
            chk["last_index"]   = idx
            chk["total_labeled"] = total_done
            save_checkpoint(chk)

        time.sleep(RATE_DELAY)

    # ── Final stats ────────────────────────────────────────────────────────
    final = pd.read_csv(OUTPUT_FILE, encoding="utf-8", low_memory=False)
    dist  = final["category_code"].value_counts() if "category_code" in final.columns else pd.Series()

    logger.info("=" * 60)
    logger.info(f"  Labeling complete!  Total rows in output: {len(final):,}")
    logger.info("  Category distribution (top 15):")
    for code, cnt in dist.head(15).items():
        logger.info(f"    {code:<12}  {cnt:>5,}")
    logger.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_labeler()
