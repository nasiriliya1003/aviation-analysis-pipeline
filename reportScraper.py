"""
reportScraper.py — Aviation Safety Network (ASN) Data Scraper
==============================================================
Scrapes incident/accident reports from https://aviation-safety.net/database/
for a user-specified year range and saves them to the extractedData/ directory.

Usage
-----
    # Use year range from config.py
    python reportScraper.py

    # Override year range via CLI
    python reportScraper.py --start 2010 --end 2023

    # Force re-scrape already completed years
    python reportScraper.py --start 2010 --end 2023 --force

Output
------
    extractedData/
    ├── aviation_safety_2000.csv   (per-year files)
    ├── aviation_safety_2001.csv
    ├── ...
    ├── batch_000.csv              (cumulative batches of 1000 records)
    ├── batch_001.csv
    └── scraper_checkpoint.json    (resume state)
"""

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from config import SCRAPER_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(
            Path(SCRAPER_CONFIG["output_dir"]) / "scraper.log",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
ASN_BASE   = SCRAPER_CONFIG["base_url"].rstrip("/")
DATA_DIR   = Path(SCRAPER_CONFIG["output_dir"])
CHKPT_FILE = Path(SCRAPER_CONFIG["checkpoint_file"])
BATCH_SIZE = SCRAPER_CONFIG["batch_size"]

COLUMNS = [
    "Date", "Type", "Registration", "Operator", "Fat.", "Location",
    "narrative", "sources", "phase", "nature",
    "departure_airport", "destination_airport",
    "country", "location_detailed",
]


# ─────────────────────────────────────────────────────────────────────────────
# Scraper Class
# ─────────────────────────────────────────────────────────────────────────────
class AviationSafetyNetScraper:
    """
    Scrapes accident/incident reports from Aviation Safety Network.

    Supports:
    - Per-year CSV output
    - Cumulative batch CSV output (every BATCH_SIZE records)
    - JSON checkpoint for interrupted resume
    - Configurable delays & retry logic
    """

    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": SCRAPER_CONFIG["user_agent"]}
        )
        self._timeout   = SCRAPER_CONFIG["timeout"]
        self._delay     = SCRAPER_CONFIG["request_delay"]
        self._max_retry = SCRAPER_CONFIG["max_retries"]
        self._min_narr  = SCRAPER_CONFIG["min_narrative_len"]

    # ── Checkpoint helpers ──────────────────────────────────────────────────

    def _load_checkpoint(self) -> Dict:
        if CHKPT_FILE.exists():
            try:
                with open(CHKPT_FILE, "r") as f:
                    chk = json.load(f)
                logger.info(
                    f"Checkpoint loaded — completed years: {chk.get('completed_years', [])}"
                )
                return chk
            except json.JSONDecodeError:
                logger.warning("Corrupt checkpoint — starting fresh.")
        return {"completed_years": [], "total_records": 0}

    def _save_checkpoint(self, chk: Dict) -> None:
        with open(CHKPT_FILE, "w") as f:
            json.dump(chk, f, indent=2)

    # ── HTTP helpers ────────────────────────────────────────────────────────

    def _get(self, url: str) -> Optional[BeautifulSoup]:
        """GET a URL with retry logic; return BeautifulSoup or None."""
        for attempt in range(1, self._max_retry + 1):
            try:
                resp = self.session.get(url, timeout=self._timeout)
                resp.raise_for_status()
                return BeautifulSoup(resp.content, "html.parser")
            except requests.exceptions.HTTPError as e:
                if resp.status_code == 404:
                    return None
                logger.warning(f"HTTP {resp.status_code} on {url} (attempt {attempt})")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Request error {e} on {url} (attempt {attempt})")
            time.sleep(self._delay * attempt)
        logger.error(f"All {self._max_retry} attempts failed for {url}")
        return None

    # ── Page-count detection ─────────────────────────────────────────────────

    def _get_page_count(self, year: int) -> int:
        soup = self._get(f"{ASN_BASE}/year/{year}")
        if soup is None:
            return 0
        pager = soup.find("div", class_="pagenumbers")
        if not pager:
            # Check if there is any table with data
            table = soup.find("table")
            return 1 if table else 0
        nums = [
            int(m.group(1))
            for a in pager.find_all("a")
            if (m := re.search(r"/(\d+)$", a.get("href", "")))
        ]
        return max(nums) if nums else 1

    # ── Listing page parser ─────────────────────────────────────────────────

    def _parse_listing_page(self, year: int, page: int) -> List[Dict]:
        url = (
            f"{ASN_BASE}/year/{year}"
            if page == 1
            else f"{ASN_BASE}/year/{year}/{page}"
        )
        soup = self._get(url)
        if soup is None:
            return []

        table = soup.find("table")
        if not table:
            return []

        records = []
        for row in table.find_all("tr")[1:]:          # skip header row
            cols = row.find_all("td")
            if len(cols) < 6:
                continue

            entry: Dict[str, Any] = {
                "Date"        : cols[0].get_text(strip=True),
                "Type"        : cols[1].get_text(strip=True),
                "Registration": cols[2].get_text(strip=True),
                "Operator"    : cols[3].get_text(strip=True),
                "Fat."        : cols[4].get_text(strip=True),
                "Location"    : cols[5].get_text(strip=True),
            }

            # Follow detail link
            link_tag = cols[0].find("a")
            if link_tag:
                href = link_tag.get("href", "")
                if href.startswith("/"):
                    href = "https://aviation-safety.net" + href
                entry.update(self._scrape_detail(href))
            else:
                entry.update(self._empty_detail())

            records.append(entry)

        time.sleep(self._delay)
        return records

    # ── Detail page parser ──────────────────────────────────────────────────

    @staticmethod
    def _empty_detail() -> Dict:
        return {
            "narrative"          : "",
            "sources"            : "",
            "phase"              : "",
            "nature"             : "",
            "departure_airport"  : "",
            "destination_airport": "",
            "country"            : "",
            "location_detailed"  : "",
        }

    def _scrape_detail(self, url: str) -> Dict:
        detail = self._empty_detail()
        soup = self._get(url)
        if soup is None:
            return detail

        # ── Narrative ────────────────────────────────────────────────────
        for selector in [
            "div.sdescription", "div.desc",
            "td[colspan='2']", ".article-content",
        ]:
            for elem in soup.select(selector):
                txt = elem.get_text(separator=" ", strip=True)
                if len(txt) >= self._min_narr:
                    detail["narrative"] = txt
                    break
            if detail["narrative"]:
                break

        # If still empty try longest <p> or <span>
        if not detail["narrative"]:
            candidates = [
                t.get_text(separator=" ", strip=True)
                for t in soup.find_all(["p", "span"])
            ]
            candidates = [c for c in candidates if len(c) >= self._min_narr]
            if candidates:
                detail["narrative"] = max(candidates, key=len)

        # ── Sources ──────────────────────────────────────────────────────
        src_node = soup.find(string=re.compile(r"[Ss]ource"))
        if src_node and src_node.parent:
            hrefs = [
                a.get("href", "")
                for a in src_node.parent.find_all("a")
            ]
            detail["sources"] = "; ".join(filter(None, hrefs))

        # ── Structured fields from detail table ──────────────────────────
        FIELD_MAP = {
            "phase of flight"  : "phase",
            "nature"           : "nature",
            "departure airport": "departure_airport",
            "destination"      : "destination_airport",
            "country"          : "country",
            "location"         : "location_detailed",
        }
        for table in soup.find_all("table"):
            for row in table.find_all("tr"):
                cells = row.find_all(["th", "td"])
                if len(cells) < 2:
                    continue
                label = cells[0].get_text(strip=True).lower()
                value = cells[1].get_text(strip=True)
                for key, field in FIELD_MAP.items():
                    if key in label and not detail[field]:
                        detail[field] = value
                        break

        time.sleep(self._delay * 0.5)
        return detail

    # ── Per-year scrape ─────────────────────────────────────────────────────

    def _scrape_year(self, year: int) -> pd.DataFrame:
        page_count = self._get_page_count(year)
        if page_count == 0:
            logger.warning(f"Year {year}: no data pages found.")
            return pd.DataFrame(columns=COLUMNS)

        logger.info(f"Year {year}: {page_count} page(s) to scrape.")
        records: List[Dict] = []

        for page in tqdm(
            range(1, page_count + 1),
            desc=f"  Year {year}",
            unit="page",
            leave=False,
        ):
            records.extend(self._parse_listing_page(year, page))

        df = pd.DataFrame(records, columns=COLUMNS)

        # Save per-year file
        year_path = DATA_DIR / f"aviation_safety_{year}.csv"
        df.to_csv(year_path, index=False, encoding="utf-8")
        logger.info(f"Saved {len(df):,} records → {year_path.name}")
        return df

    # ── Batch helper ────────────────────────────────────────────────────────

    @staticmethod
    def _save_batches(df: pd.DataFrame) -> None:
        """Write cumulative data in chunks of BATCH_SIZE rows."""
        n = len(df)
        n_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
        for i in range(n_batches):
            batch = df.iloc[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]
            path = DATA_DIR / f"batch_{i:03d}.csv"
            batch.to_csv(path, index=False, encoding="utf-8")
            logger.info(f"Batch {i:03d}: {len(batch):,} records → {path.name}")

    # ── Main entry point ────────────────────────────────────────────────────

    def run(self, start_year: int, end_year: int, force: bool = False) -> None:
        """
        Scrape all years in [start_year, end_year].

        Parameters
        ----------
        start_year : int
        end_year   : int
        force      : bool  — if True, re-scrape already completed years
        """
        chk = self._load_checkpoint()
        done = set() if force else set(chk.get("completed_years", []))

        years = list(range(start_year, end_year + 1))
        all_dfs: List[pd.DataFrame] = []

        # Load any already-scraped per-year files for batch reconstruction
        for yr in sorted(done):
            p = DATA_DIR / f"aviation_safety_{yr}.csv"
            if p.exists():
                all_dfs.append(pd.read_csv(p, low_memory=False))

        logger.info(
            f"Scraping years {start_year}–{end_year}  "
            f"({len(years)} years, {len(done)} already done)"
        )

        for year in tqdm(years, desc="Years", unit="year"):
            if year in done:
                logger.info(f"Year {year}: already completed, skipping.")
                continue

            try:
                df_year = self._scrape_year(year)
            except Exception as exc:
                logger.error(f"Year {year} failed: {exc}", exc_info=True)
                continue

            all_dfs.append(df_year)
            done.add(year)
            chk["completed_years"] = sorted(done)
            chk["total_records"]   = sum(len(d) for d in all_dfs)
            self._save_checkpoint(chk)

        # Final cumulative save
        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            combined.sort_values("Date", inplace=True, ignore_index=True)
            self._save_batches(combined)
            logger.info(
                f"\n{'='*60}\n"
                f"  Scraping complete!\n"
                f"  Total records : {len(combined):,}\n"
                f"  Years covered : {start_year}–{end_year}\n"
                f"  Output dir    : {DATA_DIR}\n"
                f"{'='*60}"
            )
        else:
            logger.warning("No records collected.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape Aviation Safety Network incident reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--start", type=int,
        default=SCRAPER_CONFIG["start_year"],
        help="First year to scrape (inclusive).",
    )
    parser.add_argument(
        "--end", type=int,
        default=SCRAPER_CONFIG["end_year"],
        help="Last year to scrape (inclusive).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-scrape years that are already in the checkpoint.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.start > args.end:
        raise ValueError(f"--start ({args.start}) must be ≤ --end ({args.end})")
    scraper = AviationSafetyNetScraper()
    scraper.run(start_year=args.start, end_year=args.end, force=args.force)
