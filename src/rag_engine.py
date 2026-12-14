"""FAISS vector search + multi-provider LLM RAG engine for the Energy Assistant.

Architecture:
- Embeddings: sentence-transformers (`all-MiniLM-L6-v2`)
- Vector Store: faiss-cpu (`IndexFlatL2`) persisted to `vector_store/`
- LLM Routing: Groq (Primary) -> OpenRouter (Fallback) -> Gemini (Optional, off by default)
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import requests
from dotenv import load_dotenv

# Keep Hugging Face model loading quiet and proxy-safe by default.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

for _logger_name in ("sentence_transformers", "transformers", "huggingface_hub", "onnxruntime"):
    logging.getLogger(_logger_name).setLevel(logging.ERROR)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = PROJECT_ROOT / "vector_store"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MAX_QUERY_CHARS = 1000

# Load .env from project root if present (no-op in cloud environments using secret vars)
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for an OpenAI-compatible chat completions provider."""

    name: str
    api_key_env: str
    model_env: str
    default_model: str
    fallback_models: tuple[str, ...]
    endpoint: str
    extra_headers: dict[str, str]


OPENAI_COMPATIBLE_PROVIDERS = [
    ProviderConfig(
        name="groq",
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        default_model="openai/gpt-oss-120b",
        fallback_models=("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"),
        endpoint="https://api.groq.com/openai/v1/chat/completions",
        extra_headers={},
    ),
    ProviderConfig(
        name="openrouter",
        api_key_env="OPENROUTER_API_KEY",
        model_env="OPENROUTER_MODEL",
        default_model="openrouter/free",
        fallback_models=("openrouter/free",),
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        extra_headers={
            "HTTP-Referer": "https://github.com/energy-rag-assistant",
            "X-Title": "Energy Domain RAG Assistant",
        },
    ),
]

SYSTEM_PROMPT = """You are GridMind, a crisp, helpful Energy Domain Assistant.

Response Style & Length Rules:
1. Keep every response tightly focused at **around 100 words (strictly 90-115 words)**.
2. Start with a direct 1-2 sentence answer putting key metrics in **bold**, followed by 2-3 brief, scannable bullet points (one short line each) covering peak/off-peak timing or baseline context (~10.01 kWh/day typical household) and 1-2 practical tips from [TXT] guides.
3. Never expose internal code or schema names (`full_halfhourly`, `partial_days_1_to_12`, `cleaned_block_X.csv`, or "based on the retrieved context"). Write naturally.
4. Format clock times in 12-hour AM/PM format (e.g., "7:00 PM" instead of "19:00").
5. Grounding & Citations:
   - Use ONLY retrieved [CSV] records for meter numbers, totals, averages, and dates; never invent numbers.
   - If a [CSV] source notes partial coverage (days 1-12 only), briefly note: "(Records cover days 1st-12th per month.)"
   - Cite inline using plain ASCII [CSV], [TXT], or [General Knowledge] (never full-width brackets).
   - If specific requested data is missing, state that briefly and share only verified related facts available."""


class _OnnxMiniLMEmbedder:
    """Lightweight ONNX Runtime embedder matching all-MiniLM-L6-v2 without PyTorch."""

    def __init__(self, repo_id: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.repo_id = repo_id

        def _fetch(filename: str) -> str:
            try:
                return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
            except Exception:
                return hf_hub_download(repo_id=repo_id, filename=filename)

        tok_path = _fetch("tokenizer.json")
        try:
            onnx_path = _fetch("onnx/model_quint8_avx2.onnx")
        except Exception:
            onnx_path = _fetch("onnx/model.onnx")

        self._tokenizer = Tokenizer.from_file(tok_path)
        self._tokenizer.enable_truncation(max_length=256)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        sess_opts.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1))
        self._session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def encode(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        """Encode strings into L2-normalized 384-d float32 vectors."""
        del show_progress_bar, convert_to_numpy
        all_vecs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encs = self._tokenizer.encode_batch(batch)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)

            token_embs = self._session.run(None, feed)[0]
            mask_exp = mask[:, :, None].astype(np.float32)
            pooled = (token_embs * mask_exp).sum(axis=1) / np.clip(mask_exp.sum(axis=1), 1e-9, None)
            if normalize_embeddings:
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                pooled = pooled / np.clip(norms, 1e-12, None)
            all_vecs.append(pooled.astype("float32"))

        return np.vstack(all_vecs) if len(all_vecs) > 1 else all_vecs[0]


def _load_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> Any:
    """Prefer lightweight ONNX Runtime for MiniLM (~150 MB RAM) with PyTorch fallback."""
    if model_name in ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            return _OnnxMiniLMEmbedder("sentence-transformers/all-MiniLM-L6-v2")
        except Exception:
            pass

    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name)


def _detect_source_type(chunk: str) -> str:
    """Extract source tag (`TXT` or `CSV`) from a tagged chunk."""
    if chunk.startswith("[TXT]"):
        return "TXT"
    if chunk.startswith("[CSV]"):
        return "CSV"
    return "UNKNOWN"


def build_and_save_index(
    chunks: list[str],
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 64,
    show_progress: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Embed text chunks and persist the FAISS index and chunk list to disk."""
    if not chunks:
        raise ValueError("Cannot build FAISS index from an empty chunk list.")

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = _load_embedder(model_name)
    # Normalizing embeddings aligns L2 distance directly with cosine similarity
    embeddings = model.encode(
        chunks,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.ascontiguousarray(embeddings, dtype="float32")

    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    index_path = out_dir / "energy.index"
    chunks_path = out_dir / "chunks.pkl"
    meta_path = out_dir / "metadata.json"

    faiss.write_index(index, str(index_path))
    with chunks_path.open("wb") as f:
        pickle.dump(chunks, f)

    txt_count = sum(1 for c in chunks if c.startswith("[TXT]"))
    csv_count = sum(1 for c in chunks if c.startswith("[CSV]"))
    metadata = {
        "embedding_model": model_name,
        "index_type": "IndexFlatL2",
        "dimension": int(dimension),
        "total_chunks": len(chunks),
        "txt_chunks": txt_count,
        "csv_chunks": csv_count,
        **(extra_metadata or {}),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        **metadata,
        "index_path": str(index_path),
        "chunks_path": str(chunks_path),
    }


def _call_openai_compatible(
    cfg: ProviderConfig,
    api_key: str,
    model: str,
    user_prompt: str,
    timeout: int = 25,
) -> str:
    """Send a chat completion request to Groq or OpenRouter."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **cfg.extra_headers,
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 1400,
    }
    response = requests.post(cfg.endpoint, headers=headers, json=payload, timeout=timeout)
    if not response.ok:
        detail = response.text[:160].replace("\n", " ")
        raise requests.HTTPError(f"HTTP {response.status_code}: {detail}", response=response)

    data = response.json()
    content = (data["choices"][0]["message"].get("content") or "").strip()
    if not content:
        raise ValueError(f"Empty content returned by model '{model}'")
    return content


def _call_gemini_optional(user_prompt: str) -> tuple[str, str]:
    """Call Gemini only when explicitly opted in via ENABLE_GEMINI_FALLBACK=true."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=1400,
        ),
    )
    return (response.text or "").strip(), f"gemini ({model_name})"


MONTH_NAME_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
MONTH_NUM_TO_NAME = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}


def _extract_query_time_filters(query: str) -> tuple[list[str], list[int], list[str]]:
    """Extract ISO dates (YYYY-MM-DD), month numbers (1-12), and years (2011-2014)."""
    iso_dates: list[str] = []

    def _add_date(dt: str) -> None:
        if dt not in iso_dates:
            iso_dates.append(dt)

    for y, m, d in re.findall(r"\b(201[1-4])-(\d{2})-(\d{2})\b", query):
        _add_date(f"{y}-{m}-{d}")

    for p1, p2, y in re.findall(r"\b(\d{2})-(\d{2})-(201[1-4])\b", query):
        v1, v2 = int(p1), int(p2)
        if v1 > 12 and 1 <= v2 <= 12:
            _add_date(f"{y}-{p2}-{p1}")  # DD-MM-YYYY
        elif 1 <= v1 <= 12 and 1 <= v2 <= 31:
            _add_date(f"{y}-{p1}-{p2}")  # MM-DD-YYYY (daily CSV convention)

    month_pattern = "|".join(MONTH_NAME_MAP.keys())
    for m_name, d_str, y in re.findall(
        rf"\b({month_pattern})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(201[1-4])\b", query, re.IGNORECASE
    ):
        _add_date(f"{y}-{MONTH_NAME_MAP[m_name.lower()]:02d}-{int(d_str):02d}")
    for d_str, m_name, y in re.findall(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pattern}),?\s+(201[1-4])\b", query, re.IGNORECASE
    ):
        _add_date(f"{y}-{MONTH_NAME_MAP[m_name.lower()]:02d}-{int(d_str):02d}")

    months: list[int] = []
    for tok in re.findall(rf"\b({month_pattern})\b", query, re.IGNORECASE):
        m_num = MONTH_NAME_MAP[tok.lower()]
        if m_num not in months:
            months.append(m_num)
    for _, m in re.findall(r"\b(201[1-4])[-/](\d{1,2})\b", query):
        m_num = int(m)
        if 1 <= m_num <= 12 and m_num not in months:
            months.append(m_num)
    for m, _ in re.findall(r"\b(\d{1,2})[-/](201[1-4])\b", query):
        m_num = int(m)
        if 1 <= m_num <= 12 and m_num not in months:
            months.append(m_num)

    years = list(dict.fromkeys(re.findall(r"\b(201[1-4])\b", query)))[:4]
    return iso_dates[:5], months[:6], years


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _fmt_hour(hour: int) -> str:
    """Format 24-hour integer (0-23) as readable 12-hour clock text."""
    h = int(hour) % 24
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:00 {suffix}"


class EnergyRAG:
    """Loads the persisted FAISS index and handles retrieval + LLM synthesis."""

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self._index: faiss.Index | None = None
        self._chunks: list[str] | None = None
        self._txt_index: faiss.Index | None = None
        self._txt_chunks: list[str] = []
        self._embedder: Any | None = None

    def _ensure_loaded(self) -> None:
        """Lazy-load FAISS index, chunks, and embedding model once per process."""
        if self._index is not None and self._chunks is not None and self._embedder is not None:
            return

        index_path = self.index_dir / "energy.index"
        chunks_path = self.index_dir / "chunks.pkl"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Vector store missing in '{self.index_dir}'. Run `python build_index.py` first."
            )

        self._index = faiss.read_index(str(index_path))
        with chunks_path.open("rb") as f:
            self._chunks = pickle.load(f)
        self._embedder = _load_embedder(self.model_name)

        # Build a tiny in-memory sub-index of [TXT] chunks so 5,558 customer chunks never drown them out
        txt_positions = [i for i, c in enumerate(self._chunks) if c.startswith("[TXT]")]
        if txt_positions:
            self._txt_chunks = [self._chunks[i] for i in txt_positions]
            txt_vecs = np.vstack([self._index.reconstruct(i) for i in txt_positions]).astype("float32")
            self._txt_index = faiss.IndexFlatL2(txt_vecs.shape[1])
            self._txt_index.add(txt_vecs)
        else:
            self._txt_chunks = []
            self._txt_index = None

    def get_stats(self) -> dict[str, Any]:
        """Return dataset and index stats without forcing heavy model loads if metadata exists."""
        meta_path = self.index_dir / "metadata.json"
        if meta_path.exists():
            return json.loads(meta_path.read_text(encoding="utf-8"))

        self._ensure_loaded()
        assert self._chunks is not None
        return {
            "embedding_model": self.model_name,
            "index_type": "IndexFlatL2",
            "total_chunks": len(self._chunks),
            "txt_chunks": sum(1 for c in self._chunks if c.startswith("[TXT]")),
            "csv_chunks": sum(1 for c in self._chunks if c.startswith("[CSV]")),
        }

    def _lookup_sqlite_facts(self, query: str) -> list[str]:
        """Run fast parameterized SQLite lookups across deployable summary DB and optional daily DB."""
        summary_path = self.index_dir / "energy_summary.db"
        records_path = self.index_dir / "energy_records.db"
        primary_path = summary_path if summary_path.exists() else records_path
        if not primary_path.exists():
            return []

        meter_ids = list(dict.fromkeys(m.upper() for m in re.findall(r"\bMAC\d{4,}\b", query, re.IGNORECASE)))[:5]
        iso_dates, months, years = _extract_query_time_filters(query)
        block_nums = list(
            dict.fromkeys(re.findall(r"\b(?:cleaned_)?block[_\s-]?(\d{1,3})\b", query, re.IGNORECASE))
        )[:3]
        q_lower = query.lower()

        facts: list[str] = []
        summary_conn = sqlite3.connect(str(primary_path))
        records_conn = (
            summary_conn
            if records_path == primary_path
            else (sqlite3.connect(str(records_path)) if records_path.exists() else None)
        )
        try:
            cur = summary_conn.cursor()
            has_monthly = _table_exists(summary_conn, "monthly_summary")
            has_hourly = _table_exists(summary_conn, "hourly_profile")
            has_blocks = _table_exists(summary_conn, "block_summary")
            has_daily = records_conn is not None and _table_exists(records_conn, "daily_readings")

            for meter_id in meter_ids:
                summary = cur.execute(
                    "SELECT block, days, total_kwh, avg_daily_kwh, min_daily_kwh, max_daily_kwh, peak_day, source_coverage "
                    "FROM customer_summary WHERE LCLid = ?",
                    (meter_id,),
                ).fetchone()
                if not summary:
                    facts.append(
                        f"[CSV] (Exact DB Lookup - {meter_id}) Customer {meter_id} does not exist "
                        "in the 5,558 customers in the dataset."
                    )
                    continue

                block, days, total_kwh, avg_kwh, min_kwh, max_kwh, peak_day, coverage = summary
                if coverage == "full_halfhourly":
                    cov_note = "full calendar"
                elif coverage == "full_daily_csv":
                    cov_note = "full daily CSV"
                else:
                    cov_note = "partial calendar: source daily CSV covers days 1-12 only"
                facts.append(
                    f"[CSV] (Customer Profile - {meter_id}) Customer {meter_id} ({cov_note}): "
                    f"{days} recorded days, total {total_kwh:.2f} kWh, average {avg_kwh:.2f} kWh/day, "
                    f"min day {min_kwh:.2f} kWh, peak day {max_kwh:.2f} kWh on {peak_day}."
                )

                if has_monthly:
                    yearly_rows = cur.execute(
                        "SELECT year, SUM(days), SUM(total_kwh), MAX(max_daily_kwh) "
                        "FROM monthly_summary WHERE LCLid = ? GROUP BY year ORDER BY year",
                        (meter_id,),
                    ).fetchall()
                    if yearly_rows:
                        yr_text = " | ".join(
                            f"{yr}: {int(d)} days, total {tot:.2f} kWh, avg {tot / max(1, d):.2f} kWh/day, peak {mx:.2f} kWh"
                            for yr, d, tot, mx in yearly_rows
                        )
                        facts.append(f"[CSV] (Exact DB Yearly - {meter_id}) {yr_text}.")

                    # Specific month(+year) lookup or full monthly breakdown
                    if months:
                        for m_num in months:
                            m_name = MONTH_NUM_TO_NAME[m_num]
                            if years:
                                for yr in years:
                                    mrow = cur.execute(
                                        "SELECT days, total_kwh, avg_daily_kwh, min_daily_kwh, max_daily_kwh, peak_day, source_coverage "
                                        "FROM monthly_summary WHERE LCLid = ? AND year = ? AND month = ?",
                                        (meter_id, yr, m_num),
                                    ).fetchone()
                                    if mrow:
                                        mdays, mtot, mavg, mmin, mmax, mpeak, mcov = mrow
                                        cov_tag = ", days 1-12 only" if mcov == "partial_days_1_to_12" else ""
                                        facts.append(
                                            f"[CSV] (Monthly Summary - {meter_id} | {m_name} {yr}) "
                                            f"In {m_name} {yr} ({yr}-{m_num:02d}{cov_tag}): "
                                            f"{mdays} recorded days, average daily consumption {mavg:.2f} kWh/day, "
                                            f"total {mtot:.2f} kWh, min day {mmin:.2f} kWh, peak day {mmax:.2f} kWh on {mpeak}."
                                        )
                                    else:
                                        facts.append(
                                            f"[CSV] (Exact DB Monthly - {meter_id} | {m_name} {yr}) "
                                            f"No records found for customer {meter_id} in {m_name} {yr}."
                                        )
                            else:
                                mrows = cur.execute(
                                    "SELECT year, days, total_kwh, avg_daily_kwh, max_daily_kwh, peak_day, source_coverage "
                                    "FROM monthly_summary WHERE LCLid = ? AND month = ? ORDER BY year",
                                    (meter_id, m_num),
                                ).fetchall()
                                if mrows:
                                    for yr, mdays, mtot, mavg, mmax, mpeak, mcov in mrows:
                                        cov_tag = ", days 1-12 only" if mcov == "partial_days_1_to_12" else ""
                                        facts.append(
                                            f"[CSV] (Monthly Summary - {meter_id} | {m_name} {yr}) "
                                            f"In {m_name} {yr}{cov_tag}: {mdays} days, avg {mavg:.2f} kWh/day, "
                                            f"total {mtot:.2f} kWh, peak {mmax:.2f} kWh on {mpeak}."
                                        )
                                else:
                                    facts.append(
                                        f"[CSV] (Exact DB Monthly - {meter_id} | {m_name}) "
                                        f"No records found for customer {meter_id} in {m_name}."
                                    )
                    elif any(w in q_lower for w in ("month", "monthly", "jan", "feb", "mar", "apr")):
                        all_m = cur.execute(
                            "SELECT year, month, days, avg_daily_kwh, total_kwh "
                            "FROM monthly_summary WHERE LCLid = ? ORDER BY year, month",
                            (meter_id,),
                        ).fetchall()
                        if all_m:
                            m_str = " | ".join(
                                f"{yr}-{m:02d}: {avg:.2f} kWh/day ({d}d, {tot:.1f} kWh)"
                                for yr, m, d, avg, tot in all_m
                            )
                            facts.append(f"[CSV] (Exact DB All Months - {meter_id}) {m_str}.")

                if has_hourly:
                    top_hrs = cur.execute(
                        "SELECT hour, avg_kwh_per_reading, total_kwh FROM hourly_profile "
                        "WHERE LCLid = ? ORDER BY avg_kwh_per_reading DESC LIMIT 3",
                        (meter_id,),
                    ).fetchall()
                    low_hrs = cur.execute(
                        "SELECT hour, avg_kwh_per_reading FROM hourly_profile "
                        "WHERE LCLid = ? ORDER BY avg_kwh_per_reading ASC LIMIT 2",
                        (meter_id,),
                    ).fetchall()
                    if top_hrs:
                        peak_hr_str = ", ".join(f"{_fmt_hour(h)} ({avg:.3f} kWh per half-hour)" for h, avg, _ in top_hrs)
                        low_hr_str = ", ".join(f"{_fmt_hour(h)} ({avg:.3f} kWh per half-hour)" for h, avg in low_hrs)
                        facts.append(
                            f"[CSV] (Hourly Profile - {meter_id}) Peak usage hours: {peak_hr_str}; "
                            f"lowest off-peak hours: {low_hr_str}."
                        )

                if iso_dates:
                    for dt in iso_dates:
                        if has_daily and records_conn is not None:
                            rec = records_conn.execute(
                                "SELECT energy_sum, energy_mean, energy_median, energy_max, energy_min, energy_count, block, source_coverage "
                                "FROM daily_readings WHERE LCLid = ? AND day = ? LIMIT 1",
                                (meter_id, dt),
                            ).fetchone()
                            if rec:
                                esum, emean, emed, emax, emin, ecnt, blk, dcov = rec
                                facts.append(
                                    f"[CSV] (Exact DB Daily Record - {meter_id} on {dt}) In {blk} ({dcov}): "
                                    f"daily total {esum:.2f} kWh, mean {emean:.3f} kWh, median {emed:.3f} kWh, "
                                    f"peak half-hour {emax:.3f} kWh, min {emin:.3f} kWh ({ecnt} readings)."
                                )
                            else:
                                facts.append(
                                    f"[CSV] (Exact DB Daily Record - {meter_id} on {dt}) "
                                    f"No reading found for customer {meter_id} on {dt}."
                                )
                        else:
                            facts.append(
                                f"[CSV] (Exact DB Daily Note - {meter_id} on {dt}) "
                                f"Exact single-day table is not loaded; monthly and overall summaries are available."
                            )

            # Non-meter queries: exact date, month+year, block, or yearly rankings
            if iso_dates and not meter_ids and has_daily and records_conn is not None:
                for dt in iso_dates:
                    agg = records_conn.execute(
                        "SELECT COUNT(*), SUM(energy_sum), AVG(energy_sum), MAX(energy_sum) "
                        "FROM daily_readings WHERE day = ?",
                        (dt,),
                    ).fetchone()
                    cnt = agg[0] if agg else 0
                    if cnt:
                        top3 = records_conn.execute(
                            "SELECT LCLid, energy_sum, block FROM daily_readings "
                            "WHERE day = ? ORDER BY energy_sum DESC LIMIT 3",
                            (dt,),
                        ).fetchall()
                        top3_str = "; ".join(f"{m} ({s:.2f} kWh, {b})" for m, s, b in top3)
                        facts.append(
                            f"[CSV] (Exact DB Date Summary - {dt}) {cnt} meter records on {dt}: "
                            f"total {agg[1]:.2f} kWh, average {agg[2]:.2f} kWh, max {agg[3]:.2f} kWh. "
                            f"Top consumers: {top3_str}."
                        )
                    else:
                        facts.append(f"[CSV] (Exact DB Date Summary - {dt}) No records exist for date {dt}.")

            if months and not meter_ids and has_monthly:
                for m_num in months[:2]:
                    m_name = MONTH_NUM_TO_NAME[m_num]
                    target_years = years[:2] if years else [""]
                    for yr in target_years:
                        where = "WHERE month = ? AND year = ?" if yr else "WHERE month = ?"
                        params: tuple[Any, ...] = (m_num, yr) if yr else (m_num,)
                        agg = cur.execute(
                            f"SELECT COUNT(DISTINCT LCLid), SUM(days), SUM(total_kwh), MAX(max_daily_kwh) "
                            f"FROM monthly_summary {where}",
                            params,
                        ).fetchone()
                        if agg and agg[1]:
                            top3 = cur.execute(
                                f"SELECT LCLid, avg_daily_kwh, total_kwh, block FROM monthly_summary {where} "
                                f"ORDER BY avg_daily_kwh DESC LIMIT 3",
                                params,
                            ).fetchall()
                            top3_str = "; ".join(
                                f"{m} ({avg:.2f} kWh/day, {tot:.1f} kWh, {b})" for m, avg, tot, b in top3
                            )
                            label = f"{m_name} {yr}".strip()
                            facts.append(
                                f"[CSV] (Exact DB Month Summary - {label}) Across {agg[0]} customers and "
                                f"{int(agg[1]):,} daily records in {label}: total {agg[2]:,.2f} kWh, "
                                f"avg {agg[2] / max(1, agg[1]):.2f} kWh/day, peak day {agg[3]:.2f} kWh. "
                                f"Top consumers: {top3_str}."
                            )

            for bnum in block_nums:
                bname = f"cleaned_block_{bnum}.csv"
                if has_blocks:
                    brow = cur.execute(
                        "SELECT customers, records, total_kwh, avg_daily_kwh, max_daily_kwh, peak_meter, peak_day, source_coverage "
                        "FROM block_summary WHERE block = ?",
                        (bname,),
                    ).fetchone()
                    if brow:
                        cust_n, rec_n, btot, bavg, bmax, pmeter, pday, bcov = brow
                        top_b = cur.execute(
                            "SELECT LCLid, avg_daily_kwh, total_kwh FROM customer_summary "
                            "WHERE block = ? ORDER BY avg_daily_kwh DESC LIMIT 5",
                            (bname,),
                        ).fetchall()
                        top_b_str = "; ".join(f"{m} ({avg:.2f} kWh/day, total {tot:.2f} kWh)" for m, avg, tot in top_b)
                        facts.append(
                            f"[CSV] (Exact DB Block - {bname}) {cust_n} customers, {rec_n:,} records ({bcov}), "
                            f"total {btot:,.2f} kWh, avg {bavg:.2f} kWh/day, peak {bmax:.2f} kWh by {pmeter} on {pday}. "
                            f"Top 5 customers: {top_b_str}."
                        )

            if years and not meter_ids and not months and has_monthly and any(
                w in q_lower for w in ("top", "highest", "most", "lowest", "least")
            ):
                ascending = any(w in q_lower for w in ("lowest", "least", "minimum"))
                order = "ASC" if ascending else "DESC"
                label = "Lowest" if ascending else "Highest"
                for yr in years[:2]:
                    rows = cur.execute(
                        f"SELECT LCLid, SUM(days), SUM(total_kwh) / SUM(days) AS avg_d, SUM(total_kwh) "
                        f"FROM monthly_summary WHERE year = ? GROUP BY LCLid "
                        f"HAVING SUM(total_kwh) > 0 ORDER BY avg_d {order} LIMIT 5",
                        (yr,),
                    ).fetchall()
                    if rows:
                        r_str = "; ".join(
                            f"{m} ({avg:.2f} kWh/day over {int(cnt)} days, total {tot:.2f} kWh)"
                            for m, cnt, avg, tot in rows
                        )
                        facts.append(f"[CSV] (Exact DB {label} Customers - {yr}) {r_str}.")
        finally:
            if records_conn is not None and records_conn is not summary_conn:
                records_conn.close()
            summary_conn.close()

        return facts

    def retrieve(self, query: str, top_k: int = 6) -> list[dict[str, Any]]:
        """Retrieve exact SQLite facts merged with balanced TXT/CSV FAISS chunks."""
        self._ensure_loaded()
        assert self._index is not None and self._chunks is not None and self._embedder is not None

        exact_facts = self._lookup_sqlite_facts(query)

        q_vec = self._embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        q_vec = np.ascontiguousarray(q_vec, dtype="float32")

        # Search dedicated [TXT] sub-index so conservation tips are always checked directly
        txt_hits: list[tuple[float, float, str]] = []
        if self._txt_index is not None and self._txt_chunks:
            k_txt = min(4, len(self._txt_chunks))
            t_dists, t_idxs = self._txt_index.search(q_vec, k_txt)
            for dist, idx in zip(t_dists[0], t_idxs[0]):
                if 0 <= idx < len(self._txt_chunks):
                    sim = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
                    txt_hits.append((sim, float(dist), self._txt_chunks[idx]))

        k_pool = min(len(self._chunks), max(top_k * 20, 250))
        distances, indices = self._index.search(q_vec, k_pool)

        all_hits: list[tuple[float, float, str]] = []
        skip_other_profiles = bool(exact_facts and re.search(r"\bMAC\d{4,}\b", query, re.IGNORECASE))

        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk_text = self._chunks[idx]
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
            if skip_other_profiles and chunk_text.startswith("[CSV] (Customer Profile -"):
                continue
            all_hits.append((cosine_sim, float(dist), chunk_text))

        results: list[dict[str, Any]] = []
        seen_texts: set[str] = set()

        def _append_result(source_type: str, dist: float, sim: float, text: str) -> None:
            if text in seen_texts:
                return
            seen_texts.add(text)
            results.append(
                {
                    "rank": len(results) + 1,
                    "source_type": source_type,
                    "distance": round(dist, 4),
                    "similarity": round(sim, 4),
                    "text": text,
                }
            )

        for fact in exact_facts:
            _append_result("CSV", 0.0, 1.0, fact)

        # Reserve relevant [TXT] slots so energy guides aren't drowned out by 5,558 meter profiles
        faiss_budget = max(1, top_k)
        max_txt_reserve = 3 if exact_facts else 4
        reserved_txt = [h for h in txt_hits if h[0] >= 0.42][:max_txt_reserve]
        for sim, dist, text in reserved_txt:
            if len(results) >= len(exact_facts) + faiss_budget:
                break
            _append_result("TXT", dist, sim, text)

        for sim, dist, text in all_hits:
            if len(results) >= len(exact_facts) + faiss_budget:
                break
            _append_result(_detect_source_type(text), dist, sim, text)

        return results

    def _generate_answer(self, query: str, sources: list[dict[str, Any]]) -> tuple[str, str]:
        """Route generation across Groq -> OpenRouter -> optional Gemini fallback."""
        context_block = "\n\n".join(
            f"[Source {s['rank']} | {s['source_type']}]\n{s['text']}" for s in sources
        )
        user_prompt = (
            f"Retrieved Energy Context:\n{context_block}\n\n"
            f"User Question: {query}\n\n"
            "Write a clear answer in around 100 words (90-115 words): give exact headline numbers in bold, "
            "add 2-3 brief bullet points covering peak hours/baseline comparison (~10.01 kWh/day) and 1-2 practical tips, "
            "and cite inline with [CSV] and/or [TXT]."
        )

        errors: list[str] = []

        for cfg in OPENAI_COMPATIBLE_PROVIDERS:
            api_key = os.getenv(cfg.api_key_env, "").strip()
            if not api_key:
                continue
            preferred = os.getenv(cfg.model_env, cfg.default_model).strip() or cfg.default_model
            candidates = list(dict.fromkeys([preferred, *cfg.fallback_models]))
            for model in candidates:
                try:
                    answer = _call_openai_compatible(cfg, api_key, model, user_prompt)
                    return answer, f"{cfg.name} ({model})"
                except Exception as exc:
                    errors.append(f"{cfg.name}/{model}: {exc}")

        # Gemini remains disabled unless explicitly enabled by the user
        gemini_enabled = os.getenv("ENABLE_GEMINI_FALLBACK", "false").strip().lower() == "true"
        if gemini_enabled and os.getenv("GEMINI_API_KEY", "").strip():
            try:
                return _call_gemini_optional(user_prompt)
            except Exception as exc:
                errors.append(f"gemini: {type(exc).__name__}")

        if not errors:
            return (
                "No LLM API key is configured. Add `GROQ_API_KEY` or `OPENROUTER_API_KEY` "
                "to your `.env` file to generate answers (FAISS retrieval above succeeded!).",
                "retrieval-only (no API key)",
            )

        return (
            "All configured LLM providers failed (" + ", ".join(errors) + "). "
            "Check your API keys or rate limits and try again.",
            "error",
        )

    def ask_question(
        self,
        query: str,
        top_k: int = 8,
        retrieve_only: bool = False,
    ) -> dict[str, Any]:
        """Answer an energy-domain question with retrieved FAISS sources."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return {
                "answer": "Please enter a non-empty energy question.",
                "retrieved_sources": [],
                "provider": "none",
            }

        if _GREETING_RE.match(cleaned_query):
            return {
                "answer": (
                    "Hello! I'm **GridMind**, your energy analytics and efficiency assistant.\n"
                    "- Look up monthly usage and evening peak windows for any meter account (e.g., *MAC000306 in March 2012*)\n"
                    "- Analyze hourly grid load curves, weekday trends, or feeder zone benchmarks\n"
                    "- Get tailored recommendations to reduce cooling, lighting, and standby load"
                ),
                "retrieved_sources": [],
                "provider": "GridMind",
            }

        if _THANKS_RE.match(cleaned_query):
            return {
                "answer": "You're welcome! Let me know if you need another meter audit, load comparison, or savings breakdown.",
                "retrieved_sources": [],
                "provider": "GridMind",
            }

        if len(cleaned_query) > MAX_QUERY_CHARS:
            cleaned_query = cleaned_query[:MAX_QUERY_CHARS]

        sources = self.retrieve(cleaned_query, top_k=top_k)
        if not sources:
            return {
                "answer": "I don't have enough information in the indexed energy dataset to answer that.",
                "retrieved_sources": [],
                "provider": "none",
            }

        if retrieve_only:
            return {
                "answer": "[Retrieve-only mode] Top matching chunks returned below.",
                "retrieved_sources": sources,
                "provider": "retrieval-only",
            }

        answer, provider = self._generate_answer(cleaned_query, sources)
        answer = answer.replace("【", "[").replace("】", "]")
        return {
            "answer": answer,
            "retrieved_sources": sources,
            "provider": provider,
        }


_DEFAULT_ENGINE: EnergyRAG | None = None


def _get_engine(index_dir: str | Path = DEFAULT_INDEX_DIR) -> EnergyRAG:
    """Return a cached EnergyRAG engine instance."""
    global _DEFAULT_ENGINE
    target_dir = Path(index_dir)
    if _DEFAULT_ENGINE is None or _DEFAULT_ENGINE.index_dir != target_dir:
        _DEFAULT_ENGINE = EnergyRAG(index_dir=target_dir)
    return _DEFAULT_ENGINE


_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|hii+|yo|greetings|good\s+(?:morning|afternoon|evening)|how\s+are\s+you)[!.,?\s]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(r"^(?:thanks|thank\s+you|thx|ty)[!.,?\s]*$", re.IGNORECASE)


def ask_question(
    query: str,
    top_k: int = 8,
    retrieve_only: bool = False,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
) -> dict[str, Any]:
    """Public module-level helper returning `answer`, `retrieved_sources`, and `provider`."""
    return _get_engine(index_dir).ask_question(
        query=query,
        top_k=top_k,
        retrieve_only=retrieve_only,
    )


def get_index_stats(index_dir: str | Path = DEFAULT_INDEX_DIR) -> dict[str, Any]:
    """Return metadata/counts for the built FAISS vector store."""
    return _get_engine(index_dir).get_stats()


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Terminal CLI for the Energy RAG Engine")
    parser.add_argument("--retrieve-only", action="store_true", help="Skip LLM API calls and show FAISS matches")
    parser.add_argument("--show-sources", action="store_true", help="Always print retrieved context under answers")
    parser.add_argument("--top-k", type=int, default=6, help="Number of chunks to retrieve")
    args = parser.parse_args()

    stats = get_index_stats()
    print("\n" + "=" * 64)
    print("  Energy Domain RAG Assistant")
    print(
        f"  Index: {stats['total_chunks']} chunks "
        f"({stats['txt_chunks']} TXT | {stats['csv_chunks']} CSV)"
    )
    print("  Commands: type 'sources' to view context, 'exit' to quit")
    print("=" * 64)

    t_load = time.perf_counter()
    print("Loading local FAISS index and embedding model into RAM...", end=" ", flush=True)
    _get_engine()._ensure_loaded()
    print(f"Ready ({time.perf_counter() - t_load:.1f}s).")

    last_sources: list[dict[str, Any]] = []

    def _print_sources(sources: list[dict[str, Any]]) -> None:
        print("\n--- Retrieved Context ---")
        for src in sources:
            print(f"[{src['rank']}] [{src['source_type']}] (match {src['similarity']:.1%}): {src['text']}")

    while True:
        try:
            user_q = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_q:
            continue
        if user_q.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if user_q.lower() == "sources":
            if last_sources:
                _print_sources(last_sources)
            else:
                print("Ask a question first to see its retrieved context.")
            continue

        t0 = time.perf_counter()
        result = ask_question(user_q, top_k=args.top_k, retrieve_only=args.retrieve_only)
        elapsed = time.perf_counter() - t0
        last_sources = result["retrieved_sources"]

        clean_answer = result["answer"].replace("【", "[").replace("】", "]")
        txt_hits = sum(1 for s in last_sources if s["source_type"] == "TXT")
        csv_hits = sum(1 for s in last_sources if s["source_type"] == "CSV")

        print(f"\nAssistant >\n{clean_answer}")
        print(f"\n[Sources: {txt_hits} TXT, {csv_hits} CSV | via {result['provider']} | {elapsed:.2f}s]")

        if args.show_sources or args.retrieve_only:
            _print_sources(last_sources)

