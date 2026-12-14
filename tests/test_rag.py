"""Lightweight unit and retrieval sanity tests for the Energy RAG pipeline."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from src.data_processor import chunk_text, clean_text, load_all_chunks
from src.rag_engine import EnergyRAG, ask_question, build_and_save_index


class TestDataProcessor(unittest.TestCase):
    def test_clean_text_removes_urls_pages_and_non_ascii(self) -> None:
        raw = "Page 3\nSet AC to 25°C — see https://example.com/tips for more info.\n\n12"
        cleaned = clean_text(raw)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("Page 3", cleaned)
        self.assertIn("25 deg C", cleaned)

    def test_chunk_text_overlap(self) -> None:
        text = " ".join(f"word{i}" for i in range(120))
        chunks = chunk_text(text, chunk_size=120, overlap=30)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 120)
            self.assertTrue(chunk.startswith("word"))

    def test_load_all_chunks_from_sample_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "tips.txt").write_text("Turn off lights when leaving a room.", encoding="utf-8")
            daily = base / "cleaned_daily_dataset"
            daily.mkdir()
            (daily / "cleaned_block_0.csv").write_text(
                "LCLid,day,energy_median,energy_mean,energy_max,energy_count,energy_std,energy_sum,energy_min\n"
                "MAC000001,01-01-2013,0.2,0.25,0.8,48,0.1,12.0,0.05\n"
                "MAC000001,01-01-2013,0.2,0.25,0.8,48,0.1,12.0,0.05\n",
                encoding="utf-8",
            )
            chunks, stats = load_all_chunks(base, chunk_size=200, overlap=40, max_rows=10)
            self.assertEqual(stats["txt_chunks"], 1)
            self.assertTrue(any(c.startswith("[TXT]") for c in chunks))
            self.assertTrue(any(c.startswith("[CSV]") for c in chunks))
            # Duplicate CSV row should be dropped; MM-DD-YYYY 01-01-2013 normalizes to 2013-01-01
            sample_rows = [c for c in chunks if "Smart meter MAC000001 on 2013-01-01" in c]
            self.assertEqual(len(sample_rows), 1)

    def test_hybrid_sqlite_customer_month_and_date_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "Data"
            daily = base / "cleaned_daily_dataset"
            hh = base / "halfhourly_dataset_cleaned"
            daily.mkdir(parents=True)
            hh.mkdir(parents=True)

            # Daily CSV only has days 01-12 (03-05-2012 = March 5)
            (daily / "cleaned_block_15.csv").write_text(
                "LCLid,day,energy_median,energy_mean,energy_max,energy_count,energy_std,energy_sum,energy_min\n"
                "MAC000306,03-05-2012,0.2,0.25,0.8,48,0.1,6.0,0.05\n",
                encoding="utf-8",
            )
            # Half-hourly CSV has full days (including March 15) and hourly readings
            (hh / "cleaned_block_15.csv").write_text(
                "LCLid,tstp,energy_kwh_hh,date,year,month,day,hour,minute,day_of_week\n"
                "MAC000306,2012-03-05 18:00:00,3.0,2012-03-05,2012,3,5,18,0,Monday\n"
                "MAC000306,2012-03-05 18:30:00,3.0,2012-03-05,2012,3,5,18,30,Monday\n"
                "MAC000306,2012-03-15 19:00:00,6.0,2012-03-15,2012,3,15,19,0,Thursday\n"
                "MAC000306,2012-03-15 19:30:00,6.0,2012-03-15,2012,3,15,19,30,Thursday\n",
                encoding="utf-8",
            )
            store_dir = Path(tmp) / "vector_store"
            chunks, _ = load_all_chunks(
                base,
                max_rows=0,
                include_household_summaries=True,
                sqlite_path=store_dir / "energy_records.db",
                summary_sqlite_path=store_dir / "energy_summary.db",
            )
            build_and_save_index(chunks, index_dir=store_dir, show_progress=False)

            engine = EnergyRAG(index_dir=store_dir)
            # Monthly lookup restored from halfhourly (2 days: 6.0 + 12.0 = 18.0 -> avg 9.00 kWh/day)
            mar = engine.ask_question("Average daily consumption of MAC000306 in March 2012?", retrieve_only=True)
            mar_text = " ".join(s["text"] for s in mar["retrieved_sources"])
            self.assertIn("9.00 kWh/day", mar_text)
            self.assertIn("full calendar", mar_text)

            # Date lookup on March 15 (restored from halfhourly)
            day_hit = engine.ask_question("What did MAC000306 use on 2012-03-15?", retrieve_only=True)
            day_text = " ".join(s["text"] for s in day_hit["retrieved_sources"])
            self.assertIn("12.00 kWh", day_text)

            # Deployable summary-only mode (even after deleting large energy_records.db) still answers March 2012
            (store_dir / "energy_records.db").unlink()
            mar_deploy = engine.ask_question("MAC000306 in March 2012?", retrieve_only=True)
            self.assertIn("9.00 kWh/day", " ".join(s["text"] for s in mar_deploy["retrieved_sources"]))

            miss = engine.ask_question("Check MAC999999", retrieve_only=True)
            self.assertIn("does not exist", " ".join(s["text"] for s in miss["retrieved_sources"]))

    def test_ddmmyyyy_full_daily_csv_date_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "Data"
            daily = base / "cleaned_daily_dataset"
            daily.mkdir(parents=True)
            # p0 > 12 ("25-04-2013") proves DD-MM-YYYY, so "01-05-2013" must parse as May 1 (2013-05-01)
            (daily / "cleaned_block_100.csv").write_text(
                "LCLid,day,energy_median,energy_mean,energy_max,energy_count,energy_std,energy_sum,energy_min\n"
                "MAC002357,25-04-2013,0.2,0.25,0.8,48,0.1,10.0,0.05\n"
                "MAC002357,01-05-2013,0.2,0.25,0.8,48,0.1,20.0,0.05\n",
                encoding="utf-8",
            )
            store_dir = Path(tmp) / "vector_store"
            chunks, _ = load_all_chunks(
                base,
                max_rows=0,
                include_household_summaries=True,
                summary_sqlite_path=store_dir / "energy_summary.db",
            )
            build_and_save_index(chunks, index_dir=store_dir, show_progress=False)
            engine = EnergyRAG(index_dir=store_dir)
            may = engine.ask_question("What was MAC002357 consumption in May 2013?", retrieve_only=True)
            may_text = " ".join(s["text"] for s in may["retrieved_sources"])
            self.assertIn("20.00 kWh/day", may_text)
            self.assertIn("full daily CSV", may_text)


class TestVectorIndexIntegration(unittest.TestCase):
    def test_ask_question_without_api_key_still_retrieves(self) -> None:
        if not Path("vector_store/energy.index").exists():
            self.skipTest("Run build_index.py first to verify persisted vector_store.")
        # Temporarily ensure no external API calls happen during unit test
        old_groq = os.environ.pop("GROQ_API_KEY", None)
        old_or = os.environ.pop("OPENROUTER_API_KEY", None)
        try:
            result = ask_question("How much energy can CFL bulbs save?", top_k=3, retrieve_only=True)
            self.assertEqual(result["provider"], "retrieval-only")
            self.assertEqual(len(result["retrieved_sources"]), 3)
        finally:
            if old_groq is not None:
                os.environ["GROQ_API_KEY"] = old_groq
            if old_or is not None:
                os.environ["OPENROUTER_API_KEY"] = old_or

    def test_greeting_returns_clean_assistant_response(self) -> None:
        res = ask_question("hi")
        self.assertEqual(res["provider"], "GridMind")
        self.assertEqual(res["retrieved_sources"], [])
        self.assertIn("GridMind", res["answer"])
        self.assertNotIn("5,558", res["answer"])
        self.assertNotIn("Phase 2", res["answer"])


class TestFastAPIServer(unittest.TestCase):
    def test_health_and_ask_endpoints(self) -> None:
        if not Path("vector_store/energy.index").exists():
            self.skipTest("Run build_index.py first to verify persisted vector_store.")
        from fastapi.testclient import TestClient
        from api import app

        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            h_json = health.json()
            self.assertTrue(h_json["ready"])
            self.assertEqual(h_json["unique_customers"], 5558)

            hi_resp = client.post("/ask", json={"query": "hi"})
            self.assertEqual(hi_resp.status_code, 200)
            self.assertEqual(hi_resp.json()["provider"], "GridMind")

            empty_resp = client.post("/ask", json={"query": ""})
            self.assertEqual(empty_resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()

