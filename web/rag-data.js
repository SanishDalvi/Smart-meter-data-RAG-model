/**
 * GridMind — Shared Telemetry Constants, DataFrame Samples & Live FastAPI Client
 * Used across index.html (Landing), chatbot.html (Chatbot), and samples.html (Data Sample).
 */

window.GridRagData = (function () {
  function resolveDefaultApiBase() {
    if (typeof window === "undefined") return "";
    if (window.GRIDMIND_API_URL) return String(window.GRIDMIND_API_URL);
    const metaApi = document.querySelector('meta[name="gridmind-api-url"]')?.getAttribute("content");
    if (metaApi) return metaApi.trim();
    return window.location.port === "8500" ? "http://127.0.0.1:8000" : "";
  }

  const API_CONFIG = {
    useMockPreview: false,
    apiBaseUrl: resolveDefaultApiBase(),
  };

  // Real observed hourly averages (kWh per 30-min reading) across 32 half-hourly blocks
  const HOURLY_GRID_LOAD = [
    0.1682, 0.1411, 0.1223, 0.1129, 0.1123, 0.1224,
    0.1550, 0.1926, 0.2137, 0.2167, 0.2145, 0.2146,
    0.2166, 0.2146, 0.2105, 0.2152, 0.2403, 0.2803,
    0.3126, 0.3214, 0.3130, 0.2938, 0.2536, 0.1993,
  ];

  // Real verbatim Pandas df.head(5) DataFrames & indexed corpus samples
  const DATA_SAMPLES = {
    halfHourlyClean: {
      command: 'pd.read_csv("Data/halfhourly_dataset_cleaned/cleaned_block_15.csv").head(5)',
      shape: "5 rows × 10 columns",
      dtypes: "str(4), float64(1), int64(5) · 107.2 MB CSV",
      columns: ["LCLid", "tstp", "energy_kwh_hh", "date", "year", "month", "day", "hour", "minute", "day_of_week"],
      numericCols: [2, 4, 5, 6, 7, 8],
      rows: [
        ["MAC000306", "2012-03-05 12:30:00", "0.283", "2012-03-05", "2012", "3", "5", "12", "30", "Monday"],
        ["MAC000306", "2012-03-05 13:00:00", "0.057", "2012-03-05", "2012", "3", "5", "13", "0", "Monday"],
        ["MAC000306", "2012-03-05 13:30:00", "0.099", "2012-03-05", "2012", "3", "5", "13", "30", "Monday"],
        ["MAC000306", "2012-03-05 14:00:00", "0.081", "2012-03-05", "2012", "3", "5", "14", "0", "Monday"],
        ["MAC000306", "2012-03-05 14:30:00", "0.118", "2012-03-05", "2012", "3", "5", "14", "30", "Monday"],
      ],
    },
    halfHourlyDirty: {
      command: 'pd.read_csv("Data/halfhourly_dataset_cleaned/cleaned_block_45.csv").head(5)',
      shape: "5 rows × 10 columns",
      dtypes: "Real broken-line NaN cells coerced cleanly in data_processor.py · 107.6 MB CSV",
      columns: ["LCLid", "tstp", "energy_kwh_hh", "date", "year", "month", "day", "hour", "minute", "day_of_week"],
      numericCols: [2, 4, 5, 6, 7, 8],
      dirtyRows: [1, 2],
      rows: [
        ["MAC000160", "2011-11-24 10:00:00", "0.296", "2011-11-24", "2011.0", "11.0", "24.0", "10", "0.0", "Thursday"],
        ["MAC000160", "2011-11-24 10:30:00", "0.000", "NaN", "NaN", "NaN", "NaN", "NaN", "NaN", "NaN"],
        ["NaN", "2011-11-24", "2011.000", "11", "24.0", "10.0", "30.0", "Thursday", "NaN", "NaN"],
        ["MAC000160", "2011-11-24 11:00:00", "0.290", "2011-11-24", "2011.0", "11.0", "24.0", "11", "0.0", "Thursday"],
        ["MAC000160", "2011-11-24 11:30:00", "0.205", "2011-11-24", "2011.0", "11.0", "24.0", "11", "30.0", "Thursday"],
      ],
    },
    dailyBlock0: {
      command: 'pd.read_csv("Data/cleaned_daily_dataset/cleaned_block_0.csv").head(5)',
      shape: "5 rows × 9 columns",
      dtypes: "str(2), float64(6), int64(1) · partial_days_1_to_12 detected",
      columns: ["LCLid", "day", "energy_median", "energy_mean", "energy_max", "energy_count", "energy_std", "energy_sum", "energy_min"],
      numericCols: [2, 3, 4, 5, 6, 7, 8],
      rows: [
        ["MAC000002", "11-01-2012", "0.2050", "0.254354", "0.964", "48", "0.155681", "12.209", "0.127"],
        ["MAC000002", "12-01-2012", "0.2160", "0.266312", "1.156", "48", "0.220856", "12.783", "0.073"],
        ["MAC000002", "11-02-2012", "0.2600", "0.309660", "1.284", "47", "0.211135", "14.554", "0.136"],
        ["MAC000002", "12-02-2012", "0.2395", "0.319875", "1.327", "48", "0.276659", "15.354", "0.077"],
        ["MAC000002", "11-03-2012", "0.2665", "0.298896", "1.137", "48", "0.184764", "14.347", "0.139"],
      ],
    },
    sqliteCustomer: {
      command: 'pd.read_sql("SELECT LCLid, block, days, total_kwh, avg_daily_kwh, peak_day, source_coverage FROM customer_summary LIMIT 5", conn)',
      shape: "5 rows × 7 columns (from 5,558 total households)",
      dtypes: "vector_store/energy_summary.db · deterministic SQLite",
      columns: ["LCLid", "block", "days", "total_kwh", "avg_daily_kwh", "peak_day", "source_coverage"],
      numericCols: [2, 3, 4],
      rows: [
        ["MAC000002", "cleaned_block_0.csv", "193", "2373.90", "12.30", "2013-03-01", "partial_days_1_to_12"],
        ["MAC000003", "cleaned_block_91.csv", "740", "14080.86", "19.03", "2013-03-26", "full_daily_csv"],
        ["MAC000004", "cleaned_block_39.csv", "257", "434.75", "1.69", "2012-10-07", "partial_days_1_to_12"],
        ["MAC000005", "cleaned_block_5.csv", "638", "2911.01", "4.56", "2013-11-11", "full_halfhourly"],
        ["MAC000006", "cleaned_block_95.csv", "761", "2167.45", "2.85", "2012-11-01", "full_daily_csv"],
      ],
    },
    sqliteBlock: {
      command: 'pd.read_sql("SELECT block, customers, records, avg_daily_kwh, peak_meter, peak_day, source_coverage FROM block_summary LIMIT 5", conn)',
      shape: "5 rows × 7 columns (from 112 blocks)",
      dtypes: "vector_store/energy_summary.db · pre-aggregated",
      columns: ["block", "customers", "records", "avg_daily_kwh", "peak_meter", "peak_day", "source_coverage"],
      numericCols: [1, 2, 3],
      rows: [
        ["cleaned_block_0.csv", "50", "9955", "21.69", "MAC004179", "2012-11-03", "partial_days_1_to_12"],
        ["cleaned_block_1.csv", "50", "31731", "18.72", "MAC000569", "2013-11-16", "full_halfhourly"],
        ["cleaned_block_10.csv", "50", "12383", "13.85", "MAC000985", "2013-03-12", "partial_days_1_to_12"],
        ["cleaned_block_100.csv", "50", "31836", "7.54", "MAC002852", "2013-01-22", "full_halfhourly"],
        ["cleaned_block_101.csv", "50", "30246", "8.23", "MAC004333", "2012-05-10", "full_halfhourly"],
      ],
    },
    txtGuides: [
      {
        file: "energy_guide.txt",
        section: "1. Energy Basics & Electricity Units",
        content: "Power (kW) is the rate of electricity use at a single moment, while Energy (kWh) is power multiplied by time. Running a 1,000-watt (1 kW) appliance for 1 hour uses 1 kWh. Typical household smart-meter consumption in this dataset averages about 10 kWh per day (~300 kWh per month).",
        query: "What is energy and what is the difference between kW and kWh?",
      },
      {
        file: "energy_guide.txt",
        section: "3. Modern Lighting Efficiency",
        content: "LED bulbs use 80% to 85% less electricity than traditional incandescent bulbs and last 15 to 25 times longer. A 9-watt to 10-watt LED bulb matches the brightness of a 60-watt incandescent bulb or a 15-watt CFL without containing mercury.",
        query: "Which bulb saves more electricity: LED, CFL, or incandescent?",
      },
      {
        file: "energy.txt + energy_guide.txt",
        section: "4. Cooling & AC Optimization",
        content: "Ceiling fans cost about 30 paise/hour compared to Rs. 10.00/hour for room ACs. Raising the thermostat by 1 deg C above 22 deg C saves 3% to 5%, while shading sunlit windows cuts AC cooling energy use by up to 40%.",
        query: "Compare running a ceiling fan vs a room air conditioner, and give practical ways to cut AC electricity use.",
      },
      {
        file: "energy_guide.txt",
        section: "5. Standby Loads & Water Heating",
        content: "Plugged-in chargers, set-top boxes, and idle monitors draw 5% to 10% of home electricity as vampire standby loads. Water heating represents 15% to 20% of household energy; lowering water heaters from 60 deg C to 50 deg C saves ~18%.",
        query: "Why is MAC001862's electricity usage so high, and how can they lower it?",
      },
    ],
    vectorChunks: [
      { id: "chunk[0]", type: "TXT", source: "energy.txt", text: "[TXT] (energy.txt) Tips for energy conservation — Lighting System: One of the best energy-saving devices is the light switch. Turn off lights when not required..." },
      { id: "chunk[27]", type: "CSV", source: "Dataset Overview", text: "[CSV] (Dataset Overview) Smart-meter dataset spans 112 block files (32 full-calendar half-hourly blocks + 80 daily-only blocks), 5,558 unique households (LCLid), and 2,583,110 daily records. Overall average daily consumption is 10.01 kWh per day." },
      { id: "chunk[28]", type: "CSV", source: "Yearly Trends", text: "[CSV] (Yearly Smart-Meter Consumption Trends) 2011: 6,098 records, total 72,915.24 kWh, avg 11.96 kWh/day, peak 66.40 kWh | 2012: 921,520 records, total 9,023,790.22 kWh, avg 9.79 kWh/day | 2013: 1,433,578 records..." },
      { id: "chunk[35]", type: "CSV", source: "cleaned_block_101.csv", text: "[CSV] (Summary - cleaned_block_101.csv) Block summary (full_halfhourly): 50 smart meters, 30,246 daily records. Average daily household consumption: 8.23 kWh (mean reading 0.172 kWh). Peak single-day usage: 49.49 kWh by meter MAC004333." },
      { id: "chunk[120]", type: "CSV", source: "cleaned_block_79.csv", text: "[CSV] (Summary - cleaned_block_79.csv) Block summary (full_daily_csv): 50 smart meters, 30,349 daily records. Average daily household consumption: 9.42 kWh (mean reading 0.197 kWh). Peak single-day usage: 62.89 kWh by meter MAC002367." },
    ],
  };

  function escapeHtml(raw) {
    return String(raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInline(escaped) {
    let out = escaped
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/\*\*/g, "")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[CSV\]/g, '<span class="cite-pill csv">Meter Data</span>')
      .replace(/\[TXT\]/g, '<span class="cite-pill txt">Guide</span>')
      .replace(/\[General Knowledge\]/g, '<span class="cite-pill gen">General</span>');
    return out;
  }

  function renderAnswerHtml(text) {
    const lines = text.split(/\r?\n/);
    const out = [];
    let inList = false;

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed) {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        continue;
      }

      const lineHtml = formatInline(escapeHtml(trimmed));
      if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${lineHtml.slice(2)}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        out.push(`<p>${lineHtml}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  function buildApiUrl(path) {
    const base = (API_CONFIG.apiBaseUrl || "").replace(/\/$/, "");
    return `${base}${path}`;
  }

  async function checkHealth() {
    const res = await fetch(buildApiUrl("/health"));
    if (!res.ok) throw new Error(`Health check failed (${res.status})`);
    return await res.json();
  }

  async function queryAssistant(query, signal) {
    const cleanQuery = String(query || "").replace(/^@(?:csv|txt|sqlite|telemetry|efficiency|grid)\s+/i, "").trim() || String(query || "").trim();
    const res = await fetch(buildApiUrl("/ask"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: cleanQuery, top_k: 8 }),
      signal,
    });
    if (!res.ok) {
      let detail = `API error (${res.status})`;
      try {
        const body = await res.json();
        if (body && body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      } catch (_) {}
      throw new Error(detail);
    }
    return await res.json();
  }

  return {
    API_CONFIG,
    HOURLY_GRID_LOAD,
    DATA_SAMPLES,
    escapeHtml,
    renderAnswerHtml,
    checkHealth,
    queryAssistant,
  };
})();
