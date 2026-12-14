/**
 * GridMind — Multipage UI Controller (Overview · Chatbot · Data Sample)
 * Coordinates Lenis smooth scroll, GSAP ScrollTrigger, ReactBits primitives,
 * ReactBits PromptBar, ChatGPT-style suggestions, and Pandas df.head() showcase.
 */

(function () {
  const DATA = window.GridRagData;
  const RB = window.GridReactBits;
  const pageType = document.body.getAttribute("data-page") || "landing";

  const htmlEl = document.documentElement;
  const wavesCanvas = document.getElementById("waves-canvas");
  const glassNav = document.querySelector(".glass-nav");
  const scrollProgress = document.getElementById("scroll-progress");
  const themeBtn = document.getElementById("theme-btn");
  const iconSun = document.getElementById("icon-sun");
  const iconMoon = document.getElementById("icon-moon");
  const backToTopBtn = document.getElementById("back-to-top-btn");

  let lenisInstance = null;
  let wavesController = null;
  let isBusy = false;

  // ---------------------------------------------------------
  // 1. Theme Management
  // ---------------------------------------------------------
  function applyTheme(theme) {
    htmlEl.setAttribute("data-theme", theme);
    localStorage.setItem("gridmind-theme", theme);
    const isLight = theme === "light";
    if (iconSun) iconSun.classList.toggle("hidden", !isLight);
    if (iconMoon) iconMoon.classList.toggle("hidden", isLight);
    if (wavesController) wavesController.redraw();
  }

  applyTheme(localStorage.getItem("gridmind-theme") || "dark");

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = htmlEl.getAttribute("data-theme") === "light" ? "dark" : "light";
      applyTheme(next);
    });
  }

  function scrollToTarget(target, offset = -76) {
    if (lenisInstance) {
      lenisInstance.scrollTo(target, { offset, duration: 1.0 });
      return;
    }
    window.scrollTo({ top: typeof target === "number" ? target : 0, behavior: "smooth" });
  }

  if (backToTopBtn) {
    backToTopBtn.addEventListener("click", () => scrollToTarget(0));
  }

  function openInChatbot(query) {
    window.location.href = `./chatbot.html?q=${encodeURIComponent(query)}`;
  }

  // ---------------------------------------------------------
  // 2. Lenis + GSAP + ReactBits Core Motion
  // ---------------------------------------------------------
  function initMotion() {
    if (RB) {
      wavesController = RB.initWaves(wavesCanvas);
      RB.initGlassSurfaces();
      RB.initSpotlightCards();
      RB.initMagnets();
      RB.initDecryptElements();
    }

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (!reduceMotion && typeof window.Lenis !== "undefined") {
      lenisInstance = new window.Lenis({
        duration: 1.15,
        easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
        smoothWheel: true,
      });

      lenisInstance.on("scroll", ({ scroll, progress }) => {
        if (glassNav) glassNav.classList.toggle("is-scrolled", scroll > 36);
        if (scrollProgress) scrollProgress.style.transform = `scaleX(${Math.min(1, Math.max(0, progress || 0))})`;
        if (typeof window.ScrollTrigger !== "undefined") {
          window.ScrollTrigger.update();
        }
      });

      if (typeof window.gsap !== "undefined") {
        window.gsap.ticker.add((time) => {
          lenisInstance.raf(time * 1000);
        });
        window.gsap.ticker.lagSmoothing(0);
      } else {
        const raf = (time) => {
          lenisInstance.raf(time);
          requestAnimationFrame(raf);
        };
        requestAnimationFrame(raf);
      }
    } else {
      window.addEventListener(
        "scroll",
        () => {
          const y = window.scrollY;
          const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
          if (glassNav) glassNav.classList.toggle("is-scrolled", y > 36);
          if (scrollProgress) scrollProgress.style.transform = `scaleX(${Math.min(1, Math.max(0, y / max))})`;
        },
        { passive: true }
      );
    }

    if (typeof window.gsap === "undefined") return;
    const gsap = window.gsap;
    if (typeof window.ScrollTrigger !== "undefined") {
      gsap.registerPlugin(window.ScrollTrigger);
    }

    if (RB) RB.initCountUps();
    if (reduceMotion) return;

    const blurTarget = document.querySelector('[data-rb="blur-text"]');
    if (RB && blurTarget) {
      RB.animateBlurText(blurTarget, { duration: 0.9, stagger: 0.042, delay: 0.06 });
    }

    if (pageType === "landing") {
      gsap.from([".hero-kicker", ".hero-lead", ".hero-cta-row", ".hero-meta-row"], {
        y: 16,
        opacity: 0,
        duration: 0.72,
        stagger: 0.07,
        delay: 0.14,
        ease: "power3.out",
        clearProps: "transform",
      });

      gsap.from(".hero-specimen", {
        y: 22,
        opacity: 0,
        duration: 0.85,
        delay: 0.22,
        ease: "power3.out",
        clearProps: "transform",
      });

      gsap.from(".spark-bar", {
        scaleY: 0,
        duration: 0.65,
        stagger: 0.018,
        delay: 0.4,
        ease: "power3.out",
      });

      if (typeof window.ScrollTrigger !== "undefined") {
        gsap.from(".metric-ledger", {
          y: 14,
          duration: 0.6,
          ease: "power3.out",
          clearProps: "transform",
          scrollTrigger: { trigger: ".metric-ledger", start: "top 98%", once: true },
        });
      }
    } else if (pageType === "chatbot") {
      gsap.from([".chat-welcome", ".composer-dock-centered"], {
        y: 16,
        opacity: 0,
        duration: 0.68,
        stagger: 0.09,
        ease: "power3.out",
        clearProps: "transform",
      });
    } else if (pageType === "samples") {
      gsap.from([".samples-lead", ".metric-ledger", ".samples-toolbar"], {
        y: 16,
        opacity: 0,
        duration: 0.68,
        stagger: 0.07,
        delay: 0.1,
        ease: "power3.out",
        clearProps: "transform",
      });
    }

    const refreshTriggers = () => window.ScrollTrigger && window.ScrollTrigger.refresh();
    window.addEventListener("load", refreshTriggers);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(refreshTriggers);
    }
  }

  // ---------------------------------------------------------
  // 3. Page 1: Landing Page Sparkline
  // ---------------------------------------------------------
  function formatHour12(h) {
    const suffix = h < 12 ? "AM" : "PM";
    const h12 = h % 12 || 12;
    return `${h12}:00 ${suffix}`;
  }

  function initLandingPage() {
    const sparkBars = document.getElementById("spark-bars");
    const sparkReadout = document.getElementById("spark-readout");
    if (!sparkBars || !DATA) return;

    const maxVal = Math.max(...DATA.HOURLY_GRID_LOAD);
    sparkBars.innerHTML = "";

    DATA.HOURLY_GRID_LOAD.forEach((val, hour) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const pct = Math.max(16, Math.round((val / maxVal) * 100));
      btn.className = "spark-bar";
      if (hour >= 18 && hour <= 21) btn.classList.add("is-peak");
      else if (hour >= 2 && hour <= 5) btn.classList.add("is-trough");

      btn.style.height = `${pct}%`;
      const label = `${formatHour12(hour)} · ${val.toFixed(3)} kWh/30m`;
      btn.setAttribute("aria-label", label);
      btn.title = `${label} — click to open in Chatbot`;

      btn.addEventListener("mouseenter", () => {
        if (sparkReadout) {
          sparkReadout.innerHTML = `<span>${formatHour12(hour)}</span><strong class="mono">${val.toFixed(3)} kWh/30m</strong>`;
        }
      });

      btn.addEventListener("click", () => {
        openInChatbot("What patterns exist in electricity demand across hours of the day and weekdays?");
      });

      sparkBars.appendChild(btn);
    });

    sparkBars.addEventListener("mouseleave", () => {
      if (sparkReadout) {
        sparkReadout.innerHTML = `<span>Peak 7:00 PM</span><strong class="mono">0.321 kWh/30m</strong>`;
      }
    });
  }

  // ---------------------------------------------------------
  // 4. Page 2: ChatGPT-Style Chatbot + ReactBits PromptBar
  // ---------------------------------------------------------
  function initChatbotPage() {
    const chatScroll = document.getElementById("chat-scroll");
    const studioEmpty = document.getElementById("studio-empty");
    const threadView = document.getElementById("thread-view");
    const newChatBtn = document.getElementById("new-chat-btn");
    const engineStatus = document.getElementById("engine-status");
    const promptHost = document.getElementById("prompt-bar-host");
    const suggestionsWrap = document.getElementById("chatgpt-suggestions");

    if (!promptHost || !threadView || !DATA || !window.GridPromptBar) return;

    if (engineStatus && DATA.checkHealth) {
      DATA.checkHealth()
        .then((h) => {
          engineStatus.textContent = h.ready ? "Ready · Live Telemetry" : "Initializing...";
        })
        .catch(() => {
          engineStatus.textContent = "Service Offline";
        });
    }

    let abortCtrl = null;
    let promptBarCtrl = null;

    function scrollThreadToBottom() {
      chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    function animateNodeIn(node) {
      if (typeof window.gsap === "undefined") return;
      window.gsap.fromTo(node, { y: 12, opacity: 0 }, { y: 0, opacity: 1, duration: 0.4, ease: "power2.out" });
    }

    function enterChatView() {
      studioEmpty.classList.add("hidden");
      threadView.classList.remove("hidden");
      if (newChatBtn) newChatBtn.classList.remove("hidden");
    }

    function resetToEmpty() {
      if (isBusy && abortCtrl) abortCtrl.abort();
      threadView.innerHTML = "";
      threadView.classList.add("hidden");
      studioEmpty.classList.remove("hidden");
      if (newChatBtn) newChatBtn.classList.add("hidden");
      if (window.location.search) {
        window.history.replaceState({}, "", "./chatbot.html");
      }
      promptBarCtrl.focus();
    }

    function appendUserMessage(query, attachments = []) {
      enterChatView();
      const row = document.createElement("div");
      row.className = "msg-user-row";
      const attachHtml = attachments.length
        ? `<div class="mono" style="font-size:0.7rem;opacity:0.75;margin-bottom:4px;">Files: ${attachments.map(DATA.escapeHtml).join(", ")}</div>`
        : "";
      row.innerHTML = `<div class="user-bubble">${attachHtml}${DATA.escapeHtml(query)}</div>`;
      threadView.appendChild(row);
      animateNodeIn(row);
      scrollThreadToBottom();
    }

    function appendLoadingCard() {
      const card = document.createElement("article");
      card.className = "answer-card";
      card.innerHTML = `
        <div class="answer-card-top">
          <div class="source-mix">
            <span class="tag tag-csv">Analyzing Telemetry</span>
          </div>
          <span class="provider-label">Searching records...</span>
        </div>
        <div class="typing-dots"><span></span><span></span><span></span></div>
      `;
      threadView.appendChild(card);
      animateNodeIn(card);
      scrollThreadToBottom();
      return card;
    }

    function populateAnswerCard(card, data) {
      const sources = Array.isArray(data.retrieved_sources) ? data.retrieved_sources : [];
      const csvCount = sources.filter((s) => s.source_type === "CSV").length;
      const txtCount = sources.filter((s) => s.source_type === "TXT").length;

      const mixBadges = [];
      if (csvCount) mixBadges.push(`<span class="tag tag-csv">${csvCount} Meter Record${csvCount > 1 ? "s" : ""}</span>`);
      if (txtCount) mixBadges.push(`<span class="tag tag-txt">${txtCount} Guide${txtCount > 1 ? "s" : ""}</span>`);
      if (!mixBadges.length) mixBadges.push(`<span class="tag tag-hybrid">Assistant</span>`);

      const evidenceHtml = sources.length
        ? `
          <details class="evidence-details">
            <summary class="evidence-summary">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
                <polyline points="9 18 15 12 9 6" />
              </svg>
              <span>Verified Sources (${sources.length})</span>
            </summary>
            <div class="evidence-list">
              ${sources
                .map((src) => {
                  const cls = src.source_type === "TXT" ? "tag-txt" : "tag-csv";
                  const label = src.source_type === "TXT" ? "Advisory Guide" : "Meter Telemetry";
                  const sim = typeof src.similarity === "number" ? Math.round(src.similarity * 100) : 0;
                  const cleanText = String(src.text || "").replace(/^\[(?:CSV|TXT)\]\s*/i, "");
                  return `
                    <div class="evidence-item">
                      <div class="evidence-head">
                        <span class="tag ${cls}">#${src.rank || ""} ${label}</span>
                        <span class="match-bar-wrap">
                          <span class="match-track"><span class="match-fill" style="width:${sim}%"></span></span>
                          <span>${sim}% match</span>
                        </span>
                      </div>
                      <p class="evidence-text">${DATA.escapeHtml(cleanText)}</p>
                    </div>
                  `;
                })
                .join("")}
            </div>
          </details>
        `
        : "";

      const followups = Array.isArray(data.followups) ? data.followups : [];
      const followupsHtml = followups.length
        ? `
          <div class="followup-suggestions">
            ${followups
              .map((fq) => `<button class="chip" type="button" data-dynamic-query="${DATA.escapeHtml(fq)}">${DATA.escapeHtml(fq)}</button>`)
              .join("")}
          </div>
        `
        : "";

      const latencyStr = typeof data.latency_s === "number" ? ` · ${data.latency_s.toFixed(1)}s` : "";
      const modelTag = `GridMind Verified${latencyStr}`;

      card.innerHTML = `
        <div class="answer-card-top">
          <div class="source-mix">${mixBadges.join("")}</div>
          <div class="provider-right">
            <span class="provider-label">${DATA.escapeHtml(modelTag)}</span>
            <button class="copy-btn" type="button">Copy</button>
          </div>
        </div>
        <div class="answer-prose">${DATA.renderAnswerHtml(data.answer || "")}</div>
        ${evidenceHtml}
        ${followupsHtml}
      `;

      const copyBtn = card.querySelector(".copy-btn");
      if (copyBtn) {
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(data.answer || "");
            copyBtn.textContent = "Copied!";
            setTimeout(() => {
              copyBtn.textContent = "Copy";
            }, 1400);
          } catch (_) {}
        });
      }

      card.querySelectorAll("[data-dynamic-query]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const q = btn.getAttribute("data-dynamic-query");
          if (q) runQuery(q, promptBarCtrl.getMeta());
        });
      });

      animateNodeIn(card);
      scrollThreadToBottom();
    }

    async function runQuery(rawQuery, meta = {}) {
      const query = rawQuery.trim();
      if (!query || isBusy) return;

      isBusy = true;
      abortCtrl = new AbortController();
      promptBarCtrl.setBusy(true);

      appendUserMessage(query, meta.attachments || []);
      const loadingCard = appendLoadingCard();

      try {
        const data = await DATA.queryAssistant(query, abortCtrl.signal);
        populateAnswerCard(loadingCard, data);
      } catch (err) {
        if (err.name === "AbortError") {
          populateAnswerCard(loadingCard, {
            answer: "Generation stopped.",
            retrieved_sources: [],
          });
        } else {
          populateAnswerCard(loadingCard, {
            answer: `Could not reach the backend service: ${err.message}`,
            retrieved_sources: [],
          });
        }
      } finally {
        isBusy = false;
        abortCtrl = null;
        promptBarCtrl.setBusy(false);
      }
    }

    promptBarCtrl = window.GridPromptBar.mount(promptHost, {
      onSend(text, meta) {
        runQuery(text, meta);
      },
      onStop() {
        if (abortCtrl) abortCtrl.abort();
      },
    });

    if (suggestionsWrap) {
      suggestionsWrap.querySelectorAll("[data-query]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const q = btn.getAttribute("data-query");
          if (q) runQuery(q, promptBarCtrl.getMeta());
        });
      });
    }

    if (newChatBtn) newChatBtn.addEventListener("click", resetToEmpty);

    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) {
        e.preventDefault();
        promptBarCtrl.focus();
      }
    });

    const incomingQuery = new URLSearchParams(window.location.search).get("q");
    if (incomingQuery && incomingQuery.trim()) {
      setTimeout(() => runQuery(incomingQuery.trim(), promptBarCtrl.getMeta()), 240);
    }
  }

  // ---------------------------------------------------------
  // 5. Page 3: Pandas df.head() CSV Showcase + Corpus Samples
  // ---------------------------------------------------------
  function initSamplesPage() {
    const samplesRoot = document.getElementById("samples-root");
    const searchInput = document.getElementById("sample-search");
    const tabButtons = document.querySelectorAll("[data-sample-tab]");
    if (!samplesRoot || !DATA || !DATA.DATA_SAMPLES) return;

    const S = DATA.DATA_SAMPLES;
    let activeTab = "all";
    let searchTerm = "";

    const matchesSearch = (txt) => !searchTerm || String(txt).toLowerCase().includes(searchTerm);

    function renderDataFrameCard(df, badgeCls, badgeLabel, actionQuery) {
      const filteredRows = df.rows.filter((r) => matchesSearch(r.join(" ")));
      if (!filteredRows.length && searchTerm) return "";

      const numSet = new Set(df.numericCols || []);
      const dirtySet = new Set(df.dirtyRows || []);

      return `
        <article class="sample-panel" data-rb="glass">
          <div class="sample-panel-head">
            <div>
              <span class="tag ${badgeCls}">${DATA.escapeHtml(badgeLabel)}</span>
              <h2>${DATA.escapeHtml(df.shape)}</h2>
            </div>
            ${
              actionQuery
                ? `<a class="ask-sample-btn mono" href="./chatbot.html?q=${encodeURIComponent(actionQuery)}">Query in Chatbot &rarr;</a>`
                : ""
            }
          </div>

          <div class="df-table-wrap" data-lenis-prevent>
            <div class="df-code-bar">
              <span><span class="df-code-prompt">&gt;&gt;&gt;</span>${DATA.escapeHtml(df.command)}</span>
              <span class="mono">${DATA.escapeHtml(df.dtypes)}</span>
            </div>
            <table class="df-table">
              <thead>
                <tr>
                  <th class="df-idx" aria-label="Index"></th>
                  ${df.columns.map((c, idx) => `<th class="${numSet.has(idx) ? "is-num" : "is-str"}">${DATA.escapeHtml(c)}</th>`).join("")}
                </tr>
              </thead>
              <tbody>
                ${df.rows
                  .map((row, idx) => {
                    if (searchTerm && !matchesSearch(row.join(" "))) return "";
                    const dirty = dirtySet.has(idx) ? "is-dirty" : "";
                    return `
                      <tr class="${dirty}">
                        <th class="df-idx" scope="row">${idx}</th>
                        ${row
                          .map((val, colIdx) => {
                            const cls = [];
                            if (numSet.has(colIdx)) cls.push("is-num");
                            if (val === "NaN") cls.push("is-nan");
                            return `<td class="${cls.join(" ")}">${DATA.escapeHtml(val)}</td>`;
                          })
                          .join("")}
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table>
            <div class="df-footer">
              <span>${DATA.escapeHtml(df.shape)}</span>
              <span>Pandas DataFrame preview</span>
            </div>
          </div>
        </article>
      `;
    }

    function renderTxtPanel() {
      const cards = S.txtGuides.filter((c) => matchesSearch(`${c.file} ${c.section} ${c.content}`));
      if (!cards.length && searchTerm) return "";

      return `
        <article class="sample-panel" data-rb="glass">
          <div class="sample-panel-head">
            <div>
              <span class="tag tag-txt">Advisory Guides</span>
              <h2>Energy Efficiency Knowledge Base</h2>
              <p>Cleaned excerpts from <code>Data/energy.txt</code> and <code>Data/energy_guide.txt</code>.</p>
            </div>
          </div>
          <div class="sample-cards-grid">
            ${cards
              .map(
                (c) => `
                <div class="sample-card">
                  <div class="sample-card-top">
                    <span class="tag tag-txt">TXT GUIDE</span>
                    <span class="mono" style="font-size:0.7rem;color:var(--ink-muted)">${DATA.escapeHtml(c.file)}</span>
                  </div>
                  <h3>${DATA.escapeHtml(c.section)}</h3>
                  <p>${DATA.escapeHtml(c.content)}</p>
                  ${
                    c.query
                      ? `<a class="ask-sample-btn mono" href="./chatbot.html?q=${encodeURIComponent(c.query)}">Ask about this guide &rarr;</a>`
                      : ""
                  }
                </div>
              `
              )
              .join("")}
          </div>
        </article>
      `;
    }

    function renderVectorPanel() {
      const vecs = S.vectorChunks.filter((v) => matchesSearch(`${v.id} ${v.type} ${v.source} ${v.text}`));
      if (!vecs.length && searchTerm) return "";

      return `
        <article class="sample-panel" data-rb="glass">
          <div class="sample-panel-head">
            <div>
              <span class="tag tag-hybrid">Semantic Index Segments</span>
              <h2>Indexed Retrieval Snippets</h2>
              <p>Representative tagged records surfaced alongside metered analytics during answer synthesis.</p>
            </div>
          </div>
          <div class="vector-list">
            ${vecs
              .map((v) => {
                const tagCls = v.type === "TXT" ? "tag-txt" : "tag-csv";
                return `
                  <div class="vector-row">
                    <div class="sample-card-top">
                      <span class="tag ${tagCls}">${DATA.escapeHtml(v.id)} · ${DATA.escapeHtml(v.type)}</span>
                      <span class="mono" style="font-size:0.7rem;color:var(--ink-muted)">${DATA.escapeHtml(v.source)}</span>
                    </div>
                    <p>${DATA.escapeHtml(v.text)}</p>
                  </div>
                `;
              })
              .join("")}
          </div>
        </article>
      `;
    }

    function renderSamples() {
      const blocks = [];
      if (activeTab === "all" || activeTab === "halfhourly") {
        blocks.push(
          renderDataFrameCard(
            S.halfHourlyClean,
            "tag-csv",
            "CSV · Half-Hourly Clean (cleaned_block_15.csv)",
            "What is the average daily energy consumption of MAC000306 in March 2012, and when are their peak hours?"
          )
        );
        blocks.push(
          renderDataFrameCard(
            S.halfHourlyDirty,
            "tag-hybrid",
            "CSV · Half-Hourly Dirty Row Example (cleaned_block_45.csv)",
            "Analyze cleaned_block_45: how many customers are in block 45, what is the average daily usage, and who are the top consumers?"
          )
        );
      }
      if (activeTab === "all" || activeTab === "daily") {
        blocks.push(
          renderDataFrameCard(
            S.dailyBlock0,
            "tag-csv",
            "CSV · Daily Summary (cleaned_block_0.csv)",
            "What is MAC000002's consumption in February 2013?"
          )
        );
      }
      if (activeTab === "all" || activeTab === "sqlite") {
        blocks.push(
          renderDataFrameCard(
            S.sqliteCustomer,
            "tag-hybrid",
            "SQLite · customer_summary.head(5)",
            "Who are the highest and lowest active daily electricity consumers across the whole dataset?"
          )
        );
        blocks.push(
          renderDataFrameCard(
            S.sqliteBlock,
            "tag-csv",
            "SQLite · block_summary.head(5)",
            "What patterns exist in electricity demand across hours of the day and weekdays?"
          )
        );
      }
      if (activeTab === "all" || activeTab === "txt") {
        blocks.push(renderTxtPanel());
      }
      if (activeTab === "all" || activeTab === "vectors") {
        blocks.push(renderVectorPanel());
      }

      const htmlOut = blocks.filter(Boolean).join("");
      samplesRoot.innerHTML =
        htmlOut ||
        `<article class="sample-panel" data-rb="glass"><p class="mono" style="color:var(--ink-secondary)">No records matched "${DATA.escapeHtml(searchTerm)}". Try "MAC000306", "NaN", "block_45", or "LED".</p></article>`;

      if (RB) RB.initGlassSurfaces(samplesRoot);

      if (typeof window.gsap !== "undefined") {
        window.gsap.fromTo(
          samplesRoot.querySelectorAll(".sample-panel"),
          { y: 16, opacity: 0 },
          { y: 0, opacity: 1, duration: 0.42, stagger: 0.06, ease: "power2.out", clearProps: "transform" }
        );
      }
    }

    tabButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.getAttribute("data-sample-tab") || "all";
        tabButtons.forEach((b) => b.classList.toggle("is-active", b === btn));
        renderSamples();
      });
    });

    if (searchInput) {
      searchInput.addEventListener("input", () => {
        searchTerm = searchInput.value.trim().toLowerCase();
        renderSamples();
      });
    }

    renderSamples();
  }

  initMotion();
  if (pageType === "landing") initLandingPage();
  if (pageType === "chatbot") initChatbotPage();
  if (pageType === "samples") initSamplesPage();
})();
