/**
 * GridMind PromptBar — Clean ReactBits PromptBar (Minimal Bar + @ Sources + / Commands)
 *
 * Implements:
 *   - `@` Data Sources menu (CSV, TXT guides, SQLite, real MAC meters, & local attach)
 *   - `/` Slash command palette with sliding `.prompt-bar__glow` hover/keyboard tracker
 *   - Optional microphone dictation button with animated equalizer bars (`.prompt-bar__eq`)
 *   - `SendGlyph` SVG path morph (`ARROW_UP` <-> `SQUARE`) with squash & tilt physics
 *   - Removable local attachment chips (`.prompt-bar__chips`)
 *   Note: `data-rb="glass"` stays strictly on `.prompt-bar__field` (never outer `.prompt-bar`)
 *   so floating `@` / `/` menus above the bar are never clipped by `overflow: hidden`.
 */

window.GridPromptBar = (function () {
  const ARROW_UP = [12, 4.5, 18.5, 11, 14.25, 11, 14.25, 19.5, 9.75, 19.5, 9.75, 11, 5.5, 11];
  const SQUARE = [12, 6, 18, 6, 18, 12, 18, 18, 6, 18, 6, 12, 6, 6];
  const LINE = 22;

  const ICONS = {
    attach: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>',
    csv: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 15l4-4 4 3 5-6"/></svg>',
    txt: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h6"/></svg>',
    db: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>',
    meter: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 4 14h7l-1 8 9-12h-7l1-8z"/></svg>',
    mic: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10a7 7 0 0 0 14 0M12 19v3M8 22h8"/></svg>',
    file: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg>',
    cancel: '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>',
  };

  const mix = (a, b, t) => a + (b - a) * t;

  function pathAt(a, b, t) {
    let d = "";
    for (let i = 0; i < a.length; i += 2) {
      d += `${i ? "L" : "M"}${mix(a[i], b[i], t).toFixed(2)} ${mix(a[i + 1], b[i + 1], t).toFixed(2)}`;
    }
    return `${d}Z`;
  }

  function cubicBezierEase(x) {
    return x < 0.5 ? 8 * x * x * x * x : 1 - Math.pow(-2 * x + 2, 4) / 2;
  }

  function parseToken(draft) {
    const m = /(^|\s)([@/])([\w.-]*)$/.exec(draft);
    if (!m) return null;
    return { kind: m[2] === "@" ? "at" : "slash", query: m[3].toLowerCase(), start: m.index + m[1].length };
  }

  function escapeHtml(raw) {
    return String(raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function mount(host, userOpts = {}) {
    if (!host) return null;

    const opts = {
      placeholder: "Ask about meter usage, peak load hours, or efficiency savings...",
      sources: [
        { key: "telemetry", name: "Meter Telemetry", description: "Interval, daily & monthly kWh records", icon: "csv" },
        { key: "efficiency", name: "Efficiency Advisory", description: "Cooling, lighting & standby best practices", icon: "txt" },
        { key: "grid", name: "Grid Load Profile", description: "24-hour & weekday demand cycles", icon: "db" },
        { key: "mac000306", name: "Account MAC000306", description: "Residential usage & evening peak breakdown", icon: "meter" },
        { key: "mac001862", name: "Account MAC001862", description: "High-consumption audit & reduction plan", icon: "meter" },
        { key: "block45", name: "Feeder Zone 45", description: "Top consumer rankings & zone benchmark", icon: "csv" },
      ],
      commands: [
        { key: "monthly", name: "/monthly", description: "Residential monthly report & peak hours", prompt: "What is the average daily energy consumption of MAC000306 in March 2012, and when are their peak hours?" },
        { key: "audit", name: "/audit", description: "High-draw account audit & savings plan", prompt: "Why is MAC001862's electricity usage so high, and how can they lower it?" },
        { key: "zone", name: "/zone", description: "Feeder Zone 45 benchmark & top accounts", prompt: "Analyze cleaned_block_45: how many customers are in block 45, what is the average daily usage, and who are the top consumers?" },
        { key: "peak", name: "/peak", description: "24-hour & weekday demand curve", prompt: "What patterns exist in electricity demand across hours of the day and weekdays?" },
        { key: "cooling", name: "/cooling", description: "Cooling cost comparison & thermostat savings", prompt: "Compare running a ceiling fan vs a room air conditioner, and give practical ways to cut AC electricity use." },
        { key: "lighting", name: "/lighting", description: "LED vs CFL vs incandescent comparison", prompt: "Which bulb saves more electricity: LED, CFL, or incandescent?" },
      ],
      width: 720,
      radius: 16,
      maxRows: 5,
      morphDuration: 240,
      squash: 0.12,
      tilt: 8,
      pressScale: 0.96,
      ...userOpts,
    };

    const reduceMotion = () =>
      Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

    const state = {
      draft: "",
      attachments: [],
      dismissed: false,
      active: 0,
      busy: false,
      listening: false,
      lastOpen: null,
      morphT: 0,
      morphDir: -1,
      morphRaf: 0,
      speechRec: null,
    };

    host.innerHTML = `
      <div class="prompt-bar" style="--pb-w:${opts.width}px; --pb-radius:${opts.radius}px; --pb-press:${opts.pressScale};">
        <div class="prompt-bar__menu hidden" role="listbox"></div>
        <div class="prompt-bar__field" data-rb="glass" role="presentation">
          <div class="prompt-bar__chips hidden"></div>
          <textarea
            id="query-input"
            class="prompt-bar__input"
            rows="1"
            maxlength="1000"
            placeholder="${escapeHtml(opts.placeholder)}"
            aria-label="Prompt"
          ></textarea>
          <div class="prompt-bar__bar">
            <span class="pb-shortcut-legend mono"><code>@</code> data sources &nbsp;·&nbsp; <code>/</code> commands</span>
            <span class="prompt-bar__spacer"></span>
            <span id="char-counter" class="mono pb-char-count">0/1000</span>
            <button type="button" class="prompt-bar__tool pb-mic-btn" aria-label="Dictate" aria-pressed="false">
              ${ICONS.mic}
            </button>
            <button id="send-btn" type="button" class="prompt-bar__send" disabled aria-label="Send">
              <svg class="prompt-bar__glyph" viewBox="0 0 24 24" aria-hidden="true" fill="currentColor" stroke="currentColor" stroke-width="2" stroke-linejoin="round">
                <path class="pb-glyph-path" d="${pathAt(ARROW_UP, SQUARE, 0)}"></path>
              </svg>
            </button>
          </div>
        </div>
        <input class="pb-file-input hidden" type="file" multiple accept=".csv,.txt,.json,.log" />
      </div>
    `;

    const root = host.querySelector(".prompt-bar");
    const menuEl = host.querySelector(".prompt-bar__menu");
    const fieldEl = host.querySelector(".prompt-bar__field");
    const chipsEl = host.querySelector(".prompt-bar__chips");
    const inputEl = host.querySelector("#query-input");
    const charCounter = host.querySelector("#char-counter");
    const micBtn = host.querySelector(".pb-mic-btn");
    const sendBtn = host.querySelector("#send-btn");
    const glyphSvg = host.querySelector(".prompt-bar__glyph");
    const glyphPath = host.querySelector(".pb-glyph-path");
    const fileInput = host.querySelector(".pb-file-input");

    if (window.GridReactBits) {
      window.GridReactBits.initGlassSurfaces(host);
    }

    const focusInput = () => inputEl.focus({ preventScroll: true });

    function activeMenuInfo() {
      const token = state.dismissed ? null : parseToken(state.draft);
      if (!token) return { open: null, token: null, query: "", list: [] };

      const q = token.query;
      if (token.kind === "at") {
        const list = opts.sources.filter(
          (s) =>
            !q ||
            s.name.toLowerCase().includes(q) ||
            s.key.toLowerCase().includes(q) ||
            (s.description && s.description.toLowerCase().includes(q))
        );
        return { open: "at", token, query: q, list };
      }

      const list = opts.commands.filter(
        (c) =>
          !q ||
          c.name.replace(/^\//, "").toLowerCase().includes(q) ||
          c.description.toLowerCase().includes(q)
      );
      return { open: "slash", token, query: q, list };
    }

    function autoResizeInput() {
      inputEl.style.height = "0px";
      const maxH = LINE * opts.maxRows;
      inputEl.style.height = `${Math.min(Math.max(LINE, inputEl.scrollHeight), maxH)}px`;
      inputEl.style.overflowY = inputEl.scrollHeight > maxH ? "auto" : "hidden";
      charCounter.textContent = `${state.draft.length}/1000`;
    }

    function morphGlyph(toBusy) {
      const target = toBusy ? 1 : 0;
      state.morphDir = toBusy ? 1 : -1;
      if (state.morphT === target) return;
      if (state.morphRaf) cancelAnimationFrame(state.morphRaf);

      if (reduceMotion()) {
        state.morphT = target;
        glyphPath.setAttribute("d", pathAt(ARROW_UP, SQUARE, target));
        glyphSvg.style.transform = "";
        return;
      }

      const startT = state.morphT;
      const startTime = performance.now();
      const dur = opts.morphDuration;

      function step(now) {
        const raw = Math.min(1, (now - startTime) / dur);
        const eased = cubicBezierEase(raw);
        const v = mix(startT, target, eased);
        state.morphT = v;

        glyphPath.setAttribute("d", pathAt(ARROW_UP, SQUARE, v));
        const goo = Math.sin(v * Math.PI);
        const sx = 1 - opts.squash * goo;
        glyphSvg.style.transform = goo ? `rotate(${state.morphDir * opts.tilt * goo}deg) scale(${sx}, ${1 / sx})` : "";

        if (raw < 1) {
          state.morphRaf = requestAnimationFrame(step);
        } else {
          state.morphT = target;
          glyphSvg.style.transform = "";
          state.morphRaf = 0;
        }
      }
      state.morphRaf = requestAnimationFrame(step);
    }

    function updateChips() {
      if (!state.attachments.length) {
        chipsEl.classList.add("hidden");
        chipsEl.innerHTML = "";
        return;
      }
      chipsEl.classList.remove("hidden");
      chipsEl.innerHTML = state.attachments
        .map(
          (file, idx) => `
          <span class="prompt-bar__chip">
            ${ICONS.file}
            <span class="prompt-bar__chip-name">${escapeHtml(file)}</span>
            <button type="button" class="prompt-bar__chip-x" data-remove-chip="${idx}" aria-label="Remove ${escapeHtml(file)}">
              ${ICONS.cancel}
            </button>
          </span>`
        )
        .join("");

      chipsEl.querySelectorAll("[data-remove-chip]").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const idx = parseInt(btn.getAttribute("data-remove-chip"), 10);
          state.attachments.splice(idx, 1);
          updateChips();
          updateControls();
        });
      });
    }

    function positionMenuGlow(openKind) {
      const glow = menuEl.querySelector(".prompt-bar__glow");
      if (!glow) return;
      const rows = Array.from(menuEl.querySelectorAll(".prompt-bar__row"));
      const { list } = activeMenuInfo();
      const cursor = Math.min(state.active, Math.max(0, list.length - 1));
      const row = rows[cursor];
      if (!row) {
        glow.style.opacity = "0";
        return;
      }
      const fresh = state.lastOpen !== openKind;
      state.lastOpen = openKind;
      if (fresh) glow.style.transition = "none";
      glow.style.top = `${row.offsetTop}px`;
      glow.style.height = `${row.offsetHeight}px`;
      glow.style.opacity = "1";
      if (fresh) {
        void glow.offsetHeight;
        glow.style.transition = "";
      }
      rows.forEach((r, i) => r.setAttribute("aria-selected", i === cursor ? "true" : "false"));
    }

    function renderMenu() {
      const { open, query, list } = activeMenuInfo();
      if (!open) {
        menuEl.classList.add("hidden");
        menuEl.innerHTML = "";
        state.lastOpen = null;
        return;
      }

      menuEl.classList.remove("hidden");
      menuEl.setAttribute("data-kind", open);
      menuEl.setAttribute("aria-label", open === "at" ? "Data sources" : "Slash commands");

      const rowsHtml = list.length
        ? list
            .map(
              (row, i) => `
            <button type="button" role="option" class="prompt-bar__row" data-row-idx="${i}">
              ${open === "at" ? `<span class="prompt-bar__row-icon">${ICONS[row.icon] || ICONS.txt}</span>` : ""}
              <span class="prompt-bar__row-name">${escapeHtml(row.name)}</span>
              ${row.description ? `<span class="prompt-bar__row-desc">${escapeHtml(row.description)}</span>` : ""}
            </button>`
            )
            .join("")
        : `<div class="prompt-bar__empty">No matches for “${escapeHtml(query)}”</div>`;

      menuEl.innerHTML = `<span class="prompt-bar__glow" aria-hidden="true"></span>${rowsHtml}`;

      menuEl.querySelectorAll(".prompt-bar__row").forEach((btn) => {
        const idx = parseInt(btn.getAttribute("data-row-idx"), 10);
        btn.addEventListener("mousedown", (e) => e.preventDefault());
        btn.addEventListener("pointerenter", () => {
          state.active = idx;
          positionMenuGlow(open);
        });
        btn.addEventListener("click", () => pickRow(list[idx]));
      });

      positionMenuGlow(open);
    }

    function pickRow(row) {
      if (!row) return;
      const { open, token } = activeMenuInfo();
      const head = token ? state.draft.slice(0, token.start) : state.draft;

      if (row.attach) {
        state.draft = head;
        inputEl.value = head;
        fileInput.click();
      } else if (open === "at") {
        const atPrompts = {
          grid: "What patterns exist in electricity demand across hours of the day and weekdays?",
          mac000306: "What is the average daily energy consumption of MAC000306 in March 2012, and when are their peak hours?",
          mac001862: "Why is MAC001862's electricity usage so high, and how can they lower it?",
          block45: "Analyze cleaned_block_45: how many customers are in block 45, what is the average daily usage, and who are the top consumers?",
        };
        const nextText = head ? `${head}@${row.key} ` : (atPrompts[row.key] || `@${row.key} `);
        state.draft = nextText;
        inputEl.value = nextText;
      } else {
        const nextText = head ? `${head}${row.prompt}` : row.prompt;
        state.draft = nextText;
        inputEl.value = nextText;
      }

      state.dismissed = false;
      autoResizeInput();
      renderMenu();
      updateControls();
      focusInput();
    }

    function closeMenus() {
      if (menuEl.classList.contains("hidden")) return;
      state.dismissed = true;
      renderMenu();
    }

    function updateControls() {
      const canSend = state.draft.trim().length > 0 || state.attachments.length > 0;
      const armed = state.busy || canSend;
      sendBtn.disabled = !armed;
      sendBtn.toggleAttribute("data-armed", armed);
      sendBtn.setAttribute("aria-label", state.busy ? "Stop" : "Send");

      if (state.listening) {
        micBtn.innerHTML = '<span class="prompt-bar__eq" aria-hidden="true"><i></i><i></i><i></i></span>';
        micBtn.setAttribute("data-on", "");
        micBtn.setAttribute("aria-pressed", "true");
        inputEl.placeholder = "Listening… click mic to finish";
      } else {
        micBtn.innerHTML = ICONS.mic;
        micBtn.removeAttribute("data-on");
        micBtn.setAttribute("aria-pressed", "false");
        inputEl.placeholder = opts.placeholder;
      }
    }

    function triggerSend() {
      const text = state.draft.trim();
      if (state.busy) {
        opts.onStop?.();
        return;
      }
      if (!text && !state.attachments.length) return;

      const meta = {
        attachments: [...state.attachments],
      };

      state.draft = "";
      state.attachments = [];
      state.dismissed = false;
      inputEl.value = "";
      autoResizeInput();
      updateChips();
      renderMenu();
      updateControls();
      focusInput();

      opts.onSend?.(text || `Attached: ${meta.attachments.join(", ")}`, meta);
    }

    inputEl.addEventListener("input", () => {
      state.draft = inputEl.value;
      state.dismissed = false;
      state.active = 0;
      autoResizeInput();
      renderMenu();
      updateControls();
    });

    inputEl.addEventListener("keydown", (e) => {
      const { open, list } = activeMenuInfo();
      if (open && list.length) {
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          const cur = Math.min(state.active, list.length - 1);
          state.active = (cur + (e.key === "ArrowDown" ? 1 : list.length - 1)) % list.length;
          positionMenuGlow(open);
          return;
        }
        if ((e.key === "Enter" && !e.shiftKey) || e.key === "Tab") {
          e.preventDefault();
          pickRow(list[Math.min(state.active, list.length - 1)]);
          return;
        }
      }
      if (e.key === "Escape" && open) {
        e.preventDefault();
        closeMenus();
        return;
      }
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        triggerSend();
      }
    });

    micBtn.addEventListener("mousedown", (e) => e.preventDefault());
    micBtn.addEventListener("click", () => {
      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (state.listening) {
        state.listening = false;
        if (state.speechRec) {
          try {
            state.speechRec.stop();
          } catch (_) {}
          state.speechRec = null;
        }
        updateControls();
        focusInput();
        return;
      }

      state.listening = true;
      updateControls();

      if (SpeechRec) {
        const rec = new SpeechRec();
        rec.lang = "en-US";
        rec.interimResults = false;
        state.speechRec = rec;
        rec.onresult = (evt) => {
          const transcript = evt.results?.[0]?.[0]?.transcript || "";
          if (transcript) {
            state.draft = state.draft.trim() ? `${state.draft.trimEnd()} ${transcript}` : transcript;
            inputEl.value = state.draft;
            autoResizeInput();
          }
          state.listening = false;
          updateControls();
          focusInput();
        };
        rec.onerror = () => {
          state.listening = false;
          updateControls();
        };
        rec.onend = () => {
          state.listening = false;
          updateControls();
        };
        try {
          rec.start();
        } catch (_) {
          state.listening = false;
          updateControls();
        }
      } else {
        setTimeout(() => {
          if (!state.listening) return;
          state.listening = false;
          const voiceSample = "What patterns exist in electricity demand across hours of the day and weekdays?";
          state.draft = state.draft.trim() ? `${state.draft.trimEnd()} ${voiceSample}` : voiceSample;
          inputEl.value = state.draft;
          autoResizeInput();
          updateControls();
          focusInput();
        }, 1000);
      }
    });

    fileInput.addEventListener("change", () => {
      const picked = Array.from(fileInput.files || []).map((f) => f.name);
      if (picked.length) {
        state.attachments.push(...picked);
        updateChips();
        updateControls();
      }
      fileInput.value = "";
    });

    fieldEl.addEventListener("click", (e) => {
      if (!e.target.closest("button")) focusInput();
    });

    sendBtn.addEventListener("mousedown", (e) => e.preventDefault());
    sendBtn.addEventListener("pointerdown", (e) => {
      if (e.button === 0 && !sendBtn.disabled) sendBtn.setAttribute("data-pressed", "");
    });
    const clearPress = () => sendBtn.removeAttribute("data-pressed");
    sendBtn.addEventListener("pointerup", clearPress);
    sendBtn.addEventListener("pointercancel", clearPress);
    sendBtn.addEventListener("pointerleave", clearPress);
    sendBtn.addEventListener("click", triggerSend);

    document.addEventListener("pointerdown", (e) => {
      if (!root.contains(e.target)) closeMenus();
    });

    autoResizeInput();
    updateControls();

    return {
      setBusy(val) {
        state.busy = Boolean(val);
        root.toggleAttribute("data-busy", state.busy);
        updateControls();
        morphGlyph(state.busy);
      },
      focus() {
        focusInput();
      },
      clear() {
        state.draft = "";
        state.attachments = [];
        inputEl.value = "";
        autoResizeInput();
        updateChips();
        renderMenu();
        updateControls();
      },
      getMeta() {
        return {};
      },
    };
  }

  return { mount };
})();
