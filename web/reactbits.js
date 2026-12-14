/**
 * GridMind ReactBits-Inspired Free Motion & Glass Primitives (Zero-Build ES/Global Module)
 *
 * Adapted cleanly from ReactBits open-source primitives:
 *   - Waves        (monochrome architectural spline field behind frosted glass)
 *   - GlassSurface (diagonal sheen + masked hairline edge rim)
 *   - SpotlightCard(subtle warm specular reflection + tactile noise grain)
 *   - Magnet       (GSAP damped cursor pull)
 *   - BlurText     (GSAP word-by-word masked focus settle)
 *   - DecryptedText(cryptographic telemetry scramble-to-resolve)
 *   - CountUp      (GSAP ScrollTrigger metric odometer)
 */

window.GridReactBits = (function () {
  const prefersReducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // -------------------------------------------------------
  // 1. Waves — Monochrome Architectural Contour Canvas
  // -------------------------------------------------------
  function initWaves(canvas) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduce = prefersReducedMotion();
    let width = 0;
    let height = 0;
    let dpr = 1;
    let rafId = 0;
    let t = 0;

    const pointer = { x: -9999, y: -9999, sx: -9999, sy: -9999, active: false };
    const ripples = [];

    function readThemeStroke() {
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      return isLight
        ? {
            base: "rgba(18, 18, 20, 0.14)",
            accent: "rgba(182, 97, 30, 0.26)",
            mid: "rgba(18, 18, 20, 0.08)",
          }
        : {
            base: "rgba(255, 255, 255, 0.14)",
            accent: "rgba(229, 133, 56, 0.24)",
            mid: "rgba(255, 255, 255, 0.065)",
          };
    }

    function resize() {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (reduce) drawFrame();
    }

    function drawFrame() {
      ctx.clearRect(0, 0, width, height);
      const colors = readThemeStroke();
      const scrollY = window.scrollY || 0;
      const lineCount = width < 768 ? 11 : 17;
      const xStep = width < 768 ? 22 : 16;

      // Smooth pointer inertia
      pointer.sx += (pointer.x - pointer.sx) * 0.12;
      pointer.sy += (pointer.y - pointer.sy) * 0.12;

      // Advance active click ripples
      for (let r = ripples.length - 1; r >= 0; r--) {
        ripples[r].radius += 9;
        ripples[r].life -= 0.018;
        if (ripples[r].life <= 0) ripples.splice(r, 1);
      }

      for (let i = 0; i < lineCount; i++) {
        const norm = i / (lineCount - 1);
        const yBase = height * (0.1 + norm * 0.84) - ((scrollY * 0.08) % (height * 0.18));

        ctx.beginPath();
        ctx.lineWidth = i % 5 === 0 ? 1.15 : 0.85;
        if (i === 5 || i === 12) ctx.strokeStyle = colors.accent;
        else if (i === 8) ctx.strokeStyle = colors.mid;
        else ctx.strokeStyle = colors.base;

        for (let x = -20; x <= width + 20; x += xStep) {
          const wave1 = Math.sin(x * 0.0028 + t * 0.55 + i * 0.42) * 26;
          const wave2 = Math.cos(x * 0.0061 - t * 0.35 + i * 0.78) * 12;
          const drift = Math.sin((x + scrollY * 0.35) * 0.0017 + i * 0.25) * 14;
          let dy = wave1 + wave2 + drift;

          if (pointer.active) {
            const dx = x - pointer.sx;
            const dY = yBase - pointer.sy;
            const dist = Math.hypot(dx, dY);
            if (dist < 220) {
              const force = Math.pow(1 - dist / 220, 2);
              dy += (dY >= 0 ? 1 : -1) * force * 24;
            }
          }

          for (let r = 0; r < ripples.length; r++) {
            const rip = ripples[r];
            const distR = Math.hypot(x - rip.x, yBase - rip.y);
            const band = Math.abs(distR - rip.radius);
            if (band < 70) {
              dy += Math.cos((band / 70) * Math.PI * 0.5) * 18 * rip.life;
            }
          }

          const py = yBase + dy;
          if (x === -20) ctx.moveTo(x, py);
          else ctx.lineTo(x, py);
        }
        ctx.stroke();
      }
    }

    function loop() {
      if (!document.hidden && !reduce) {
        t += 0.012;
        drawFrame();
        rafId = requestAnimationFrame(loop);
      } else {
        rafId = 0;
      }
    }

    window.addEventListener("resize", resize);
    window.addEventListener(
      "pointermove",
      (e) => {
        pointer.x = e.clientX;
        pointer.y = e.clientY;
        if (!pointer.active) {
          pointer.sx = e.clientX;
          pointer.sy = e.clientY;
          pointer.active = true;
        }
      },
      { passive: true }
    );
    window.addEventListener(
      "pointerdown",
      (e) => {
        if (!reduce) {
          ripples.push({ x: e.clientX, y: e.clientY, radius: 12, life: 0.9 });
          if (ripples.length > 4) ripples.shift();
        }
      },
      { passive: true }
    );
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && !rafId && !reduce) loop();
    });

    resize();
    if (!reduce) loop();
    else drawFrame();

    return { redraw: drawFrame };
  }

  // -------------------------------------------------------
  // 2. GlassSurface — Frosted Sheen & Hairline Specular Rim
  // -------------------------------------------------------
  function initGlassSurfaces(root = document) {
    root.querySelectorAll('[data-rb="glass"]').forEach((el) => {
      if (el.dataset.glassInit) return;
      el.dataset.glassInit = "1";
      el.classList.add("rb-glass");

      const sheen = document.createElement("span");
      sheen.className = "rb-glass-sheen";
      sheen.setAttribute("aria-hidden", "true");

      const rim = document.createElement("span");
      rim.className = "rb-glass-rim";
      rim.setAttribute("aria-hidden", "true");

      el.prepend(rim);
      el.prepend(sheen);
    });
  }

  // -------------------------------------------------------
  // 3. SpotlightCard — Neutral Specular Rim & Tactile Grain
  // -------------------------------------------------------
  function initSpotlightCards(root = document) {
    root.querySelectorAll('[data-rb="spotlight"], [data-rb-spot="true"], [data-rb-extra="spotlight"]').forEach((card) => {
      if (card.dataset.spotInit) return;
      card.dataset.spotInit = "1";
      card.classList.add("rb-spotlight");

      const grain = document.createElement("span");
      grain.className = "rb-spotlight-grain";
      grain.setAttribute("aria-hidden", "true");

      const edge = document.createElement("span");
      edge.className = "rb-spotlight-edge";
      edge.setAttribute("aria-hidden", "true");

      const light = document.createElement("span");
      light.className = "rb-spotlight-light";
      light.setAttribute("aria-hidden", "true");

      card.prepend(edge);
      card.prepend(light);
      card.prepend(grain);

      card.addEventListener(
        "pointermove",
        (e) => {
          const rect = card.getBoundingClientRect();
          const x = e.clientX - rect.left;
          const y = e.clientY - rect.top;
          card.style.setProperty("--spot-x", `${x}px`);
          card.style.setProperty("--spot-y", `${y}px`);
          card.style.setProperty("--spot-opacity", "1");
        },
        { passive: true }
      );

      card.addEventListener("pointerleave", () => {
        card.style.setProperty("--spot-opacity", "0");
      });
    });
  }

  // -------------------------------------------------------
  // 4. Magnet — Spring-Damped Cursor Pull via GSAP
  // -------------------------------------------------------
  function initMagnets(root = document) {
    if (prefersReducedMotion() || window.matchMedia("(pointer: coarse)").matches) return;
    if (typeof window.gsap === "undefined") return;

    root.querySelectorAll('[data-rb="magnet"], [data-rb-magnet="true"]').forEach((el) => {
      if (el.dataset.magnetInit) return;
      el.dataset.magnetInit = "1";
      const strength = parseFloat(el.dataset.magnetStrength || "0.26");

      el.addEventListener(
        "pointermove",
        (e) => {
          const rect = el.getBoundingClientRect();
          const relX = e.clientX - (rect.left + rect.width / 2);
          const relY = e.clientY - (rect.top + rect.height / 2);
          window.gsap.to(el, {
            x: relX * strength,
            y: relY * strength,
            duration: 0.32,
            ease: "power2.out",
            overwrite: "auto",
          });
        },
        { passive: true }
      );

      el.addEventListener("pointerleave", () => {
        window.gsap.to(el, {
          x: 0,
          y: 0,
          duration: 0.65,
          ease: "elastic.out(1, 0.42)",
          overwrite: "auto",
        });
      });
    });
  }

  // -------------------------------------------------------
  // 5. BlurText — Word-by-Word Masked Focus Settle
  // -------------------------------------------------------
  function splitBlurText(el) {
    if (!el || el.dataset.blurSplit) return el ? el.querySelectorAll(".rb-blur-word") : [];
    el.dataset.blurSplit = "1";

    const nodes = Array.from(el.childNodes);
    const fragment = document.createDocumentFragment();
    const wordSpans = [];

    nodes.forEach((node) => {
      if (node.nodeType === Node.TEXT_NODE) {
        const parts = node.textContent.split(/(\s+)/);
        parts.forEach((part) => {
          if (!part) return;
          if (/^\s+$/.test(part)) {
            fragment.appendChild(document.createTextNode(part));
          } else {
            const mask = document.createElement("span");
            mask.className = "rb-word-mask";
            const word = document.createElement("span");
            word.className = "rb-blur-word";
            word.textContent = part;
            mask.appendChild(word);
            fragment.appendChild(mask);
            wordSpans.push(word);
          }
        });
      } else if (node.nodeType === Node.ELEMENT_NODE) {
        const cloneWrap = node.cloneNode(false);
        const parts = node.textContent.split(/(\s+)/);
        parts.forEach((part) => {
          if (!part) return;
          if (/^\s+$/.test(part)) {
            cloneWrap.appendChild(document.createTextNode(part));
          } else {
            const mask = document.createElement("span");
            mask.className = "rb-word-mask";
            const word = document.createElement("span");
            word.className = "rb-blur-word";
            word.textContent = part;
            mask.appendChild(word);
            cloneWrap.appendChild(mask);
            wordSpans.push(word);
          }
        });
        fragment.appendChild(cloneWrap);
      }
    });

    el.innerHTML = "";
    el.appendChild(fragment);
    return wordSpans;
  }

  function animateBlurText(el, options = {}) {
    const words = splitBlurText(el);
    if (!words.length) return;
    if (prefersReducedMotion() || typeof window.gsap === "undefined") {
      words.forEach((w) => {
        w.style.opacity = "1";
        w.style.filter = "none";
        w.style.transform = "none";
      });
      return;
    }

    return window.gsap.fromTo(
      words,
      {
        yPercent: 112,
        opacity: 0,
        filter: "blur(7px)",
      },
      {
        yPercent: 0,
        opacity: 1,
        filter: "blur(0px)",
        duration: options.duration || 0.85,
        stagger: options.stagger || 0.042,
        delay: options.delay || 0,
        ease: "power3.out",
      }
    );
  }

  // -------------------------------------------------------
  // 6. DecryptedText — Monospace Telemetry Scramble
  // -------------------------------------------------------
  function decryptText(el, durationMs = 520) {
    if (!el || prefersReducedMotion()) return;
    const original = el.dataset.decryptText || el.textContent;
    el.dataset.decryptText = original;

    const glyphs = "0123456789ABCDEF/—·+";
    const start = performance.now();
    const chars = original.split("");

    if (el._decryptRaf) cancelAnimationFrame(el._decryptRaf);

    function step(now) {
      const progress = Math.min(1, (now - start) / durationMs);
      const revealedCount = Math.floor(progress * chars.length);

      let out = "";
      for (let i = 0; i < chars.length; i++) {
        const ch = chars[i];
        if (/\s|[·/—.,:-]/.test(ch) || i < revealedCount) {
          out += ch;
        } else {
          out += glyphs[Math.floor(Math.random() * glyphs.length)];
        }
      }
      el.textContent = out;

      if (progress < 1) {
        el._decryptRaf = requestAnimationFrame(step);
      } else {
        el.textContent = original;
        el._decryptRaf = 0;
      }
    }

    el._decryptRaf = requestAnimationFrame(step);
  }

  function initDecryptElements(root = document) {
    root.querySelectorAll('[data-rb="decrypt"]').forEach((el) => {
      if (el.dataset.decryptInit) return;
      el.dataset.decryptInit = "1";
      el.dataset.decryptText = el.textContent;

      if (el.dataset.rbTrigger === "hover") {
        el.addEventListener("mouseenter", () => decryptText(el, 420));
      }
    });
  }

  // -------------------------------------------------------
  // 7. CountUp — Precision Numeric Odometer
  // -------------------------------------------------------
  function initCountUps(root = document) {
    const els = root.querySelectorAll('[data-rb="countup"]');
    if (!els.length) return;

    els.forEach((el) => {
      if (el.dataset.countInit) return;
      el.dataset.countInit = "1";
      const target = parseFloat(el.dataset.target || "0");
      const decimals = parseInt(el.dataset.decimals || "0", 10);
      const suffix = el.dataset.suffix || "";

      const renderVal = (val) => {
        const formatted =
          decimals > 0
            ? val.toLocaleString("en-US", {
                minimumFractionDigits: decimals,
                maximumFractionDigits: decimals,
              })
            : Math.round(val).toLocaleString("en-US");
        el.textContent = `${formatted}${suffix}`;
      };

      if (prefersReducedMotion() || typeof window.gsap === "undefined" || typeof window.ScrollTrigger === "undefined") {
        renderVal(target);
        return;
      }

      const counter = { value: target };
      renderVal(target);

      window.ScrollTrigger.create({
        trigger: el,
        start: "top 95%",
        once: true,
        onEnter: () => {
          counter.value = decimals > 0 ? target * 0.72 : Math.round(target * 0.72);
          window.gsap.to(counter, {
            value: target,
            duration: 1.15,
            ease: "power3.out",
            onUpdate: () => renderVal(counter.value),
          });
        },
      });
    });
  }

  return {
    initWaves,
    initGlassSurfaces,
    initSpotlightCards,
    initMagnets,
    splitBlurText,
    animateBlurText,
    decryptText,
    initDecryptElements,
    initCountUps,
  };
})();
