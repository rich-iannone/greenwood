// The homepage hero's animated backdrop: a field of small Kaplan-Meier plots. Each draws its curves
// from left to right, one group of patients or two, stepping down at each death with ticks at each
// censoring and a faint 95% band, then fades and makes way for new patients. It's faint behind the
// logo and tagline, paused out of view, and still with reduced motion.
(() => {
  "use strict";

  const hero = document.querySelector(".gd-hero");
  if (!hero) return;
  const canvas = document.createElement("canvas");
  canvas.id = "gwh-backdrop";
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  hero.prepend(canvas);

  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const root = document.documentElement;
  const isDark = () => root.classList.contains("quarto-dark") || document.body.classList.contains("quarto-dark");

  const rand = (lo, hi) => lo + Math.random() * (hi - lo);
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const smooth = (lo, hi, x) => {
    const k = clamp((x - lo) / (hi - lo), 0, 1);
    return k * k * (3 - 2 * k);
  };

  // The canvas's size (in CSS pixels); the name and tagline's box in it, which is kept clear; and
  // the page's text over it (the lead, the calls to action, the numbers and the sidebar), kept
  // nearly so
  let W = 0;
  let H = 0;
  let dpr = 1;
  const focus = { left: 0, right: 0, top: 0, bottom: 0 };
  let texts = [];
  const TEXTS = ["#quarto-document-content > p:first-of-type", ".gwh-cta", ".gwh-stats", "#quarto-margin-sidebar"];

  // How much of a thing to draw at a point: less near the name and tagline, and over text
  const gap = (r, x, y) => Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
  const clearing = (x, y, over = 0.3) => {
    let k = 0.08 + 0.92 * smooth(0, 120, gap(focus, x, y));
    for (const r of texts) k = Math.min(k, over + (1 - over) * smooth(0, 110, gap(r, x, y)));
    return k;
  };

  function layout() {
    const box = hero.getBoundingClientRect();
    const nav = document.getElementById("quarto-header");
    const navHeight = nav ? nav.offsetHeight : 0;
    const heroTop = box.top + window.scrollY;
    // From under the navbar to below the hero (where it fades out), across the page
    const top = navHeight - heroTop;
    const width = root.clientWidth;
    const height = Math.round(heroTop - navHeight + box.height + Math.min(340, window.innerHeight * 0.4));
    canvas.style.left = `${-box.left}px`;
    canvas.style.top = `${top}px`;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const parts = Array.from(hero.querySelectorAll(".gd-hero-logo, .gd-hero-name, .gd-hero-tagline"))
      .map((el) => el.getBoundingClientRect())
      .filter((r) => r.width > 0 && r.height > 0);
    if (parts.length > 0) {
      focus.left = Math.min(...parts.map((r) => r.left));
      focus.right = Math.max(...parts.map((r) => r.right));
      focus.top = Math.min(...parts.map((r) => r.top)) - box.top - top;
      focus.bottom = Math.max(...parts.map((r) => r.bottom)) - box.top - top;
    } else {
      focus.left = width * 0.3;
      focus.right = width * 0.7;
      focus.top = height * 0.2;
      focus.bottom = height * 0.6;
    }
    texts = TEXTS.map((selector) => document.querySelector(selector))
      .filter((el) => el !== null)
      .map((el) => el.getBoundingClientRect())
      .filter((r) => r.width > 0 && r.height > 0)
      .map((r) => ({ left: r.left, right: r.right, top: r.top - box.top - top, bottom: r.bottom - box.top - top }));

    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const resized = Math.abs(width - W) > W * 0.1 || Math.abs(height - H) > H * 0.1;
    if (width !== W || height !== H || ratio !== dpr) {
      W = width;
      H = height;
      dpr = ratio;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    return resized;
  }

  /* ── The survival curves ───────────────────────────────────────────────────────────────────── */

  // A panel's size; how long its curves take to draw, how long they stay, how long they take to
  // fade, and the pause before new ones are drawn in their place
  const PW = 200;
  const PH = 112;
  const PGAP = 46;
  const DRAW = [3.5, 6];
  const HOLD = [4, 10];
  const FADE = 1.6;
  const PAUSE = [0.4, 2];

  let panels = [];

  // A group of patients: event times from a Weibull distribution, censored at random, and their
  // Kaplan-Meier curve, with its 95% band (by Greenwood's formula) and the times of its censorings
  function group(color, scale) {
    const n = Math.round(rand(24, 48));
    const shape = rand(0.8, 1.6);
    const follow = rand(1.4, 2.6) * scale;
    const subjects = [];
    for (let i = 0; i < n; i++) {
      const event = scale * Math.pow(-Math.log(1 - Math.random()), 1 / shape);
      const censor = Math.random() < 0.3 ? rand(0, follow) : follow;
      subjects.push({ time: Math.min(event, censor), event: event <= censor });
    }
    subjects.sort((a, b) => a.time - b.time);
    const steps = [];
    const censored = [];
    let atRisk = n;
    let surv = 1;
    let sum = 0;
    let i = 0;
    while (i < n) {
      const time = subjects[i].time;
      let d = 0;
      let c = 0;
      while (i < n && subjects[i].time === time) {
        if (subjects[i].event) d++;
        else c++;
        i++;
      }
      if (d > 0) {
        surv *= 1 - d / atRisk;
        if (atRisk > d) sum += d / (atRisk * (atRisk - d));
        const half = 1.96 * surv * Math.sqrt(sum);
        steps.push({ time, surv, lo: clamp(surv - half, 0, 1), hi: clamp(surv + half, 0, 1) });
      }
      for (let k = 0; k < c; k++) censored.push({ time, surv });
      atRisk -= d + c;
    }
    return { color, steps, censored, end: subjects[n - 1].time };
  }

  // New curves for a panel: one group, or two that differ in how long they survive
  function fill(panel, born) {
    const two = Math.random() < 0.55;
    const palette = ["green", "wood", "blue"];
    const groups = two
      ? [group("green", rand(0.9, 1.3)), group("wood", rand(0.45, 0.8))]
      : [group(palette[Math.floor(Math.random() * 3)], rand(0.6, 1.2))];
    panel.groups = groups;
    panel.tmax = Math.max(...groups.map((g) => g.end));
    panel.born = born;
    panel.draw = rand(...DRAW);
    panel.hold = rand(...HOLD);
  }

  function init(t) {
    panels = [];
    const cols = Math.ceil(W / (PW + PGAP)) + 1;
    const rows = Math.ceil(H / (PH + PGAP)) + 1;
    // (The grid's columns are staggered, and it's centred on the page)
    const left = (W - (cols * (PW + PGAP) - PGAP)) / 2;
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        const panel = {
          x: left + c * (PW + PGAP),
          y: r * (PH + PGAP) - (c % 2 ? PH / 2 : 0) + 16,
        };
        fill(panel, 0);
        // (As if they'd been running: each panel partway through its curves' life)
        panel.born = t - rand(0, panel.draw + panel.hold);
        panels.push(panel);
      }
    }
  }

  // The colors, light and dark
  const COLORS = {
    green: ["5,145,14", "76,195,90"],
    wood: ["141,92,0", "217,162,76"],
    blue: ["47,111,192", "120,170,230"],
  };

  // A step function's path up to time `upto`, from its value at time 0 (`at` gives each step's value)
  function trace(steps, at, upto, sx, sy, start) {
    ctx.moveTo(sx(0), sy(start));
    let level = start;
    for (const step of steps) {
      if (step.time > upto) break;
      ctx.lineTo(sx(step.time), sy(level));
      level = at(step);
      ctx.lineTo(sx(step.time), sy(level));
    }
    ctx.lineTo(sx(upto), sy(level));
    return level;
  }

  function draw(t) {
    const dark = isDark();
    const axis = dark ? "230,232,236" : "40,44,52";

    for (const panel of panels) {
      if (panel.x > W || panel.x + PW < 0 || panel.y > H || panel.y + PH < 0) continue;

      // Curves whose time is up give way, after a pause, to new ones
      const life = panel.draw + panel.hold + FADE;
      if (t - panel.born > life) fill(panel, t + rand(...PAUSE));

      const fade = clearing(panel.x + PW / 2, panel.y + PH / 2, 0.25);
      if (fade < 0.02) continue;
      const age = t - panel.born;

      // The axes, always there
      ctx.strokeStyle = `rgba(${axis},${(dark ? 0.2 : 0.16) * fade})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(panel.x, panel.y - 4);
      ctx.lineTo(panel.x, panel.y + PH);
      ctx.lineTo(panel.x + PW, panel.y + PH);
      ctx.stroke();
      if (age < 0) continue;

      // How far the curves have been drawn, and how much they've faded
      const k = clamp(age / panel.draw, 0, 1);
      const upto = panel.tmax * (1 - Math.pow(1 - k, 2));
      const a = fade * (1 - smooth(panel.draw + panel.hold, life, age));
      if (a < 0.01) continue;
      const sx = (v) => panel.x + (v / panel.tmax) * PW;
      const sy = (v) => panel.y + (1 - v) * PH;

      for (const g of panel.groups) {
        const rgb = COLORS[g.color][dark ? 1 : 0];

        // The band: the upper limit forward, then the lower one back
        ctx.fillStyle = `rgba(${rgb},${(dark ? 0.1 : 0.08) * a})`;
        ctx.beginPath();
        trace(g.steps, (s) => s.hi, upto, sx, sy, 1);
        const lows = [{ x: sx(0), y: sy(1) }];
        let level = 1;
        for (const step of g.steps) {
          if (step.time > upto) break;
          lows.push({ x: sx(step.time), y: sy(level) });
          level = step.lo;
          lows.push({ x: sx(step.time), y: sy(level) });
        }
        lows.push({ x: sx(upto), y: sy(level) });
        for (let j = lows.length - 1; j >= 0; j--) ctx.lineTo(lows[j].x, lows[j].y);
        ctx.closePath();
        ctx.fill();

        // The curve
        ctx.strokeStyle = `rgba(${rgb},${(dark ? 0.62 : 0.5) * a})`;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = "round";
        ctx.beginPath();
        const last = trace(g.steps, (s) => s.surv, upto, sx, sy, 1);
        ctx.stroke();

        // The censorings drawn so far, as ticks
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        for (const c of g.censored) {
          if (c.time > upto) break;
          ctx.moveTo(sx(c.time), sy(c.surv) - 3.5);
          ctx.lineTo(sx(c.time), sy(c.surv) + 3.5);
        }
        ctx.stroke();

        // While it's drawing, a point at the curve's leading edge
        if (k < 1) {
          ctx.fillStyle = `rgba(${rgb},${(dark ? 0.8 : 0.65) * a * (1 - smooth(0.85, 1, k))})`;
          ctx.beginPath();
          ctx.arc(sx(upto), sy(last), 2.6, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
  }

  /* ── Running it ────────────────────────────────────────────────────────────────────────────── */

  let t = 0;
  let last = 0;
  let frame = 0;
  let inView = true;
  let ready = false;

  function paint() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    draw(t);
  }

  const running = () => inView && !motion.matches && !document.hidden;

  function tick(now) {
    frame = 0;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
    last = now;
    t += dt;
    paint();
    if (running()) frame = requestAnimationFrame(tick);
  }

  function start() {
    if (!ready) return;
    if (running()) {
      if (frame === 0) {
        last = 0;
        frame = requestAnimationFrame(tick);
      }
    } else {
      // (Still: one frame, as it is)
      if (frame !== 0) cancelAnimationFrame(frame);
      frame = 0;
      paint();
    }
  }

  let pending = 0;
  function refit() {
    cancelAnimationFrame(pending);
    pending = requestAnimationFrame(() => {
      if (layout() || !ready) {
        init(t);
      }
      ready = true;
      canvas.classList.add("gwh-on");
      start();
    });
  }

  t = 20;
  refit();
  if ("ResizeObserver" in window) new ResizeObserver(refit).observe(hero);
  window.addEventListener("resize", refit);
  motion.addEventListener("change", start);
  document.addEventListener("visibilitychange", start);
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      inView = entries[entries.length - 1].isIntersecting;
      start();
    }).observe(canvas);
  }
  // (A theme's toggle: redrawn at once, if it's still)
  new MutationObserver(() => {
    if (!running()) paint();
  }).observe(root, { attributes: true, attributeFilter: ["class", "data-bs-theme"] });
})();
