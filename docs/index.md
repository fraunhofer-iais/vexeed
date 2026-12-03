---
title: Home
hide:
  - navigation
  - toc
  - tabs
---

<style>
/* ------------------------------------------------------------------ */
/* Zensical layout overrides                                          */
/* ------------------------------------------------------------------ */
.md-footer { display: none; }

/* Widen only the main content grid — fixes the empty right-side      */
/* space previously reserved for the sidebar/TOC. Header is untouched.*/
.md-main .md-grid {
  max-width: initial;
}

.md-main__inner {
  display: block;
  margin: 0;
  max-width: none;
}

.md-sidebar,
.md-sidebar--primary,
.md-sidebar--secondary {
  display: none !important;
  width: 0 !important;
}

.md-content {
  max-width: none;
  margin: 0;
}

.md-content__inner {
  margin: 0;
  padding: 0;
}

.md-content__inner::before {
  display: none;
}

html:has(.landing-page),
body:has(.landing-page) {
  overflow: hidden;
}

body:has(.landing-page) .md-header__inner {
  position: relative !important;
}

/* The repo/source slot is empty (no repo_url configured) — remove it
   from the layout so it can't reserve space. */
body:has(.landing-page) .md-header__source {
  display: none !important;
}

/* Pin the palette (light/dark) toggle to the right edge. */
body:has(.landing-page) .md-header__option {
  position: absolute !important;
  top: 50% !important;
  right: 0.25rem !important;
  transform: translateY(-50%) !important;
  margin: 0 !important;
}

/* Pin the search button just to the left of the palette toggle. */
body:has(.landing-page) .md-header__inner > .md-search {
  position: absolute !important;
  top: 50% !important;
  right: 3rem !important;
  transform: translateY(-50%) !important;
  margin: 0 !important;
}

/* ------------------------------------------------------------------ */
/* Theme tokens                                                       */
/* ------------------------------------------------------------------ */
.landing-page {
  --header-height: 3.2rem;

  --bg: #05070a;
  --bg-2: #0a0d0a;
  --glow: rgba(24, 197, 181, 0.20);

  --text-primary: #f3f6f4;
  --text-secondary: #9aa8a0;

  --green: #1287D1;
  --green-bright: #18C5B5;
  --green-light: #1CCEEB;
  --green-dim: #0B4F8A;

  --accent-green: #20F37D;
  --accent-green-light: #8ffcc4;

  --red: #e5484d;
  --red-bright: #ff4d52;
  --red-light: #ff8a8d;

  position: relative;
  isolation: isolate;
  width: 100%;
  height: calc(100vh - var(--header-height));
  min-height: 0;
  overflow: hidden;
  display: grid;
  place-items: center;
  box-sizing: border-box;
  padding: 2rem;
  color: var(--text-primary);
  font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
  background:
    radial-gradient(ellipse 55% 45% at 50% 38%, var(--glow) 0%, transparent 70%),
    linear-gradient(180deg, var(--bg) 0%, var(--bg-2) 100%);
}

/* ------------------------------------------------------------------ */
/* Background layer 1: circuit-trace texture, slowly drifting         */
/* ------------------------------------------------------------------ */
.landing-circuit {
  position: absolute;
  inset: -10%;
  z-index: 0;
  pointer-events: none;
  opacity: 0.7;
  background-image:
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='96' height='96'%3E%3Cpath d='M8 8H48V48H88' stroke='rgba(24,197,181,0.24)' stroke-width='1' fill='none'/%3E%3Cpath d='M88 8H68V88' stroke='rgba(24,197,181,0.16)' stroke-width='1' fill='none'/%3E%3Cpath d='M8 88H28V68' stroke='rgba(24,197,181,0.14)' stroke-width='1' fill='none'/%3E%3Ccircle cx='8' cy='8' r='2' fill='rgba(24,197,181,0.45)'/%3E%3Ccircle cx='48' cy='48' r='2' fill='rgba(24,197,181,0.4)'/%3E%3Ccircle cx='88' cy='8' r='1.6' fill='rgba(24,197,181,0.32)'/%3E%3Ccircle cx='88' cy='88' r='1.6' fill='rgba(24,197,181,0.32)'/%3E%3Ccircle cx='8' cy='88' r='1.6' fill='rgba(24,197,181,0.3)'/%3E%3C/svg%3E");
  background-size: 96px 96px;
  mask-image: radial-gradient(ellipse 60% 55% at 50% 45%, black 30%, transparent 78%);
  animation: circuit-drift 28s linear infinite;
}

@keyframes circuit-drift {
  from { background-position: 0 0; }
  to   { background-position: 192px 96px; }
}

/* ------------------------------------------------------------------ */
/* Background layer: flickering probe pads (teal pass + red fail)    */
/* Longer, smoother hold; several overlap at once.                    */
/* ------------------------------------------------------------------ */
.landing-pads { position: absolute; inset: 0; z-index: 0; pointer-events: none; }

.pad {
  position: absolute;
  width: 5px;
  height: 5px;
  border-radius: 50%;
  opacity: 0.25;
  animation-name: pad-flicker;
  animation-timing-function: ease-in-out;
  animation-iteration-count: infinite;
}

.pad--green {
  background: var(--green-bright);
  box-shadow: 0 0 10px 2px rgba(24, 197, 181, 0.6);
}

.pad--red {
  background: var(--red-bright);
  box-shadow: 0 0 10px 2px rgba(255, 77, 82, 0.6);
}

@keyframes pad-flicker {
  0%, 100% { opacity: 0.25; transform: scale(0.85); }
  50%      { opacity: 1;    transform: scale(1.3); }
}

.pad:nth-of-type(1) { top: 16%; left: 11%; animation-duration: 3.6s; animation-delay: 0s; }
.pad:nth-of-type(2) { top: 27%; left: 84%; animation-duration: 4.2s; animation-delay: 0.3s; }
.pad:nth-of-type(3) { top: 78%; left: 19%; animation-duration: 3.9s; animation-delay: 0.6s; }
.pad:nth-of-type(4) { top: 69%; left: 79%; animation-duration: 4.6s; animation-delay: 0.1s; }
.pad:nth-of-type(5) { top: 47%; left: 93%; animation-duration: 3.8s; animation-delay: 0.9s; }
.pad:nth-of-type(6) { top: 52%; left: 5%;  animation-duration: 4.4s; animation-delay: 0.4s; }
.pad:nth-of-type(7) { top: 9%;  left: 47%; animation-duration: 4.0s; animation-delay: 0.7s; }
.pad:nth-of-type(8) { top: 90%; left: 61%; animation-duration: 3.7s; animation-delay: 0.2s; }
.pad:nth-of-type(9) { top: 35%; left: 35%; animation-duration: 4.3s; animation-delay: 1.1s; }

/* ------------------------------------------------------------------ */
/* Background layer 2: grain + vignette                               */
/* ------------------------------------------------------------------ */
.landing-noise {
  position: absolute;
  inset: 0;
  z-index: 1;
  opacity: 0.05;
  mix-blend-mode: overlay;
  pointer-events: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  background-size: 120px 120px;
}

.landing-vignette {
  position: absolute;
  inset: 0;
  z-index: 1;
  pointer-events: none;
  background: radial-gradient(
    ellipse 70% 70% at 50% 50%,
    transparent 55%,
    rgba(0, 0, 0, 0.6) 100%
  );
}

/* ------------------------------------------------------------------ */
/* Content                                                            */
/* ------------------------------------------------------------------ */
.landing-content {
  position: relative;
  z-index: 2;
  width: min(100%, 600px);
  margin: 0 auto;
  text-align: center;
}

.landing-label {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  margin: 0 0 1.1rem;
  padding: 0.32rem 0.75rem;
  border: 1px solid rgba(24, 197, 181, 0.25);
  border-radius: 999px;
  background: rgba(24, 197, 181, 0.06);
  backdrop-filter: blur(6px);
  color: var(--green-bright);
  font-family: "JetBrains Mono", monospace;
  font-size: 0.7rem;
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}

.landing-label::before {
  content: "";
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--green-bright);
  box-shadow: 0 0 8px var(--green-bright);
}

.landing-title {
  position: relative;
  margin: 0;
  font-family: "Space Grotesk", "Inter", sans-serif;
  color: var(--text-primary);
  font-size: clamp(1.9rem, 4.4vw, 2.9rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.15;
  text-wrap: balance;
}

.landing-title .accent-red {
  position: relative;
  display: inline-block;
  background: linear-gradient(100deg, #ff4d52 5%, #ff8a8d 50%, #ff4d52 95%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  text-shadow:
    0 0 10px rgba(255, 77, 82, 0.4),
    0 0 24px rgba(255, 77, 82, 0.22);
  filter: drop-shadow(0 0 12px rgba(229, 72, 77, 0.28));
}

.landing-title .accent-red::before {
  content: "";
  position: absolute;
  inset: -25% -10%;
  z-index: -1;
  background: radial-gradient(
    ellipse 60% 65% at 50% 55%,
    rgba(229, 72, 77, 0.22) 0%,
    rgba(229, 72, 77, 0.08) 45%,
    transparent 75%
  );
  filter: blur(5px);
  pointer-events: none;
}

.landing-divider {
  width: 46px;
  height: 3px;
  margin: 1.3rem auto;
  border-radius: 2px;
  background: linear-gradient(90deg, var(--green-dim), var(--green-bright), var(--green-light));
}

.landing-description {
  max-width: 440px;
  margin: 0 auto;
  color: var(--text-secondary);
  font-family: "JetBrains Mono", monospace;
  font-size: 0.8rem;
  font-weight: 500;
  letter-spacing: 0.01em;
  line-height: 1.75;
  text-wrap: balance;
}

/* ------------------------------------------------------------------ */
/* Buttons                                                            */
/* ------------------------------------------------------------------ */
@property --angle {
  syntax: '<angle>';
  initial-value: 0deg;
  inherits: false;
}

@keyframes spin-border {
  to { --angle: 360deg; }
}

.landing-actions {
  display: flex;
  justify-content: center;
  gap: 0.65rem;
  margin-top: 2rem;
}

.btn {
  position: relative;
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.48rem 1.05rem;
  border-radius: 0.45rem;
  font-family: "Inter", sans-serif;
  font-weight: 600;
  font-size: 0.78rem;
  letter-spacing: 0.01em;
  text-decoration: none !important;
  cursor: pointer;
  isolation: isolate;
  transition: transform 0.25s ease, box-shadow 0.25s ease;
}

.btn:hover { transform: translateY(-2px); }
.btn:active { transform: translateY(-1px) scale(0.97); }

.btn:focus-visible {
  outline: 2px solid var(--accent-green);
  outline-offset: 3px;
}

.btn-arrow {
  width: 13px;
  height: 13px;
  transition: transform 0.25s ease;
  flex-shrink: 0;
}

.btn:hover .btn-arrow { transform: translateX(3px); }

/* Primary: filled gradient */
.btn-primary {
  overflow: hidden;
  color: #04120b !important;
  background: linear-gradient(135deg, var(--accent-green-light) 0%, var(--accent-green) 45%, var(--green-bright) 100%);
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.35),
    0 4px 14px rgba(32, 243, 125, 0.26);
}

.btn-primary:hover {
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.45),
    0 10px 24px rgba(32, 243, 125, 0.38);
}

/* Secondary: glass panel with a slowly rotating gradient border */
.btn-secondary {
  color: var(--text-secondary) !important;
  background:
    linear-gradient(var(--bg-2), var(--bg-2)) padding-box,
    conic-gradient(
      from var(--angle),
      var(--green-dim),
      var(--accent-green),
      var(--green-light),
      var(--accent-green),
      var(--green-dim)
    ) border-box;
  border: 1.2px solid transparent;
  backdrop-filter: blur(8px);
  animation: spin-border 7s linear infinite;
}

.btn-secondary:hover {
  color: var(--text-primary) !important;
  box-shadow: 0 6px 18px rgba(32, 243, 125, 0.16);
}

/* ------------------------------------------------------------------ */
/* Responsive + accessibility                                         */
/* ------------------------------------------------------------------ */
@media screen and (max-width: 600px) {
  .landing-page { padding: 1.5rem; }
  .landing-actions { flex-direction: column; }
  .btn { width: 100%; box-sizing: border-box; justify-content: center; }
}

@media (prefers-reduced-motion: reduce) {
  .landing-circuit,
  .pad,
  .btn-secondary {
    animation: none;
  }

  .btn,
  .btn-arrow {
    transition: none;
  }
}
</style>

<div class="landing-page">
  <div class="landing-circuit" aria-hidden="true"></div>

  <div class="landing-pads" aria-hidden="true">
    <span class="pad pad--red"></span>
    <span class="pad pad--green"></span>
    <span class="pad pad--green"></span>
    <span class="pad pad--red"></span>
    <span class="pad pad--green"></span>
    <span class="pad pad--green"></span>
    <span class="pad pad--red"></span>
    <span class="pad pad--green"></span>
    <span class="pad pad--red"></span>
  </div>

  <div class="landing-noise" aria-hidden="true"></div>
  <div class="landing-vignette" aria-hidden="true"></div>

  <main class="landing-content">
    <p class="landing-label">Machine-learning robustness testing</p>

    <h1 class="landing-title"><span class="accent-red">Break your models</span> before they break in production</h1>

    <div class="landing-divider"></div>

    <p class="landing-description">
      Test machine-learning models with controlled input mutations,
      coverage-guided exploration, and reproducible experiment tracking.
    </p>

    <div class="landing-actions">
      <a class="btn btn-primary" href="get-started/">
        <span>Get started</span>
        <svg class="btn-arrow" width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path d="M3 8h10M9 4l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </a>

      <a class="btn btn-secondary" href="about.md">
        <span>Learn More</span>
        <svg class="btn-arrow" width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path d="M3 8h10M9 4l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </a>
    </div>
  </main>
</div>