'use strict';

// Browser local splash screen & live boot-stage overlay for playgta6web.
// Bridges the moment the user opens the local server to the first real WebGPU
// frame (FIRST_PRESENT / BinkVideoPresenter). Accepts BootTracer (W40) snapshots
// for progress, stage labels, streaming readiness, and unresolved-import / trap
// diagnostics. Never bundles copyrighted game splash images — only an optional
// runtime splashImageUrl (e.g. /game/xbs_splash.png) with a clean CSS/SVG fallback.
// Zero external dependencies; UMD export for Browser (globalThis.PlayGta6SplashOverlay)
// and Node.js (module.exports).

(function (root) {
  /** Guest boot milestones in chronological order (mirrors BootTracer BOOT_MILESTONES). */
  const BOOT_STAGE_ORDER = Object.freeze([
    'PGIM_LOAD',
    'TLS_INIT',
    'CRT_INITTERM',
    'ENTRY_CALL',
    'XMEM_INIT',
    'GDK_INIT',
    'D3D12_CREATE_DEVICE',
    'BINK_OPEN',
    'FIRST_PRESENT',
  ]);

  /** High-level monotonic splash boot phases (W311). */
  const BOOT_PHASE_ORDER = Object.freeze([
    'PGIM_LOAD',
    'WASM_INIT',
    'D3D12_INIT',
    'ASSET_STREAMING',
    'FIRST_VISIBLE_FRAME',
  ]);

  /** Monotonic progress bands for each canonical boot phase (W311). */
  const BOOT_PHASE_RANGES = Object.freeze({
    PGIM_LOAD: Object.freeze({ min: 0, max: 20, defaultPct: 11 }),
    WASM_INIT: Object.freeze({ min: 20, max: 67, defaultPct: 35 }),
    D3D12_INIT: Object.freeze({ min: 67, max: 85, defaultPct: 78 }),
    ASSET_STREAMING: Object.freeze({ min: 85, max: 99, defaultPct: 90 }),
    FIRST_VISIBLE_FRAME: Object.freeze({ min: 100, max: 100, defaultPct: 100 }),
  });

  /** Mapping from BootTracer milestones & W311 phases to canonical monotonic phases. */
  const STAGE_TO_PHASE = Object.freeze({
    PGIM_LOAD: 'PGIM_LOAD',
    WASM_INIT: 'WASM_INIT',
    TLS_INIT: 'WASM_INIT',
    CRT_INITTERM: 'WASM_INIT',
    ENTRY_CALL: 'WASM_INIT',
    XMEM_INIT: 'WASM_INIT',
    GDK_INIT: 'WASM_INIT',
    D3D12_INIT: 'D3D12_INIT',
    D3D12_CREATE_DEVICE: 'D3D12_INIT',
    ASSET_STREAMING: 'ASSET_STREAMING',
    BINK_OPEN: 'ASSET_STREAMING',
    FIRST_VISIBLE_FRAME: 'FIRST_VISIBLE_FRAME',
    FIRST_PRESENT: 'FIRST_VISIBLE_FRAME',
  });

  /** Human-readable labels for each boot stage. */
  const BOOT_STAGE_LABELS = Object.freeze({
    NOT_STARTED: 'Waiting to start',
    PGIM_LOAD: 'Loading guest image',
    WASM_INIT: 'Initializing Wasm64 runtime',
    TLS_INIT: 'Initializing TLS',
    CRT_INITTERM: 'Running CRT startup',
    ENTRY_CALL: 'Calling guest entry',
    XMEM_INIT: 'Initializing XMem',
    GDK_INIT: 'Initializing GDK runtime',
    D3D12_INIT: 'Initializing D3D12',
    D3D12_CREATE_DEVICE: 'Creating D3D12 device',
    BINK_OPEN: 'Opening Bink stream',
    ASSET_STREAMING: 'Loading game assets...',
    FIRST_PRESENT: 'First frame presented',
    FIRST_VISIBLE_FRAME: 'First frame presented',
  });
  const BOOT_STAGE_LABEL_SET = new Set(Object.values(BOOT_STAGE_LABELS));

  const DEFAULT_FADE_MS = 400;
  const DEFAULT_FADE_OUT_MS = 220;
  const DEFAULT_VISIBLE_FRAME_FADE_MS = 450;
  const DEFAULT_HOLD_FALLBACK_TIMEOUT_MS = 240000;
  const DEFAULT_ELAPSED_INTERVAL_MS = 250;
  const DEFAULT_LOADING_ASSETS_MESSAGE = 'Loading game assets...';
  const DEFAULT_GREG_IMAGE_URL = './assets/greg.png';
  const DEFAULT_GREG_CLICK_THRESHOLD = 3;
  const GREG_SECRET_WORD = 'greg';
  const STAGE_NOT_STARTED = 'NOT_STARTED';
  const STYLE_ATTR = 'data-pg6-splash-style';
  const ROOT_CLASS = 'pg6-splash';
  const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';
  const SCRIPTED_INPUT_PRESET_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/i;
  const DISMISS_REASON_RE = /^[a-z0-9][a-z0-9_.:-]{0,63}$/i;
  const HUD_HIDDEN_VALUES = new Set(['0', 'false', 'off', 'no', 'none', 'hidden']);
  const GREG_ENABLED_VALUES = new Set(['1', 'true', 'on', 'yes']);
  const GREG_DISABLED_VALUES = new Set(['0', 'false', 'off', 'no']);
  const SPLASH_HOLD_ENABLED_VALUES = new Set(['1', 'true', 'on', 'yes']);
  const SPLASH_HOLD_DISABLED_VALUES = new Set(['0', 'false', 'off', 'no']);
  const SPLASH_HOLD_QUERY_KEYS = new Set(['splashhold', 'holduntilvisible']);
  const DISMISS_REASONS = Object.freeze({
    FIRST_PRESENT: 'first_present',
    FIRST_VISIBLE_FRAME: 'first_visible_frame',
    HOLD_FALLBACK_TIMEOUT: 'hold_fallback_timeout',
    IMMEDIATE: 'immediate',
    HUD_HIDDEN: 'hud_hidden',
    INSTANT_HIDE: 'instant_hide',
    REDUCED_MOTION: 'reduced_motion',
    MANUAL: 'manual',
  });

  const FALLBACK_SVG =
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" role="img" aria-label="playgta6web">' +
    '<defs><radialGradient id="pg6g" cx="50%" cy="46%" r="68%">' +
    '<stop offset="0%" stop-color="#070709"/><stop offset="58%" stop-color="#020203"/>' +
    '<stop offset="100%" stop-color="#000000"/></radialGradient></defs>' +
    '<rect width="640" height="360" fill="url(#pg6g)"/>' +
    '<text x="320" y="176" text-anchor="middle" fill="#e8eef7" font-family="Segoe UI, system-ui, sans-serif" ' +
    'font-size="36" font-weight="600" letter-spacing="0.08em">playgta6web</text>' +
    '<text x="320" y="214" text-anchor="middle" fill="#9e9e9e" font-family="Segoe UI, system-ui, sans-serif" ' +
    'font-size="14" letter-spacing="0.18em">LOCAL BOOT</text></svg>';

  const SHARED_CSS =
    '.' +
    ROOT_CLASS +
    '{' +
    'position:fixed;inset:0;z-index:9999;display:flex;flex-direction:column;align-items:center;' +
    'justify-content:flex-end;box-sizing:border-box;padding:0 12px 24px;' +
    'background:var(--color-background-body,#111112);color:var(--color-text-primary,#dfe2e5);' +
    'font-family:var(--font-family-body,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif);' +
    'opacity:1;transition:opacity var(--pg6-splash-fade,400ms) var(--pg6-splash-ease,cubic-bezier(0.22,1,0.36,1));' +
    'pointer-events:auto;' +
    '}' +
    '.' +
    ROOT_CLASS +
    '[hidden]{display:none!important;}' +
    '.' +
    ROOT_CLASS +
    '.pg6-splash--fading{opacity:0;pointer-events:none;}' +
    '.' +
    ROOT_CLASS +
    '[data-greg-backdrop="true"]{background:#0b0c10;}' +
    '.' +
    ROOT_CLASS +
    '__media{position:absolute;inset:0;overflow:hidden;}' +
    '.' +
    ROOT_CLASS +
    '__media--greg{display:flex;align-items:center;justify-content:center;box-sizing:border-box;' +
    'padding:28px 28px 124px;' +
    'background:radial-gradient(circle at 50% 44%,rgba(38,41,50,0.42) 0%,rgba(15,16,22,0.88) 54%,#0b0c10 100%),#0b0c10;}' +
    '.' +
    ROOT_CLASS +
    '__img,.pg6-splash__fallback{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;}' +
    '.' +
    ROOT_CLASS +
    '__img.' +
    ROOT_CLASS +
    '__img--greg{position:relative;inset:auto;width:min(1040px,92vw);height:auto;' +
    'max-width:100%;max-height:calc(100vh - 152px);aspect-ratio:2/1;object-fit:contain;object-position:center;' +
    'border-radius:var(--radius-container,16px);user-select:none;pointer-events:none;' +
    'box-shadow:0 22px 58px rgba(0,0,0,0.68),0 0 0 1px rgba(255,255,255,0.08);' +
    'animation:pg6-greg-pulse 4800ms ease-in-out infinite;}' +
    '.' +
    ROOT_CLASS +
    '__fallback{display:flex;align-items:center;justify-content:center;background:#000;}' +
    '.' +
    ROOT_CLASS +
    '__fallback svg{width:100%;height:100%;}' +
    '.' +
    ROOT_CLASS +
    '__panel{' +
    'position:relative;z-index:1;width:min(340px,calc(100vw - 24px));max-width:340px;box-sizing:border-box;' +
    'display:flex;flex-direction:column;gap:8px;padding:12px 14px;' +
    'border:none;border-radius:var(--radius-container,16px);' +
    'background:var(--color-background-surface,rgba(31,31,34,0.94));' +
    'box-shadow:var(--shadow-high,0 4px 10px rgba(0,0,0,0.36),0 16px 36px rgba(0,0,0,0.56));' +
    'backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);' +
    'color:var(--color-text-primary,#dfe2e5);' +
    'font-family:var(--font-family-body,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif);' +
    'font-size:12px;line-height:1.4;user-select:none;contain:layout style paint;' +
    '}' +
    '.' +
    ROOT_CLASS +
    '__stage-row,.' +
    ROOT_CLASS +
    '__status-row{' +
    'display:flex;align-items:center;align-self:stretch;gap:8px;width:100%;min-height:18px;' +
    'max-width:100%;box-sizing:border-box;padding:0;border:none;border-radius:0;' +
    'background:transparent;box-shadow:none;backdrop-filter:none;-webkit-backdrop-filter:none;' +
    '}' +
    '.' +
    ROOT_CLASS +
    '__spinner{position:relative;flex:0 0 auto;width:14px;height:14px;display:inline-flex;' +
    'align-items:center;justify-content:center;cursor:pointer;user-select:none;}' +
    '.' +
    ROOT_CLASS +
    '__spinner--greg{width:14px;height:14px;}' +
    '.' +
    ROOT_CLASS +
    '__spinner-ring{box-sizing:border-box;width:14px;height:14px;border-radius:var(--radius-full,9999px);' +
    'border:2px solid var(--color-track,rgba(255,255,255,0.11));' +
    'border-top-color:var(--color-accent,#dfe2e5);animation:pg6-spin 850ms linear infinite;}' +
    '.' +
    ROOT_CLASS +
    '__greg{width:22px;height:22px;object-fit:contain;border:none;' +
    'box-shadow:none;display:none;animation:none;}' +
    '.' +
    ROOT_CLASS +
    '__spinner[hidden],.' +
    ROOT_CLASS +
    '__spinner-ring[hidden],.' +
    ROOT_CLASS +
    '__greg[hidden]{display:none!important;}' +
    '.' +
    ROOT_CLASS +
    '__stage{min-width:0;flex:1;' +
    'font-family:var(--font-family-body,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif);' +
    'font-size:12px;font-weight:var(--font-weight-medium,500);line-height:1.4;letter-spacing:0;' +
    'color:var(--color-text-primary,#dfe2e5);text-shadow:none;' +
    'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}' +
    '.' +
    ROOT_CLASS +
    '__bar,.pg6-splash__stream{width:100%;height:4px;border:none;border-radius:var(--radius-full,9999px);' +
    'background:var(--color-track,rgba(255,255,255,0.11));overflow:hidden;}' +
    '.' +
    ROOT_CLASS +
    '__bar-fill,.pg6-splash__stream-fill{display:block;height:100%;width:0%;' +
    'border-radius:var(--radius-full,9999px);background:var(--color-accent,#dfe2e5);' +
    'transition:width 180ms var(--ease-standard,cubic-bezier(0.24,1,0.4,1)),' +
    'background-color var(--duration-fast,125ms) var(--ease-standard,cubic-bezier(0.24,1,0.4,1));}' +
    '.' +
    ROOT_CLASS +
    '__bar-fill[data-state="ok"]{background:var(--color-success,#64af4c);}' +
    '.' +
    ROOT_CLASS +
    '__stream{opacity:0.75;}' +
    '.' +
    ROOT_CLASS +
    '__stream[hidden],.pg6-splash__badge[hidden],.pg6-splash__scripted[hidden]{display:none!important;}' +
    '.' +
    ROOT_CLASS +
    '__scripted{align-self:flex-start;padding:2px 8px;border:none;border-radius:var(--radius-full,9999px);' +
    'background:var(--color-neutral,rgba(223,226,229,0.12));' +
    'color:var(--color-text-primary,#dfe2e5);font-size:11px;font-weight:var(--font-weight-medium,500);line-height:1.3;}' +
    '.' +
    ROOT_CLASS +
    '__meta{display:flex;align-items:baseline;justify-content:space-between;gap:8px;' +
    'font-family:var(--font-family-code,ui-monospace,"SF Mono",SFMono-Regular,Menlo,Monaco,Consolas,"Liberation Mono",monospace);' +
    'font-size:11px;line-height:1.3;color:var(--color-text-secondary,#9e9e9e);' +
    'font-variant-numeric:tabular-nums;text-shadow:none;}' +
    '.' +
    ROOT_CLASS +
    '__elapsed-label{font-family:var(--font-family-body,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif);' +
    'font-size:11px;font-weight:var(--font-weight-medium,500);color:var(--color-text-secondary,#9e9e9e);}' +
    '.' +
    ROOT_CLASS +
    '__elapsed{font-family:var(--font-family-code,ui-monospace,"SF Mono",SFMono-Regular,Menlo,Monaco,Consolas,"Liberation Mono",monospace);' +
    'font-size:11px;font-weight:var(--font-weight-medium,500);color:var(--color-text-primary,#dfe2e5);' +
    'font-variant-numeric:tabular-nums;}' +
    '.' +
    ROOT_CLASS +
    '__badge{margin-top:2px;padding:8px 10px;border:none;border-radius:var(--radius-element,12px);' +
    'background:var(--color-error-muted,rgba(255,152,144,0.18));' +
    'color:var(--color-on-error-muted,#ffaea7);font-size:11px;font-weight:var(--font-weight-medium,500);line-height:1.4;}' +
    '@keyframes pg6-spin{from{transform:rotate(0deg);}to{transform:rotate(360deg);}}' +
    '@keyframes pg6-greg-pulse{0%,100%{transform:scale(1);filter:drop-shadow(0 18px 44px rgba(0,0,0,0.58));}' +
    '50%{transform:scale(1.012);filter:drop-shadow(0 24px 56px rgba(0,0,0,0.72));}}' +
    '.' +
    ROOT_CLASS +
    '[data-reduced-motion="true"] .' +
    ROOT_CLASS +
    '__spinner-ring,.' +
    ROOT_CLASS +
    '[data-reduced-motion="true"] .' +
    ROOT_CLASS +
    '__greg,.' +
    ROOT_CLASS +
    '[data-reduced-motion="true"] .' +
    ROOT_CLASS +
    '__img--greg{animation:none!important;transform:none!important;}' +
    '@media (prefers-reduced-motion: reduce){.' +
    ROOT_CLASS +
    ',.' +
    ROOT_CLASS +
    '__bar-fill,.' +
    ROOT_CLASS +
    '__stream-fill{transition:none!important;}.' +
    ROOT_CLASS +
    '__spinner-ring,.' +
    ROOT_CLASS +
    '__greg,.' +
    ROOT_CLASS +
    '__img--greg{animation:none!important;transform:none!important;}}';

  /**
   * Strictly validate a scripted-input preset identifier.
   * Rejects paths, URLs, control characters, whitespace-containing text, and
   * non-string values to `null`.
   *
   * @param {unknown} raw
   * @returns {string|null}
   */
  function sanitizeScriptedInputPreset(raw) {
    if (typeof raw !== 'string') {
      return null;
    }
    const trimmed = raw.trim();
    if (!trimmed || /[\x00-\x1F\x7F]/.test(trimmed)) {
      return null;
    }
    if (!SCRIPTED_INPUT_PRESET_RE.test(trimmed)) {
      return null;
    }
    return trimmed;
  }

  /**
   * Strictly validate a dismissal reason tag for telemetry.
   * Rejects paths, URLs, control characters, whitespace, and oversized strings.
   *
   * @param {unknown} raw
   * @returns {string|null}
   */
  function sanitizeDismissReason(raw) {
    if (typeof raw !== 'string') {
      return null;
    }
    const trimmed = raw.trim();
    if (!trimmed || /[\x00-\x1F\x7F]/.test(trimmed)) {
      return null;
    }
    if (!DISMISS_REASON_RE.test(trimmed)) {
      return null;
    }
    return trimmed;
  }

  function readLastQueryParam(search, targetKey) {
    if (search === null || search === undefined || search === '') {
      return null;
    }
    try {
      const normalizedTarget = String(targetKey).trim().toLowerCase();
      let params = null;
      if (typeof URLSearchParams === 'function' && search instanceof URLSearchParams) {
        params = search;
      } else {
        let raw = null;
        if (typeof search === 'string') {
          raw = search;
        } else if (typeof search === 'object' && typeof search.search === 'string') {
          raw = search.search;
        }
        if (typeof raw !== 'string' || raw.length === 0) {
          return null;
        }
        const hashIdx = raw.indexOf('#');
        const withoutHash = hashIdx >= 0 ? raw.slice(0, hashIdx) : raw;
        const qIdx = withoutHash.indexOf('?');
        const query = qIdx >= 0 ? withoutHash.slice(qIdx + 1) : withoutHash;
        if (!query) {
          return null;
        }
        if (typeof URLSearchParams === 'function') {
          params = new URLSearchParams(query);
        } else {
          let lastValue = null;
          for (const part of query.split('&')) {
            if (!part) continue;
            const eqIdx = part.indexOf('=');
            const rawKey = eqIdx >= 0 ? part.slice(0, eqIdx) : part;
            const rawVal = eqIdx >= 0 ? part.slice(eqIdx + 1) : '';
            const key = decodeURIComponent(rawKey).trim().toLowerCase();
            if (key === normalizedTarget) {
              lastValue = decodeURIComponent(rawVal).trim().toLowerCase();
            }
          }
          return lastValue;
        }
      }

      if (!params) {
        return null;
      }
      let lastValue = null;
      for (const [key, value] of params.entries()) {
        if (String(key).trim().toLowerCase() === normalizedTarget) {
          lastValue = String(value).trim().toLowerCase();
        }
      }
      return lastValue;
    } catch {
      return null;
    }
  }

  /**
   * Detect whether a URL query string / URLSearchParams / Location disables the HUD
   * (e.g. `?hud=0`, `?hud=false`, `?hud=off`, `?hud=no`). Never throws.
   *
   * @param {unknown} search
   * @returns {boolean}
   */
  function isHudHiddenQuery(search) {
    const value = readLastQueryParam(search, 'hud');
    return value !== null && HUD_HIDDEN_VALUES.has(value);
  }

  /**
   * Detect whether a URL query string / URLSearchParams / Location enables the
   * Spinning Greg easter egg (e.g. `?greg=1`, `?greg=true`, `?greg=on`, `?greg=yes`).
   * Never throws.
   *
   * @param {unknown} search
   * @returns {boolean}
   */
  function isGregQuery(search) {
    const value = readLastQueryParam(search, 'greg');
    return value !== null && GREG_ENABLED_VALUES.has(value);
  }

  /**
   * Resolve default Spinning Greg state from URL query params.
   * Spinning Greg is enabled by default unless explicitly disabled via `?greg=0` /
   * `?greg=false` / `?greg=off` / `?greg=no`. Never throws.
   *
   * @param {unknown} search
   * @returns {boolean}
   */
  function resolveDefaultGregMode(search) {
    const value = readLastQueryParam(search, 'greg');
    if (value !== null && GREG_DISABLED_VALUES.has(value)) {
      return false;
    }
    return true;
  }

  function readLastMatchingQueryParam(search, targetKeys) {
    if (search === null || search === undefined || search === '') {
      return null;
    }
    try {
      let params = null;
      if (typeof URLSearchParams === 'function' && search instanceof URLSearchParams) {
        params = search;
      } else {
        let raw = null;
        if (typeof search === 'string') {
          raw = search;
        } else if (typeof search === 'object' && typeof search.search === 'string') {
          raw = search.search;
        }
        if (typeof raw !== 'string' || raw.length === 0) {
          return null;
        }
        const hashIdx = raw.indexOf('#');
        const withoutHash = hashIdx >= 0 ? raw.slice(0, hashIdx) : raw;
        const qIdx = withoutHash.indexOf('?');
        const query = qIdx >= 0 ? withoutHash.slice(qIdx + 1) : withoutHash;
        if (!query) {
          return null;
        }
        if (typeof URLSearchParams === 'function') {
          params = new URLSearchParams(query);
        } else {
          let lastValue = null;
          for (const part of query.split('&')) {
            if (!part) continue;
            const eqIdx = part.indexOf('=');
            const rawKey = eqIdx >= 0 ? part.slice(0, eqIdx) : part;
            const rawVal = eqIdx >= 0 ? part.slice(eqIdx + 1) : '';
            const key = decodeURIComponent(rawKey).trim().toLowerCase();
            if (targetKeys.has(key)) {
              lastValue = decodeURIComponent(rawVal).trim().toLowerCase();
            }
          }
          return lastValue;
        }
      }

      if (!params) {
        return null;
      }
      let lastValue = null;
      for (const [key, value] of params.entries()) {
        if (targetKeys.has(String(key).trim().toLowerCase())) {
          lastValue = String(value).trim().toLowerCase();
        }
      }
      return lastValue;
    } catch {
      return null;
    }
  }

  /**
   * Detect whether a URL query string / URLSearchParams / Location enables holding
   * the splash overlay past `FIRST_PRESENT` until `notifyFirstVisibleFrame()`
   * (accepts both `?splashHold=` and `?holdUntilVisible=`, recognizing
   * `1`/`true`/`on`/`yes` as true and `0`/`false`/`off`/`no` as false; last occurrence wins).
   * Never throws.
   *
   * @param {unknown} search
   * @returns {boolean}
   */
  function isSplashHoldQuery(search) {
    const value = readLastMatchingQueryParam(search, SPLASH_HOLD_QUERY_KEYS);
    if (value === null || SPLASH_HOLD_DISABLED_VALUES.has(value)) {
      return false;
    }
    return SPLASH_HOLD_ENABLED_VALUES.has(value);
  }

  function isEditableEventTarget(target) {
    if (!target || typeof target !== 'object') {
      return false;
    }
    if (target.isContentEditable === true) {
      return true;
    }
    if (typeof target.getAttribute === 'function') {
      try {
        const ce = target.getAttribute('contenteditable');
        if (ce === '' || ce === 'true' || ce === 'plaintext-only') {
          return true;
        }
      } catch {
        // ignore
      }
    }
    const tag = typeof target.tagName === 'string' ? target.tagName.toUpperCase() : '';
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
  }

  function resolveSearchSource(opts, doc) {
    if (opts.locationSearch !== undefined && opts.locationSearch !== null) {
      return opts.locationSearch;
    }
    if (opts.search !== undefined && opts.search !== null) {
      return opts.search;
    }
    try {
      if (opts.windowObj && opts.windowObj.location && typeof opts.windowObj.location.search === 'string') {
        return opts.windowObj.location.search;
      }
    } catch {
      // ignore
    }
    try {
      if (doc && doc.defaultView && doc.defaultView.location && typeof doc.defaultView.location.search === 'string') {
        return doc.defaultView.location.search;
      }
    } catch {
      // ignore
    }
    try {
      if (doc && doc.location && typeof doc.location.search === 'string') {
        return doc.location.search;
      }
    } catch {
      // ignore
    }
    try {
      if (typeof window !== 'undefined' && window && window.location && typeof window.location.search === 'string') {
        return window.location.search;
      }
    } catch {
      // ignore
    }
    return null;
  }

  function clampPct(value) {
    const n = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(n)) return 0;
    if (n <= 0) return 0;
    if (n >= 100) return 100;
    return n;
  }

  function stageIndex(stage) {
    if (typeof stage !== 'string' || stage.length === 0) return -1;
    const upper = stage.trim().toUpperCase();
    if (upper === STAGE_NOT_STARTED) return -1;
    return BOOT_STAGE_ORDER.indexOf(upper);
  }

  /**
   * Map a BootTracer milestone or W311 phase name to one of the 5 canonical
   * monotonic phases (`PGIM_LOAD`, `WASM_INIT`, `D3D12_INIT`, `ASSET_STREAMING`,
   * `FIRST_VISIBLE_FRAME`), or `null` if unknown/not started.
   *
   * @param {unknown} stage
   * @param {{ holdingForVisibleFrame?: boolean }} [options]
   * @returns {string|null}
   */
  function resolveBootPhase(stage, options) {
    if (typeof stage !== 'string' || stage.length === 0) return null;
    const upper = stage.trim().toUpperCase();
    if (upper === STAGE_NOT_STARTED) return null;
    if (upper === 'FIRST_PRESENT' && options && options.holdingForVisibleFrame === true) {
      return 'ASSET_STREAMING';
    }
    return STAGE_TO_PHASE[upper] || null;
  }

  function phaseIndex(phase) {
    if (typeof phase !== 'string' || phase.length === 0) return -1;
    return BOOT_PHASE_ORDER.indexOf(phase.trim().toUpperCase());
  }

  /**
   * Clamp a candidate progress percentage within a canonical phase's `[min, max]`
   * band while enforcing strict monotonicity (`>= currentPct`) so parallel
   * preload events can never jump the progress bar backwards or prematurely hit
   * 100% before dismissal / first visible frame.
   *
   * @param {string|null|undefined} stageOrPhase
   * @param {number} candidatePct
   * @param {number} [currentPct=0]
   * @param {{ holdingForVisibleFrame?: boolean }} [options]
   * @returns {number}
   */
  function clampMonotonicPhaseProgress(stageOrPhase, candidatePct, currentPct = 0, options) {
    const holding = Boolean(options && options.holdingForVisibleFrame === true);
    const prev = Math.round(clampPct(currentPct));
    const raw = Math.round(clampPct(candidatePct));
    const phase = resolveBootPhase(stageOrPhase, { holdingForVisibleFrame: holding });
    const range = phase ? BOOT_PHASE_RANGES[phase] : null;
    let bounded = raw;
    if (range) {
      const maxPct = holding ? Math.min(range.max, 99) : range.max;
      bounded = Math.max(range.min, Math.min(maxPct, raw));
    }
    const monotonic = Math.max(prev, bounded);
    return holding ? Math.min(99, monotonic) : monotonic;
  }

  function sanitizeNonNegativeMs(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      return 0;
    }
    return Math.round(value);
  }

  function labelForStage(stage) {
    if (typeof stage !== 'string' || stage.length === 0) {
      return BOOT_STAGE_LABELS.NOT_STARTED;
    }
    const upper = stage.trim().toUpperCase();
    return BOOT_STAGE_LABELS[upper] || upper;
  }

  /**
   * Compute a 0..100 boot progress percentage from a BootTracer-style snapshot.
   * Prefers an explicit `progressPct`, otherwise derives it from `stage` /
   * `phaseProgress` / `milestonesReached` against `BOOT_STAGE_ORDER` and
   * `BOOT_PHASE_RANGES`.
   *
   * @param {object|null|undefined} snapshot
   * @returns {number}
   */
  function computeBootProgress(snapshot) {
    if (!snapshot || typeof snapshot !== 'object') {
      return 0;
    }
    if (snapshot.progressPct !== undefined && snapshot.progressPct !== null) {
      const explicitPct =
        typeof snapshot.progressPct === 'number'
          ? snapshot.progressPct
          : Number(snapshot.progressPct);
      if (Number.isFinite(explicitPct)) {
        return Math.round(clampPct(explicitPct));
      }
    }
    const phase = resolveBootPhase(snapshot.stage);
    const phaseRange = phase ? BOOT_PHASE_RANGES[phase] : null;
    if (
      phaseRange &&
      snapshot.phaseProgress !== undefined &&
      snapshot.phaseProgress !== null
    ) {
      const ratioRaw = Number(snapshot.phaseProgress);
      if (Number.isFinite(ratioRaw)) {
        const ratio = Math.max(0, Math.min(1, ratioRaw));
        return Math.round(phaseRange.min + (phaseRange.max - phaseRange.min) * ratio);
      }
    }
    const idx = stageIndex(snapshot.stage);
    if (idx >= 0) {
      return Math.round(((idx + 1) / BOOT_STAGE_ORDER.length) * 100);
    }
    if (phaseRange) {
      return phaseRange.defaultPct;
    }
    const reached = Number(snapshot.milestonesReached);
    if (Number.isFinite(reached) && reached > 0) {
      return Math.round(clampPct((reached / BOOT_STAGE_ORDER.length) * 100));
    }
    return 0;
  }

  function asArray(value) {
    return Array.isArray(value) ? value : [];
  }

  function formatElapsed(ms) {
    const n = typeof ms === 'number' && Number.isFinite(ms) ? Math.max(0, ms) : 0;
    if (n < 1000) return `${Math.round(n)} ms`;
    return `${(n / 1000).toFixed(1)} s`;
  }

  /**
   * Format an elapsed duration in milliseconds as a live wall-clock string
   * (`MM:SS` under 1 hour, `H:MM:SS` at 1 hour and above).
   *
   * @param {number} ms
   * @returns {string}
   */
  function formatElapsedClock(ms) {
    const n = typeof ms === 'number' && Number.isFinite(ms) ? Math.max(0, ms) : 0;
    const totalSeconds = Math.floor(n / 1000);
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const seconds = totalSeconds % 60;
    const mm = String(minutes).padStart(2, '0');
    const ss = String(seconds).padStart(2, '0');
    if (hours > 0) {
      return `${hours}:${mm}:${ss}`;
    }
    return `${mm}:${ss}`;
  }

  function streamingPct(streamingProgress) {
    if (streamingProgress === undefined || streamingProgress === null) return null;
    if (typeof streamingProgress === 'number') return clampPct(streamingProgress);
    if (typeof streamingProgress === 'object') {
      if (streamingProgress.pct !== undefined) return clampPct(streamingProgress.pct);
      if (streamingProgress.progressPct !== undefined) return clampPct(streamingProgress.progressPct);
      const loaded = Number(streamingProgress.loadedBytes);
      const total = Number(streamingProgress.totalBytes);
      if (Number.isFinite(loaded) && Number.isFinite(total) && total > 0) {
        return clampPct((loaded / total) * 100);
      }
    }
    return null;
  }

  function formatTrapBadge(traps, unresolvedImports) {
    const imports = asArray(unresolvedImports);
    const trapList = asArray(traps);
    const parts = [];

    if (imports.length > 0) {
      const top = imports
        .slice(0, 3)
        .map((entry) => {
          if (typeof entry === 'string') return entry;
          if (entry && typeof entry === 'object') {
            return entry.name || (entry.dll && entry.symbol ? `${entry.dll}!${entry.symbol}` : entry.symbol) || null;
          }
          return null;
        })
        .filter(Boolean);
      if (top.length > 0) {
        parts.push(`Unresolved imports (${imports.length}): ${top.join(', ')}`);
      } else {
        parts.push(`Unresolved imports: ${imports.length}`);
      }
    }

    if (trapList.length > 0) {
      const latest = trapList[trapList.length - 1];
      const kind =
        latest && typeof latest === 'object'
          ? latest.kind || 'TRAP'
          : typeof latest === 'string'
            ? latest
            : 'TRAP';
      parts.push(`Traps: ${trapList.length} (latest ${kind})`);
    }

    return parts.length > 0 ? parts.join(' · ') : '';
  }

  function ensureSharedStyle(doc) {
    if (!doc || typeof doc.createElement !== 'function') return null;
    const head = doc.head || (doc.getElementsByTagName && doc.getElementsByTagName('head')[0]) || null;
    if (!head) return null;
    if (typeof doc.querySelector === 'function') {
      const existing = doc.querySelector(`style[${STYLE_ATTR}]`);
      if (existing) return existing;
    }
    const style = doc.createElement('style');
    style.setAttribute(STYLE_ATTR, '1');
    style.textContent = SHARED_CSS;
    if (typeof head.appendChild === 'function') {
      head.appendChild(style);
    }
    return style;
  }

  function createEl(doc, tag, className, attrs) {
    const el = doc.createElement(tag);
    if (className) el.className = className;
    if (attrs) {
      for (const [key, value] of Object.entries(attrs)) {
        if (value === undefined || value === null) continue;
        if (key === 'text') {
          el.textContent = String(value);
        } else if (key === 'html') {
          el.innerHTML = String(value);
        } else {
          el.setAttribute(key, String(value));
        }
      }
    }
    return el;
  }

  function setElementClass(el, className, active) {
    if (!el) return;
    if (
      el.classList &&
      typeof el.classList.add === 'function' &&
      typeof el.classList.remove === 'function'
    ) {
      if (active) {
        el.classList.add(className);
      } else {
        el.classList.remove(className);
      }
    } else if (typeof el.className === 'string') {
      const tokens = el.className.split(/\s+/).filter((c) => c && c !== className);
      if (active) tokens.push(className);
      el.className = tokens.join(' ');
    }
  }

  /**
   * Controllable splash / boot-stage overlay.
   */
  class SplashOverlayController {
    /**
     * @param {object} [options]
     * @param {Document|object} [options.documentObj]
     * @param {Window|object|null} [options.windowObj]
     * @param {Element|object|null} [options.parent]
     * @param {Element|object|null} [options.root]
     * @param {string|null} [options.splashImageUrl]
     * @param {number} [options.fadeMs]
     * @param {(() => void)|null} [options.onDismiss]
     * @param {((fn: Function, ms: number) => any)} [options.setTimeout]
     * @param {((id: any) => void)} [options.clearTimeout]
     * @param {(() => number)} [options.nowFn]
     * @param {boolean} [options.reducedMotion]
     * @param {((query: string) => { matches?: boolean } | null)} [options.matchMedia]
     * @param {boolean} [options.instantHide]
     * @param {string|URLSearchParams|object|null} [options.locationSearch]
     * @param {string|URLSearchParams|object|null} [options.search]
     * @param {string|null} [options.scriptedInput]
     * @param {boolean} [options.gregMode]
     * @param {number} [options.gregClickThreshold=3]
     * @param {string|null} [options.gregImageUrl]
     * @param {boolean} [options.holdUntilVisible=false]
     * @param {number} [options.holdFallbackTimeoutMs=240000]
     * @param {number} [options.visibleFrameFadeMs=450]
     * @param {boolean} [options.autoMount=true]
     * @param {boolean} [options.visible=true]
     */
    constructor(options = {}) {
      if (options !== undefined && (options === null || typeof options !== 'object')) {
        throw new TypeError('SplashOverlayController options must be an object');
      }

      const opts = options || {};
      const doc =
        opts.documentObj ||
        (typeof document !== 'undefined' ? document : null) ||
        (root && root.document) ||
        null;
      if (!doc || typeof doc.createElement !== 'function') {
        throw new TypeError('SplashOverlayController requires a document with createElement');
      }

      if (opts.onDismiss !== undefined && opts.onDismiss !== null && typeof opts.onDismiss !== 'function') {
        throw new TypeError('onDismiss must be a function or null');
      }
      if (opts.setTimeout !== undefined && typeof opts.setTimeout !== 'function') {
        throw new TypeError('setTimeout must be a function');
      }
      if (opts.clearTimeout !== undefined && typeof opts.clearTimeout !== 'function') {
        throw new TypeError('clearTimeout must be a function');
      }
      if (opts.setInterval !== undefined && typeof opts.setInterval !== 'function') {
        throw new TypeError('setInterval must be a function');
      }
      if (opts.clearInterval !== undefined && typeof opts.clearInterval !== 'function') {
        throw new TypeError('clearInterval must be a function');
      }
      if (
        opts.elapsedIntervalMs !== undefined &&
        opts.elapsedIntervalMs !== null &&
        (typeof opts.elapsedIntervalMs !== 'number' ||
          !Number.isFinite(opts.elapsedIntervalMs) ||
          opts.elapsedIntervalMs < 0)
      ) {
        throw new TypeError('elapsedIntervalMs must be a non-negative finite number');
      }
      if (opts.nowFn !== undefined && opts.nowFn !== null && typeof opts.nowFn !== 'function') {
        throw new TypeError('nowFn must be a function');
      }
      if (
        opts.reducedMotion !== undefined &&
        opts.reducedMotion !== null &&
        typeof opts.reducedMotion !== 'boolean'
      ) {
        throw new TypeError('reducedMotion must be a boolean');
      }
      if (
        opts.matchMedia !== undefined &&
        opts.matchMedia !== null &&
        typeof opts.matchMedia !== 'function'
      ) {
        throw new TypeError('matchMedia must be a function');
      }
      if (
        opts.instantHide !== undefined &&
        opts.instantHide !== null &&
        typeof opts.instantHide !== 'boolean'
      ) {
        throw new TypeError('instantHide must be a boolean');
      }
      if (
        opts.windowObj !== undefined &&
        opts.windowObj !== null &&
        typeof opts.windowObj !== 'object'
      ) {
        throw new TypeError('windowObj must be an object or null');
      }
      if (
        opts.gregMode !== undefined &&
        opts.gregMode !== null &&
        typeof opts.gregMode !== 'boolean'
      ) {
        throw new TypeError('gregMode must be a boolean');
      }
      if (
        opts.gregClickThreshold !== undefined &&
        opts.gregClickThreshold !== null &&
        (!Number.isInteger(opts.gregClickThreshold) || opts.gregClickThreshold < 1)
      ) {
        throw new TypeError('gregClickThreshold must be a positive integer');
      }
      if (
        opts.gregImageUrl !== undefined &&
        opts.gregImageUrl !== null &&
        typeof opts.gregImageUrl !== 'string'
      ) {
        throw new TypeError('gregImageUrl must be a string or null');
      }
      if (
        opts.holdUntilVisible !== undefined &&
        opts.holdUntilVisible !== null &&
        typeof opts.holdUntilVisible !== 'boolean'
      ) {
        throw new TypeError('holdUntilVisible must be a boolean');
      }
      if (
        opts.holdFallbackTimeoutMs !== undefined &&
        opts.holdFallbackTimeoutMs !== null &&
        (typeof opts.holdFallbackTimeoutMs !== 'number' ||
          !Number.isFinite(opts.holdFallbackTimeoutMs) ||
          opts.holdFallbackTimeoutMs < 0)
      ) {
        throw new TypeError('holdFallbackTimeoutMs must be a non-negative finite number');
      }
      if (
        opts.visibleFrameFadeMs !== undefined &&
        opts.visibleFrameFadeMs !== null &&
        (typeof opts.visibleFrameFadeMs !== 'number' ||
          !Number.isFinite(opts.visibleFrameFadeMs) ||
          opts.visibleFrameFadeMs < 0)
      ) {
        throw new TypeError('visibleFrameFadeMs must be a non-negative finite number');
      }
      if (
        opts.fadeOutMs !== undefined &&
        opts.fadeOutMs !== null &&
        (typeof opts.fadeOutMs !== 'number' ||
          !Number.isFinite(opts.fadeOutMs) ||
          opts.fadeOutMs < 0)
      ) {
        throw new TypeError('fadeOutMs must be a non-negative finite number');
      }

      this._document = doc;
      this._window = opts.windowObj && typeof opts.windowObj === 'object' ? opts.windowObj : null;
      this._parent =
        opts.parent ||
        opts.mountEl ||
        (doc.body && typeof doc.body.appendChild === 'function' ? doc.body : null) ||
        (typeof doc.documentElement !== 'undefined' ? doc.documentElement : null);
      this._splashImageUrl =
        typeof opts.splashImageUrl === 'string' && opts.splashImageUrl.length > 0
          ? opts.splashImageUrl
          : null;
      this._gregImageUrl =
        typeof opts.gregImageUrl === 'string' && opts.gregImageUrl.trim().length > 0
          ? opts.gregImageUrl.trim()
          : DEFAULT_GREG_IMAGE_URL;
      this._gregClickThreshold =
        typeof opts.gregClickThreshold === 'number'
          ? opts.gregClickThreshold
          : DEFAULT_GREG_CLICK_THRESHOLD;
      const hasExplicitFadeOutMs = typeof opts.fadeOutMs === 'number';
      const hasExplicitFadeMs =
        typeof opts.fadeMs === 'number' && Number.isFinite(opts.fadeMs) && opts.fadeMs >= 0;
      const hasExplicitVisibleFrameFadeMs = typeof opts.visibleFrameFadeMs === 'number';

      this._fadeOutMs = hasExplicitFadeOutMs ? opts.fadeOutMs : DEFAULT_FADE_OUT_MS;
      this._fadeMs = hasExplicitFadeMs
        ? opts.fadeMs
        : hasExplicitFadeOutMs
          ? this._fadeOutMs
          : DEFAULT_FADE_MS;
      this._visibleFrameFadeMs = hasExplicitVisibleFrameFadeMs
        ? opts.visibleFrameFadeMs
        : hasExplicitFadeOutMs
          ? this._fadeOutMs
          : DEFAULT_VISIBLE_FRAME_FADE_MS;
      this._holdFallbackTimeoutMs =
        typeof opts.holdFallbackTimeoutMs === 'number'
          ? opts.holdFallbackTimeoutMs
          : DEFAULT_HOLD_FALLBACK_TIMEOUT_MS;
      this._onDismiss = typeof opts.onDismiss === 'function' ? opts.onDismiss : null;
      this._setTimeout =
        typeof opts.setTimeout === 'function'
          ? opts.setTimeout
          : typeof setTimeout === 'function'
            ? setTimeout
            : (fn) => {
                fn();
                return 0;
              };
      this._clearTimeout =
        typeof opts.clearTimeout === 'function'
          ? opts.clearTimeout
          : typeof clearTimeout === 'function'
            ? clearTimeout
            : () => {};
      this._setInterval =
        typeof opts.setInterval === 'function'
          ? opts.setInterval
          : typeof setInterval === 'function'
            ? setInterval
            : null;
      this._clearInterval =
        typeof opts.clearInterval === 'function'
          ? opts.clearInterval
          : typeof clearInterval === 'function'
            ? clearInterval
            : () => {};
      this._elapsedIntervalMs =
        typeof opts.elapsedIntervalMs === 'number'
          ? opts.elapsedIntervalMs
          : DEFAULT_ELAPSED_INTERVAL_MS;
      this._elapsedTimer = null;
      this._lastElapsedText = '';
      this._nowFn = typeof opts.nowFn === 'function' ? opts.nowFn : () => Date.now();
      this._reducedMotionOverride =
        typeof opts.reducedMotion === 'boolean' ? opts.reducedMotion : null;
      this._matchMedia = typeof opts.matchMedia === 'function' ? opts.matchMedia : null;

      const searchSource = resolveSearchSource(opts, doc);
      this._hudHidden = isHudHiddenQuery(searchSource);
      this._instantHide =
        typeof opts.instantHide === 'boolean' ? opts.instantHide : this._hudHidden;
      this._gregMode =
        typeof opts.gregMode === 'boolean' ? opts.gregMode : resolveDefaultGregMode(searchSource);
      this._gregImageFailed = false;
      this._gregBackdropFailed = false;
      this._usingGregBackdrop = false;
      this._activeImageUrl = null;
      this._onGregImageError = null;
      this._holdUntilVisible =
        typeof opts.holdUntilVisible === 'boolean'
          ? opts.holdUntilVisible
          : isSplashHoldQuery(searchSource);
      this._gregClickCount = 0;
      this._gregKeyBuffer = '';
      this._onSpinnerClick = null;
      this._onKeyDown = null;
      this._keyTarget = null;

      const autoHiddenByHud =
        this._hudHidden && opts.visible === undefined && opts.instantHide !== false;
      const createdAtMs = this._safeNow();

      this._destroyed = false;
      this._visible = autoHiddenByHud ? false : opts.visible !== false;
      this._dismissed = autoHiddenByHud;
      this._fading = false;
      this._fadeOutCompleted = Boolean(autoHiddenByHud);
      this._fadeTimer = null;
      this._holdFallbackTimer = null;
      this._holdingForVisibleFrame = false;
      this._heldForVisibleFrame = false;
      this._holdStartedAtMs = null;
      this._firstVisibleFrameMs = null;
      this._blackPresentsWhileHeld = 0;
      this._loadingPresents = 0;
      this._loadingRealPackDraws = 0;
      this._holdFallbackTimedOut = false;
      this._pendingDismissReason = null;
      this._splashStartedAtMs = createdAtMs;
      this._totalSplashMs = autoHiddenByHud ? 0 : null;
      this._dismissedAtMs = autoHiddenByHud ? createdAtMs : null;
      this._dismissCount = autoHiddenByHud ? 1 : 0;
      this._fadeDurationMs = autoHiddenByHud ? 0 : null;
      this._dismissReason = autoHiddenByHud ? DISMISS_REASONS.HUD_HIDDEN : null;
      this._scriptedInputPreset = sanitizeScriptedInputPreset(opts.scriptedInput);
      this._imageFailed = false;
      this._usingFallback = this._splashImageUrl === null;
      this._progressPct = 0;
      this._streamPct = null;
      this._stage = STAGE_NOT_STARTED;
      this._phase = STAGE_NOT_STARTED;
      this._highestPhaseIndex = -1;
      this._activePhase = null;
      this._activePhaseStartedAtMs = null;
      this._stageDurationsMs = Object.create(null);
      this._stageLabel = BOOT_STAGE_LABELS.NOT_STARTED;
      this._statusText = this._stageLabel;
      this._elapsedMs = 0;
      this._badgeText = '';
      this._readyForSplash = false;
      this._lastSnapshot = null;
      this._domCache = {
        stageText: undefined,
        pct: undefined,
        barState: undefined,
        streamPct: undefined,
        badgeText: undefined,
        scriptedInputPreset: undefined,
        isBusy: undefined,
        holdingForVisibleFrame: undefined,
        elapsedMs: undefined,
      };
      this._spinnerCache = {
        initialized: false,
        reducedMotion: undefined,
        activeGreg: undefined,
        hideSpinner: undefined,
        fading: undefined,
        gregImageUrl: undefined,
        usingGregBackdrop: undefined,
      };

      this._styleEl = ensureSharedStyle(doc);
      this._root = opts.root && typeof opts.root === 'object' ? opts.root : this._buildDom();
      this._bindElements();

      if (opts.autoMount !== false && this._parent && this._root && !this._root.parentNode) {
        try {
          this._parent.appendChild(this._root);
        } catch {
          // Parent mocks may omit appendChild; tests can still drive the root directly.
        }
      }

      this._applyVisibility(this._visible);
      this._syncChrome();
      if (this._visible && !this._dismissed) {
        this._startElapsedTimer();
      }
    }

    _safeNow() {
      try {
        const value = this._nowFn();
        if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
          return value;
        }
      } catch {
        // Faulty injected clocks must never throw out of the overlay.
      }
      return 0;
    }

    _isReducedMotion() {
      if (this._reducedMotionOverride !== null) {
        return this._reducedMotionOverride;
      }
      let mediaFn = this._matchMedia;
      if (!mediaFn && this._window && typeof this._window.matchMedia === 'function') {
        mediaFn = this._window.matchMedia.bind(this._window);
      } else if (!mediaFn && this._document && this._document.defaultView && typeof this._document.defaultView.matchMedia === 'function') {
        mediaFn = this._document.defaultView.matchMedia.bind(this._document.defaultView);
      } else if (!mediaFn && typeof window !== 'undefined' && window && typeof window.matchMedia === 'function') {
        mediaFn = window.matchMedia.bind(window);
      } else if (!mediaFn && root && typeof root.matchMedia === 'function') {
        mediaFn = root.matchMedia.bind(root);
      }
      if (!mediaFn) {
        return false;
      }
      try {
        const result = mediaFn(REDUCED_MOTION_QUERY);
        return Boolean(result && result.matches);
      } catch {
        return false;
      }
    }

    _buildDom() {
      const doc = this._document;
      const root = createEl(doc, 'div', ROOT_CLASS, {
        role: 'status',
        'aria-live': 'polite',
        'aria-atomic': 'true',
        'aria-busy': 'true',
      });
      const initialFadeMs = this._isReducedMotion() || this._instantHide ? 0 : this._fadeMs;
      root.style.setProperty('--pg6-splash-fade', `${initialFadeMs}ms`);

      const media = createEl(doc, 'div', `${ROOT_CLASS}__media`);
      const img = createEl(doc, 'img', `${ROOT_CLASS}__img`, {
        alt: 'Local splash',
        decoding: 'async',
      });
      const fallback = createEl(doc, 'div', `${ROOT_CLASS}__fallback`);
      fallback.innerHTML = FALLBACK_SVG;
      media.appendChild(img);
      media.appendChild(fallback);

      const panel = createEl(doc, 'div', `${ROOT_CLASS}__panel`);
      const scripted = createEl(doc, 'div', `${ROOT_CLASS}__scripted`, {
        'aria-hidden': 'true',
        'data-active': 'false',
      });
      scripted.hidden = true;
      if (scripted.style) scripted.style.display = 'none';

      const stageRow = createEl(
        doc,
        'div',
        `${ROOT_CLASS}__stage-row ${ROOT_CLASS}__status-row`
      );
      const spinner = createEl(doc, 'span', `${ROOT_CLASS}__spinner`, {
        'aria-hidden': 'true',
        'data-greg-mode': this._gregMode ? 'true' : 'false',
      });
      const spinnerRing = createEl(doc, 'span', `${ROOT_CLASS}__spinner-ring`, {
        'aria-hidden': 'true',
      });
      spinnerRing.hidden = false;
      if (spinnerRing.style) spinnerRing.style.display = '';
      const gregImg = createEl(doc, 'img', `${ROOT_CLASS}__greg`, {
        src: this._gregImageUrl,
        alt: 'Greg Theft Auto',
        'aria-hidden': 'true',
        draggable: 'false',
        decoding: 'async',
      });
      gregImg.hidden = true;
      if (gregImg.style) {
        gregImg.style.display = 'none';
        gregImg.style.animation = 'none';
      }
      spinner.appendChild(spinnerRing);
      spinner.appendChild(gregImg);

      const stage = createEl(doc, 'div', `${ROOT_CLASS}__stage`);
      stageRow.appendChild(spinner);
      stageRow.appendChild(stage);

      const stream = createEl(doc, 'div', `${ROOT_CLASS}__stream`);
      stream.hidden = true;
      const streamFill = createEl(doc, 'div', `${ROOT_CLASS}__stream-fill`);
      stream.appendChild(streamFill);

      const meta = createEl(doc, 'div', `${ROOT_CLASS}__meta`);
      const elapsedLabel = createEl(doc, 'span', `${ROOT_CLASS}__elapsed-label`, {
        text: 'Elapsed',
      });
      const elapsed = createEl(doc, 'span', `${ROOT_CLASS}__elapsed`, {
        role: 'timer',
        'aria-live': 'off',
        'data-elapsed-ms': '0',
        'aria-label': 'Elapsed: 00:00',
        text: '00:00',
      });
      meta.appendChild(elapsedLabel);
      meta.appendChild(elapsed);

      const badge = createEl(doc, 'div', `${ROOT_CLASS}__badge`);
      badge.hidden = true;

      panel.appendChild(scripted);
      panel.appendChild(stageRow);
      panel.appendChild(stream);
      panel.appendChild(meta);
      panel.appendChild(badge);

      root.appendChild(media);
      root.appendChild(panel);

      this._els = {
        root,
        media,
        img,
        fallback,
        scripted,
        stageRow,
        spinner,
        spinnerRing,
        gregImg,
        stage,
        bar: null,
        barFill: null,
        stream,
        streamFill,
        pct: null,
        elapsedLabel,
        elapsed,
        badge,
      };

      return root;
    }

    _resolveKeyTarget() {
      if (this._window && typeof this._window.addEventListener === 'function') {
        return this._window;
      }
      if (this._document && typeof this._document.addEventListener === 'function') {
        return this._document;
      }
      try {
        if (
          this._document &&
          this._document.defaultView &&
          typeof this._document.defaultView.addEventListener === 'function'
        ) {
          return this._document.defaultView;
        }
      } catch {
        // ignore
      }
      try {
        if (typeof window !== 'undefined' && window && typeof window.addEventListener === 'function') {
          return window;
        }
      } catch {
        // ignore
      }
      return null;
    }

    _bindElements() {
      const els = this._els || {};
      if (!els.root) {
        this._els = {
          root: this._root,
          media: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__media`) : null,
          img: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__img`) : null,
          fallback: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__fallback`) : null,
          scripted: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__scripted`) : null,
          stageRow: this._root.querySelector
            ? this._root.querySelector(`.${ROOT_CLASS}__stage-row`) ||
              this._root.querySelector(`.${ROOT_CLASS}__status-row`)
            : null,
          spinner: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__spinner`) : null,
          spinnerRing: this._root.querySelector
            ? this._root.querySelector(`.${ROOT_CLASS}__spinner-ring`)
            : null,
          gregImg: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__greg`) : null,
          stage: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__stage`) : null,
          bar: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__bar`) : null,
          barFill: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__bar-fill`) : null,
          stream: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__stream`) : null,
          streamFill: this._root.querySelector
            ? this._root.querySelector(`.${ROOT_CLASS}__stream-fill`)
            : null,
          pct: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__pct`) : null,
          elapsedLabel: this._root.querySelector
            ? this._root.querySelector(`.${ROOT_CLASS}__elapsed-label`)
            : null,
          elapsed: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__elapsed`) : null,
          badge: this._root.querySelector ? this._root.querySelector(`.${ROOT_CLASS}__badge`) : null,
        };
      }

      const img = this._els.img;
      if (img) {
        this._onImageError = () => {
          if (this._usingGregBackdrop) {
            this._gregBackdropFailed = true;
          } else {
            this._imageFailed = true;
          }
          this._syncImage();
          this._syncSpinner();
        };
        try {
          if (typeof img.addEventListener === 'function') {
            img.addEventListener('error', this._onImageError);
          } else {
            img.onerror = this._onImageError;
          }
        } catch {
          this._onImageError = null;
        }
      }

      const gregImg = this._els.gregImg;
      if (gregImg) {
        this._onGregImageError = () => {
          this._gregImageFailed = true;
          this._syncSpinner();
        };
        try {
          if (typeof gregImg.addEventListener === 'function') {
            gregImg.addEventListener('error', this._onGregImageError);
          } else {
            gregImg.onerror = this._onGregImageError;
          }
        } catch {
          this._onGregImageError = null;
        }
      }

      const spinner = this._els.spinner;
      if (spinner && typeof spinner.addEventListener === 'function') {
        this._onSpinnerClick = () => {
          if (this._destroyed || !this._visible || this._dismissed) {
            return;
          }
          this._gregClickCount += 1;
          if (this._gregClickCount >= this._gregClickThreshold) {
            this._gregClickCount = 0;
            this.toggleGregMode();
          }
        };
        try {
          spinner.addEventListener('click', this._onSpinnerClick);
        } catch {
          this._onSpinnerClick = null;
        }
      }

      if (this._visible && !this._dismissed) {
        this._attachKeyListener();
      }

      this._syncImage();
    }

    _attachKeyListener() {
      if (this._destroyed || this._keyTarget) {
        return;
      }
      const keyTarget = this._resolveKeyTarget();
      if (!keyTarget) {
        return;
      }
      if (!this._onKeyDown) {
        this._onKeyDown = (event) => {
          if (this._destroyed || !this._visible || this._dismissed) {
            return;
          }
          if (!event || typeof event.key !== 'string') {
            return;
          }
          if (event.ctrlKey || event.metaKey || event.altKey) {
            return;
          }
          if (isEditableEventTarget(event.target)) {
            return;
          }
          const ch = event.key.toLowerCase();
          if (ch.length !== 1) {
            return;
          }
          this._gregKeyBuffer = (this._gregKeyBuffer + ch).slice(-GREG_SECRET_WORD.length);
          if (this._gregKeyBuffer === GREG_SECRET_WORD) {
            this._gregKeyBuffer = '';
            this.toggleGregMode();
          }
        };
      }
      try {
        keyTarget.addEventListener('keydown', this._onKeyDown);
        this._keyTarget = keyTarget;
      } catch {
        this._onKeyDown = null;
        this._keyTarget = null;
      }
    }

    _detachKeyListener() {
      if (this._keyTarget && this._onKeyDown) {
        try {
          if (typeof this._keyTarget.removeEventListener === 'function') {
            this._keyTarget.removeEventListener('keydown', this._onKeyDown);
          }
        } catch {
          // ignore
        }
      }
      this._keyTarget = null;
      this._gregKeyBuffer = '';
    }

    _syncImage() {
      const img = this._els && this._els.img;
      const media = this._els && this._els.media;
      const fallback = this._els && this._els.fallback;
      const useGregBackdrop =
        Boolean(this._gregMode) && Boolean(this._gregImageUrl) && !this._gregBackdropFailed;
      const useSplashImage =
        !useGregBackdrop && Boolean(this._splashImageUrl) && !this._imageFailed;
      const activeUrl = useGregBackdrop
        ? this._gregImageUrl
        : useSplashImage
          ? this._splashImageUrl
          : null;
      let useImage = Boolean(activeUrl);
      let gregBackdropActive = useGregBackdrop && useImage;

      if (img) {
        try {
          if (useImage) {
            if (typeof img.setAttribute === 'function') {
              if (!img.getAttribute || img.getAttribute('src') !== activeUrl) {
                img.setAttribute('src', activeUrl);
              }
              const altText = gregBackdropActive ? 'Greg Theft Auto' : 'Local splash';
              if (!img.getAttribute || img.getAttribute('alt') !== altText) {
                img.setAttribute('alt', altText);
              }
              img.setAttribute('data-greg-backdrop', gregBackdropActive ? 'true' : 'false');
              img.setAttribute('draggable', 'false');
            } else if (img.src !== activeUrl) {
              img.src = activeUrl;
            }
            img.hidden = false;
            if (img.style) {
              img.style.display = '';
              img.style.objectFit = gregBackdropActive ? 'contain' : 'cover';
              img.style.animation = gregBackdropActive && this._isReducedMotion() ? 'none' : '';
            }
          } else {
            if (typeof img.removeAttribute === 'function') {
              img.removeAttribute('src');
            } else {
              img.src = '';
            }
            if (typeof img.setAttribute === 'function') {
              img.setAttribute('data-greg-backdrop', 'false');
            }
            img.hidden = true;
            if (img.style) {
              img.style.display = 'none';
              img.style.objectFit = '';
              img.style.animation = '';
            }
          }
          setElementClass(img, `${ROOT_CLASS}__img--greg`, gregBackdropActive);
        } catch {
          // Image attribute updates must never throw out of the overlay.
          if (useGregBackdrop) {
            this._gregBackdropFailed = true;
          } else {
            this._imageFailed = true;
          }
          useImage = false;
          gregBackdropActive = false;
        }
      }

      if (media) {
        try {
          setElementClass(media, `${ROOT_CLASS}__media--greg`, gregBackdropActive);
          if (typeof media.setAttribute === 'function') {
            media.setAttribute('data-greg-backdrop', gregBackdropActive ? 'true' : 'false');
          }
        } catch {
          // ignore
        }
      }

      if (this._root) {
        try {
          if (typeof this._root.setAttribute === 'function') {
            this._root.setAttribute('data-greg-backdrop', gregBackdropActive ? 'true' : 'false');
          }
          if (this._root.style) {
            this._root.style.backgroundColor = gregBackdropActive ? '' : '#000';
          }
        } catch {
          // ignore
        }
      }

      if (fallback) {
        fallback.hidden = useImage;
        if (fallback.style) {
          fallback.style.display = useImage ? 'none' : '';
        }
      }

      this._usingGregBackdrop = gregBackdropActive;
      this._activeImageUrl = useImage ? activeUrl : null;
      this._usingFallback = !useImage;
    }

    _removeFadingClass(el) {
      if (!el) return;
      if (el.classList && typeof el.classList.remove === 'function') {
        el.classList.remove('pg6-splash--fading');
      } else if (typeof el.className === 'string') {
        el.className = el.className
          .split(/\s+/)
          .filter((c) => c && c !== 'pg6-splash--fading')
          .join(' ');
      }
    }

    _applyVisibility(visible) {
      const root = this._root;
      if (!root) return;
      try {
        if (visible) {
          root.hidden = false;
          if (root.style) {
            root.style.display = '';
            root.style.opacity = '';
          }
          this._removeFadingClass(root);
        } else {
          root.hidden = true;
          if (root.style) {
            root.style.display = 'none';
            root.style.opacity = '';
          }
          this._removeFadingClass(root);
        }
      } catch {
        // Visibility updates must never throw.
      }
      this._visible = Boolean(visible);
    }

    _enterPhase(phase) {
      const idx = phaseIndex(phase);
      if (idx < 0) {
        return false;
      }
      if (idx < this._highestPhaseIndex) {
        return false;
      }
      const canonical = BOOT_PHASE_ORDER[idx];
      const now = this._safeNow();
      if (this._activePhase !== canonical) {
        this._finalizeActivePhase(now);
        this._highestPhaseIndex = idx;
        this._phase = canonical;
        this._activePhase = canonical;
        this._activePhaseStartedAtMs = now;
        if (this._stageDurationsMs[canonical] === undefined) {
          this._stageDurationsMs[canonical] = 0;
        }
      } else {
        this._highestPhaseIndex = idx;
        this._phase = canonical;
        if (this._activePhaseStartedAtMs === null) {
          this._activePhaseStartedAtMs = now;
        }
      }
      return true;
    }

    _finalizeActivePhase(nowMs) {
      if (this._activePhase === null || this._activePhaseStartedAtMs === null) {
        return;
      }
      const now = typeof nowMs === 'number' && Number.isFinite(nowMs) && nowMs >= 0 ? nowMs : this._safeNow();
      const delta = sanitizeNonNegativeMs(now - this._activePhaseStartedAtMs);
      const prev = sanitizeNonNegativeMs(this._stageDurationsMs[this._activePhase]);
      this._stageDurationsMs[this._activePhase] = sanitizeNonNegativeMs(prev + delta);
      this._activePhaseStartedAtMs = null;
    }

    _getSanitizedStageDurationsMs() {
      const out = {};
      const now = this._safeNow();
      for (const phase of BOOT_PHASE_ORDER) {
        const isRecorded = Object.prototype.hasOwnProperty.call(this._stageDurationsMs, phase);
        const isActive = this._activePhase === phase && this._activePhaseStartedAtMs !== null;
        if (!isRecorded && !isActive) {
          continue;
        }
        const stored = sanitizeNonNegativeMs(this._stageDurationsMs[phase]);
        const live = isActive ? sanitizeNonNegativeMs(now - this._activePhaseStartedAtMs) : 0;
        out[phase] = sanitizeNonNegativeMs(stored + live);
      }
      return out;
    }

    _getSanitizedTotalSplashMs() {
      if (
        typeof this._totalSplashMs === 'number' &&
        Number.isFinite(this._totalSplashMs) &&
        this._totalSplashMs >= 0
      ) {
        return sanitizeNonNegativeMs(this._totalSplashMs);
      }
      return sanitizeNonNegativeMs(this._safeNow() - this._splashStartedAtMs);
    }

    _syncSpinner() {
      const els = this._els || {};
      const spinner = els.spinner;
      const spinnerRing = els.spinnerRing;
      const gregImg = els.gregImg;
      const reducedMotion = this._isReducedMotion();
      const activeGreg = Boolean(this._gregMode) && !this._gregBackdropFailed && !this._gregImageFailed;
      const hideSpinner = Boolean(this._dismissed) && !this._fading;
      const fading = Boolean(this._fading);
      const gregImageUrl = this._gregImageUrl;
      const usingGregBackdrop = Boolean(this._usingGregBackdrop);

      const sCache = this._spinnerCache;
      if (
        sCache &&
        sCache.initialized &&
        sCache.reducedMotion === reducedMotion &&
        sCache.activeGreg === activeGreg &&
        sCache.hideSpinner === hideSpinner &&
        sCache.fading === fading &&
        sCache.gregImageUrl === gregImageUrl &&
        sCache.usingGregBackdrop === usingGregBackdrop
      ) {
        return;
      }

      if (this._root) {
        try {
          if (typeof this._root.setAttribute === 'function') {
            this._root.setAttribute('data-greg-mode', activeGreg ? 'true' : 'false');
            this._root.setAttribute('data-reduced-motion', reducedMotion ? 'true' : 'false');
          }
        } catch {
          // ignore
        }
      }

      if (els.img && els.img.style && usingGregBackdrop) {
        try {
          els.img.style.animation = reducedMotion ? 'none' : '';
        } catch {
          // ignore
        }
      }

      if (spinner) {
        try {
          spinner.hidden = hideSpinner;
          if (spinner.style) spinner.style.display = hideSpinner ? 'none' : '';
          if (typeof spinner.setAttribute === 'function') {
            spinner.setAttribute('aria-hidden', 'true');
            spinner.setAttribute('data-greg-mode', activeGreg ? 'true' : 'false');
            spinner.setAttribute('data-reduced-motion', reducedMotion ? 'true' : 'false');
          }
          const gregClass = `${ROOT_CLASS}__spinner--greg`;
          if (spinner.classList && typeof spinner.classList.remove === 'function') {
            spinner.classList.remove(gregClass);
          } else if (typeof spinner.className === 'string') {
            spinner.className = spinner.className
              .split(/\s+/)
              .filter((c) => c && c !== gregClass)
              .join(' ');
          }
        } catch {
          // Spinner updates must never throw.
        }
      }

      if (spinnerRing) {
        try {
          spinnerRing.hidden = false;
          if (spinnerRing.style) {
            spinnerRing.style.display = '';
            spinnerRing.style.animation = reducedMotion || fading ? 'none' : '';
          }
        } catch {
          // ignore
        }
      }

      if (gregImg) {
        try {
          if (typeof gregImg.setAttribute === 'function') {
            if (!gregImg.getAttribute || gregImg.getAttribute('src') !== gregImageUrl) {
              gregImg.setAttribute('src', gregImageUrl);
            }
            if (!gregImg.getAttribute || gregImg.getAttribute('alt') !== 'Greg Theft Auto') {
              gregImg.setAttribute('alt', 'Greg Theft Auto');
            }
            if (!gregImg.getAttribute || gregImg.getAttribute('aria-hidden') !== 'true') {
              gregImg.setAttribute('aria-hidden', 'true');
            }
            if (!gregImg.getAttribute || gregImg.getAttribute('draggable') !== 'false') {
              gregImg.setAttribute('draggable', 'false');
            }
          } else if (gregImg.src !== gregImageUrl) {
            gregImg.src = gregImageUrl;
          }
          gregImg.hidden = true;
          if (gregImg.style) {
            gregImg.style.display = 'none';
            gregImg.style.animation = 'none';
          }
        } catch {
          // ignore
        }
      }

      if (sCache) {
        sCache.initialized = true;
        sCache.reducedMotion = reducedMotion;
        sCache.activeGreg = activeGreg;
        sCache.hideSpinner = hideSpinner;
        sCache.fading = fading;
        sCache.gregImageUrl = gregImageUrl;
        sCache.usingGregBackdrop = usingGregBackdrop;
      }
    }

    _computeLiveElapsedMs() {
      const clockElapsed =
        typeof this._totalSplashMs === 'number' &&
        Number.isFinite(this._totalSplashMs) &&
        this._totalSplashMs >= 0
          ? sanitizeNonNegativeMs(this._totalSplashMs)
          : sanitizeNonNegativeMs(this._safeNow() - this._splashStartedAtMs);
      const reportedElapsed = sanitizeNonNegativeMs(this._elapsedMs);
      return Math.max(clockElapsed, reportedElapsed);
    }

    _syncElapsedDisplay(force = false) {
      const els = this._els || {};
      const liveMs = this._computeLiveElapsedMs();
      const formatted = formatElapsedClock(liveMs);
      const cache = this._domCache;
      const textChanged = formatted !== this._lastElapsedText;
      const msChanged = !cache || liveMs !== cache.elapsedMs;
      if (els.elapsed && (textChanged || (force && msChanged))) {
        try {
          if (textChanged) {
            els.elapsed.textContent = formatted;
            if (typeof els.elapsed.setAttribute === 'function') {
              els.elapsed.setAttribute('aria-label', `Elapsed: ${formatted}`);
            }
          }
          if (msChanged && typeof els.elapsed.setAttribute === 'function') {
            els.elapsed.setAttribute('data-elapsed-ms', String(liveMs));
          }
        } catch {
          // ignore
        }
      }
      this._lastElapsedText = formatted;
      if (cache) {
        cache.elapsedMs = liveMs;
      }
      return formatted;
    }

    _startElapsedTimer() {
      if (
        this._destroyed ||
        this._dismissed ||
        !this._visible ||
        this._elapsedTimer !== null ||
        !this._setInterval ||
        this._elapsedIntervalMs <= 0
      ) {
        return;
      }
      this._syncElapsedDisplay(true);
      try {
        const id = this._setInterval(() => {
          if (this._destroyed || this._dismissed || !this._visible) {
            this._stopElapsedTimer();
            return;
          }
          this._syncElapsedDisplay(false);
        }, this._elapsedIntervalMs);
        if (id && typeof id === 'object' && typeof id.unref === 'function') {
          id.unref();
        }
        this._elapsedTimer = id;
      } catch {
        this._elapsedTimer = null;
      }
    }

    _stopElapsedTimer() {
      if (this._elapsedTimer !== null && this._elapsedTimer !== undefined) {
        try {
          this._clearInterval(this._elapsedTimer);
        } catch {
          // ignore
        }
        this._elapsedTimer = null;
      }
    }

    _syncChrome() {
      const els = this._els || {};
      const cache = this._domCache;
      const pct = Math.round(clampPct(this._progressPct));
      const stageText = this._statusText || this._stageLabel || labelForStage(this._stage);

      const stageChanged = !cache || cache.stageText !== stageText;
      if (stageChanged) {
        if (els.stage) els.stage.textContent = stageText;
        if (cache) cache.stageText = stageText;
      }

      const pctChanged = !cache || cache.pct !== pct;
      if (pctChanged) {
        const pctLabel = `${pct}%`;
        if (els.pct) els.pct.textContent = pctLabel;
        if (els.barFill && els.barFill.style) {
          els.barFill.style.width = pctLabel;
        }
        if (els.bar) {
          try {
            els.bar.setAttribute('aria-valuenow', String(pct));
            els.bar.setAttribute('aria-label', `Boot progress ${pctLabel}`);
          } catch {
            // ignore
          }
        }
        if (cache) cache.pct = pct;
      }

      this._syncElapsedDisplay(false);

      if (els.barFill) {
        const barState =
          !this._holdingForVisibleFrame && (pct >= 100 || this._readyForSplash) ? 'ok' : 'active';
        if (!cache || cache.barState !== barState) {
          try {
            if (typeof els.barFill.setAttribute === 'function') {
              els.barFill.setAttribute('data-state', barState);
            }
          } catch {
            // ignore
          }
          if (cache) cache.barState = barState;
        }
      }

      const rawStreamPct = this._streamPct;
      const normStreamPct =
        rawStreamPct === null || rawStreamPct === undefined
          ? null
          : Math.round(clampPct(rawStreamPct));
      if (!cache || cache.streamPct !== normStreamPct) {
        if (els.stream) {
          if (normStreamPct === null) {
            els.stream.hidden = true;
          } else {
            els.stream.hidden = false;
            if (els.streamFill && els.streamFill.style) {
              els.streamFill.style.width = `${normStreamPct}%`;
            }
          }
        }
        if (cache) cache.streamPct = normStreamPct;
      }

      if (!cache || cache.badgeText !== this._badgeText) {
        if (els.badge) {
          if (this._badgeText) {
            els.badge.hidden = false;
            els.badge.textContent = this._badgeText;
          } else {
            els.badge.hidden = true;
            els.badge.textContent = '';
          }
        }
        if (cache) cache.badgeText = this._badgeText;
      }

      if (!cache || cache.scriptedInputPreset !== this._scriptedInputPreset) {
        if (els.scripted) {
          try {
            if (this._scriptedInputPreset) {
              els.scripted.hidden = false;
              if (els.scripted.style) els.scripted.style.display = '';
              els.scripted.textContent = `Scripted input: ${this._scriptedInputPreset}`;
              els.scripted.setAttribute('aria-hidden', 'false');
              els.scripted.setAttribute('data-active', 'true');
              els.scripted.setAttribute('data-preset', this._scriptedInputPreset);
            } else {
              els.scripted.hidden = true;
              if (els.scripted.style) els.scripted.style.display = 'none';
              els.scripted.textContent = '';
              els.scripted.setAttribute('aria-hidden', 'true');
              els.scripted.setAttribute('data-active', 'false');
              if (typeof els.scripted.removeAttribute === 'function') {
                els.scripted.removeAttribute('data-preset');
              }
            }
          } catch {
            // Scripted-input pill updates must never throw.
          }
        }
        if (cache) cache.scriptedInputPreset = this._scriptedInputPreset;
      }

      this._syncSpinner();

      if (this._root) {
        const isBusy =
          !this._dismissed && (this._holdingForVisibleFrame || !this._readyForSplash);
        const holding = Boolean(this._holdingForVisibleFrame);
        try {
          if (!cache || cache.isBusy !== isBusy) {
            this._root.setAttribute('aria-busy', isBusy ? 'true' : 'false');
            if (cache) cache.isBusy = isBusy;
          }
          if (stageChanged) {
            this._root.setAttribute('aria-label', stageText);
          }
          if (!cache || cache.holdingForVisibleFrame !== holding) {
            this._root.setAttribute('data-holding-for-visible', holding ? 'true' : 'false');
            const holdClass = `${ROOT_CLASS}--holding`;
            if (
              this._root.classList &&
              typeof this._root.classList.add === 'function' &&
              typeof this._root.classList.remove === 'function'
            ) {
              if (holding) {
                this._root.classList.add(holdClass);
              } else {
                this._root.classList.remove(holdClass);
              }
            } else if (typeof this._root.className === 'string') {
              const tokens = this._root.className.split(/\s+/).filter((c) => c && c !== holdClass);
              if (holding) tokens.push(holdClass);
              this._root.className = tokens.join(' ');
            }
            if (cache) cache.holdingForVisibleFrame = holding;
          }
        } catch {
          // ignore
        }
      }
    }

    _clearFadeTimer() {
      if (this._fadeTimer !== null && this._fadeTimer !== undefined) {
        try {
          this._clearTimeout(this._fadeTimer);
        } catch {
          // ignore
        }
        this._fadeTimer = null;
      }
      this._fading = false;
    }

    _clearHoldFallbackTimer() {
      if (this._holdFallbackTimer !== null && this._holdFallbackTimer !== undefined) {
        try {
          this._clearTimeout(this._holdFallbackTimer);
        } catch {
          // ignore
        }
        this._holdFallbackTimer = null;
      }
    }

    _ensureHoldFallbackTimer() {
      if (
        this._destroyed ||
        this._dismissed ||
        !this._holdingForVisibleFrame ||
        this._holdFallbackTimer !== null ||
        this._holdFallbackTimeoutMs <= 0
      ) {
        return;
      }
      this._holdFallbackTimer = this._setTimeout(() => {
        this._holdFallbackTimer = null;
        if (this._destroyed || this._dismissed || !this._holdingForVisibleFrame) {
          return;
        }
        this._holdingForVisibleFrame = false;
        this._holdFallbackTimedOut = true;
        this._progressPct = 100;
        this._syncChrome();
        this.dismiss({
          fadeMs: this._visibleFrameFadeMs,
          reason: DISMISS_REASONS.HOLD_FALLBACK_TIMEOUT,
        });
      }, this._holdFallbackTimeoutMs);
      if (this._holdFallbackTimer && typeof this._holdFallbackTimer.unref === 'function') {
        this._holdFallbackTimer.unref();
      }
    }

    _fireDismiss() {
      if (typeof this._onDismiss === 'function') {
        try {
          this._onDismiss();
        } catch {
          // Callback errors must not break dismiss.
        }
      }
    }

    /**
     * Apply a BootTracer-compatible snapshot and refresh the overlay chrome.
     *
     * @param {object|null|undefined} snapshot
     * @returns {object} Current controller state.
     */
    updateBootState(snapshot) {
      if (this._destroyed) {
        return this.getState();
      }
      const snap = snapshot && typeof snapshot === 'object' ? snapshot : {};
      this._lastSnapshot = snap;

      const hasExplicitStage =
        typeof snap.stage === 'string' && snap.stage.trim().length > 0;
      const incomingStage = hasExplicitStage
        ? snap.stage.trim().toUpperCase()
        : this._stage !== STAGE_NOT_STARTED
          ? this._stage
          : STAGE_NOT_STARTED;
      const effectiveHolding =
        this._holdingForVisibleFrame ||
        (this._holdUntilVisible &&
          this._firstVisibleFrameMs === null &&
          !this._dismissed &&
          incomingStage === 'FIRST_PRESENT');
      const incomingPhase = resolveBootPhase(incomingStage, {
        holdingForVisibleFrame: effectiveHolding,
      });
      const incomingPhaseIdx = incomingPhase ? phaseIndex(incomingPhase) : -1;
      const isStaleEarlierPhase =
        incomingPhaseIdx >= 0 && incomingPhaseIdx < this._highestPhaseIndex;

      if (!isStaleEarlierPhase) {
        this._stage = incomingStage;
        this._stageLabel = labelForStage(this._stage);
        if (incomingPhase) {
          this._enterPhase(incomingPhase);
        }
      }

      const rawProgress = computeBootProgress(snap);
      const clampPhase =
        incomingPhase || (this._phase !== STAGE_NOT_STARTED ? this._phase : null);
      this._progressPct = clampMonotonicPhaseProgress(
        clampPhase,
        rawProgress,
        this._progressPct,
        { holdingForVisibleFrame: effectiveHolding }
      );

      const hasExplicitElapsed =
        typeof snap.elapsedMs === 'number' && Number.isFinite(snap.elapsedMs);
      const incomingElapsed = hasExplicitElapsed ? snap.elapsedMs : 0;
      if (hasExplicitElapsed) {
        if (!isStaleEarlierPhase) {
          this._elapsedMs = incomingElapsed;
        } else if (incomingElapsed > this._elapsedMs) {
          this._elapsedMs = incomingElapsed;
        }
      }

      this._readyForSplash =
        this._readyForSplash ||
        Boolean(snap.readyForSplash) ||
        incomingStage === 'FIRST_PRESENT' ||
        incomingStage === 'FIRST_VISIBLE_FRAME';
      if (!isStaleEarlierPhase) {
        this._streamPct = streamingPct(snap.streamingProgress);
      }

      const traps = snap.traps !== undefined ? snap.traps : snap.recentTraps;
      this._badgeText = formatTrapBadge(traps, snap.unresolvedImports);

      if (!isStaleEarlierPhase) {
        if (typeof snap.statusText === 'string' && snap.statusText.trim().length > 0) {
          this._statusText = snap.statusText.trim();
        } else if (!this._holdingForVisibleFrame && (hasExplicitStage || this._stage === STAGE_NOT_STARTED)) {
          this._statusText = this._stageLabel;
        }
      }

      if (!this._dismissed || this._visible || this._fading) {
        this._syncChrome();
      }

      if (this._readyForSplash && !this._dismissed) {
        // Caller may still want an explicit onFirstPresent(); do not auto-dismiss here.
      }

      return this.getState();
    }

    /**
     * Backwards-compatible convenience helper for callers updating progress directly.
     *
     * @param {number|object|null|undefined} progress
     * @returns {object} Current controller state.
     */
    updateProgress(progress) {
      if (this._destroyed) {
        return this.getState();
      }
      if (typeof progress === 'number') {
        return this.updateBootState({
          stage: this._stage,
          progressPct: progress,
          elapsedMs: this._elapsedMs,
        });
      }
      if (progress && typeof progress === 'object') {
        const patch = {
          stage: progress.stage || this._stage,
          elapsedMs:
            typeof progress.elapsedMs === 'number' ? progress.elapsedMs : this._elapsedMs,
        };
        if (progress.progressPct !== undefined) {
          patch.progressPct = progress.progressPct;
        } else if (progress.pct !== undefined) {
          patch.progressPct = progress.pct;
        }
        if (
          progress.loadedBytes !== undefined ||
          progress.totalBytes !== undefined ||
          progress.streamingProgress !== undefined
        ) {
          patch.streamingProgress = progress.streamingProgress || progress;
        }
        if (typeof progress.statusText === 'string') {
          patch.statusText = progress.statusText;
        }
        return this.updateBootState(patch);
      }
      return this.getState();
    }

    /**
     * Backwards-compatible convenience helper for callers updating stage / status text directly.
     *
     * @param {string} stage
     * @param {string} [statusText]
     * @returns {object} Current controller state.
     */
    setStage(stage, statusText) {
      if (this._destroyed) {
        return this.getState();
      }
      const patch = {
        stage,
        elapsedMs: this._elapsedMs,
      };
      if (typeof statusText === 'string' && statusText.trim().length > 0) {
        patch.statusText = statusText;
      }
      return this.updateBootState(patch);
    }

    /**
     * Dynamically set or clear the local splash image URL (e.g. after `/api/status`
     * discovers `/game/xbs_splash.png`). Resets prior image-error state when URL changes.
     *
     * @param {string|null|undefined} url
     * @returns {object} Current controller state.
     */
    setSplashImageUrl(url) {
      if (this._destroyed) {
        return this.getState();
      }
      const nextUrl = typeof url === 'string' && url.trim().length > 0 ? url.trim() : null;
      if (nextUrl !== this._splashImageUrl) {
        this._splashImageUrl = nextUrl;
        this._imageFailed = false;
        this._syncImage();
      }
      return this.getState();
    }

    /** Alias used by BootOrchestrator (W44). */
    setSplashImage(url) {
      return this.setSplashImageUrl(url);
    }

    /**
     * Set or clear the optional scripted-input indicator pill. Strictly sanitizes
     * the preset identifier against `/^[a-z0-9][a-z0-9_-]{0,31}$/i` (invalid values
     * and `null`/`undefined` clear and hide the pill).
     *
     * @param {string|null|undefined} presetOrNull
     * @returns {object} Current controller state.
     */
    setScriptedInput(presetOrNull) {
      if (this._destroyed) {
        return this.getState();
      }
      this._scriptedInputPreset = sanitizeScriptedInputPreset(presetOrNull);
      if (this._visible || this._fading) {
        this._syncChrome();
      }
      return this.getState();
    }

    /**
     * Enable or disable Greg mode (centered Greg splash backdrop + Spinning Greg
     * loading spinner).
     *
     * @param {boolean} enabled
     * @returns {object} Current controller state.
     */
    setGregMode(enabled) {
      if (this._destroyed) {
        return this.getState();
      }
      this._gregMode = Boolean(enabled);
      this._gregClickCount = 0;
      this._gregKeyBuffer = '';
      this._syncSpinner();
      this._syncImage();
      return this.getState();
    }

    /**
     * Toggle the Spinning Greg loading spinner easter egg.
     *
     * @returns {object} Current controller state.
     */
    toggleGregMode() {
      if (this._destroyed) {
        return this.getState();
      }
      return this.setGregMode(!this._gregMode);
    }

    _completeDismiss(effectiveFadeMs, startedAtMs, reason) {
      this._stopElapsedTimer();
      this._detachKeyListener();
      const completedAtMs = this._safeNow();
      let fadeDurationMs = 0;
      if (effectiveFadeMs > 0) {
        const measured = completedAtMs - startedAtMs;
        fadeDurationMs = Number.isFinite(measured) && measured > 0 ? measured : effectiveFadeMs;
      }
      this._finalizeActivePhase(completedAtMs);
      this._totalSplashMs = sanitizeNonNegativeMs(completedAtMs - this._splashStartedAtMs);
      this._syncElapsedDisplay(true);
      this._fadeOutCompleted = true;
      this._dismissedAtMs = completedAtMs;
      this._dismissCount += 1;
      this._fadeDurationMs = fadeDurationMs;
      this._dismissReason =
        sanitizeDismissReason(reason) ||
        this._pendingDismissReason ||
        DISMISS_REASONS.MANUAL;
      this._pendingDismissReason = null;
      this._fading = false;
      this._applyVisibility(false);
      this._syncSpinner();
      this._fireDismiss();
    }

    /**
     * Update splash stage text and progress while the game streams archives
     * (e.g. RPF loading between `FIRST_PRESENT` and the first visible frame).
     * Never dismisses the overlay when `holdUntilVisible` is active.
     *
     * @param {{ presents?: number, realPackDraws?: number, message?: string, elapsedMs?: number, progressPct?: number }} [progress]
     * @returns {object} Current controller state.
     */
    setLoadingAssetsProgress(progress = {}) {
      if (this._destroyed || this._dismissed) {
        return this.getState();
      }

      const info = progress && typeof progress === 'object' ? progress : {};
      this._enterPhase('ASSET_STREAMING');
      if (
        typeof info.presents === 'number' &&
        Number.isFinite(info.presents) &&
        info.presents >= 0
      ) {
        this._loadingPresents = Math.floor(info.presents);
        if (this._holdUntilVisible || this._holdingForVisibleFrame) {
          this._blackPresentsWhileHeld = this._loadingPresents;
        }
      }
      if (
        typeof info.realPackDraws === 'number' &&
        Number.isFinite(info.realPackDraws) &&
        info.realPackDraws >= 0
      ) {
        this._loadingRealPackDraws = Math.floor(info.realPackDraws);
      }
      if (
        typeof info.elapsedMs === 'number' &&
        Number.isFinite(info.elapsedMs) &&
        info.elapsedMs >= 0
      ) {
        this._elapsedMs = info.elapsedMs;
      }

      if (this._holdUntilVisible) {
        this._holdingForVisibleFrame = true;
        this._heldForVisibleFrame = true;
        if (this._holdStartedAtMs === null) {
          this._holdStartedAtMs = this._safeNow();
        }
        this._ensureHoldFallbackTimer();
      }

      let candidatePct;
      if (typeof info.progressPct === 'number' && Number.isFinite(info.progressPct)) {
        candidatePct = clampPct(info.progressPct);
      } else {
        const presentFactor = Math.min(this._loadingPresents, 300) / 300;
        const drawFactor = Math.min(this._loadingRealPackDraws, 60) / 60;
        candidatePct = 90 + Math.round((drawFactor * 0.7 + presentFactor * 0.3) * 9);
      }
      this._progressPct = clampMonotonicPhaseProgress(
        'ASSET_STREAMING',
        candidatePct,
        this._progressPct,
        { holdingForVisibleFrame: true }
      );

      const cleanMsg =
        typeof info.message === 'string'
          ? info.message.replace(/[\x00-\x1F\x7F]+/g, ' ').trim()
          : '';
      if (cleanMsg.length > 0) {
        this._statusText = cleanMsg;
      } else if (this._loadingRealPackDraws > 0 && this._loadingPresents > 0) {
        this._statusText = `${DEFAULT_LOADING_ASSETS_MESSAGE} (${this._loadingRealPackDraws} draws, ${this._loadingPresents} frames)`;
      } else if (this._loadingRealPackDraws > 0) {
        this._statusText = `${DEFAULT_LOADING_ASSETS_MESSAGE} (${this._loadingRealPackDraws} draws)`;
      } else if (this._loadingPresents > 0) {
        this._statusText = `${DEFAULT_LOADING_ASSETS_MESSAGE} (${this._loadingPresents} frames)`;
      } else {
        this._statusText = DEFAULT_LOADING_ASSETS_MESSAGE;
      }

      this._syncChrome();
      return this.getState();
    }

    /**
     * Signal that the first non-black visible frame has rendered and smoothly fade
     * out the splash overlay. Records `heldForVisibleFrame`, `firstVisibleFrameMs`,
     * `blackPresentsWhileHeld`, and sanitized phase timing telemetry. Idempotent once dismissed.
     *
     * @param {{ fadeOutMs?: number, fadeDurationMs?: number, fadeMs?: number, reducedMotion?: boolean, immediate?: boolean, instant?: boolean, instantHide?: boolean, reason?: string }} [options]
     * @returns {object} Current controller state.
     */
    notifyFirstVisibleFrame(options) {
      if (this._destroyed) {
        return this.getState();
      }

      this._clearHoldFallbackTimer();
      this._holdingForVisibleFrame = false;

      if (this._firstVisibleFrameMs === null) {
        this._firstVisibleFrameMs = this._safeNow();
      }

      this._readyForSplash = true;
      this._stage = 'FIRST_PRESENT';
      this._stageLabel = labelForStage(this._stage);
      if (!this._dismissed) {
        this._enterPhase('FIRST_VISIBLE_FRAME');
      }
      this._progressPct = 100;
      if (!this._dismissed) {
        this._statusText = this._stageLabel;
        this._syncChrome();
      }

      const opts = options && typeof options === 'object' ? { ...options } : {};
      let resolvedFadeMs = this._visibleFrameFadeMs;
      if (typeof opts.fadeOutMs === 'number' && Number.isFinite(opts.fadeOutMs)) {
        resolvedFadeMs = Math.max(0, opts.fadeOutMs);
      } else if (typeof opts.fadeDurationMs === 'number' && Number.isFinite(opts.fadeDurationMs)) {
        resolvedFadeMs = Math.max(0, opts.fadeDurationMs);
      } else if (typeof opts.fadeMs === 'number' && Number.isFinite(opts.fadeMs)) {
        resolvedFadeMs = Math.max(0, opts.fadeMs);
      }
      opts.fadeMs = resolvedFadeMs;
      delete opts.fadeOutMs;
      if (opts.reason === undefined) {
        opts.reason = DISMISS_REASONS.FIRST_VISIBLE_FRAME;
      }

      return this.dismiss(opts);
    }

    /**
     * Signal that the first WebGPU / Bink frame has been presented and dismiss the overlay
     * (or enter the smooth loading-assets hold phase when `holdUntilVisible` is enabled).
     * Supports immediate dismissal via `{ immediate: true }`, `{ instant: true }`,
     * `{ instantHide: true }`, `{ fadeOutMs: 0 }`, `{ fadeMs: 0 }`, constructor `instantHide: true`,
     * `?hud=0`, or `prefers-reduced-motion`.
     *
     * @param {{ fadeOutMs?: number, fadeMs?: number, reducedMotion?: boolean, immediate?: boolean, instant?: boolean, instantHide?: boolean, reason?: string, message?: string }} [options]
     * @returns {object}
     */
    onFirstPresent(options) {
      if (this._destroyed) {
        return this.getState();
      }
      if (this._holdUntilVisible && !this._dismissed) {
        const opts = options && typeof options === 'object' ? options : {};
        this._readyForSplash = true;
        this._stage = 'FIRST_PRESENT';
        this._stageLabel = labelForStage(this._stage);
        this._holdingForVisibleFrame = true;
        this._heldForVisibleFrame = true;
        this._enterPhase('ASSET_STREAMING');
        if (this._holdStartedAtMs === null) {
          this._holdStartedAtMs = this._safeNow();
        }
        this._blackPresentsWhileHeld += 1;
        this._loadingPresents = Math.max(this._loadingPresents, this._blackPresentsWhileHeld);
        this._progressPct = clampMonotonicPhaseProgress(
          'ASSET_STREAMING',
          Math.max(this._progressPct, 90),
          this._progressPct,
          { holdingForVisibleFrame: true }
        );
        const customMessage =
          typeof opts.message === 'string'
            ? opts.message.replace(/[\x00-\x1F\x7F]+/g, ' ').trim()
            : '';
        if (customMessage.length > 0) {
          this._statusText = customMessage;
        } else if (
          !this._statusText ||
          this._statusText === BOOT_STAGE_LABELS.NOT_STARTED ||
          this._statusText === this._stageLabel ||
          BOOT_STAGE_LABEL_SET.has(this._statusText)
        ) {
          this._statusText = DEFAULT_LOADING_ASSETS_MESSAGE;
        }
        this._ensureHoldFallbackTimer();
        this._syncChrome();
        return this.getState();
      }
      if (this._dismissed && !this._fading) {
        return this.getState();
      }
      this._readyForSplash = true;
      this._stage = 'FIRST_PRESENT';
      this._stageLabel = labelForStage(this._stage);
      if (!this._dismissed) {
        this._enterPhase('FIRST_VISIBLE_FRAME');
        this._progressPct = 100;
        this._statusText = this._stageLabel;
        this._syncChrome();
      }

      const opts = options && typeof options === 'object' ? { ...options } : {};
      if (opts.reason === undefined) {
        opts.reason = DISMISS_REASONS.FIRST_PRESENT;
      }
      return this.dismiss(opts);
    }

    /**
     * Immediately dismiss the overlay with zero transition delay (no CSS fade timer).
     * Cancels any in-flight fade animation and hides synchronously so automated video
     * captures and `FIRST_PRESENT` Bink2 frames are never occluded. Idempotent once dismissed.
     *
     * @param {string|{ reason?: string }} [options]
     * @returns {object}
     */
    dismissImmediate(options) {
      if (this._destroyed) {
        return this.getState();
      }
      let opts;
      if (typeof options === 'string') {
        opts = { reason: options };
      } else if (options && typeof options === 'object') {
        opts = { ...options };
      } else {
        opts = {};
      }
      if (opts.reason === undefined) {
        opts.reason = DISMISS_REASONS.IMMEDIATE;
      }
      opts.immediate = true;
      opts.fadeMs = 0;
      return this.dismiss(opts);
    }

    /**
     * Smoothly cross-fade the overlay out, then hide it. Idempotent.
     * Honors `immediate` / `instant` / `instantHide`, `?hud=0`, and
     * `prefers-reduced-motion` (or `reducedMotion: true`) by skipping transition
     * delay and hiding synchronously. Calling with immediate mode while a fade
     * is in flight cancels the pending timer and completes dismissal immediately.
     *
     * @param {{ fadeMs?: number, reducedMotion?: boolean, immediate?: boolean, instant?: boolean, instantHide?: boolean, reason?: string }} [options]
     * @returns {object}
     */
    dismiss(options = {}) {
      if (this._destroyed) {
        return this.getState();
      }

      const opts = options && typeof options === 'object' ? options : {};
      const explicitImmediate =
        typeof opts.immediate === 'boolean'
          ? opts.immediate
          : typeof opts.instant === 'boolean'
            ? opts.instant
            : typeof opts.instantHide === 'boolean'
              ? opts.instantHide
              : null;
      const requestedFadeMs =
        typeof opts.fadeOutMs === 'number' && Number.isFinite(opts.fadeOutMs)
          ? Math.max(0, opts.fadeOutMs)
          : typeof opts.fadeMs === 'number' && Number.isFinite(opts.fadeMs)
            ? Math.max(0, opts.fadeMs)
            : this._fadeMs;
      const reducedMotion =
        typeof opts.reducedMotion === 'boolean'
          ? opts.reducedMotion
          : this._isReducedMotion();
      const useInstant = explicitImmediate !== null ? explicitImmediate : this._instantHide;
      const effectiveFadeMs = useInstant || reducedMotion ? 0 : requestedFadeMs;

      const explicitReason = sanitizeDismissReason(opts.reason);
      const defaultReason =
        explicitImmediate === true
          ? DISMISS_REASONS.IMMEDIATE
          : this._hudHidden && useInstant
            ? DISMISS_REASONS.HUD_HIDDEN
            : useInstant
              ? DISMISS_REASONS.INSTANT_HIDE
              : reducedMotion
                ? DISMISS_REASONS.REDUCED_MOTION
                : DISMISS_REASONS.MANUAL;
      const resolvedReason = explicitReason || defaultReason;

      if (this._dismissed) {
        if (this._fading && (explicitImmediate === true || effectiveFadeMs === 0)) {
          const upgradedReason =
            explicitReason ||
            (explicitImmediate === true
              ? DISMISS_REASONS.IMMEDIATE
              : this._pendingDismissReason || resolvedReason);
          this._clearFadeTimer();
          if (this._root) {
            try {
              this._root.style && this._root.style.setProperty('--pg6-splash-fade', '0ms');
              this._root.setAttribute('aria-busy', 'false');
            } catch {
              // ignore
            }
          }
          if (this._domCache) {
            this._domCache.isBusy = false;
          }
          this._completeDismiss(0, this._safeNow(), upgradedReason);
        }
        return this.getState();
      }

      const startedAtMs = this._safeNow();

      this._dismissed = true;
      this._holdingForVisibleFrame = false;
      this._fadeOutCompleted = false;
      this._pendingDismissReason = resolvedReason;
      this._stopElapsedTimer();
      this._detachKeyListener();
      this._clearFadeTimer();
      this._clearHoldFallbackTimer();
      this._fading = effectiveFadeMs > 0;
      this._syncElapsedDisplay(true);
      this._enterPhase('FIRST_VISIBLE_FRAME');
      if (this._progressPct < 100) {
        this._progressPct = 100;
        this._syncChrome();
      } else {
        this._syncSpinner();
      }

      if (this._root) {
        try {
          this._root.style && this._root.style.setProperty('--pg6-splash-fade', `${effectiveFadeMs}ms`);
          this._root.setAttribute('data-holding-for-visible', 'false');
          if (this._root.classList && typeof this._root.classList.remove === 'function') {
            this._root.classList.remove(`${ROOT_CLASS}--holding`);
          }
          if (effectiveFadeMs > 0) {
            if (this._root.classList && typeof this._root.classList.add === 'function') {
              this._root.classList.add('pg6-splash--fading');
            } else if (typeof this._root.className === 'string') {
              this._root.className = `${this._root.className} pg6-splash--fading`.trim();
            }
            if (this._root.style) {
              this._root.style.opacity = '0';
            }
          }
          this._root.setAttribute('aria-busy', 'false');
          if (this._domCache) {
            this._domCache.isBusy = false;
            this._domCache.holdingForVisibleFrame = false;
          }
        } catch {
          // ignore
        }
      }

      if (effectiveFadeMs <= 0) {
        this._completeDismiss(0, startedAtMs, resolvedReason);
        return this.getState();
      }

      this._fading = true;
      this._fadeTimer = this._setTimeout(() => {
        this._fadeTimer = null;
        if (this._destroyed) {
          return;
        }
        this._completeDismiss(effectiveFadeMs, startedAtMs, resolvedReason);
      }, effectiveFadeMs);
      if (this._fadeTimer && typeof this._fadeTimer.unref === 'function') {
        this._fadeTimer.unref();
      }

      return this.getState();
    }

    /**
     * Show the overlay (clears a prior hide/dismiss; idempotent when already visible
     * and active). Pass `{ reset: true }` to reset boot stage/progress on restart.
     *
     * @param {{ reset?: boolean }} [options]
     * @returns {object}
     */
    show(options) {
      if (this._destroyed) return this.getState();
      const reset = Boolean(options && typeof options === 'object' && options.reset === true);
      if (this._visible && !this._dismissed && !this._fading && !reset) {
        return this.getState();
      }
      this._clearFadeTimer();
      this._clearHoldFallbackTimer();
      this._dismissed = false;
      this._fading = false;
      this._fadeOutCompleted = false;
      this._holdingForVisibleFrame = false;
      this._pendingDismissReason = null;
      if (reset) {
        this._stage = STAGE_NOT_STARTED;
        this._phase = STAGE_NOT_STARTED;
        this._highestPhaseIndex = -1;
        this._activePhase = null;
        this._activePhaseStartedAtMs = null;
        this._stageDurationsMs = Object.create(null);
        this._splashStartedAtMs = this._safeNow();
        this._totalSplashMs = null;
        this._stageLabel = BOOT_STAGE_LABELS.NOT_STARTED;
        this._statusText = this._stageLabel;
        this._progressPct = 0;
        this._streamPct = null;
        this._elapsedMs = 0;
        this._badgeText = '';
        this._readyForSplash = false;
        this._heldForVisibleFrame = false;
        this._holdStartedAtMs = null;
        this._firstVisibleFrameMs = null;
        this._blackPresentsWhileHeld = 0;
        this._loadingPresents = 0;
        this._loadingRealPackDraws = 0;
        this._holdFallbackTimedOut = false;
      }
      if (!reset && this._totalSplashMs !== null) {
        this._totalSplashMs = null;
      }
      if (this._root && this._root.style && typeof this._root.style.setProperty === 'function') {
        try {
          const fadeMs = this._isReducedMotion() || this._instantHide ? 0 : this._fadeMs;
          this._root.style.setProperty('--pg6-splash-fade', `${fadeMs}ms`);
        } catch {
          // ignore
        }
      }
      this._applyVisibility(true);
      this._attachKeyListener();
      this._syncChrome();
      this._startElapsedTimer();
      return this.getState();
    }

    /**
     * Hide the overlay without firing `onDismiss`. Immediate by default (and when
     * `fadeOutMs: 0`), or smoothly fades out when passed `{ fadeOutMs > 0 }`.
     * Always cancels any in-flight fade/fallback timers (zero leaked timers) and is
     * idempotent when already hidden.
     *
     * @param {{ fadeOutMs?: number, fadeMs?: number, reducedMotion?: boolean }} [options]
     * @returns {object}
     */
    hide(options) {
      if (this._destroyed) return this.getState();
      const opts = options && typeof options === 'object' ? options : null;
      const requestedFadeMs =
        opts && typeof opts.fadeOutMs === 'number' && Number.isFinite(opts.fadeOutMs)
          ? Math.max(0, opts.fadeOutMs)
          : opts && typeof opts.fadeMs === 'number' && Number.isFinite(opts.fadeMs)
            ? Math.max(0, opts.fadeMs)
            : 0;
      const reducedMotion =
        opts && typeof opts.reducedMotion === 'boolean'
          ? opts.reducedMotion
          : this._isReducedMotion();
      const effectiveFadeMs = this._instantHide || reducedMotion ? 0 : requestedFadeMs;

      if (!this._visible && !this._fading) {
        return this.getState();
      }
      const wasFading = this._fading;
      this._stopElapsedTimer();
      this._detachKeyListener();
      this._clearFadeTimer();
      this._clearHoldFallbackTimer();
      this._fading = false;
      this._holdingForVisibleFrame = false;
      this._pendingDismissReason = null;
      if (wasFading) {
        this._dismissed = false;
      }

      if (effectiveFadeMs > 0 && !wasFading) {
        this._fadeOutCompleted = false;
        if (this._root) {
          try {
            this._root.style && this._root.style.setProperty('--pg6-splash-fade', `${effectiveFadeMs}ms`);
            if (this._root.classList && typeof this._root.classList.add === 'function') {
              this._root.classList.add('pg6-splash--fading');
            } else if (typeof this._root.className === 'string') {
              this._root.className = `${this._root.className} pg6-splash--fading`.trim();
            }
            if (this._root.style) {
              this._root.style.opacity = '0';
            }
          } catch {
            // ignore
          }
        }
        this._fading = true;
        this._fadeTimer = this._setTimeout(() => {
          this._fadeTimer = null;
          if (this._destroyed) {
            return;
          }
          this._fading = false;
          this._fadeOutCompleted = true;
          this._applyVisibility(false);
        }, effectiveFadeMs);
        if (this._fadeTimer && typeof this._fadeTimer.unref === 'function') {
          this._fadeTimer.unref();
        }
        return this.getState();
      }

      this._applyVisibility(false);
      return this.getState();
    }

    /**
     * Return a sanitized, JSON-safe telemetry snapshot of overlay visibility,
     * dismissal timing/counts/reason, phase timing durations, reduced-motion/instant-hide
     * state, and scripted-input preset.
     *
     * @returns {object}
     */
    getStats() {
      return {
        visible: Boolean(this._visible),
        dismissed: Boolean(this._dismissed),
        fading: Boolean(this._fading),
        fadeOutCompleted: Boolean(this._fadeOutCompleted),
        destroyed: Boolean(this._destroyed),
        dismissedAtMs:
          typeof this._dismissedAtMs === 'number' && Number.isFinite(this._dismissedAtMs) && this._dismissedAtMs >= 0
            ? this._dismissedAtMs
            : null,
        dismissCount:
          typeof this._dismissCount === 'number' && Number.isFinite(this._dismissCount) && this._dismissCount >= 0
            ? Math.floor(this._dismissCount)
            : 0,
        fadeDurationMs:
          typeof this._fadeDurationMs === 'number' &&
          Number.isFinite(this._fadeDurationMs) &&
          this._fadeDurationMs >= 0
            ? this._fadeDurationMs
            : null,
        dismissReason: sanitizeDismissReason(this._dismissReason),
        fadeMs: this._fadeMs,
        fadeOutMs: this._fadeOutMs,
        instantHide: Boolean(this._instantHide),
        hudHidden: Boolean(this._hudHidden),
        reducedMotion: this._isReducedMotion(),
        stage: this._stage,
        phase: this._phase,
        progressPct: Math.round(clampPct(this._progressPct)),
        stageDurationsMs: this._getSanitizedStageDurationsMs(),
        totalSplashMs: this._getSanitizedTotalSplashMs(),
        liveElapsedMs: this._computeLiveElapsedMs(),
        elapsedText: formatElapsedClock(this._computeLiveElapsedMs()),
        readyForSplash: Boolean(this._readyForSplash),
        scriptedInputPreset: this._scriptedInputPreset,
        gregMode: Boolean(this._gregMode),
        gregBackdropActive: Boolean(this._usingGregBackdrop),
        holdUntilVisible: Boolean(this._holdUntilVisible),
        holdingForVisibleFrame: Boolean(this._holdingForVisibleFrame),
        heldForVisibleFrame: Boolean(this._heldForVisibleFrame),
        firstVisibleFrameMs:
          typeof this._firstVisibleFrameMs === 'number' &&
          Number.isFinite(this._firstVisibleFrameMs) &&
          this._firstVisibleFrameMs >= 0
            ? this._firstVisibleFrameMs
            : null,
        blackPresentsWhileHeld:
          typeof this._blackPresentsWhileHeld === 'number' &&
          Number.isFinite(this._blackPresentsWhileHeld) &&
          this._blackPresentsWhileHeld >= 0
            ? Math.floor(this._blackPresentsWhileHeld)
            : 0,
        loadingRealPackDraws:
          typeof this._loadingRealPackDraws === 'number' &&
          Number.isFinite(this._loadingRealPackDraws) &&
          this._loadingRealPackDraws >= 0
            ? Math.floor(this._loadingRealPackDraws)
            : 0,
        holdFallbackTimeoutMs: this._holdFallbackTimeoutMs,
        holdFallbackTimedOut: Boolean(this._holdFallbackTimedOut),
        visibleFrameFadeMs: this._visibleFrameFadeMs,
      };
    }

    /** @returns {object} */
    getState() {
      return {
        visible: this._visible,
        dismissed: this._dismissed,
        fading: this._fading,
        fadeOutCompleted: Boolean(this._fadeOutCompleted),
        destroyed: this._destroyed,
        progressPct: Math.round(clampPct(this._progressPct)),
        streamPct: this._streamPct === null || this._streamPct === undefined
          ? null
          : Math.round(clampPct(this._streamPct)),
        stage: this._stage,
        phase: this._phase,
        stageLabel: this._stageLabel,
        statusText: this._statusText,
        elapsedMs: this._elapsedMs,
        liveElapsedMs: this._computeLiveElapsedMs(),
        elapsedText: formatElapsedClock(this._computeLiveElapsedMs()),
        stageDurationsMs: this._getSanitizedStageDurationsMs(),
        totalSplashMs: this._getSanitizedTotalSplashMs(),
        badgeText: this._badgeText,
        readyForSplash: this._readyForSplash,
        splashImageUrl: this._splashImageUrl,
        activeSplashImageUrl: this._activeImageUrl,
        gregBackdropActive: Boolean(this._usingGregBackdrop),
        gregBackdropFailed: Boolean(this._gregBackdropFailed),
        usingFallback: this._usingFallback,
        imageFailed: this._imageFailed,
        fadeMs: this._fadeMs,
        fadeOutMs: this._fadeOutMs,
        instantHide: this._instantHide,
        hudHidden: this._hudHidden,
        dismissedAtMs: this._dismissedAtMs,
        dismissCount: this._dismissCount,
        fadeDurationMs: this._fadeDurationMs,
        dismissReason: this._dismissReason,
        reducedMotion: this._isReducedMotion(),
        scriptedInputPreset: this._scriptedInputPreset,
        gregMode: Boolean(this._gregMode),
        holdUntilVisible: Boolean(this._holdUntilVisible),
        holdingForVisibleFrame: Boolean(this._holdingForVisibleFrame),
        heldForVisibleFrame: Boolean(this._heldForVisibleFrame),
        firstVisibleFrameMs: this._firstVisibleFrameMs,
        blackPresentsWhileHeld: this._blackPresentsWhileHeld,
        loadingRealPackDraws: this._loadingRealPackDraws,
        holdFallbackTimeoutMs: this._holdFallbackTimeoutMs,
        holdFallbackTimedOut: Boolean(this._holdFallbackTimedOut),
        visibleFrameFadeMs: this._visibleFrameFadeMs,
        root: this._root,
      };
    }

    /** Tear down DOM listeners / nodes and cancel all pending timers. Idempotent. */
    destroy() {
      if (this._destroyed) {
        return;
      }
      const destroyedAtMs = this._safeNow();
      this._finalizeActivePhase(destroyedAtMs);
      if (this._totalSplashMs === null) {
        this._totalSplashMs = sanitizeNonNegativeMs(destroyedAtMs - this._splashStartedAtMs);
      }
      this._destroyed = true;
      this._stopElapsedTimer();
      this._clearFadeTimer();
      this._clearHoldFallbackTimer();
      this._holdingForVisibleFrame = false;
      this._pendingDismissReason = null;
      this._gregClickCount = 0;
      this._gregKeyBuffer = '';

      const img = this._els && this._els.img;
      if (img && this._onImageError) {
        try {
          if (typeof img.removeEventListener === 'function') {
            img.removeEventListener('error', this._onImageError);
          } else {
            img.onerror = null;
          }
        } catch {
          // ignore
        }
      }
      this._onImageError = null;

      const gregImg = this._els && this._els.gregImg;
      if (gregImg && this._onGregImageError) {
        try {
          if (typeof gregImg.removeEventListener === 'function') {
            gregImg.removeEventListener('error', this._onGregImageError);
          } else {
            gregImg.onerror = null;
          }
        } catch {
          // ignore
        }
      }
      this._onGregImageError = null;

      const spinner = this._els && this._els.spinner;
      if (spinner && this._onSpinnerClick) {
        try {
          if (typeof spinner.removeEventListener === 'function') {
            spinner.removeEventListener('click', this._onSpinnerClick);
          }
        } catch {
          // ignore
        }
      }
      this._onSpinnerClick = null;

      if (this._keyTarget && this._onKeyDown) {
        try {
          if (typeof this._keyTarget.removeEventListener === 'function') {
            this._keyTarget.removeEventListener('keydown', this._onKeyDown);
          }
        } catch {
          // ignore
        }
      }
      this._onKeyDown = null;
      this._keyTarget = null;

      if (this._root && this._root.parentNode && typeof this._root.parentNode.removeChild === 'function') {
        try {
          this._root.parentNode.removeChild(this._root);
        } catch {
          // ignore
        }
      }

      this._visible = false;
      this._els = null;
      this._root = null;
      this._parent = null;
      this._styleEl = null;
      this._lastSnapshot = null;
      this._domCache = null;
      this._spinnerCache = null;
      this._onDismiss = null;
    }
  }

  const exportedApi = {
    BOOT_STAGE_ORDER,
    BOOT_STAGE_LABELS,
    BOOT_PHASE_ORDER,
    BOOT_PHASE_RANGES,
    DISMISS_REASONS,
    computeBootProgress,
    formatElapsedClock,
    resolveBootPhase,
    clampMonotonicPhaseProgress,
    sanitizeScriptedInputPreset,
    sanitizeDismissReason,
    isHudHiddenQuery,
    isGregQuery,
    resolveDefaultGregMode,
    isSplashHoldQuery,
    SplashOverlayController,
    DEFAULT_FADE_MS,
    DEFAULT_FADE_OUT_MS,
    DEFAULT_VISIBLE_FRAME_FADE_MS,
    DEFAULT_HOLD_FALLBACK_TIMEOUT_MS,
    DEFAULT_ELAPSED_INTERVAL_MS,
    DEFAULT_LOADING_ASSETS_MESSAGE,
    DEFAULT_GREG_IMAGE_URL,
    DEFAULT_GREG_CLICK_THRESHOLD,
    GREG_SECRET_WORD,
    REDUCED_MOTION_QUERY,
  };

  if (typeof globalThis !== 'undefined') {
    globalThis.PlayGta6SplashOverlay = exportedApi;
  } else if (root) {
    root.PlayGta6SplashOverlay = exportedApi;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof self !== 'undefined' ? self : this);
