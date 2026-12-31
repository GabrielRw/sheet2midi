/* Client side sheet2midi Studio: Pyodide WASM + Verovio WASM + WebAudio player */
"use strict";

const state = {
  pyodide: null,
  pyReady: false,
  verovio: null,
  verovioPage: 1,
  verovioPageCount: 0,
  currentInput: null, // { filename, bytes }
  result: null,
  audioCtx: null,
  playing: false,
  playStartCtxTime: 0,
  playOffsetSec: 0,
  activeNodes: [],
  rafId: null,
  omrAbort: null
};

const el = (id) => document.getElementById(id);

function formatSeconds(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function formatBytes(n) {
  if (!n) return "0 B";
  if (n < 1024) return `${n} B`;
  return `${(n / 1024).toFixed(1)} KB`;
}

function setStatus(text, kind) {
  const pill = el("engine-status");
  pill.textContent = text;
  pill.className = `status-pill status-${kind}`;
}

function showError(msg) {
  const banner = el("error-banner");
  if (!msg) {
    banner.hidden = true;
    banner.textContent = "";
    return;
  }
  banner.hidden = false;
  banner.textContent = msg;
}

function base64ToBytes(b64) {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function downloadBlob(data, filename, mime) {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function baseStem(name) {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(0, dot) : name;
}

/* ---------- Pyodide Bootstrap ---------- */
async function initPyodide() {
  try {
    setStatus("Loading Python runtime...", "loading");
    if (typeof loadPyodide !== "function") {
      throw new Error("Pyodide script failed to load from CDN.");
    }
    const pyodide = await loadPyodide();
    setStatus("Loading sheet2midi wheel...", "loading");

    const wheelResp = await fetch("./pkg/sheet2midi.whl");
    if (!wheelResp.ok) {
      throw new Error(`Failed to fetch wheel (HTTP ${wheelResp.status}).`);
    }
    const wheelBuf = new Uint8Array(await wheelResp.arrayBuffer());
    pyodide.FS.writeFile("/tmp/sheet2midi.whl", wheelBuf);

    await pyodide.runPythonAsync(`
import json, sys, zipfile
from pathlib import Path

pkg_dir = Path("/tmp/s2m_pkg")
if not pkg_dir.exists():
    pkg_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/tmp/sheet2midi.whl", "r") as zf:
        zf.extractall(pkg_dir)
if str(pkg_dir) not in sys.path:
    sys.path.insert(0, str(pkg_dir))

import sheet2midi
from sheet2midi.web_bridge import convert_bytes_for_web, convert_ekern_for_web, list_web_profiles
_s2m_version = sheet2midi.__version__
`);

    const version = pyodide.globals.get("_s2m_version");
    const profilesJson = await pyodide.runPythonAsync("json.dumps(list_web_profiles())");
    const profiles = JSON.parse(profilesJson);

    const select = el("profile-select");
    select.innerHTML = '<option value="auto">Auto (from score)</option>';
    for (const p of profiles) {
      const opt = document.createElement("option");
      opt.value = p.name;
      opt.textContent = p.name.replaceAll("_", " ");
      select.appendChild(opt);
    }
    select.disabled = false;

    state.pyodide = pyodide;
    state.pyReady = true;
    setStatus(`Ready · sheet2midi v${version}`, "ok");

    // Preload the first sample so the studio is immediately interactive
    await loadSample("solo_trumpet_expressive.json");
  } catch (err) {
    console.error(err);
    setStatus("Engine failed to load", "error");
    showError(`Could not initialize Pyodide: ${err.message || err}`);
  }
}

/* ---------- Verovio WASM Bootstrap ---------- */
function waitForVerovioModule(timeoutMs = 15000) {
  return new Promise((resolve) => {
    const start = Date.now();
    const check = () => {
      if (typeof verovio !== "undefined" && verovio.toolkit) {
        try {
          const tk = new verovio.toolkit();
          resolve(tk);
          return;
        } catch {
          // WASM module may still be initializing
        }
      }
      if (Date.now() - start > timeoutMs) {
        resolve(null);
        return;
      }
      setTimeout(check, 150);
    };
    check();
  });
}

async function initVerovio() {
  const tk = await waitForVerovioModule();
  if (tk) {
    state.verovio = tk;
    if (state.result && state.result.mei_xml) {
      renderVerovio(state.result.mei_xml);
    }
  }
}

function renderVerovio(meiXml) {
  const container = el("engraving-container");
  if (!meiXml) {
    container.innerHTML = '<p class="empty-state">No MEI preview available.</p>';
    el("page-indicator").textContent = "Page 0 / 0";
    el("prev-page").disabled = true;
    el("next-page").disabled = true;
    return;
  }
  if (!state.verovio) {
    container.innerHTML = '<p class="empty-state">Loading Verovio engraver...</p>';
    return;
  }
  try {
    const widthPx = Math.max(420, Math.min(1100, container.clientWidth - 28));
    state.verovio.setOptions({
      pageWidth: Math.round(widthPx * 2.15),
      pageHeight: 1650,
      scale: 42,
      adjustPageHeight: true,
      header: "none",
      footer: "none",
      breaks: "auto"
    });
    state.verovio.loadData(meiXml);
    state.verovioPageCount = state.verovio.getPageCount();
    state.verovioPage = 1;
    showVerovioPage(1);
  } catch (err) {
    console.warn("Verovio render error:", err);
    container.innerHTML = `<p class="empty-state">Engraver could not render this MEI score (${err.message || err}). MIDI download still works.</p>`;
  }
}

function showVerovioPage(pageNum) {
  if (!state.verovio || state.verovioPageCount < 1) return;
  const clamped = Math.max(1, Math.min(state.verovioPageCount, pageNum));
  state.verovioPage = clamped;
  const svg = state.verovio.renderToSVG(clamped);
  el("engraving-container").innerHTML = svg;
  el("page-indicator").textContent = `Page ${clamped} / ${state.verovioPageCount}`;
  el("prev-page").disabled = clamped <= 1;
  el("next-page").disabled = clamped >= state.verovioPageCount;
}

/* ---------- Conversion ---------- */
async function loadSample(filename) {
  try {
    showError("");
    const resp = await fetch(`./examples/${filename}`);
    if (!resp.ok) {
      throw new Error(`Sample fetch failed (HTTP ${resp.status}).`);
    }
    const bytes = new Uint8Array(await resp.arrayBuffer());
    state.currentInput = { filename, bytes };
    el("convert-btn").disabled = !state.pyReady;
    if (state.pyReady) {
      await runConversion();
    }
  } catch (err) {
    showError(String(err.message || err));
  }
}

const DEFAULT_OMR_ENDPOINT = "https://gabrielrw-sheet2midi-omr.hf.space";
const MAX_OMR_BYTES = 10 * 1024 * 1024;
const OMR_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg", ".webp"];

function getOmrEndpoint() {
  const input = el("omr-endpoint-input");
  const raw = (input ? input.value : DEFAULT_OMR_ENDPOINT).trim().replace(/\/+$/, "");
  return raw || DEFAULT_OMR_ENDPOINT;
}

function setOmrStatus(text, isError = false, isOk = false) {
  const s = el("omr-status");
  if (s) {
    s.textContent = text;
    s.style.color = isError ? "var(--err-ink)" : isOk ? "var(--ok-ink)" : "var(--muted)";
  }
  const pill = el("omr-pill");
  if (pill) {
    if (isOk) {
      pill.textContent = "Online";
      pill.className = "badge";
    } else if (isError) {
      pill.textContent = "Offline";
      pill.className = "badge badge-neutral";
    }
  }
}

async function testOmrEndpoint() {
  const endpoint = getOmrEndpoint();
  try {
    localStorage.setItem("s2m_omr_endpoint", endpoint);
  } catch {
    // Ignore storage errors in private browsing
  }
  setOmrStatus("Checking OMR engine health...");
  const btn = el("omr-test-btn");
  if (btn) btn.disabled = true;
  try {
    const resp = await fetch(`${endpoint}/health`);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const info = await resp.json();
    const backends = Array.isArray(info.backends) && info.backends.length ? info.backends.join(", ") : "none";
    setOmrStatus(`OMR engine ready (${backends}, max ${info.limits?.max_pages ?? 5} pages).`, false, true);
  } catch (err) {
    setOmrStatus(
      `OMR endpoint unreachable (${err.message || err}). Ensure GabrielRw/sheet2midi-omr Space is running or use local CLI.`,
      true,
      false
    );
  } finally {
    if (btn) btn.disabled = false;
  }
}

function setOmrProgress(visible, label = "", percent = 0) {
  const box = el("omr-progress-box");
  if (!box) return;
  box.hidden = !visible;
  const lbl = el("omr-progress-label");
  const bar = el("omr-progress-bar");
  if (lbl && label) lbl.textContent = label;
  if (bar) bar.value = Math.max(0, Math.min(100, Math.round(percent)));
}

function cancelActiveOmr() {
  if (state.omrAbort) {
    state.omrAbort.abort();
    state.omrAbort = null;
  }
  setOmrProgress(false);
}

function sleepWithAbort(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("Cancelled", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Cancelled", "AbortError"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function formatJobProgress(job) {
  if (job.status === "queued") {
    const pos = job.queue_position || 1;
    return { label: `Queued (position ${pos})...`, pct: 4 };
  }
  if (job.stage === "rendering") {
    return { label: "Rendering PDF pages...", pct: 10 };
  }
  if (job.stage === "validating") {
    return { label: "Validating recognized score...", pct: 95 };
  }
  if (job.stage === "recognizing") {
    const cur = Math.max(1, job.page_current || 1);
    const total = Math.max(cur, job.page_total || 1);
    const pct = Math.min(90, Math.round(((cur - 0.5) / total) * 85) + 8);
    return { label: `Recognizing page ${cur} of ${total}...`, pct };
  }
  if (job.status === "done") {
    return { label: "Done", pct: 100 };
  }
  return { label: "Processing sheet music...", pct: 20 };
}

async function pollOmrJob(endpoint, jobId, pollIntervalMs, signal) {
  const interval = Math.max(500, pollIntervalMs || 1500);
  while (!signal.aborted) {
    await sleepWithAbort(interval, signal);
    const resp = await fetch(`${endpoint}/api/jobs/${encodeURIComponent(jobId)}`, { signal });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errJson = await resp.json();
        if (errJson && errJson.detail) detail = String(errJson.detail);
      } catch {
        // Ignore non JSON body
      }
      throw new Error(detail);
    }
    const job = await resp.json();
    const prog = formatJobProgress(job);
    setOmrProgress(true, prog.label, prog.pct);
    setOmrStatus(prog.label);
    if (job.status === "done") {
      return job.result;
    }
    if (job.status === "error") {
      throw new Error(job.error || "OMR processing failed.");
    }
  }
  throw new DOMException("Cancelled", "AbortError");
}

async function runRemoteOmr(file) {
  if (file.size > MAX_OMR_BYTES) {
    showError("File exceeds the 10 MB free tier limit. Please compress or split the PDF to 5 pages or fewer.");
    return;
  }
  if (!state.pyReady) {
    showError("Python WebAssembly engine is still loading. Wait a moment and drop the file again.");
    return;
  }

  cancelActiveOmr();
  const abortController = new AbortController();
  state.omrAbort = abortController;

  const endpoint = getOmrEndpoint();
  const solo = Boolean(el("omr-solo-toggle")?.checked);
  const preprocess = Boolean(el("omr-preprocess-toggle")?.checked);
  const convertBtn = el("convert-btn");
  convertBtn.disabled = true;
  convertBtn.textContent = "Recognizing sheet...";
  setStatus("Recognizing PDF/photo...", "loading");
  setOmrProgress(true, "Uploading sheet music...", 3);
  setOmrStatus("Uploading sheet music to free OMR Space...");
  showError("");

  try {
    const form = new FormData();
    form.append("file", file);
    form.append("solo", String(solo));
    form.append("preprocess", String(preprocess));
    form.append("max_pages", "5");

    let data = null;
    const jobResp = await fetch(`${endpoint}/api/jobs`, {
      method: "POST",
      body: form,
      signal: abortController.signal
    });

    if (jobResp.status === 404 || jobResp.status === 405) {
      // Backwards compatibility with older synchronous /api/omr deployments
      setOmrProgress(true, "Recognizing sheet music (sync fallback)...", 35);
      setOmrStatus("Recognizing sheet music (synchronous endpoint)...");
      const syncForm = new FormData();
      syncForm.append("file", file);
      syncForm.append("solo", String(solo));
      syncForm.append("preprocess", String(preprocess));
      syncForm.append("max_pages", "5");
      const syncResp = await fetch(`${endpoint}/api/omr`, {
        method: "POST",
        body: syncForm,
        signal: abortController.signal
      });
      if (!syncResp.ok) {
        let detail = `HTTP ${syncResp.status}`;
        try {
          const errJson = await syncResp.json();
          if (errJson && errJson.detail) detail = String(errJson.detail);
        } catch {
          // Ignore non JSON error body
        }
        throw new Error(detail);
      }
      data = await syncResp.json();
    } else if (!jobResp.ok) {
      let detail = `HTTP ${jobResp.status}`;
      try {
        const errJson = await jobResp.json();
        if (errJson && errJson.detail) detail = String(errJson.detail);
      } catch {
        // Ignore non JSON error body
      }
      throw new Error(detail);
    } else {
      const ticket = await jobResp.json();
      const pos = ticket.queue_position || 1;
      setOmrProgress(true, `Queued (position ${pos})...`, 5);
      setOmrStatus(`Job queued (position ${pos})...`);
      data = await pollOmrJob(endpoint, ticket.job_id, ticket.poll_interval_ms, abortController.signal);
    }

    const scoreBytes = new TextEncoder().encode(JSON.stringify(data.score));
    state.currentInput = { filename: `${baseStem(file.name)}.json`, bytes: scoreBytes };
    setOmrProgress(true, "Done", 100);
    setOmrStatus(
      `Recognized ${file.name} in ${data.elapsed_s}s (${data.flagged_measures?.length || 0} flagged bars).`,
      false,
      true
    );
    await runConversion();
    setStatus(`Ready · sheet2midi v${state.result?.version || "0.6.0"}`, "ok");
    setTimeout(() => setOmrProgress(false), 1200);
  } catch (err) {
    if (err && err.name === "AbortError") {
      setStatus(`Ready · sheet2midi v${state.result?.version || "0.6.0"}`, "ok");
      setOmrStatus("OMR cancelled.");
      return;
    }
    console.error(err);
    setOmrProgress(false);
    setStatus(`Ready · sheet2midi v${state.result?.version || "0.6.0"}`, "ok");
    setOmrStatus(`OMR failed: ${err.message || err}`, true, false);
    showError(
      `PDF/photo OMR could not complete (${err.message || err}). ` +
      'Make sure the OMR Space is online, or run locally: pip install "sheet2midi[omr,pdf]" && sheet2midi convert score.pdf -o out.mid'
    );
  } finally {
    if (state.omrAbort === abortController) {
      state.omrAbort = null;
    }
    convertBtn.disabled = !state.currentInput;
    convertBtn.textContent = "Convert to MIDI";
  }
}

function getOmrMode() {
  const sel = el("omr-mode-select");
  return sel && sel.value === "local" ? "local" : "remote";
}

function getLocalModelBaseUrl() {
  const input = el("omr-local-url-input");
  const fallback = window.Sheet2MidiLocalOmr?.DEFAULT_MODEL_BASE_URL || "https://huggingface.co/GabrielRw/sheet2midi-smt-onnx/resolve/main";
  const raw = (input ? input.value : fallback).trim().replace(/\/+$/, "");
  return raw || fallback;
}

async function refreshLocalCacheStatus() {
  const statusEl = el("omr-local-cache-status");
  if (!statusEl || !window.Sheet2MidiLocalOmr) return;
  const info = await window.Sheet2MidiLocalOmr.getCacheStatus(getLocalModelBaseUrl());
  if (!info.supported) {
    statusEl.textContent = "Browser cache API unavailable in this context.";
  } else if (info.cachedCount === 3) {
    const mb = (info.totalBytes / (1024 * 1024)).toFixed(1);
    statusEl.textContent = `Cached locally (${mb} MB, ready for offline OMR).`;
  } else if (info.cachedCount > 0) {
    statusEl.textContent = `Partially cached (${info.cachedCount} of 3 files).`;
  } else {
    statusEl.textContent = "Not cached yet (downloaded once on first local scan).";
  }
}

function syncOmrModeUI() {
  const mode = getOmrMode();
  const remotePanel = el("omr-remote-panel");
  const localPanel = el("omr-local-panel");
  const pill = el("omr-pill");
  if (remotePanel) remotePanel.hidden = mode !== "remote";
  if (localPanel) localPanel.hidden = mode !== "local";
  if (pill) {
    if (mode === "local") {
      pill.textContent = "Local WASM";
      pill.className = "badge";
    } else {
      pill.textContent = "Free HF Space";
      pill.className = "badge badge-neutral";
    }
  }
  if (mode === "local") {
    refreshLocalCacheStatus();
  }
}

async function runLocalOmr(file) {
  if (!window.Sheet2MidiLocalOmr) {
    showError("Local browser OMR module failed to load.");
    return;
  }
  if (!state.pyReady) {
    showError("Python WebAssembly engine is still loading. Wait a moment and drop the file again.");
    return;
  }
  if (file.size > MAX_OMR_BYTES) {
    showError("File exceeds the 10 MB limit. Please compress or split the PDF to 5 pages or fewer.");
    return;
  }

  cancelActiveOmr();
  const abortController = new AbortController();
  state.omrAbort = abortController;

  const convertBtn = el("convert-btn");
  convertBtn.disabled = true;
  convertBtn.textContent = "Recognizing locally...";
  setStatus("Recognizing locally (WASM)...", "loading");
  setOmrProgress(true, "Preparing local ONNX engine...", 3);
  showError("");

  try {
    const modelBaseUrl = getLocalModelBaseUrl();
    const out = await window.Sheet2MidiLocalOmr.recognizeFile(file, {
      modelBaseUrl,
      signal: abortController.signal,
      onProgress: (label, pct) => {
        setOmrProgress(true, label, pct);
      }
    });

    if (!out.systemTexts || out.systemTexts.length === 0) {
      throw new Error("No musical staves were recognized on this file.");
    }

    setOmrProgress(true, "Converting recognized score to MIDI...", 96);
    const profile = el("profile-select").value || "auto";
    const humanize = parseFloat(el("humanize-range").value || "0");
    const pianoPedal = Boolean(el("piano-pedal-toggle").checked);
    const rawBpm = el("bpm-input").value.trim();
    const bpm = rawBpm ? parseFloat(rawBpm) : null;

    state.pyodide.globals.set("_in_ekern_filename", file.name);
    state.pyodide.globals.set("_in_ekern_texts_json", JSON.stringify(out.systemTexts));
    state.pyodide.globals.set("_in_profile", profile);
    state.pyodide.globals.set("_in_humanize", humanize);
    state.pyodide.globals.set("_in_piano_pedal", pianoPedal);
    state.pyodide.globals.set("_in_bpm", bpm);

    const outJson = await state.pyodide.runPythonAsync(`
res = convert_ekern_for_web(
    _in_ekern_filename,
    json.loads(_in_ekern_texts_json),
    profile=_in_profile,
    humanize=_in_humanize,
    piano_pedal=bool(_in_piano_pedal),
    default_bpm=_in_bpm,
)
json.dumps(res)
`);

    const result = JSON.parse(outJson);
    const scoreBytes = new TextEncoder().encode(result.score_json || "{}");
    state.currentInput = { filename: `${baseStem(file.name)}.json`, bytes: scoreBytes };
    state.result = result;
    updateUI(result);
    renderVerovio(result.mei_xml);

    setOmrProgress(true, "Done", 100);
    setStatus(`Ready · sheet2midi v${result.version || "0.6.0"}`, "ok");
    const cacheStatus = el("omr-local-cache-status");
    if (cacheStatus) {
      cacheStatus.textContent = `Recognized ${out.systemCount} staff strip${out.systemCount === 1 ? "" : "s"} across ${out.pageCount} page${out.pageCount === 1 ? "" : "s"} in ${out.elapsedSec}s (${out.backend}).`;
    }
    setTimeout(() => setOmrProgress(false), 1200);
  } catch (err) {
    if (err && err.name === "AbortError") {
      setStatus(`Ready · sheet2midi v${state.result?.version || "0.6.0"}`, "ok");
      return;
    }
    console.error(err);
    setOmrProgress(false);
    setStatus(`Ready · sheet2midi v${state.result?.version || "0.6.0"}`, "ok");
    showError(`Local browser OMR failed (${err.message || err}). Ensure the ONNX model URL is reachable or switch to Free HF Space mode.`);
  } finally {
    if (state.omrAbort === abortController) {
      state.omrAbort = null;
    }
    convertBtn.disabled = !state.currentInput;
    convertBtn.textContent = "Convert to MIDI";
  }
}

async function handleFile(file) {
  if (!file) return;
  showError("");
  const lower = file.name.toLowerCase();
  if (OMR_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    if (getOmrMode() === "local") {
      await runLocalOmr(file);
    } else {
      await runRemoteOmr(file);
    }
    return;
  }
  const bytes = new Uint8Array(await file.arrayBuffer());
  state.currentInput = { filename: file.name, bytes };
  el("convert-btn").disabled = !state.pyReady;
  if (state.pyReady) {
    await runConversion();
  }
}

async function runConversion() {
  if (!state.pyReady || !state.currentInput) return;
  stopPlayback();
  showError("");
  el("convert-btn").disabled = true;
  el("convert-btn").textContent = "Converting...";

  try {
    const profile = el("profile-select").value || "auto";
    const humanize = parseFloat(el("humanize-range").value || "0");
    const pianoPedal = Boolean(el("piano-pedal-toggle").checked);
    const rawBpm = el("bpm-input").value.trim();
    const bpm = rawBpm ? parseFloat(rawBpm) : null;

    state.pyodide.globals.set("_in_filename", state.currentInput.filename);
    state.pyodide.globals.set("_in_bytes", state.currentInput.bytes);
    state.pyodide.globals.set("_in_profile", profile);
    state.pyodide.globals.set("_in_humanize", humanize);
    state.pyodide.globals.set("_in_piano_pedal", pianoPedal);
    state.pyodide.globals.set("_in_bpm", bpm);

    const outJson = await state.pyodide.runPythonAsync(`
res = convert_bytes_for_web(
    _in_filename,
    bytes(_in_bytes),
    profile=_in_profile,
    humanize=_in_humanize,
    piano_pedal=bool(_in_piano_pedal),
    default_bpm=_in_bpm,
)
json.dumps(res)
`);

    const result = JSON.parse(outJson);
    state.result = result;
    updateUI(result);
    renderVerovio(result.mei_xml);
  } catch (err) {
    console.error(err);
    showError(String(err.message || err));
  } finally {
    el("convert-btn").disabled = false;
    el("convert-btn").textContent = "Convert to MIDI";
  }
}

function updateUI(res) {
  el("score-title").textContent = res.title || res.filename;
  el("score-subtitle").textContent = `${res.filename} · ${res.parts_count} part${res.parts_count === 1 ? "" : "s"}`;

  el("stat-measures").textContent = String(res.measure_count);
  el("stat-notes").textContent = String(res.note_count);
  el("stat-duration").textContent = formatSeconds(res.duration_seconds);
  el("stat-size").textContent = formatBytes(res.midi_size_bytes);

  // Show piano only humanize and sustain pedal controls exclusively for piano scores or profiles
  const pianoControls = el("piano-controls");
  const pianoNote = el("piano-only-note");
  const pedalBadge = el("pedal-badge");
  if (res.has_piano) {
    pianoControls.hidden = false;
    pianoNote.hidden = true;
    pedalBadge.hidden = false;
    if (res.pedal_source === "score") {
      pedalBadge.textContent = `Pedal: Score lag CC64 (${res.pedal_event_count})`;
      pedalBadge.className = "status-pill status-ok";
    } else if (res.pedal_source === "auto") {
      pedalBadge.textContent = `Pedal: Auto lag CC64 (${res.pedal_event_count})`;
      pedalBadge.className = "status-pill status-ok";
    } else {
      pedalBadge.textContent = "Pedal: Off";
      pedalBadge.className = "status-pill status-idle";
    }
  } else {
    pianoControls.hidden = true;
    pianoNote.hidden = false;
    pedalBadge.hidden = true;
    pedalBadge.textContent = "";
  }

  const badge = el("validation-badge");
  const errCount = res.validation.errors.length;
  const warnCount = res.validation.warnings.length;
  if (errCount > 0) {
    badge.textContent = `${errCount} error${errCount === 1 ? "" : "s"}`;
    badge.className = "status-pill status-error";
  } else if (warnCount > 0) {
    badge.textContent = `Valid (${warnCount} warn)`;
    badge.className = "status-pill status-loading";
  } else {
    badge.textContent = "Valid · 0 issues";
    badge.className = "status-pill status-ok";
  }

  el("diag-summary").textContent = `${errCount} error${errCount === 1 ? "" : "s"}, ${warnCount} warning${warnCount === 1 ? "" : "s"}`;
  const list = el("diag-list");
  list.innerHTML = "";
  if (errCount === 0 && warnCount === 0) {
    const li = document.createElement("li");
    li.className = "diag-item diag-ok";
    li.innerHTML = '<span class="diag-code">PASS</span><span>All musical invariants passed (beat sums, ties, slurs, and ranges).</span>';
    list.appendChild(li);
  } else {
    for (const issue of res.validation.errors) {
      const li = document.createElement("li");
      li.className = "diag-item diag-error";
      li.innerHTML = `<span class="diag-code">${issue.code}</span><span>${issue.location}: ${issue.message}</span>`;
      list.appendChild(li);
    }
    for (const issue of res.validation.warnings) {
      const li = document.createElement("li");
      li.className = "diag-item diag-warn";
      li.innerHTML = `<span class="diag-code">${issue.code}</span><span>${issue.location}: ${issue.message}</span>`;
      list.appendChild(li);
    }
  }

  el("dl-midi").disabled = false;
  el("dl-mei").disabled = false;
  el("dl-xml").disabled = false;

  const hasNotes = res.playback_events.length > 0;
  el("play-btn").disabled = !hasNotes;
  el("seek-bar").disabled = !hasNotes;
  el("seek-bar").max = String(Math.max(0.1, res.duration_seconds));
  el("seek-bar").value = "0";
  el("time-elapsed").textContent = "0:00";
  el("time-total").textContent = formatSeconds(res.duration_seconds);
  state.playOffsetSec = 0;
}

/* ---------- WebAudio Expressive MIDI Player ---------- */
function midiToFreq(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function effectiveReleaseEnd(ev, pedalEvents) {
  let end = ev.end_s;
  // For keyboard voices (GM 0 to 7), extend note release while CC64 sustain pedal is held
  if (ev.program >= 0 && ev.program <= 7 && pedalEvents.length > 0) {
    let held = false;
    for (const pe of pedalEvents) {
      if (pe.channel !== ev.channel) continue;
      if (pe.time_s <= ev.end_s) {
        held = pe.value >= 64;
      } else if (held) {
        if (pe.value < 64) {
          end = Math.max(end, pe.time_s);
          break;
        }
      }
    }
  }
  return Math.min(end, ev.start_s + 12.0);
}

function scheduleNote(ctx, master, ev, startOffset, pedalEvents) {
  const relStart = ev.start_s - startOffset;
  const rawEnd = effectiveReleaseEnd(ev, pedalEvents);
  const relEnd = rawEnd - startOffset;
  if (relEnd <= 0) return;

  const now = ctx.currentTime + 0.04;
  const tOn = now + Math.max(0, relStart);
  const dur = Math.max(0.05, relEnd - Math.max(0, relStart));
  const freq = midiToFreq(ev.pitch);
  const vel = Math.max(0.08, Math.min(1.0, ev.velocity / 127));

  const gain = ctx.createGain();
  const isBrass = ev.program >= 56 && ev.program <= 63;
  const isString = ev.program >= 40 && ev.program <= 47;
  const isWoodwind = ev.program >= 64 && ev.program <= 79;

  if (isBrass || isString || isWoodwind) {
    const osc = ctx.createOscillator();
    osc.type = isBrass ? "sawtooth" : isString ? "triangle" : "sine";
    osc.frequency.setValueAtTime(freq, tOn);

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(isBrass ? freq * 2.2 : freq * 3.0, tOn);
    if (isBrass) {
      filter.frequency.linearRampToValueAtTime(Math.min(6000, freq * (3.2 + vel * 3.2)), tOn + Math.min(0.08, dur * 0.3));
    }

    const peak = vel * (isBrass ? 0.16 : 0.22);
    const atk = isBrass ? 0.028 : isString ? 0.045 : 0.022;
    const rel = 0.06;
    gain.gain.setValueAtTime(0.0001, tOn);
    gain.gain.linearRampToValueAtTime(peak, tOn + Math.min(atk, dur * 0.4));
    gain.gain.setValueAtTime(peak * 0.85, tOn + Math.max(atk, dur - 0.01));
    gain.gain.exponentialRampToValueAtTime(0.0001, tOn + dur + rel);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(master);
    osc.start(tOn);
    osc.stop(tOn + dur + rel + 0.02);
    state.activeNodes.push(osc);
  } else {
    // Warm acoustic piano approximation: fundamental + soft 2nd harmonic with natural decay
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = "triangle";
    osc2.type = "sine";
    osc1.frequency.setValueAtTime(freq, tOn);
    osc2.frequency.setValueAtTime(freq * 2, tOn);

    const overGain = ctx.createGain();
    overGain.gain.setValueAtTime(0.28, tOn);

    const peak = vel * 0.24;
    const decayTime = Math.max(0.45, Math.min(3.5, dur * 1.4));
    gain.gain.setValueAtTime(0.0001, tOn);
    gain.gain.linearRampToValueAtTime(peak, tOn + 0.008);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.0005, peak * 0.25), tOn + Math.min(0.45, decayTime));
    gain.gain.exponentialRampToValueAtTime(0.0001, tOn + dur + 0.35);

    osc1.connect(gain);
    osc2.connect(overGain);
    overGain.connect(gain);
    gain.connect(master);

    osc1.start(tOn);
    osc2.start(tOn);
    osc1.stop(tOn + dur + 0.38);
    osc2.stop(tOn + dur + 0.38);
    state.activeNodes.push(osc1, osc2);
  }
}

function stopPlayback() {
  state.playing = false;
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  for (const node of state.activeNodes) {
    try {
      node.stop();
    } catch {
      // Node may already have finished
    }
  }
  state.activeNodes = [];
  if (el("play-btn")) {
    el("play-btn").textContent = "Play";
  }
}

function startPlayback(fromSec = 0) {
  if (!state.result || !state.result.playback_events.length) return;
  stopPlayback();

  if (!state.audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    state.audioCtx = new AudioCtx();
  }
  if (state.audioCtx.state === "suspended") {
    state.audioCtx.resume();
  }

  const ctx = state.audioCtx;
  const master = ctx.createGain();
  master.gain.value = 0.72;
  master.connect(ctx.destination);

  const total = state.result.duration_seconds;
  const clampedStart = Math.max(0, Math.min(total, fromSec));
  state.playOffsetSec = clampedStart;
  state.playStartCtxTime = ctx.currentTime + 0.04;
  state.playing = true;
  el("play-btn").textContent = "Stop";

  const pedals = state.result.pedal_events || [];
  for (const ev of state.result.playback_events) {
    if (ev.end_s >= clampedStart) {
      scheduleNote(ctx, master, ev, clampedStart, pedals);
    }
  }

  const tick = () => {
    if (!state.playing) return;
    const elapsed = state.playOffsetSec + Math.max(0, ctx.currentTime - state.playStartCtxTime);
    el("seek-bar").value = String(Math.min(total, elapsed));
    el("time-elapsed").textContent = formatSeconds(elapsed);
    if (elapsed >= total + 0.25) {
      stopPlayback();
      state.playOffsetSec = 0;
      el("seek-bar").value = "0";
      el("time-elapsed").textContent = "0:00";
      return;
    }
    state.rafId = requestAnimationFrame(tick);
  };
  state.rafId = requestAnimationFrame(tick);
}

/* ---------- Wire DOM Events ---------- */
function bindEvents() {
  const dropZone = el("drop-zone");
  const fileInput = el("file-input");

  fileInput.addEventListener("change", (ev) => {
    if (ev.target.files && ev.target.files[0]) {
      handleFile(ev.target.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dropZone.classList.add("drag-active");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      dropZone.classList.remove("drag-active");
    });
  });

  dropZone.addEventListener("drop", (ev) => {
    const files = ev.dataTransfer && ev.dataTransfer.files;
    if (files && files[0]) {
      handleFile(files[0]);
    }
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      loadSample(btn.dataset.sample);
    });
  });

  el("humanize-range").addEventListener("input", (ev) => {
    el("humanize-value").textContent = parseFloat(ev.target.value).toFixed(2);
  });
  el("humanize-range").addEventListener("change", () => {
    if (state.currentInput && state.pyReady) runConversion();
  });
  el("piano-pedal-toggle").addEventListener("change", () => {
    if (state.currentInput && state.pyReady) runConversion();
  });

  el("convert-btn").addEventListener("click", runConversion);
  el("profile-select").addEventListener("change", () => {
    if (state.currentInput && state.pyReady) runConversion();
  });

  el("dl-midi").addEventListener("click", () => {
    if (!state.result) return;
    downloadBlob(base64ToBytes(state.result.midi_b64), `${baseStem(state.result.filename)}.mid`, "audio/midi");
  });

  el("dl-mei").addEventListener("click", () => {
    if (!state.result) return;
    downloadBlob(state.result.mei_xml, `${baseStem(state.result.filename)}.mei`, "application/xml");
  });

  el("dl-xml").addEventListener("click", () => {
    if (!state.result) return;
    downloadBlob(state.result.musicxml, `${baseStem(state.result.filename)}.musicxml`, "application/vnd.recordare.musicxml+xml");
  });

  el("play-btn").addEventListener("click", () => {
    if (state.playing) {
      stopPlayback();
    } else {
      startPlayback(parseFloat(el("seek-bar").value || "0"));
    }
  });

  el("seek-bar").addEventListener("change", (ev) => {
    const target = parseFloat(ev.target.value || "0");
    state.playOffsetSec = target;
    el("time-elapsed").textContent = formatSeconds(target);
    if (state.playing) {
      startPlayback(target);
    }
  });

  el("prev-page").addEventListener("click", () => showVerovioPage(state.verovioPage - 1));
  el("next-page").addEventListener("click", () => showVerovioPage(state.verovioPage + 1));

  const omrInput = el("omr-endpoint-input");
  if (omrInput) {
    try {
      const saved = localStorage.getItem("s2m_omr_endpoint");
      if (saved) omrInput.value = saved;
    } catch {
      // Ignore storage access errors
    }
    omrInput.addEventListener("change", () => {
      try {
        localStorage.setItem("s2m_omr_endpoint", getOmrEndpoint());
      } catch {
        // Ignore storage access errors
      }
    });
  }
  const omrTestBtn = el("omr-test-btn");
  if (omrTestBtn) {
    omrTestBtn.addEventListener("click", testOmrEndpoint);
  }
  const omrCancelBtn = el("omr-cancel-btn");
  if (omrCancelBtn) {
    omrCancelBtn.addEventListener("click", cancelActiveOmr);
  }
  const omrModeSel = el("omr-mode-select");
  if (omrModeSel) {
    try {
      const savedMode = localStorage.getItem("s2m_omr_mode");
      if (savedMode === "local" || savedMode === "remote") omrModeSel.value = savedMode;
    } catch {
      // Ignore storage access errors
    }
    omrModeSel.addEventListener("change", () => {
      try {
        localStorage.setItem("s2m_omr_mode", getOmrMode());
      } catch {
        // Ignore storage access errors
      }
      syncOmrModeUI();
    });
  }
  const localUrlInput = el("omr-local-url-input");
  if (localUrlInput) {
    try {
      const savedUrl = localStorage.getItem("s2m_omr_local_url");
      if (savedUrl) localUrlInput.value = savedUrl;
    } catch {
      // Ignore storage access errors
    }
    localUrlInput.addEventListener("change", () => {
      try {
        localStorage.setItem("s2m_omr_local_url", getLocalModelBaseUrl());
      } catch {
        // Ignore storage access errors
      }
      refreshLocalCacheStatus();
    });
  }
  const clearCacheBtn = el("omr-cache-clear-btn");
  if (clearCacheBtn) {
    clearCacheBtn.addEventListener("click", async () => {
      if (window.Sheet2MidiLocalOmr) {
        await window.Sheet2MidiLocalOmr.clearCache();
        await refreshLocalCacheStatus();
      }
    });
  }
  syncOmrModeUI();
}

window.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  initPyodide();
  initVerovio();
});
