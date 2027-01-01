/* Client side sheet2midi: Pyodide WASM + Verovio WASM + WebAudio player */
"use strict";

const DEFAULT_OMR_ENDPOINT = "https://gabrielrw-sheet2midi-omr.hf.space";
const MAX_OMR_BYTES = 10 * 1024 * 1024;
const OMR_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg", ".webp"];
const PIANO_PROFILES = new Set(["piano", "electric_piano", "harpsichord", "organ"]);

const urlParams = new URLSearchParams(window.location.search);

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

function setStatus(text, kind) {
  const pill = el("engine-status");
  if (!pill) return;
  pill.textContent = text;
  pill.className = `status-pill status-${kind}`;
}

function showError(msg) {
  const banner = el("error-banner");
  if (!banner) return;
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

function getOmrEndpoint() {
  const param = (urlParams.get("omr") || "").trim().replace(/\/+$/, "");
  return param || DEFAULT_OMR_ENDPOINT;
}

function getHomrModelBaseUrl() {
  const param = (urlParams.get("model") || "").trim().replace(/\/+$/, "");
  if (param) return param;
  return window.Sheet2MidiHomrLocal?.DEFAULT_MODEL_BASE_URL || "./models/homr";
}

function getPianoExpressionSettings() {
  const toggle = el("piano-expressive-toggle");
  const enabled = toggle ? Boolean(toggle.checked) : true;
  return {
    pianoPedal: enabled,
    humanize: enabled ? 0.25 : 0.0
  };
}

/* ---------- Pyodide Bootstrap ---------- */
async function initPyodide() {
  try {
    setStatus("Loading...", "loading");
    if (typeof loadPyodide !== "function") {
      throw new Error("Python runtime failed to load.");
    }
    const pyodide = await loadPyodide();

    const wheelResp = await fetch("./pkg/sheet2midi.whl");
    if (!wheelResp.ok) {
      throw new Error(`Failed to fetch package (HTTP ${wheelResp.status}).`);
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
from sheet2midi.web_bridge import convert_bytes_for_web, convert_musicxml_pages_for_web, list_web_profiles
`);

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
    setStatus("Ready", "ok");
  } catch (err) {
    console.error(err);
    setStatus("Error", "error");
    showError(`Could not initialize converter: ${err.message || err}`);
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
    container.innerHTML = '<p class="empty-state">No preview available.</p>';
    el("page-indicator").textContent = "0 / 0";
    el("prev-page").disabled = true;
    el("next-page").disabled = true;
    return;
  }
  if (!state.verovio) {
    container.innerHTML = '<p class="empty-state">Loading preview...</p>';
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
    container.innerHTML = `<p class="empty-state">Preview unavailable (${err.message || err}). MIDI download still works.</p>`;
  }
}

function showVerovioPage(pageNum) {
  if (!state.verovio || state.verovioPageCount < 1) return;
  const clamped = Math.max(1, Math.min(state.verovioPageCount, pageNum));
  state.verovioPage = clamped;
  el("engraving-container").innerHTML = state.verovio.renderToSVG(clamped);
  el("page-indicator").textContent = `${clamped} / ${state.verovioPageCount}`;
  el("prev-page").disabled = clamped <= 1;
  el("next-page").disabled = clamped >= state.verovioPageCount;
}

/* ---------- OMR Progress ---------- */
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
    return { label: `Queued (${job.queue_position || 1})...`, pct: 4 };
  }
  if (job.stage === "rendering") {
    return { label: "Reading PDF...", pct: 12 };
  }
  if (job.stage === "validating") {
    return { label: "Checking score...", pct: 95 };
  }
  if (job.stage === "recognizing") {
    const cur = Math.max(1, job.page_current || 1);
    const total = Math.max(cur, job.page_total || 1);
    const pct = Math.min(90, Math.round(((cur - 0.5) / total) * 84) + 8);
    return { label: `Scanning page ${cur} of ${total}...`, pct };
  }
  if (job.status === "done") {
    return { label: "Done", pct: 100 };
  }
  return { label: "Scanning...", pct: 20 };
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
    if (job.status === "done") return job.result;
    if (job.status === "error") throw new Error(job.error || "Scan failed.");
  }
  throw new DOMException("Cancelled", "AbortError");
}

async function runRemoteOmr(file) {
  if (file.size > MAX_OMR_BYTES) {
    showError("File is larger than 10 MB. Please split or compress the PDF (up to 5 pages).");
    return;
  }
  if (!state.pyReady) {
    showError("Converter is still loading. Try again in a moment.");
    return;
  }

  cancelActiveOmr();
  const abortController = new AbortController();
  state.omrAbort = abortController;

  const endpoint = getOmrEndpoint();
  const selectedProfile = el("profile-select").value || "auto";
  const inferSolo = selectedProfile !== "auto" && !PIANO_PROFILES.has(selectedProfile);

  setStatus("Scanning...", "loading");
  setOmrProgress(true, "Uploading...", 3);
  showError("");

  try {
    const form = new FormData();
    form.append("file", file);
    form.append("solo", String(inferSolo));
    form.append("preprocess", "true");
    form.append("max_pages", "5");

    let data = null;
    const jobResp = await fetch(`${endpoint}/api/jobs`, {
      method: "POST",
      body: form,
      signal: abortController.signal
    });

    if (jobResp.status === 404 || jobResp.status === 405) {
      setOmrProgress(true, "Scanning...", 35);
      const syncForm = new FormData();
      syncForm.append("file", file);
      syncForm.append("solo", String(inferSolo));
      syncForm.append("preprocess", "true");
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
          // Ignore non JSON body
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
        // Ignore non JSON body
      }
      throw new Error(detail);
    } else {
      const ticket = await jobResp.json();
      setOmrProgress(true, `Queued (${ticket.queue_position || 1})...`, 5);
      data = await pollOmrJob(endpoint, ticket.job_id, ticket.poll_interval_ms, abortController.signal);
    }

    const scoreBytes = new TextEncoder().encode(JSON.stringify(data.score));
    state.currentInput = { filename: `${baseStem(file.name)}.json`, bytes: scoreBytes };
    setOmrProgress(true, "Done", 100);
    await runConversion();
    setStatus("Ready", "ok");
    setTimeout(() => setOmrProgress(false), 900);
  } catch (err) {
    if (err && err.name === "AbortError") {
      setStatus("Ready", "ok");
      return;
    }
    console.error(err);
    setOmrProgress(false);
    setStatus("Ready", "ok");
    showError(`Could not scan file (${err.message || err}). Please check your connection and try again.`);
  } finally {
    if (state.omrAbort === abortController) {
      state.omrAbort = null;
    }
  }
}

async function runBrowserHomr(file) {
  if (!window.Sheet2MidiHomrLocal) {
    showError("Browser scanner module failed to load.");
    return;
  }
  if (!state.pyReady) {
    showError("Converter is still loading. Try again in a moment.");
    return;
  }
  if (file.size > MAX_OMR_BYTES) {
    showError("File is larger than 10 MB. Please split or compress the PDF (up to 5 pages).");
    return;
  }

  cancelActiveOmr();
  const abortController = new AbortController();
  state.omrAbort = abortController;

  const selectedProfile = el("profile-select").value || "auto";
  const inferSolo = selectedProfile !== "auto" && !PIANO_PROFILES.has(selectedProfile);

  setStatus("Scanning...", "loading");
  setOmrProgress(true, "Preparing scanner...", 2);
  showError("");

  try {
    const xmlPages = await window.Sheet2MidiHomrLocal.recognizeFile(state.pyodide, file, {
      modelBaseUrl: getHomrModelBaseUrl(),
      soloMode: inferSolo,
      preprocess: true,
      signal: abortController.signal,
      onProgress: (label, pct) => setOmrProgress(true, label, pct)
    });
    if (!xmlPages || xmlPages.length === 0) {
      throw new Error("No musical staves found on this file.");
    }

    setOmrProgress(true, "Building MIDI...", 96);
    const { pianoPedal, humanize } = getPianoExpressionSettings();

    state.pyodide.globals.set("_in_xml_filename", file.name);
    state.pyodide.globals.set("_in_xml_pages_json", JSON.stringify(xmlPages));
    state.pyodide.globals.set("_in_profile", selectedProfile);
    state.pyodide.globals.set("_in_humanize", humanize);
    state.pyodide.globals.set("_in_piano_pedal", pianoPedal);

    const outJson = await state.pyodide.runPythonAsync(`
res = convert_musicxml_pages_for_web(
    _in_xml_filename,
    json.loads(_in_xml_pages_json),
    profile=_in_profile,
    humanize=_in_humanize,
    piano_pedal=bool(_in_piano_pedal),
    default_bpm=None,
)
json.dumps(res)
`);

    const result = JSON.parse(outJson);
    state.currentInput = {
      filename: `${baseStem(file.name)}.json`,
      bytes: new TextEncoder().encode(result.score_json || "{}")
    };
    state.result = result;
    updateUI(result);
    renderVerovio(result.mei_xml);

    setOmrProgress(true, "Done", 100);
    setStatus("Ready", "ok");
    setTimeout(() => setOmrProgress(false), 900);
  } catch (err) {
    if (err && err.name === "AbortError") {
      setStatus("Ready", "ok");
      return;
    }
    console.error(err);
    setOmrProgress(false);
    setStatus("Ready", "ok");
    showError(`Could not scan file (${err.message || err}). Please try again.`);
  } finally {
    if (state.omrAbort === abortController) {
      state.omrAbort = null;
    }
  }
}

/* ---------- Conversion ---------- */
async function handleFile(file) {
  if (!file) return;
  showError("");
  const lower = file.name.toLowerCase();
  if (OMR_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    const hasCustomOmr = Boolean((urlParams.get("omr") || "").trim());
    if (hasCustomOmr) {
      await runRemoteOmr(file);
    } else {
      await runBrowserHomr(file);
    }
    return;
  }
  state.currentInput = { filename: file.name, bytes: new Uint8Array(await file.arrayBuffer()) };
  if (state.pyReady) {
    await runConversion();
  }
}

async function runConversion() {
  if (!state.pyReady || !state.currentInput) return;
  stopPlayback();
  showError("");

  try {
    const profile = el("profile-select").value || "auto";
    const { pianoPedal, humanize } = getPianoExpressionSettings();

    state.pyodide.globals.set("_in_filename", state.currentInput.filename);
    state.pyodide.globals.set("_in_bytes", state.currentInput.bytes);
    state.pyodide.globals.set("_in_profile", profile);
    state.pyodide.globals.set("_in_humanize", humanize);
    state.pyodide.globals.set("_in_piano_pedal", pianoPedal);

    const outJson = await state.pyodide.runPythonAsync(`
res = convert_bytes_for_web(
    _in_filename,
    bytes(_in_bytes),
    profile=_in_profile,
    humanize=_in_humanize,
    piano_pedal=bool(_in_piano_pedal),
    default_bpm=None,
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
  }
}

function parseFractionValue(raw) {
  const s = String(raw || "").trim();
  if (!s) return NaN;
  if (s.includes("/")) {
    const [n, d] = s.split("/").map(Number);
    return d ? n / d : NaN;
  }
  return Number(s);
}

function formatBeatDelta(absDiff) {
  const eps = 1e-3;
  const named = [
    [0.25, "1 sixteenth note"],
    [0.5, "1 eighth note"],
    [0.75, "3 sixteenth notes"],
    [1.0, "1 quarter note"],
    [1.5, "3 eighth notes"],
    [2.0, "2 beats"],
  ];
  for (const [val, label] of named) {
    if (Math.abs(absDiff - val) < eps) return label;
  }
  const rounded = Number(absDiff.toFixed(2));
  return `${rounded} beat${rounded === 1 ? "" : "s"}`;
}

function formatDiagNumber(val) {
  const rounded = Number(val.toFixed(2));
  return Number.isInteger(rounded) ? String(rounded) : String(rounded);
}

function formatDiagIssue(issue) {
  const loc = String(issue.location || "");
  const mMatch = loc.match(/:m(\d+)/);
  const barLabel = mMatch ? `Bar ${mMatch[1]}` : loc;
  const code = String(issue.code || "Issue");
  const msg = String(issue.message || "");

  if (code === "BEAT_SUM") {
    const vMatch = msg.match(/voice\s+(\d+)/i);
    const sMatch = msg.match(/spans\s+([\d/]+)\s+quarters\s+\(sum=[\d/]+,\s*expected\s+([\d/]+)\)/i);
    if (sMatch) {
      const actual = parseFractionValue(sMatch[1]);
      const expected = parseFractionValue(sMatch[2]);
      if (Number.isFinite(actual) && Number.isFinite(expected)) {
        const diff = actual - expected;
        const dir = diff < 0 ? "short" : "too long";
        const deltaLabel = formatBeatDelta(Math.abs(diff));
        const voiceNote = vMatch && vMatch[1] !== "1" ? ` (voice ${vMatch[1]})` : "";
        return {
          label: "Rhythm",
          text: `${barLabel} is ${dir} by ${deltaLabel} (read ${formatDiagNumber(actual)} beats, expected ${formatDiagNumber(expected)})${voiceNote}.`,
        };
      }
    }
  }

  const labelMap = {
    PARTIAL_FINAL_BAR: "Ending",
    RANGE: "Range",
    LARGE_LEAP: "Leap",
    OCTAVE_OUTLIER: "Octave",
    TIE_ORPHAN_STOP: "Tie",
    TIE_DANGLING_START: "Tie",
    SLUR_ORDER: "Slur",
    SLUR_ANCHOR: "Slur",
    DOUBLE_ACC: "Accidental",
    BREATH_MID_TIE: "Breath",
  };
  return {
    label: labelMap[code] || code,
    text: barLabel ? `${barLabel}: ${msg}` : msg,
  };
}

function updateUI(res) {
  el("score-title").textContent = res.title || res.filename;
  const barsLabel = res.measure_count === 1 ? "bar" : "bars";
  el("score-subtitle").textContent = `${res.measure_count} ${barsLabel} · ${formatSeconds(res.duration_seconds)}`;

  const pianoControls = el("piano-controls");
  if (pianoControls) {
    pianoControls.hidden = !res.has_piano;
  }

  const badge = el("validation-badge");
  const errCount = res.validation.errors.length;
  const warnCount = res.validation.warnings.length;
  const totalIssues = errCount + warnCount;
  badge.hidden = false;
  if (errCount > 0) {
    badge.textContent = `${totalIssues} issue${totalIssues === 1 ? "" : "s"}`;
    badge.className = "status-pill status-error badge-btn";
  } else if (warnCount > 0) {
    badge.textContent = `${warnCount} note${warnCount === 1 ? "" : "s"}`;
    badge.className = "status-pill status-loading badge-btn";
  } else {
    badge.textContent = "Valid";
    badge.className = "status-pill status-ok badge-btn";
  }

  const list = el("diag-list");
  list.innerHTML = "";
  if (totalIssues === 0) {
    const li = document.createElement("li");
    li.className = "diag-item diag-ok";
    const cSpan = document.createElement("span");
    cSpan.className = "diag-code";
    cSpan.textContent = "OK";
    const tSpan = document.createElement("span");
    tSpan.textContent = "All bar lengths, ties, and ranges look clean.";
    li.append(cSpan, tSpan);
    list.appendChild(li);
  } else {
    for (const issue of res.validation.errors) {
      const fmt = formatDiagIssue(issue);
      const li = document.createElement("li");
      li.className = "diag-item diag-error";
      const cSpan = document.createElement("span");
      cSpan.className = "diag-code";
      cSpan.textContent = fmt.label;
      const tSpan = document.createElement("span");
      tSpan.textContent = fmt.text;
      li.append(cSpan, tSpan);
      list.appendChild(li);
    }
    for (const issue of res.validation.warnings) {
      const fmt = formatDiagIssue(issue);
      const li = document.createElement("li");
      li.className = "diag-item diag-warn";
      const cSpan = document.createElement("span");
      cSpan.className = "diag-code";
      cSpan.textContent = fmt.label;
      const tSpan = document.createElement("span");
      tSpan.textContent = fmt.text;
      li.append(cSpan, tSpan);
      list.appendChild(li);
    }
  }
  const drawer = el("diag-drawer");
  if (drawer) {
    drawer.hidden = errCount === 0;
  }

  el("dl-midi").disabled = false;
  el("dl-mei").disabled = false;
  el("dl-xml").disabled = false;
  const extraExports = el("extra-exports");
  if (extraExports) extraExports.hidden = false;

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
  if (ev.program >= 0 && ev.program <= 7 && pedalEvents.length > 0) {
    let held = false;
    for (const pe of pedalEvents) {
      if (pe.channel !== ev.channel) continue;
      if (pe.time_s <= ev.end_s) {
        held = pe.value >= 64;
      } else if (held && pe.value < 64) {
        end = Math.max(end, pe.time_s);
        break;
      }
    }
  }
  return Math.min(end, ev.start_s + 12.0);
}

function scheduleNote(ctx, master, ev, startOffset, pedalEvents) {
  const relStart = ev.start_s - startOffset;
  const relEnd = effectiveReleaseEnd(ev, pedalEvents) - startOffset;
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
      const picked = ev.target.files[0];
      ev.target.value = "";
      handleFile(picked);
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

  el("profile-select").addEventListener("change", () => {
    if (state.currentInput && state.pyReady) runConversion();
  });

  el("piano-expressive-toggle").addEventListener("change", () => {
    if (state.currentInput && state.pyReady) runConversion();
  });

  el("validation-badge").addEventListener("click", () => {
    const drawer = el("diag-drawer");
    if (drawer) drawer.hidden = !drawer.hidden;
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

  const omrCancelBtn = el("omr-cancel-btn");
  if (omrCancelBtn) {
    omrCancelBtn.addEventListener("click", cancelActiveOmr);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  initPyodide();
  initVerovio();
});
