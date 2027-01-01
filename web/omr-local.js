/* 100% client side browser OMR via onnxruntime-web (WASM SIMD) and pdf.js.
 * Loads runtime libraries and quantized SMT ONNX weights lazily only when used,
 * caches weights permanently in the browser Cache API, and performs zero uploads.
 */
"use strict";

(function () {
  const ORT_VERSION = "1.20.1";
  const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const PDFJS_VERSION = "4.8.69";
  const PDFJS_MODULE = `https://cdn.jsdelivr.net/npm/pdfjs-dist@${PDFJS_VERSION}/build/pdf.min.mjs`;
  const PDFJS_WORKER = `https://cdn.jsdelivr.net/npm/pdfjs-dist@${PDFJS_VERSION}/build/pdf.worker.min.mjs`;
  const CACHE_NAME = "sheet2midi-smt-onnx-v1";
  const DEFAULT_MODEL_BASE_URL = "./models/smt";
  const MAX_LOCAL_PAGES = 5;

  let ortPromise = null;
  let pdfjsPromise = null;
  let loadedModelKey = null;
  let loadedState = null; // { vocab, encSess, decSess, backend }

  function normalizeBaseUrl(raw) {
    const cleaned = String(raw || "").trim().replace(/\/+$/, "");
    return cleaned || DEFAULT_MODEL_BASE_URL;
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[data-s2m-src="${src}"]`);
      if (existing) {
        if (existing.dataset.loaded === "1") {
          resolve();
          return;
        }
        existing.addEventListener("load", () => resolve(), { once: true });
        existing.addEventListener("error", () => reject(new Error(`Failed to load ${src}`)), { once: true });
        return;
      }
      const s = document.createElement("script");
      s.src = src;
      s.async = true;
      s.dataset.s2mSrc = src;
      s.onload = () => {
        s.dataset.loaded = "1";
        resolve();
      };
      s.onerror = () => reject(new Error(`Failed to load ${src}`));
      document.head.appendChild(s);
    });
  }

  async function ensureOrt() {
    if (!ortPromise) {
      ortPromise = loadScript(`${ORT_CDN}ort.min.js`).then(() => {
        if (!window.ort) {
          throw new Error("onnxruntime-web failed to initialize.");
        }
        window.ort.env.wasm.wasmPaths = ORT_CDN;
        // Single threaded WASM runs safely on GitHub Pages without COOP/COEP headers
        window.ort.env.wasm.numThreads = 1;
        window.ort.env.wasm.simd = true;
        return window.ort;
      });
    }
    return ortPromise;
  }

  async function ensurePdfjs() {
    if (!pdfjsPromise) {
      pdfjsPromise = import(PDFJS_MODULE).then((mod) => {
        mod.GlobalWorkerOptions.workerSrc = PDFJS_WORKER;
        return mod;
      });
    }
    return pdfjsPromise;
  }

  async function fetchWithCache(url, onBytes, signal) {
    let cache = null;
    if (typeof caches !== "undefined") {
      try {
        cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(url);
        if (hit && hit.ok) {
          const buf = new Uint8Array(await hit.arrayBuffer());
          if (onBytes) onBytes(buf.byteLength, buf.byteLength, true);
          return buf;
        }
      } catch {
        cache = null;
      }
    }

    const resp = await fetch(url, { signal });
    if (!resp.ok) {
      throw new Error(`Model download failed (HTTP ${resp.status}) for ${url}`);
    }
    const contentLen = parseInt(resp.headers.get("content-length") || "0", 10);
    if (!resp.body || !resp.body.getReader) {
      const buf = new Uint8Array(await resp.arrayBuffer());
      if (cache) {
        try {
          await cache.put(url, new Response(buf, { headers: { "Content-Type": resp.headers.get("content-type") || "application/octet-stream" } }));
        } catch {
          // Ignore quota errors
        }
      }
      if (onBytes) onBytes(buf.byteLength, buf.byteLength, false);
      return buf;
    }

    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      if (signal && signal.aborted) {
        await reader.cancel();
        throw new DOMException("Cancelled", "AbortError");
      }
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onBytes) onBytes(received, contentLen, false);
    }
    const combined = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      combined.set(c, offset);
      offset += c.byteLength;
    }
    if (cache) {
      try {
        await cache.put(url, new Response(combined, { headers: { "Content-Type": resp.headers.get("content-type") || "application/octet-stream" } }));
      } catch {
        // Ignore quota errors
      }
    }
    return combined;
  }

  async function ensureModelLoaded(baseUrl, onProgress, signal) {
    const normalized = normalizeBaseUrl(baseUrl);
    if (loadedModelKey === normalized && loadedState) {
      return loadedState;
    }
    if (onProgress) onProgress("Loading ONNX Runtime WASM...", 4);
    const ort = await ensureOrt();

    if (onProgress) onProgress("Downloading tokenizer metadata...", 8);
    const vocabBytes = await fetchWithCache(`${normalized}/vocab.json`, null, signal);
    const vocab = JSON.parse(new TextDecoder().decode(vocabBytes));

    if (onProgress) onProgress("Downloading SMT encoder model...", 14);
    const encBytes = await fetchWithCache(
      `${normalized}/smt_encoder.onnx`,
      (got, total, cached) => {
        if (!onProgress) return;
        if (cached) {
          onProgress("Loaded encoder from browser cache", 26);
        } else if (total > 0) {
          const mb = (got / (1024 * 1024)).toFixed(1);
          const totMb = (total / (1024 * 1024)).toFixed(1);
          onProgress(`Downloading encoder (${mb} / ${totMb} MB)...`, 12 + Math.round((got / total) * 18));
        } else {
          const mb = (got / (1024 * 1024)).toFixed(1);
          onProgress(`Downloading encoder (${mb} MB)...`, 20);
        }
      },
      signal
    );

    if (onProgress) onProgress("Downloading SMT decoder model...", 32);
    const decBytes = await fetchWithCache(
      `${normalized}/smt_decoder_step.onnx`,
      (got, total, cached) => {
        if (!onProgress) return;
        if (cached) {
          onProgress("Loaded decoder from browser cache", 46);
        } else if (total > 0) {
          const mb = (got / (1024 * 1024)).toFixed(1);
          const totMb = (total / (1024 * 1024)).toFixed(1);
          onProgress(`Downloading decoder (${mb} / ${totMb} MB)...`, 32 + Math.round((got / total) * 18));
        } else {
          const mb = (got / (1024 * 1024)).toFixed(1);
          onProgress(`Downloading decoder (${mb} MB)...`, 40);
        }
      },
      signal
    );

    if (onProgress) onProgress("Initializing WASM inference sessions...", 52);
    const sessionOpts = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    };
    const encSess = await ort.InferenceSession.create(encBytes, sessionOpts);
    const decSess = await ort.InferenceSession.create(decBytes, sessionOpts);
    const hasGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
    const backend = hasGpu ? "wasm-simd (WebGPU available)" : "wasm-simd";

    loadedModelKey = normalized;
    loadedState = { ort, vocab, encSess, decSess, backend };
    return loadedState;
  }

  async function renderFileToCanvases(file, onProgress, signal) {
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".pdf")) {
      if (onProgress) onProgress("Loading PDF renderer...", 54);
      const pdfjs = await ensurePdfjs();
      const buf = await file.arrayBuffer();
      const pdf = await pdfjs.getDocument({ data: buf }).promise;
      const total = Math.min(MAX_LOCAL_PAGES, pdf.numPages);
      const canvases = [];
      for (let p = 1; p <= total; p += 1) {
        if (signal && signal.aborted) throw new DOMException("Cancelled", "AbortError");
        if (onProgress) onProgress(`Rendering PDF page ${p} of ${total}...`, 55);
        const page = await pdf.getPage(p);
        const baseVp = page.getViewport({ scale: 1.0 });
        const targetW = 1920;
        const scale = Math.min(3.2, Math.max(1.5, targetW / Math.max(1, baseVp.width)));
        const vp = page.getViewport({ scale });
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(vp.width);
        canvas.height = Math.round(vp.height);
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        await page.render({ canvasContext: ctx, viewport: vp }).promise;
        canvases.push(canvas);
      }
      return canvases;
    }

    const bitmap = await createImageBitmap(file);
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0);
    if (bitmap.close) bitmap.close();
    return [canvas];
  }

  function detectStaffBandsFromCanvas(canvas) {
    const w = canvas.width;
    const h = canvas.height;
    if (h < 220 || w < 400) {
      return [[0, h]];
    }
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h).data;

    // Sample histogram for gentle autocontrast normalization
    const hist = new Int32Array(256);
    for (let i = 0; i < imgData.length; i += 16) {
      const lum = Math.round(0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2]);
      hist[lum] += 1;
    }
    const totalSamples = Math.max(1, Math.floor(imgData.length / 16));
    const lowTarget = Math.floor(totalSamples * 0.01);
    const highTarget = Math.floor(totalSamples * 0.99);
    let acc = 0;
    let lo = 0;
    let hi = 255;
    for (let v = 0; v < 256; v += 1) {
      acc += hist[v];
      if (acc >= lowTarget) {
        lo = v;
        break;
      }
    }
    acc = 0;
    for (let v = 255; v >= 0; v -= 1) {
      acc += hist[v];
      if (totalSamples - acc <= highTarget) {
        hi = v;
        break;
      }
    }
    const span = Math.max(1, hi - lo);
    const activeYs = [];
    for (let y = 0; y < h; y += 1) {
      let dark = 0;
      const rowStart = y * w * 4;
      for (let x = 0; x < w; x += 2) {
        const idx = rowStart + x * 4;
        const lum = 0.299 * imgData[idx] + 0.587 * imgData[idx + 1] + 0.114 * imgData[idx + 2];
        const norm = ((lum - lo) * 255) / span;
        if (norm < 195) dark += 1;
      }
      const frac = dark / Math.max(1, Math.ceil(w / 2));
      if (frac >= 0.24 && frac <= 0.96) {
        activeYs.push(y);
      }
    }

    if (activeYs.length === 0) {
      return [[0, h]];
    }
    const maxGap = Math.max(12, Math.floor(h * 0.015));
    const minCoreH = 16;
    const maxCoreH = Math.max(26, Math.floor(h * 0.14));
    const cores = [];
    let start = activeYs[0];
    let prev = start;
    for (let i = 1; i < activeYs.length; i += 1) {
      const y = activeYs[i];
      if (y - prev > maxGap) {
        const ch = prev - start + 1;
        if (ch >= minCoreH && ch <= maxCoreH) {
          cores.push([start, prev + 1]);
        }
        start = y;
      }
      prev = y;
    }
    const lastH = prev - start + 1;
    if (lastH >= minCoreH && lastH <= maxCoreH) {
      cores.push([start, prev + 1]);
    }
    if (cores.length === 0) {
      return [[0, h]];
    }

    const bands = [];
    for (let i = 0; i < cores.length; i += 1) {
      const [c0, c1] = cores[i];
      const ch = Math.max(1, c1 - c0);
      const pad = Math.max(24, Math.round(ch * 1.2));
      let top = Math.max(0, c0 - pad);
      let bot = Math.min(h, c1 + pad);
      if (i > 0) {
        const prevMid = Math.floor((cores[i - 1][1] + c0) / 2);
        top = Math.max(top, prevMid);
      }
      if (i + 1 < cores.length) {
        const nextMid = Math.floor((c1 + cores[i + 1][0]) / 2);
        bot = Math.min(bot, nextMid);
      }
      if (bot - top >= 55) {
        bands.push([top, bot]);
      }
    }
    return bands.length > 0 ? bands : [[0, h]];
  }

  function stripToModelTensor(ort, pageCanvas, y0, y1, maxH, maxW) {
    const srcW = pageCanvas.width;
    const srcH = Math.max(1, y1 - y0);
    const scale = Math.min(maxH / srcH, maxW / srcW, 1.0);
    const newW = Math.max(16, Math.round(srcW * scale));
    const newH = Math.max(16, Math.round(srcH * scale));
    const padW = (16 - (newW % 16)) % 16;
    const padH = (16 - (newH % 16)) % 16;
    const outW = newW + padW;
    const outH = newH + padH;

    const c = document.createElement("canvas");
    c.width = outW;
    c.height = outH;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, outW, outH);
    ctx.drawImage(pageCanvas, 0, y0, srcW, srcH, 0, 0, newW, newH);

    const rgba = ctx.getImageData(0, 0, outW, outH).data;
    const lums = new Float32Array(outW * outH);
    const hist = new Int32Array(256);
    for (let i = 0; i < lums.length; i += 1) {
      const p = i * 4;
      const lum = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
      lums[i] = lum;
      hist[Math.max(0, Math.min(255, Math.round(lum)))] += 1;
    }
    const lowTarget = Math.floor(lums.length * 0.01);
    const highTarget = Math.floor(lums.length * 0.99);
    let acc = 0;
    let lo = 0;
    let hi = 255;
    for (let v = 0; v < 256; v += 1) {
      acc += hist[v];
      if (acc >= lowTarget) {
        lo = v;
        break;
      }
    }
    acc = 0;
    for (let v = 255; v >= 0; v -= 1) {
      acc += hist[v];
      if (lums.length - acc <= highTarget) {
        hi = v;
        break;
      }
    }
    const span = Math.max(1, hi - lo);
    const floatData = new Float32Array(lums.length);
    for (let i = 0; i < lums.length; i += 1) {
      const norm = Math.max(0, Math.min(255, ((lums[i] - lo) * 255) / span));
      floatData[i] = norm / 255.0;
    }
    return new ort.Tensor("float32", floatData, [1, 1, outH, outW]);
  }

  function detokenizeIds(ids, i2w) {
    const out = [];
    for (const id of ids) {
      const tok = i2w[String(id)] || "";
      if (!tok || tok === "<bos>" || tok === "<eos>" || tok === "<pad>") continue;
      out.push(tok);
    }
    return out.join("").replaceAll("<b>", "\n").replaceAll("<s>", " ").replaceAll("<t>", "\t");
  }

  async function recognizeStrip(modelState, pageCanvas, y0, y1, signal, onTokenStep) {
    const { ort, vocab, encSess, decSess } = modelState;
    const numLayers = vocab.num_layers;
    const numHeads = vocab.num_heads;
    const dHead = vocab.d_head;
    const bosId = vocab.bos_id;
    const eosId = vocab.eos_id;
    const maxSteps = Math.min(vocab.maxlen || 512, 384);

    const pixelTensor = stripToModelTensor(ort, pageCanvas, y0, y1, vocab.maxh, vocab.maxw);
    const encOuts = await encSess.run({ pixel_values: pixelTensor });

    const crossFeed = {};
    for (let i = 0; i < numLayers; i += 1) {
      crossFeed[`cross_k_${i}`] = encOuts[`cross_k_${i}`];
      crossFeed[`cross_v_${i}`] = encOuts[`cross_v_${i}`];
    }

    const emptyKvData = new Float32Array(0);
    let pastK = Array.from({ length: numLayers }, () => new ort.Tensor("float32", emptyKvData, [1, numHeads, 0, dHead]));
    let pastV = Array.from({ length: numLayers }, () => new ort.Tensor("float32", emptyKvData, [1, numHeads, 0, dHead]));
    let curTok = bosId;
    const predictedIds = [];

    for (let step = 0; step < maxSteps; step += 1) {
      if (signal && signal.aborted) {
        throw new DOMException("Cancelled", "AbortError");
      }
      const feed = {
        token_id: new ort.Tensor("int64", BigInt64Array.from([BigInt(curTok)]), [1, 1]),
        step_pos: new ort.Tensor("int64", BigInt64Array.from([BigInt(step)]), [1]),
        ...crossFeed
      };
      for (let i = 0; i < numLayers; i += 1) {
        feed[`past_k_${i}`] = pastK[i];
        feed[`past_v_${i}`] = pastV[i];
      }

      const outs = await decSess.run(feed);
      const logitsData = outs.logits.data;
      let bestIdx = 0;
      let bestVal = logitsData[0];
      for (let j = 1; j < logitsData.length; j += 1) {
        if (logitsData[j] > bestVal) {
          bestVal = logitsData[j];
          bestIdx = j;
        }
      }
      if (bestIdx === eosId) break;
      predictedIds.push(bestIdx);
      curTok = bestIdx;
      for (let i = 0; i < numLayers; i += 1) {
        pastK[i] = outs[`present_k_${i}`];
        pastV[i] = outs[`present_v_${i}`];
      }
      if (step % 15 === 14) {
        if (onTokenStep) onTokenStep(step + 1);
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    return detokenizeIds(predictedIds, vocab.i2w);
  }

  async function recognizeFile(file, options = {}) {
    const t0 = performance.now();
    const baseUrl = normalizeBaseUrl(options.modelBaseUrl);
    const onProgress = options.onProgress || (() => {});
    const signal = options.signal || new AbortController().signal;

    const modelState = await ensureModelLoaded(baseUrl, onProgress, signal);
    const canvases = await renderFileToCanvases(file, onProgress, signal);

    const allStrips = [];
    for (let p = 0; p < canvases.length; p += 1) {
      const bands = detectStaffBandsFromCanvas(canvases[p]);
      for (const [y0, y1] of bands) {
        allStrips.push({ page: p + 1, canvas: canvases[p], y0, y1 });
      }
    }

    const systemTexts = [];
    const total = Math.max(1, allStrips.length);
    for (let i = 0; i < allStrips.length; i += 1) {
      if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
      const st = allStrips[i];
      const basePct = 56 + Math.round((i / total) * 40);
      onProgress(`Recognizing staff ${i + 1} of ${total} locally...`, basePct);
      const ekern = await recognizeStrip(modelState, st.canvas, st.y0, st.y1, signal, (tokCount) => {
        onProgress(`Recognizing staff ${i + 1} of ${total} (${tokCount} tokens)...`, basePct);
      });
      if (ekern && ekern.trim()) {
        systemTexts.push(ekern);
      }
    }

    return {
      systemTexts,
      systemCount: systemTexts.length,
      pageCount: canvases.length,
      elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(2)),
      backend: modelState.backend
    };
  }

  async function getCacheStatus(baseUrl) {
    if (typeof caches === "undefined") {
      return { supported: false, cachedCount: 0, totalBytes: 0 };
    }
    try {
      const normalized = normalizeBaseUrl(baseUrl);
      const cache = await caches.open(CACHE_NAME);
      let count = 0;
      let bytes = 0;
      for (const fname of ["vocab.json", "smt_encoder.onnx", "smt_decoder_step.onnx"]) {
        const hit = await cache.match(`${normalized}/${fname}`);
        if (hit) {
          count += 1;
          const b = await hit.arrayBuffer();
          bytes += b.byteLength;
        }
      }
      return { supported: true, cachedCount: count, totalBytes: bytes };
    } catch {
      return { supported: false, cachedCount: 0, totalBytes: 0 };
    }
  }

  async function clearCache() {
    loadedModelKey = null;
    loadedState = null;
    if (typeof caches !== "undefined") {
      await caches.delete(CACHE_NAME);
    }
  }

  window.Sheet2MidiLocalOmr = {
    DEFAULT_MODEL_BASE_URL,
    recognizeFile,
    getCacheStatus,
    clearCache
  };
})();
