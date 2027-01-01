/* 100% client side full homr OMR engine (Pyodide + onnxruntime-web + pdf.js).
 * Powered by homr (AGPL-3.0, https://github.com/liebharc/homr).
 * Downloads homr's fp16w ONNX models and Python sources once with live MB progress,
 * caches them permanently in the browser Cache API, and processes files locally with zero uploads.
 */
"use strict";

(function () {
  const ORT_VERSION = "1.20.1";
  const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const PDFJS_VERSION = "4.8.69";
  const PDFJS_MODULE = `https://cdn.jsdelivr.net/npm/pdfjs-dist@${PDFJS_VERSION}/build/pdf.min.mjs`;
  const PDFJS_WORKER = `https://cdn.jsdelivr.net/npm/pdfjs-dist@${PDFJS_VERSION}/build/pdf.worker.min.mjs`;
  const CACHE_NAME = "sheet2midi-homr-onnx-v1";
  const DEFAULT_MODEL_BASE_URL = "./models/homr";
  const MAX_LOCAL_PAGES = 5;

  let ortPromise = null;
  let pdfjsPromise = null;
  let pyPkgsReady = false;
  let homrUnpacked = false;
  let loadedBaseUrl = null;
  let sessions = null; // { ort, segnet, staffPieces, staffRelations, numbers, encoder, decoder }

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

  async function fetchCachedWithProgress(url, onBytes, signal) {
    let cache = null;
    if (typeof caches !== "undefined") {
      try {
        cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(url);
        if (hit && hit.ok) {
          const buf = new Uint8Array(await hit.arrayBuffer());
          if (onBytes) onBytes(buf.byteLength, true);
          return buf;
        }
      } catch {
        cache = null;
      }
    }

    const resp = await fetch(url, { signal });
    if (!resp.ok) {
      throw new Error(`Failed to download ${url} (HTTP ${resp.status})`);
    }
    if (!resp.body || !resp.body.getReader) {
      const buf = new Uint8Array(await resp.arrayBuffer());
      if (cache) {
        try {
          await cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } }));
        } catch {
          // Ignore quota errors
        }
      }
      if (onBytes) onBytes(buf.byteLength, false);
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
      if (onBytes) onBytes(received, false);
    }

    const out = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.byteLength;
    }
    if (cache) {
      try {
        await cache.put(url, new Response(out, { headers: { "Content-Type": "application/octet-stream" } }));
      } catch {
        // Ignore quota errors
      }
    }
    return out;
  }

  async function ensureRuntimeAndModels(pyodide, baseUrl, onProgress, signal) {
    const normalized = normalizeBaseUrl(baseUrl);
    if (!pyPkgsReady) {
      onProgress("Loading image runtime...", 3);
      await pyodide.loadPackage(["numpy", "opencv-python", "pillow", "typing-extensions"]);
      pyPkgsReady = true;
    }

    if (loadedBaseUrl === normalized && sessions && homrUnpacked) {
      return sessions;
    }

    onProgress("Loading ONNX engine...", 5);
    const ort = await ensureOrt();

    const manifestResp = await fetch(`${normalized}/manifest.json`, { signal });
    if (!manifestResp.ok) {
      throw new Error(`Model manifest unavailable (HTTP ${manifestResp.status}).`);
    }
    const manifest = await manifestResp.json();
    const totalBytes = Number(manifest.total_bytes) || 1;
    const filesMap = {};
    let completedBytes = 0;

    for (const item of manifest.files) {
      if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
      const url = `${normalized}/${item.name}`;
      const data = await fetchCachedWithProgress(
        url,
        (gotBytes, fromCache) => {
          const aggregate = Math.min(totalBytes, completedBytes + gotBytes);
          const gotMb = (aggregate / (1024 * 1024)).toFixed(1);
          const totMb = (totalBytes / (1024 * 1024)).toFixed(1);
          const pct = 6 + Math.round((aggregate / totalBytes) * 40);
          const label = fromCache
            ? `Loading cached models (${gotMb} / ${totMb} MB)...`
            : `Downloading sheet models (${gotMb} / ${totMb} MB)...`;
          onProgress(label, pct);
        },
        signal
      );
      completedBytes += data.byteLength;
      filesMap[item.name] = data;
    }

    if (!homrUnpacked) {
      onProgress("Preparing sheet parser...", 48);
      pyodide.FS.writeFile("/tmp/homr_py.zip", filesMap["homr_py.zip"]);
      await pyodide.runPythonAsync(`
import sys, zipfile
from pathlib import Path
from sheet2midi.homr_browser import install_pyodide_shims, recognize_pages_homr_browser

homr_dir = Path("/tmp/homr_pkg")
if not homr_dir.exists():
    homr_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/tmp/homr_py.zip", "r") as zf:
        zf.extractall(homr_dir)
if str(homr_dir) not in sys.path:
    sys.path.insert(0, str(homr_dir))
install_pyodide_shims()
`);
      homrUnpacked = true;
    }

    onProgress("Initializing scanner...", 50);
    const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    const segnet = await ort.InferenceSession.create(filesMap["segnet.onnx"], opts);
    const staffPieces = await ort.InferenceSession.create(filesMap["staff_pieces.onnx"], opts);
    const staffRelations = await ort.InferenceSession.create(filesMap["staff_relations.onnx"], opts);
    const numbers = await ort.InferenceSession.create(filesMap["numbers.onnx"], opts);
    const encoder = await ort.InferenceSession.create(filesMap["encoder.onnx"], opts);
    const decoder = await ort.InferenceSession.create(filesMap["decoder.onnx"], opts);

    loadedBaseUrl = normalized;
    sessions = { ort, segnet, staffPieces, staffRelations, numbers, encoder, decoder };
    return sessions;
  }

  function makeJsBridge(s, signal) {
    const { ort, segnet, staffPieces, staffRelations, numbers, encoder, decoder } = s;

    const toF32 = (raw) => {
      if (raw instanceof Float32Array) return raw;
      if (raw && typeof raw.toJs === "function") {
        const js = raw.toJs({ create_proxies: false });
        return js instanceof Float32Array ? js : Float32Array.from(js);
      }
      return Float32Array.from(raw);
    };

    const toU8 = (raw) => {
      if (raw instanceof Uint8Array) return raw;
      if (raw && typeof raw.toBytes === "function") {
        return raw.toBytes();
      }
      if (raw && typeof raw.toJs === "function") {
        const js = raw.toJs({ create_proxies: false });
        return js instanceof Uint8Array ? js : Uint8Array.from(js);
      }
      return Uint8Array.from(raw);
    };

    const safeDispose = (t) => {
      if (t && typeof t.dispose === "function") {
        try {
          t.dispose();
        } catch {
          // Ignore already disposed tensors
        }
      }
    };

    return {
      async runSegnetBatch(rawFlat, n) {
        if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
        const arr = toF32(rawFlat);
        const inp = new ort.Tensor("float32", arr, [n, 3, 320, 320]);
        let outs = null;
        try {
          outs = await segnet.run({ input: inp });
          const outTensor = outs.output;
          const data = outTensor.data;
          const plane = 320 * 320;
          const classes = 6;
          const res = new Uint8Array(n * plane);
          for (let b = 0; b < n; b += 1) {
            const bOff = b * classes * plane;
            const rOff = b * plane;
            for (let p = 0; p < plane; p += 1) {
              let bestC = 0;
              let bestV = data[bOff + p];
              for (let c = 1; c < classes; c += 1) {
                const v = data[bOff + c * plane + p];
                if (v > bestV) {
                  bestV = v;
                  bestC = c;
                }
              }
              res[rOff + p] = bestC;
            }
          }
          await new Promise((r) => setTimeout(r, 0));
          return res;
        } finally {
          safeDispose(inp);
          if (outs) Object.values(outs).forEach(safeDispose);
        }
      },

      async runStaffPieces(rawCrops, rawFeats, n) {
        if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
        const cArr = toF32(rawCrops);
        const fArr = toF32(rawFeats);
        const cT = new ort.Tensor("float32", cArr, [n, 5, 40, 192]);
        const fT = new ort.Tensor("float32", fArr, [n, 5]);
        let outs = null;
        try {
          outs = await staffPieces.run({ crop: cT, features: fT });
          return Float32Array.from(outs.logits.data);
        } finally {
          safeDispose(cT);
          safeDispose(fT);
          if (outs) Object.values(outs).forEach(safeDispose);
        }
      },

      async runStaffRelations(rawCrops, n) {
        if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
        const cArr = toF32(rawCrops);
        const cT = new ort.Tensor("float32", cArr, [n, 5, 96, 96]);
        let outs = null;
        try {
          outs = await staffRelations.run({ crop: cT });
          return Float32Array.from(outs.logits.data);
        } finally {
          safeDispose(cT);
          if (outs) Object.values(outs).forEach(safeDispose);
        }
      },

      async runNumbers(rawCrops, n) {
        if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
        const cArr = toF32(rawCrops);
        const cT = new ort.Tensor("float32", cArr, [n, 1, 80, 48]);
        let outs = null;
        try {
          outs = await numbers.run({ crops: cT });
          const numData = outs.numerator.data;
          const denData = outs.denominator.data;
          const cntData = outs.count.data;

          const numOut = [];
          const denOut = [];
          const cntOut = [];
          for (let b = 0; b < n; b += 1) {
            const slots = [];
            for (let sIdx = 0; sIdx < 2; sIdx += 1) {
              const start = (b * 2 + sIdx) * 11;
              slots.push(Array.from(numData.subarray(start, start + 11)));
            }
            numOut.push(slots);
            denOut.push(Array.from(denData.subarray(b * 7, b * 7 + 7)));
            const cSlots = [];
            for (let sIdx = 0; sIdx < 3; sIdx += 1) {
              const start = (b * 3 + sIdx) * 11;
              cSlots.push(Array.from(cntData.subarray(start, start + 11)));
            }
            cntOut.push(cSlots);
          }
          return JSON.stringify({ numerator: numOut, denominator: denOut, count: cntOut });
        } finally {
          safeDispose(cT);
          if (outs) Object.values(outs).forEach(safeDispose);
        }
      },

      async runTromrStaff(rawU8, h, w) {
        if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
        const u8 = toU8(rawU8);
        const norm = new Float32Array(h * w);
        for (let i = 0; i < norm.length; i += 1) {
          norm[i] = (u8[i] / 255.0 - 0.7931) / 0.1738;
        }
        const encIn = new ort.Tensor("float32", norm, [1, 1, h, w]);
        let encOuts = null;
        let ctxTensor = null;
        let ctxRedTensor = null;
        let caches = [];
        const rows = [];

        try {
          encOuts = await encoder.run({ input: encIn });
          ctxTensor = encOuts.output;
          const ctxDim = ctxTensor.dims[2];
          ctxRedTensor = new ort.Tensor(
            "float32",
            Float32Array.from(ctxTensor.data.subarray(0, ctxDim)),
            [1, 1, ctxDim]
          );

          const emptyKv = new Float32Array(0);
          caches = Array.from({ length: 32 }, () => new ort.Tensor("float32", emptyKv, [1, 8, 0, 64]));
          let r = 1;
          let p = 0;
          let l = 0;
          let a = 0;
          let sl = 0;

          const argmaxLast = (t) => {
            const len = t.dims[t.dims.length - 1];
            const d = t.data;
            const offset = d.length - len;
            let bestI = 0;
            let bestV = d[offset];
            for (let i = 1; i < len; i += 1) {
              const v = d[offset + i];
              if (v > bestV) {
                bestV = v;
                bestI = i;
              }
            }
            return bestI;
          };

          for (let step = 0; step < 608; step += 1) {
            if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
            const rT = new ort.Tensor("int64", BigInt64Array.from([BigInt(r)]), [1, 1]);
            const pT = new ort.Tensor("int64", BigInt64Array.from([BigInt(p)]), [1, 1]);
            const lT = new ort.Tensor("int64", BigInt64Array.from([BigInt(l)]), [1, 1]);
            const aT = new ort.Tensor("int64", BigInt64Array.from([BigInt(a)]), [1, 1]);
            const sT = new ort.Tensor("int64", BigInt64Array.from([BigInt(sl)]), [1, 1]);
            const cLenT = new ort.Tensor("int64", BigInt64Array.from([BigInt(step)]), [1]);

            const feed = {
              rhythms: rT,
              pitchs: pT,
              lifts: lT,
              articulations: aT,
              slurs: sT,
              context: step === 0 ? ctxTensor : ctxRedTensor,
              cache_len: cLenT
            };
            for (let i = 0; i < 32; i += 1) {
              feed[`cache_in${i}`] = caches[i];
            }

            const decOuts = await decoder.run(feed);
            safeDispose(rT);
            safeDispose(pT);
            safeDispose(lT);
            safeDispose(aT);
            safeDispose(sT);
            safeDispose(cLenT);

            r = argmaxLast(decOuts.out_rhythms);
            p = argmaxLast(decOuts.out_pitchs);
            l = argmaxLast(decOuts.out_lifts);
            const pos = argmaxLast(decOuts.out_positions);
            a = argmaxLast(decOuts.out_articulations);
            sl = argmaxLast(decOuts.out_slurs);
            const att = decOuts.attention.data;
            const ax = att.length > 0 ? Number(att[0]) : NaN;
            const ay = att.length > 1 ? Number(att[1]) : NaN;

            safeDispose(decOuts.out_rhythms);
            safeDispose(decOuts.out_pitchs);
            safeDispose(decOuts.out_lifts);
            safeDispose(decOuts.out_positions);
            safeDispose(decOuts.out_articulations);
            safeDispose(decOuts.out_slurs);
            safeDispose(decOuts.attention);

            const oldCaches = caches;
            caches = [];
            for (let i = 0; i < 32; i += 1) {
              caches.push(decOuts[`cache_out${i}`]);
            }
            oldCaches.forEach(safeDispose);

            if (r === 2) break;
            rows.push([r, p, l, a, sl, pos, ax, ay]);
            if (step % 16 === 15) {
              await new Promise((res) => setTimeout(res, 0));
            }
          }
          return JSON.stringify(rows);
        } finally {
          safeDispose(encIn);
          safeDispose(ctxTensor);
          safeDispose(ctxRedTensor);
          caches.forEach(safeDispose);
        }
      }
    };
  }

  async function fileToPageBytesList(file, onProgress, signal) {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".pdf")) {
      return [new Uint8Array(await file.arrayBuffer())];
    }
    onProgress("Reading PDF pages...", 51);
    const pdfjs = await ensurePdfjs();
    const buf = await file.arrayBuffer();
    const pdf = await pdfjs.getDocument({ data: buf }).promise;
    const total = Math.min(MAX_LOCAL_PAGES, pdf.numPages);
    const pages = [];
    for (let p = 1; p <= total; p += 1) {
      if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
      onProgress(`Rendering PDF page ${p} of ${total}...`, 51);
      const page = await pdf.getPage(p);
      const baseVp = page.getViewport({ scale: 1.0 });
      const scale = Math.min(3.2, Math.max(1.8, 1920 / Math.max(1, baseVp.width)));
      const vp = page.getViewport({ scale });
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(vp.width);
      canvas.height = Math.round(vp.height);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      await page.render({ canvasContext: ctx, viewport: vp }).promise;
      const blob = await new Promise((res) => canvas.toBlob(res, "image/png"));
      pages.push(new Uint8Array(await blob.arrayBuffer()));
    }
    return pages;
  }

  async function recognizeFile(pyodide, file, options = {}) {
    const baseUrl = normalizeBaseUrl(options.modelBaseUrl);
    const soloMode = Boolean(options.soloMode);
    const preprocess = options.preprocess !== false;
    const onProgress = options.onProgress || (() => {});
    const signal = options.signal || new AbortController().signal;

    const loaded = await ensureRuntimeAndModels(pyodide, baseUrl, onProgress, signal);
    const pageBytesList = await fileToPageBytesList(file, onProgress, signal);
    const jsBridge = makeJsBridge(loaded, signal);

    pyodide.globals.set("_homr_pages", pageBytesList);
    pyodide.globals.set("_homr_bridge", jsBridge);
    pyodide.globals.set("_homr_solo", soloMode);
    pyodide.globals.set("_homr_prep", preprocess);
    pyodide.globals.set("_homr_prog", (msg, pct) => {
      onProgress(String(msg), Number(pct));
    });

    try {
      const xmlJson = await pyodide.runPythonAsync(`
import json
_xml_pages = await recognize_pages_homr_browser(
    list(_homr_pages),
    _homr_bridge,
    solo_mode=bool(_homr_solo),
    preprocess=bool(_homr_prep),
    progress_cb=_homr_prog,
)
json.dumps(_xml_pages)
`);
      return JSON.parse(xmlJson);
    } finally {
      try {
        pyodide.globals.delete("_homr_pages");
        pyodide.globals.delete("_homr_bridge");
        pyodide.globals.delete("_homr_prog");
      } catch {
        // Ignore cleanup errors
      }
    }
  }

  async function clearCache() {
    loadedBaseUrl = null;
    sessions = null;
    if (typeof caches !== "undefined") {
      await caches.delete(CACHE_NAME);
    }
  }

  window.Sheet2MidiHomrLocal = {
    DEFAULT_MODEL_BASE_URL,
    recognizeFile,
    clearCache
  };
})();
