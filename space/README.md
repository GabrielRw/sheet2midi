---
title: sheet2midi OMR API
emoji: 🎼
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# sheet2midi OMR API

Free Docker CPU Space powering PDF and sheet photo optical music recognition for [sheet2midi Studio](https://gabrielrw.github.io/sheet2midi/).

## Endpoints

* `GET /health` returns service version, detected OMR backends, and upload limits.
* `POST /api/omr` accepts multipart form upload (`file`: `.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`; optional `solo`, `preprocess`, `max_pages`) and returns validated `ScoreIR` JSON plus per measure diagnostics.

## Guardrails

* Max upload size: `10 MB`
* Max PDF pages per request: `5`
* Concurrency cap: `2` simultaneous jobs
* Temporary uploaded files are deleted immediately after each request finishes.
