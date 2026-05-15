# csm-tts test + build orchestration.
# Defaults to CPU because the dev box may not have CUDA. Override with FEATURES.

CARGO        := cargo
FEATURES     := cpu                 # one of: cpu, cuda, metal
CARGO_FLAGS  := --no-default-features --features $(FEATURES)
BIND         := 127.0.0.1:8090
MODEL_DIR    := models/sesame_csm_merged
WAV_OUT      := /tmp/csm-out.wav
SERVER_LOG   := /tmp/csm-server.log
PY           := .venv/bin/python

# Use the dev binary by default; release path is harder to type and slow to rebuild.
BIN_DEV      := target/debug/csm-tts
BIN_RELEASE  := target/release/csm-tts

.DEFAULT_GOAL := help

.PHONY: help
help:  ## list available targets
	@awk 'BEGIN {FS = ":.*##"; printf "Usage: make <target>\n\nTargets:\n"} \
	      /^[a-zA-Z_-]+:.*##/ { printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2 }' \
	      $(MAKEFILE_LIST)

# ───────────────────────── build ───────────────────────────────────────────

.PHONY: build
build:  ## dev build (FEATURES=cpu by default; override e.g. FEATURES=cuda)
	$(CARGO) build $(CARGO_FLAGS)

.PHONY: release
release:  ## release build with fat LTO; binary at target/release/csm-tts
	$(CARGO) build --release $(CARGO_FLAGS)

.PHONY: cuda
cuda:  ## release build with CUDA feature (requires CUDA toolkit)
	$(CARGO) build --release --features cuda

.PHONY: check
check:  ## fast type-check; no codegen
	$(CARGO) check $(CARGO_FLAGS)

.PHONY: clean
clean:  ## cargo clean
	$(CARGO) clean

# ───────────────────────── test ────────────────────────────────────────────

.PHONY: test
test:  ## unit tests (silence trim, sampling primitives)
	$(CARGO) test $(CARGO_FLAGS)

.PHONY: smoke
smoke: build  ## load checkpoint + exercise backbone, depth, mimi forward
	RUST_LOG=info $(BIN_DEV) --cpu --smoke

.PHONY: parity
parity:  ## Python oracle: dump bit-exact reference values from HF transformers
	@test -x $(PY) || (echo "need .venv at $(PY) — see scripts/parity_dump.py header"; exit 1)
	$(PY) scripts/parity_dump.py

.PHONY: audio
audio: build  ## end-to-end: start server, POST /v1/tts, save WAV to /tmp/csm-out.wav
	@echo "→ starting server on $(BIND) (log: $(SERVER_LOG))"
	@RUST_LOG=info $(BIN_DEV) --cpu --bind $(BIND) > $(SERVER_LOG) 2>&1 & \
	 SERVER_PID=$$!; \
	 trap "kill $$SERVER_PID 2>/dev/null" EXIT INT TERM; \
	 for i in 1 2 3 4 5 6 7 8 9 10; do \
	   curl -fs --max-time 1 http://$(BIND)/healthz >/dev/null 2>&1 && break; \
	   sleep 1; \
	 done; \
	 echo "→ POST /v1/tts (this is slow on CPU dev — ~30s for 1s of audio)"; \
	 curl -s --max-time 600 -X POST http://$(BIND)/v1/tts \
	     -H 'Content-Type: application/json' \
	     -d '{"text":"hello world. This is a test","speaker":0}' \
	     -o $(WAV_OUT) -w 'http=%{http_code} size=%{size_download} time=%{time_total}s\n'; \
	 echo "→ saved $(WAV_OUT)"; \
	 file $(WAV_OUT)

.PHONY: validate
validate: test smoke parity  ## run every test layer except end-to-end audio

# ───────────────────────── serve ───────────────────────────────────────────

.PHONY: serve
serve: build  ## run the server in the foreground (override BIND to change addr)
	RUST_LOG=info $(BIN_DEV) --cpu --bind $(BIND)

.PHONY: serve-release
serve-release: release  ## run the release binary in the foreground
	RUST_LOG=info $(BIN_RELEASE) --bind $(BIND)
