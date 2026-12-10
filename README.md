# Qwen4 on two Tesla P100s

Mainline **llama.cpp / llama-server** is the baseline for this GGUF deployment:
text-only OpenAI-compatible API, CUDA offload and continuous batching. This
repository builds **linux/amd64 only** for P100 `sm_60` and the original E5-2670
(AVX, without AVX2/FMA/F16C/BMI2). No model weights are included.

The default source pin is `9aeaa889c6f6b1bb8073a4788c76b139de9229eb`,
containing the `qwen4exp` model implementation and mmap/lazy engram support.
Docker defaults are `CUDA_VERSION=12.4.1`, `UBUNTU_VERSION=22.04`. Ubuntu 22.04
inside the container is compatible with an Ubuntu 26.04 host. CUDA 13 cannot
compile for Pascal; do not replace the base with CUDA 13.

**Performance status:** defaults are a starting point, not measured optimal
settings. No R720 throughput or 128K/256K multi-request capacity is claimed.
More concurrent requests can improve aggregate throughput while slowing each
request. P100 has no tensor cores or native BF16/FP8 acceleration, so modern
vLLM/SGLang GPU recipes are not drop-in alternatives for these cards.

## Host and model preparation

Install Docker Engine, the Compose plugin and NVIDIA Container Toolkit using
their official Ubuntu instructions. Use a P100-compatible NVIDIA proprietary
driver supporting CUDA 12.4.1 (the corresponding Linux driver is 550.54.15 or
newer; confirm that the selected driver branch still supports Pascal).
Configure the NVIDIA container runtime. Do not install the open GPU kernel
module variant for P100. The host does not need a CUDA compiler.

Check the actual CPU flags and PCIe/NUMA topology:

```sh
lscpu
nvidia-smi
nvidia-smi topo -m
docker run --rm --gpus all nvidia/cuda:12.4.1-runtime-ubuntu22.04 nvidia-smi
```

Both GPUs must appear. Keep your existing 150 W limits on the host; the
container does not change them. Check GPU cooling, clocks and throttling under
load. Avoid CPU offload of routed experts unless memory requires it: these old
CPUs and the PCIe/NUMA links can become the bottleneck.

Download **both** GGUF shards to the SSD using the Hugging Face CLI, or use
your existing files. For reproducible runs, record the model revision:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include 'UD-Q4_K_M/*' --local-dir /srv/models/qwen4
```

`UD-Q4_K_M` is about 35.2 GB on disk; `UD-Q4_K_XL` about 36.2 GB. The roughly
11.52 GB engram is placed on CPU and read through mmap/lazy loading, not put on
the GPUs. Remaining weights, cache, hybrid recurrent state and compute buffers
still need room on **each** GPU; 32 GiB is not a single shared allocation.
128 GB host RAM can cache SSD pages, but cold reads and NUMA placement matter.

Ensure UID 10001 can traverse the model directories and read the files.
The container is non-root and mounts the model directory read-only.

## Run

Create a local `.env` (ignored by Git):

```dotenv
MODEL_DIR=/srv/models/qwen4
IMAGE=ghcr.io/candrist/docker-llama-p100:latest
PARALLEL=4
CTX_SIZE=32768
```

Then:

```sh
docker compose pull
docker compose up -d
docker compose logs -f
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Explain NUMA briefly."}],"max_tokens":256}'
```

Loading a model may take longer than the health check start period; inspect
logs rather than interpreting an unhealthy status as proof of a crash.
The API binds only to host localhost by default. Do not expose it publicly
without a separately managed authenticated TLS proxy and request limits.
There is no automatic model download, restart loop or host power adjustment.

To use XL, download `UD-Q4_K_XL/*` and set:

```dotenv
MODEL_PATH=/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

Configuration knobs: `PARALLEL`, `CTX_SIZE`, `BATCH_SIZE` (default 1024),
`UBATCH_SIZE` (256), `THREADS` (16), `GPU_LAYERS` (99), `SPLIT_MODE` (layer),
`TENSOR_SPLIT` (1,1), `FLASH_ATTN` (auto), `CACHE_TYPE_K/V` (f16),
`LAZY_MODE` (on), and `SPEC_DRAFT_N_MAX` (unset = MTP off; a positive integer
adds `--spec-type draft-mtp --spec-draft-n-max N`, using the MTP head embedded
in the first GGUF shard, about 2 GB extra VRAM). Unsupported values fail
through the server; check its logs.
Set environment values in `.env`, then recreate the service.

Additional flags can be supplied using a Compose override `command`, e.g.
`command: ["--reasoning", "off", "--temp", "0.7", "--top-p", "0.8",
"--presence-penalty", "1.5"]`. Server help/version/list-devices bypass model
checks:

```sh
docker compose run --rm --no-deps llama --help
docker compose run --rm --no-deps llama --list-devices
docker compose run --rm --no-deps llama /opt/llama/llama-bench --help
```

## Context and batching

Four slots are four simultaneous requests, **not** a token batch size of four.
`CTX_SIZE` is total configured cache capacity, not automatically the capacity
of every request. With the default explicit four slots and split KV allocation,
32768 total tokens gives approximately 8192 per slot; verify `n_ctx_slot`,
`n_ctx_seq` and `kv_unified` in startup logs. Inputs, chat-template tokens,
thinking and output all count. Context shifting is disabled to avoid silently
discarding context.

Increase per-slot capacity progressively: 8K, 16K, 32K, 64K, then 128K.
For equal split allocations, multiply by the slot count. A requested
256K + three 128K requests has a 655360-token aggregate budget; with five 128K
requests it is 917504. Equal-size slots allowing 256K each require more capacity
than those mixed sums. `--kv-unified` and `--kv-unified-per-slot` permit a shared
pool in supported configurations, but do not reserve arbitrary unequal budgets
or guarantee Qwen4 hybrid-state compatibility. Test them explicitly before use.
Allow output headroom within the slot limit; do not submit a 128K prompt into
a 128K slot and expect extra generation space.

Start with four slots; try six only after the four-slot run is stable. If memory
or latency is unacceptable, **reduce context or concurrency first**. Unsupported
quantized KV or flash attention paths must not be assumed available on P100.

## Benchmark on the R720

The Python harness has no third-party dependencies. It launches synchronized
streaming requests and reports client-observed TTFT, latency, per-request decode
rate, aggregate output throughput, actual token counts, finish reasons,
answer text and the server's native timing object when supplied. Native timings
include prompt/prefill measurements; client TTFT also includes scheduling,
network and prefill and must not be labeled pure prefill speed.
Truncated streams, server errors and missing usage fail visibly.

```sh
python3 scripts/benchmark.py --concurrency 1 --rounds 3 \
  --label 'Q4_K_M mainline layer 1,1 ctx32768 warm' \
  --output benchmark-results/single.json
python3 scripts/benchmark.py --concurrency 4 --rounds 3 \
  --label 'Q4_K_M mainline layer 1,1 ctx32768 warm' \
  --output benchmark-results/four.json
```

For six, configure `PARALLEL=6`, recreate, then use `--concurrency 6`.
Use the same prompts and output limits across configurations. A single
`--prompt-file` is reused; multiple files must match the concurrency exactly.
For long mixed-context tests, supply one long and the remaining shorter files,
check the **reported prompt token counts**, and reserve output space.
Do not assume character count is token count. Include a retrieval/correctness
question in the long prompts; `--expect-text MARKER` makes a missing marker fail.
Repeat across different slots and reused sessions to catch state corruption.

Record alongside each JSON:

```sh
docker compose config > benchmark-results/compose.txt
docker compose logs --no-color > benchmark-results/server.log
curl --fail http://127.0.0.1:8080/props > benchmark-results/props.json
curl --fail http://127.0.0.1:8080/metrics > benchmark-results/metrics.txt
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm \
  --format=csv -l 1
```

Run GPU sampling in a separate terminal; save it per configuration. Also observe
host RAM (`free -h`) and SSD/CPU activity (`iostat -xz 1`, `vmstat 1` if available).
Record image digest, source-ref (`/opt/llama/source-ref`), driver, quant/model
revision and hardware topology. Do not clear system page caches on a shared host.
Label startup/warm trials honestly: a server restart alone does not clear host
page cache or guarantee a cold SSD trial.

Compare one variable at a time: M vs XL; 1/4/6 requests; batch 512/1024/2048
and microbatch 128/256/512; layer vs supported row/tensor splitting; thread counts
8/16 and NUMA placement; f16 vs supported quantized KV; and optional
`--spec-type draft-mtp --spec-draft-n-max 2` vs no speculation. Tensor splitting
is experimental. MTP can hurt concurrent throughput or use extra memory;
do not enable it by default. Prefill caching, early EOS and thinking must be
reported, not counted as improved raw compute throughput.

[junkgpulab/llama.cpp-p100](https://github.com/junkgpulab/llama.cpp-p100) contains
a Qwen4 implementation at `c89a8dcecaf60ef34ee099f25fa4e34c3f9bff72`.
[shinbunbun's patch set](https://github.com/shinbunbun/llama-cpp-p100-patches)
also documents Qwen4 work. These are **unmeasured external comparison candidates**,
not dependencies of this image. Build their pinned revisions separately with
compatible CUDA/CPU flags and the same model/workload; verify server flags and
correctness before comparing. Their published figures for other hardware,
models or slot counts are not an R720 performance estimate.

## Build and publish

```sh
docker build --platform linux/amd64 -t docker-llama-p100:local .
IMAGE=docker-llama-p100:local docker compose up -d
```

The workflow is **`.github/workflows/build.yml`**, not `.github/actions/build`.
It builds on relevant main pushes, `v*` tags and manual dispatch, with no PR or
scheduled trigger. It validates helpers/Compose, builds and smoke-tests without
a GPU (binary/layout checks plus entrypoint flag checks without launching
`llama-server`), then publishes the same source/settings through Buildx cache to
`ghcr.io/candrist/docker-llama-p100` with `latest`, UTC `YYYYMMDD.N`, and release
tags. Only `linux/amd64` is built; provenance and SBOM entries are metadata,
not other runnable architectures. Third-party actions are pinned. Publication is
serialized; registry errors other than a missing manifest stop the job.
GitHub concurrency can replace an older pending run; use manual dispatch to
re-run a skipped publication.

Manual `source_ref` accepts a full lowercase 40-character llama.cpp commit SHA.
Source stays pinned unless explicitly overridden; rebuilds refresh mutable
CUDA base tags and apt packages. This is source reproducibility, not bit-for-bit
reproducibility. Keep image digests for rollback:
`IMAGE=ghcr.io/candrist/docker-llama-p100@sha256:...`.
After the first successful push, set the GHCR package to **public** in its
settings if needed. No PAT is required; Actions uses `GITHUB_TOKEN`.
This checkout alone does not publish an image or run tests on your R720.

Local helper checks:

```sh
sh -n entrypoint.sh
python3 -m unittest discover -s tests -v
docker compose config --quiet
```

## Persistent cross-assistant context

For long-term project memory across Copilot, Claude and ChatGPT, see
`project-session-data/`:

- `project-session-data/universal-context/` for curated handoff context
- `project-session-data/imported-session-1ac623a1/` for raw historical session data

If startup fails, check shard readability, both GPU devices, host driver support,
per-card allocation/OOM, CPU illegal-instruction errors and exact server flags.
Reduce context before offloading more experts to the CPU; retain failed-run
logs and return to the last known-good image digest.
