# GPU Cloud Setup for OCR Dominator

OCR Dominator uses GPU cloud instances (Vast.ai, RunPod) to run the OCR
models. You configure the endpoints in `config.yaml` — this guide covers
setting up the GPU side.

## Architecture

```
┌─────────────────────────────────────────────────┐
│  OCR Dominator (your machine)                    │
│  - PDF ingestion, diff detection, arbitration    │
│  - Config points to remote GPU endpoints         │
└──────────┬──────────────────────┬───────────────┘
           │                      │
           ▼                      ▼
┌──────────────────┐   ┌──────────────────┐
│  GPU Pod 1        │   │  GPU Pod 2        │
│  Ollama + Qwen    │   │  vLLM + GLM-OCR   │
│  Port 11434       │   │  Port 8000         │
│  (OCR pass 1)     │   │  (OCR pass 2)      │
└──────────────────┘   └──────────────────┘
```

## Option A: Vast.ai (cheaper, community cloud)

### Qwen via Ollama

1. **Launch instance** via Vast.ai web UI or CLI:
   - Image: `nvidia/cuda:12.4.0-runtime-ubuntu22.04`
   - GPU: RTX 3090 or better (24 GB+ VRAM)
   - Disk: 60 GB

2. **SSH in** and run:
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama serve &
   ollama pull qwen2.5-vl:72b
   ```

3. **Expose port 11434** via Vast.ai's port mapping or an SSH tunnel:
   ```bash
   ssh -L 11434:localhost:11434 -p <port> root@<ip>
   ```

4. **Configure OCR Dominator:**
   ```yaml
   qwen:
     endpoint: "http://localhost:11434/api/generate"
     model: "qwen2.5-vl:72b"
   ```

### GLM-OCR via vLLM

1. **Launch instance:**
   - Image: `nvidia/cuda:12.4.0-runtime-ubuntu22.04`
   - GPU: RTX 3090 or better (24 GB+)
   - Disk: 80 GB

2. **SSH in** and run:
   ```bash
   pip install vllm
   export HF_HUB_ENABLE_HF_TRANSFER=1
   python -m vllm.entrypoints.openai.api_server \
     --model zai-org/GLM-OCR \
     --max-model-len 8192 \
     --gpu-memory-utilization 0.90 \
     --port 8000
   ```

3. **Expose port 8000:**
   ```bash
   ssh -L 8000:localhost:8000 -p <port> root@<ip>
   ```

4. **Configure OCR Dominator:**
   ```yaml
   glm:
     endpoint: "http://localhost:8000/v1/chat/completions"
     model: "zai-org/GLM-OCR"
   ```

### Programmatic provisioning

```python
from ocr_dominator.gpu_deploy import vast_launch_ollama, vast_launch_vllm

api_key = os.environ["VAST_AI_API_KEY"]

# Launch Qwen instance
instance = vast_launch_ollama(api_key, model_name="qwen2.5-vl:72b")
print(f"Instance ID: {instance['new_contract']}")

# Launch GLM instance
instance = vast_launch_vllm(api_key, model_name="zai-org/GLM-OCR")
print(f"Instance ID: {instance['new_contract']}")
```

## Option B: RunPod (secure cloud, more reliable)

RunPod pods get a public proxy URL automatically — no SSH tunnel needed.

### Qwen via Ollama

1. **Create pod** via RunPod web UI or API:
   - Template: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1`
   - GPU: RTX 3090 (24 GB)
   - Expose port: 11434 (HTTP)

2. **In the Web Terminal:**
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   export OLLAMA_HOST=0.0.0.0:11434
   ollama serve &
   ollama pull qwen2.5-vl:72b
   ```

3. **Use the proxy URL** from the RunPod dashboard:
   ```yaml
   qwen:
     endpoint: "https://<pod-id>-11434.proxy.runpod.net/api/generate"
     model: "qwen2.5-vl:72b"
   ```

### GLM-OCR via vLLM

1. **Create pod:**
   - Template: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1`
   - GPU: RTX 3090
   - Expose port: 8000 (HTTP)

2. **Web Terminal:**
   ```bash
   pip install vllm
   export HF_HUB_ENABLE_HF_TRANSFER=1
   python -m vllm.entrypoints.openai.api_server \
     --model zai-org/GLM-OCR \
     --host 0.0.0.0 \
     --port 8000 \
     --max-model-len 8192
   ```

3. **Configure:**
   ```yaml
   glm:
     endpoint: "https://<pod-id>-8000.proxy.runpod.net/v1/chat/completions"
     model: "zai-org/GLM-OCR"
   ```

## Parallel Multi-GPU Processing

For large books (500+ pages), split the workload across multiple GPU instances:

```bash
# Split pages into 4 chunks for 4 GPU instances
ocr-dominator split-pages output/my_book/ --chunks 4

# Deploy to instances (each gets a different endpoint)
# Or configure 4 separate config files with different endpoints
```

Each chunk file lists the pages assigned to that GPU. Copy the chunk file
and a runner script to each instance, run in parallel, then collect results.

## API Key Configuration

Set these in your shell environment before running OCR Dominator:

```bash
export VAST_AI_API_KEY="your-vast-api-key"
export RUNPOD_API_KEY="your-runpod-api-key"
export GEMINI_API_KEY="your-gemini-api-key"
```

Or add a `gpu` section to `config.yaml`:

```yaml
gpu:
  provider: "vast"          # or "runpod"
  vast_api_key: "${VAST_AI_API_KEY}"
  runpod_api_key: "${RUNPOD_API_KEY}"
```

## Cost Estimates

| Provider | GPU | $/hr | Pages/hr (GLM) | Cost per 550-page book |
|----------|-----|------|-----------------|------------------------|
| Vast.ai | RTX 3090 | ~$0.15 | ~10 | ~$8 |
| Vast.ai | RTX 4090 | ~$0.30 | ~10 | ~$16 |
| RunPod | RTX 3090 | ~$0.34 | ~10 | ~$19 |
| RunPod | A6000 | ~$0.79 | ~15 | ~$29 |

GLM-OCR tiling is the bottleneck (~10 pages/hr regardless of GPU because
the model fully saturates a single GPU). Qwen via Ollama is faster (~30-40
pages/hr on a 3090). Running both simultaneously on two GPUs brings total
OCR time to ~15 hours for a 550-page book.
