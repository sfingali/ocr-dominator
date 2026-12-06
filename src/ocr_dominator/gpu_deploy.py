"""GPU cloud deployment helpers for OCR Dominator.

Provision GPU instances on Vast.ai or RunPod, split page lists into
parallel-processing chunks, and generate per-chunk runner scripts.

All API keys come from config or environment — nothing hardcoded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

# ---------------------------------------------------------------------------
# Vast.ai provisioning
# ---------------------------------------------------------------------------


def _vast_api(
    method: str,
    path: str,
    api_key: str,
    json_data: dict | None = None,
) -> dict[str, Any]:
    """Call the Vast.ai REST API (v0)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    url = f"https://console.vast.ai/api/v0{path}"
    if method == "GET":
        resp = requests.get(url, headers=headers, timeout=30)
    elif method == "POST":
        resp = requests.post(url, json=json_data or {}, headers=headers, timeout=30)
    elif method == "DELETE":
        resp = requests.delete(url, headers=headers, timeout=30)
    else:
        raise ValueError(f"Unknown method: {method}")
    resp.raise_for_status()
    return resp.json()


def vast_launch_ollama(
    api_key: str,
    model_name: str = "qwen2.5-vl:72b",
    gpu_name: str = "RTX 3090",
    disk_gb: int = 60,
) -> dict[str, Any]:
    """Launch a Vast.ai instance with Ollama + model for Qwen OCR.

    Returns the instance dict. The Ollama endpoint will be available at
    ``http://<instance_ip>:11434`` once the instance is running and the
    startup script completes (typically 5–10 minutes).
    """
    startup = (
        "#!/bin/bash\n"
        "set -e\n"
        "apt-get update -qq && apt-get install -y -qq curl 2>/dev/null\n"
        "curl -fsSL https://ollama.com/install.sh | sh\n"
        f"ollama serve &\nsleep 5\n"
        f"ollama pull {model_name}\n"
        "echo 'READY' > /root/ready.txt\n"
    )
    return _vast_api("POST", "/asks/", api_key, {
        "client_id": "me",
        "image": "nvidia/cuda:12.4.0-runtime-ubuntu22.04",
        "env": {},
        "price": None,
        "disk": disk_gb,
        "label": f"ocr-dominator-qwen-{model_name}",
        "onstart": startup,
        "runtype": "ssh",
        "image_login": None,
        "python_utf8": False,
        "lang_utf8": False,
        "use_jupyter_lab": False,
        "jupyter_dir": None,
        "create_from": None,
        "force": False,
        "gpu_name": gpu_name,
        "num_gpus": 1,
        "extra": None,
        "ssh_key": None,  # uses default key
    })


def vast_launch_vllm(
    api_key: str,
    model_name: str = "zai-org/GLM-OCR",
    gpu_name: str = "RTX 3090",
    disk_gb: int = 80,
) -> dict[str, Any]:
    """Launch a Vast.ai instance with vLLM serving GLM-OCR.

    The endpoint will be at ``http://<instance_ip>:8000/v1/chat/completions``.
    """
    startup = (
        "#!/bin/bash\n"
        "set -e\n"
        "pip install vllm 2>/dev/null\n"
        "export HF_HUB_ENABLE_HF_TRANSFER=1\n"
        f"python -m vllm.entrypoints.openai.api_server "
        f"--model {model_name} "
        f"--max-model-len 8192 "
        f"--gpu-memory-utilization 0.90 "
        f"--port 8000 &\n"
        "echo 'READY' > /root/ready.txt\n"
    )
    return _vast_api("POST", "/asks/", api_key, {
        "client_id": "me",
        "image": "nvidia/cuda:12.4.0-runtime-ubuntu22.04",
        "env": {},
        "price": None,
        "disk": disk_gb,
        "label": f"ocr-dominator-glm-{model_name}",
        "onstart": startup,
        "runtype": "ssh",
        "image_login": None,
        "python_utf8": False,
        "lang_utf8": False,
        "use_jupyter_lab": False,
        "jupyter_dir": None,
        "create_from": None,
        "force": False,
        "gpu_name": gpu_name,
        "num_gpus": 1,
        "extra": None,
        "ssh_key": None,
    })


def vast_list_instances(api_key: str) -> list[dict]:
    """List running Vast.ai instances."""
    data = _vast_api("GET", "/instances/", api_key)
    return data.get("instances", [])


def vast_destroy(api_key: str, instance_id: int) -> dict:
    """Destroy a Vast.ai instance."""
    return _vast_api("DELETE", f"/instances/{instance_id}/", api_key)


# ---------------------------------------------------------------------------
# RunPod provisioning
# ---------------------------------------------------------------------------


def runpod_create_pod(
    api_key: str,
    image: str,
    gpu_type: str = "NVIDIA RTX 3090",
    gpu_count: int = 1,
    container_disk: int = 50,
    env: dict[str, str] | None = None,
    name: str = "ocr-dominator",
) -> dict[str, Any]:
    """Create a RunPod GPU pod via GraphQL API."""
    query = """
    mutation CreatePod($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id, name, imageName, gpuCount, machine { podHostId }, runtime { ports { ip, isIpPublic, privatePort, publicPort, type } }
      }
    }
    """
    resp = requests.post(
        "https://api.runpod.io/graphql",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "query": query,
            "variables": {
                "input": {
                    "name": name,
                    "imageName": image,
                    "gpuTypeId": gpu_type,
                    "gpuCount": gpu_count,
                    "containerDiskInGb": container_disk,
                    "volumeInGb": 0,
                    "ports": "8000/http,11434/http",
                    "env": [{"key": k, "value": v} for k, v in (env or {}).items()],
                    "cloudType": "SECURE",
                }
            },
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Chunk splitting for parallel GPU processing
# ---------------------------------------------------------------------------


def split_page_chunks(
    pages_dir: Path,
    num_chunks: int,
    image_format: str = "png",
) -> list[str]:
    """Split page list into *num_chunks* roughly-equal chunks for parallel GPU processing.

    Returns a list of chunk files written to disk, one per chunk.
    Useful for running GLM OCR across multiple Vast.ai/RunPod instances.
    """
    pages = sorted(
        p.name for p in pages_dir.glob(f"*.{image_format}")
    )
    chunk_size = max(1, len(pages) // num_chunks)
    chunk_files = []

    for i in range(num_chunks):
        start = i * chunk_size
        end = start + chunk_size if i < num_chunks - 1 else len(pages)
        chunk_path = pages_dir / f"chunk_{i+1}.txt"
        chunk_path.write_text("\n".join(pages[start:end]))
        chunk_files.append(str(chunk_path))

    return chunk_files


def render_chunk_runner_script(
    vllm_url: str,
    chunk_file: str,
    pages_dir: str,
    out_dir: str,
    model: str = "zai-org/GLM-OCR",
    tile_ratio: float = 1.5,
    overlap: float = 0.2,
) -> str:
    """Generate a self-contained Python script that processes one page chunk.

    Designed to be scp'd to a Vast.ai/RunPod instance and run there.
    """
    return (
        "#!/usr/bin/env python3\n"
        '"""GLM-OCR chunk runner — auto-generated by OCR Dominator."""\n'
        "import base64, os, re, requests, sys, time\n"
        "from PIL import Image\n\n"
        f"VLLM_URL = {vllm_url!r}\n"
        f"CHUNK_FILE = {chunk_file!r}\n"
        f"MODEL = {model!r}\n"
        f"OVERLAP = {overlap}\n"
        f"TILE_RATIO = {tile_ratio}\n"
        f"PAGES_DIR = {pages_dir!r}\n"
        f"OUT_DIR = {out_dir!r}\n"
        "os.makedirs(OUT_DIR, exist_ok=True)\n\n"
        "def tile_page(img, ratio=TILE_RATIO, overlap=OVERLAP):\n"
        "    w, h = img.size\n"
        "    if w <= 0 or h <= 0:\n"
        "        return []\n"
        "    tile_h = max(int(w / ratio), 1)\n"
        "    step = max(int(tile_h * (1 - overlap)), 1)\n"
        "    tiles = []\n"
        "    y = 0\n"
        "    while y < h:\n"
        "        remaining = h - y\n"
        "        if remaining < tile_h * 0.3:\n"
        "            y = max(0, h - tile_h)\n"
        "            tiles.append((y, img.crop((0, y, w, h))))\n"
        "            break\n"
        "        end_y = min(y + tile_h, h)\n"
        "        tiles.append((y, img.crop((0, y, w, end_y))))\n"
        "        if end_y >= h:\n"
        "            break\n"
        "        y += step\n"
        "    return tiles\n\n"
        "def ocr_tile(tile, retries=3):\n"
        '    tmp = f"/tmp/glm_tile_{os.getpid()}.png"\n'
        "    tile.save(tmp)\n"
        '    with open(tmp, "rb") as f:\n'
        "        b64 = base64.b64encode(f.read()).decode()\n"
        "    os.remove(tmp)\n"
        "    for attempt in range(retries):\n"
        "        try:\n"
        '            resp = requests.post(VLLM_URL, json={\n'
        '                "model": MODEL,\n'
        '                "messages": [{"role": "user", "content": [\n'
        '                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},\n'
        '                    {"type": "text", "text": "Extract ALL text from this document region. Preserve paragraphs, line breaks, and reading order. Output ONLY the text — no commentary."}\n'
        "                ]}],\n"
        '                "max_tokens": 4096, "temperature": 0.1\n'
        "            }, timeout=300)\n"
        "            if resp.status_code == 200:\n"
        '                return resp.json()["choices"][0]["message"]["content"].strip()\n'
        "        except Exception:\n"
        "            time.sleep(2)\n"
        "    return ''\n\n"
        "def main():\n"
        "    with open(CHUNK_FILE) as f:\n"
        "        pages = [l.strip() for l in f if l.strip()]\n"
        f"    print(f'Chunk runner: {{len(pages)}} pages')\n"
        "    for i, page_file in enumerate(pages):\n"
        "        m = re.match(r'page_([0-9]+)\\.', page_file)\n"
        "        if not m: continue\n"
        "        pg = m.group(1)\n"
        "        img_path = os.path.join(PAGES_DIR, page_file)\n"
        "        out_path = os.path.join(OUT_DIR, f'page_{pg}.txt')\n"
        "        if os.path.exists(out_path) and os.path.getsize(out_path) > 50:\n"
        "            continue\n"
        "        img = Image.open(img_path).convert('RGB')\n"
        f"        tiles = tile_page(img)\n"
        f"        print(f'[{{i+1}}/{{len(pages)}}] page_{{pg}}: {{img.size[0]}}x{{img.size[1]}}px -> {{len(tiles)}} tiles')\n"
        "        results = [ocr_tile(t) for _, t in tiles]\n"
        '        with open(out_path, "w") as f: f.write("\\n\\n".join(results))\n'
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
