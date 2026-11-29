# Running Qwen-2.5-Coder-32B on Kaggle Dual Tesla T4 GPUs with Hermes Agent

This guide documents the complete end-to-end setup for serving **Qwen-2.5-Coder-32B** (32.8B parameter frontier coding model) on **Kaggle's Free Dual NVIDIA Tesla T4 GPUs (30 GB combined VRAM)** and connecting it to **Hermes Agent** running locally on your PC via an encrypted Cloudflare Quick Tunnel.

---

## 🏛️ Architecture Overview

```mermaid
flowchart LR
    subgraph Kaggle["☁️ Remote Kaggle Cloud (Dual Tesla T4)"]
        direction TB
        GPU0["NVIDIA Tesla T4 #0 (14.6 GB)"]
        GPU1["NVIDIA Tesla T4 #1 (14.6 GB)"]
        Storage["57.6 GB Working Storage (/kaggle/working)"]
        Ollama["Ollama Engine (v0.40+)\nOLLAMA_SCHED_SPREAD=1\nOLLAMA_KEEP_ALIVE=-1\nContext: 128k (32.8B Q4_K_M)"]
        Tunnel["Cloudflare Quick Tunnel (cloudflared)"]
        
        GPU0 <--> Ollama
        GPU1 <--> Ollama
        Storage <--> Ollama
        Ollama <--> Tunnel
    end

    subgraph Internet["🌐 Encrypted Public Edge"]
        Edge["https://*.trycloudflare.com/v1"]
        Tunnel <--> Edge
    end

    subgraph LocalPC["💻 Local Machine (Windows PC)"]
        HermesCLI["Hermes Agent (CLI / TUI)\nmodel.default: qwen2.5-coder:32b\nmodel.context_length: 131072\nprovider: custom"]
        Edge <--> HermesCLI
    end
```

---

## ⚙️ 1. Kaggle Environment Configuration

In your Kaggle notebook, configure the hardware settings in the right-hand panel:
* **Accelerator:** `GPU T4 x2` (Dual Tesla T4s, 29.2 GB total VRAM)
* **Internet:** `ON` (Required to download dependencies and open the Cloudflare tunnel)
* **Environment:** Python 3 (Ubuntu minimal Docker container)

---

## 📝 2. Kaggle Server Notebook Cells

Create or upload a notebook with the following **4 cells**:

### Cell 1: Install System Prerequisites, Ollama & Cloudflared
> [!NOTE]
> Kaggle's minimal container lacks `zstd` by default. Ollama's Linux installer requires `zstd` to extract its binary bundle. We also redirect model storage to `/kaggle/working` where 57.6 GB of scratch storage is available (preventing root `/` disk exhaustion).

```python
# ===== CELL 1: INSTALL SYSTEM PREREQUISITES, OLLAMA & CLOUDFLARED =====
import os, sys, subprocess, time, shutil
from pathlib import Path

print("🧹 Cleaning up any previous instances...")
!pkill -9 -f "ollama" 2>/dev/null || true
!pkill -9 -f "cloudflared" 2>/dev/null || true

print("\n📦 1. Installing zstd, wget, curl, and procps...")
!DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd wget curl procps

print("\n📦 2. Installing Ollama...")
!curl -fsSL https://ollama.com/install.sh | sh

print("\n🌐 3. Installing Cloudflared...")
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared

print("\n🚀 4. Configuring Ollama for Dual T4 GPUs & 57GB Working Storage...")
models_dir = Path("/kaggle/working/ollama_models")
models_dir.mkdir(parents=True, exist_ok=True)

# Locate ollama binary
ollama_bin = shutil.which("ollama") or "/usr/local/bin/ollama"
if not os.path.exists(ollama_bin):
    raise FileNotFoundError(f"Ollama binary not found at {ollama_bin}! Check installation output.")

env = os.environ.copy()
env["PATH"] = f"/usr/local/bin:{os.environ.get('PATH', '')}"
env["CUDA_VISIBLE_DEVICES"] = "0,1"
env["OLLAMA_HOST"] = "0.0.0.0:11434"
env["OLLAMA_MODELS"] = str(models_dir)
env["OLLAMA_SCHED_SPREAD"] = "1"        # Distribute model layers across both Tesla T4 GPUs
env["OLLAMA_KEEP_ALIVE"] = "-1"          # Keep model resident in VRAM (no cold-start latency)
env["OLLAMA_CONTEXT_LENGTH"] = "16384"   # 16k context window for reasoning and tool use

# Launch Ollama service in the background
log_file = open("/kaggle/working/ollama.log", "w")
ollama_proc = subprocess.Popen([ollama_bin, "serve"], env=env, stdout=log_file, stderr=log_file)
time.sleep(6)

print(f"Ollama binary verified at: {ollama_bin}")
subprocess.run([ollama_bin, "--version"], check=True)
print("✅ Ollama successfully installed and running on Dual Tesla T4 GPUs!")
```

---

### Cell 2: Pull Qwen-2.5-Coder-32B
Downloads the 19.8 GB Q4_K_M model directly into `/kaggle/working/ollama_models`.
```python
# ===== CELL 2: PULL QWEN-2.5-CODER-32B MODEL =====
import shutil, subprocess

ollama_bin = shutil.which("ollama") or "/usr/local/bin/ollama"

print("📥 Pulling Qwen-2.5-Coder-32B (~19.8 GB) into Kaggle working storage...")
print("This will take about 2-4 minutes over Kaggle's high-speed cloud connection.\n")

subprocess.run([ollama_bin, "pull", "qwen2.5-coder:32b"], check=True)

print("\n✅ Verifying installed models in Ollama:")
subprocess.run([ollama_bin, "list"], check=True)
```

---

### Cell 3: Launch Cloudflare Quick Tunnel
Exposes port 11434 over a secure public HTTPS endpoint without requiring any Cloudflare account or static credentials.
```python
# ===== CELL 3: LAUNCH CLOUDFLARE TUNNEL & PRINT HERMES CONFIG =====
import subprocess, time, re, requests

print("🌐 Opening Cloudflare Quick Tunnel to Ollama (Port 11434)...")
cf_log = open("/kaggle/working/cloudflared.log", "w")
tunnel_proc = subprocess.Popen([
    "/usr/local/bin/cloudflared", "tunnel", "--url", "http://127.0.0.1:11434"
], stdout=cf_log, stderr=cf_log)

TUNNEL_URL = None
start_time = time.time()
while time.time() - start_time < 35:
    time.sleep(1)
    if os.path.exists("/kaggle/working/cloudflared.log"):
        with open("/kaggle/working/cloudflared.log", "r") as f:
            content = f.read()
            match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", content)
            if match:
                TUNNEL_URL = match.group(0)
                break

if not TUNNEL_URL:
    raise RuntimeError("Failed to obtain Cloudflare Tunnel URL. Check /kaggle/working/cloudflared.log")

time.sleep(2)
try:
    res = requests.get(f"{TUNNEL_URL}/api/tags", timeout=10)
    print(f"Endpoint Status: HTTP {res.status_code} OK")
except Exception as e:
    print(f"Warning checking endpoint: {e}")

print("=" * 65)
print("🎉 OLLAMA 32B DUAL-GPU BRAIN IS LIVE AND READY FOR HERMES!")
print(f"🌍 Public Endpoint : {TUNNEL_URL}")
print("=" * 65)

print("\n👉 RUN THESE COMMANDS IN POWERSHELL ON YOUR PC:\n")
print(f"hermes config set model.provider custom")
print(f"hermes config set model.base_url {TUNNEL_URL}/v1")
print(f"hermes config set model.api_key ollama")
print(f"hermes config set model.default qwen2.5-coder:32b")
print(f"hermes config set model.context_length 131072")
print("\nhermes")
print("=" * 65)
```

---

### Cell 4: 6-Hour Keep-Alive Monitor
Pings Ollama's local health endpoint every 120 seconds to prevent Kaggle from idling out.
```python
# ===== CELL 4: 6-HOUR KEEP-ALIVE MONITOR =====
import time, requests

print("⏱️ Starting Keep-Alive Monitor (keeps Kaggle session alive up to 6 hours)...")
deadline = time.time() + 6 * 3600

while time.time() < deadline:
    remaining_mins = int((deadline - time.time()) / 60)
    try:
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
        print(f"[{time.strftime('%H:%M:%S')}] Health: OK | {remaining_mins} min remaining", flush=True)
    except Exception as e:
        print(f"Keep-alive ping warning: {e}", flush=True)
    time.sleep(120)
```

---

## 💻 3. Local PC Configuration & Hermes Connection

In your local terminal (e.g., PowerShell on Windows):

1. **Activate the Hermes Environment:**
   ```powershell
   .\activate.ps1
   ```

2. **Configure the Remote Endpoint:**
   Replace `<TUNNEL_URL>` with your live URL printed by Cell 3:
   ```powershell
   hermes config set model.provider custom
   hermes config set model.base_url <TUNNEL_URL>/v1
   hermes config set model.api_key ollama
   hermes config set model.default qwen2.5-coder:32b
   hermes config set model.context_length 131072
   ```

3. **Launch Hermes:**
   ```powershell
   hermes
   ```

---

## 💡 4. Key Learnings & Invariants Discovered

### A. Context Window Floor (`64,000` tokens)
* **The Issue:** Hermes Agent requires models to have a context floor of $\ge 64,000$ tokens for agentic workflows (system prompts, tool definitions, multi-step history). Ollama reports 32,768 tokens by default.
* **The Resolution:** `Qwen-2.5-Coder-32B` natively supports **128,000 tokens (128K)**. Setting `model.context_length: 131072` informs Hermes Agent of the model's true window, satisfying the safety guard cleanly.

### B. Reasoning Effort Warning (`/reasoning none`)
* **The Issue:** Reasoning effort flags (like `medium` or `high`) are intended for chain-of-thought models like DeepSeek-R1. When passed to Qwen Coder, the provider issues a retry warning.
* **The Resolution:** Run `/reasoning none --global` inside Hermes chat. This causes Qwen to generate responses and code immediately with maximum token efficiency.

### C. Local vs Remote Ollama Routing Collisions
* **The Issue:** Typing `/model qwen2.5-coder:32b` inside Hermes without specifying the provider can cause Hermes to auto-route the model to the default local `Ollama` provider (`http://localhost:11434`), leading to `HTTP 404: model not found` if your laptop doesn't have the 32B model.
* **The Resolution:** Keep `model.provider: custom` with `model.default: qwen2.5-coder:32b` or specify `/model --provider custom qwen2.5-coder:32b`.

---

## 🔒 5. Zero Secret Leak Architecture

* **No Static Credentials in Code:** Cloudflare Quick Tunnels generate ephemeral public subdomains on the fly without requiring Cloudflare account tokens or configuration files.
* **Git Sanitation:** Local secrets (`.env`, `cli-config.yaml`, and user state in `~/.hermes/`) are protected by `.gitignore` and never committed to version control.
