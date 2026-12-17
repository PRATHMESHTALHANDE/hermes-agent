<p align="center">
  <img src="assets/banner.png" alt="Hermes Agent" width="100%">
</p>

# Hermes Agent ☤ (Kaggle Dual-T4 & Heavy Model Edition)

<p align="center">
  <a href="https://github.com/PRATHMESHTALHANDE/hermes-agent"><img src="https://img.shields.io/badge/Maintained%20by-Prathmesh%20Talhande-blue?style=for-the-badge" alt="Maintained by Prathmesh Talhande"></a>
  <a href="https://github.com/NousResearch/hermes-agent"><img src="https://img.shields.io/badge/Upstream-Nous%20Research-blueviolet?style=for-the-badge" alt="Upstream Nous Research"></a>
  <a href="https://github.com/PRATHMESHTALHANDE/hermes-agent/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License: MIT"></a>
  <a href="docs/KAGGLE_DUAL_T4_32B_SETUP.md"><img src="https://img.shields.io/badge/Kaggle%20GPU-Dual%20Tesla%20T4%20(30GB)-orange?style=for-the-badge&logo=nvidia" alt="Kaggle Dual T4"></a>
  <a href="docs/KAGGLE_DUAL_T4_32B_SETUP.md"><img src="https://img.shields.io/badge/Default%20Brain-Qwen%202.5%20Coder%2032B-red?style=for-the-badge" alt="Qwen 2.5 Coder 32B"></a>
</p>

> **Hermes Agent** is the self-improving AI agent originally built by [Nous Research](https://nousresearch.com). It features a closed learning loop, autonomous skill creation, multi-platform gateways (Telegram, Discord, Slack, CLI), and native tool calling.
>
> **This edition supercharges Hermes with remote, free, high-performance cloud compute:** Run frontier 32B+ open-weight models (like **Qwen-2.5-Coder-32B**) on **Kaggle's Free Dual NVIDIA Tesla T4 GPUs (30 GB combined VRAM)** and securely stream responses to your local machine via an account-free **Pinggy SSH Tunnel (Port 443)** — zero expensive local hardware or cloud API subscriptions required.

---

## 🏛️ Architecture Overview

```mermaid
flowchart LR
    subgraph Kaggle["☁️ Remote Cloud: Kaggle Notebook (Dual T4 GPUs)"]
        direction TB
        GPU0["Tesla T4 #0 (14.6 GB VRAM)"]
        GPU1["Tesla T4 #1 (14.6 GB VRAM)"]
        Disk["57.6 GB Working Storage (/kaggle/working)"]
        OllamaEngine["Ollama Multi-GPU Daemon\n• Layer Splitting (OLLAMA_SCHED_SPREAD=1)\n• VRAM Residency (OLLAMA_KEEP_ALIVE=-1)\n• Native 128k Context (32.8B Q4_K_M)"]
        TunnelHost["Pinggy SSH Tunnel (Port 443)"]

        GPU0 <--> OllamaEngine
        GPU1 <--> OllamaEngine
        Disk <--> OllamaEngine
        OllamaEngine <--> TunnelHost
    end

    subgraph Internet["🌐 Zero-Config Secure Edge"]
        PublicEdge["https://<ephemeral-id>.run.pinggy-free.link/v1"]
        TunnelHost <--> PublicEdge
    end

    subgraph LocalPC["💻 Local Machine (Windows / macOS / Linux)"]
        Hermes["Hermes Agent (CLI / TUI / Gateway)\n• model.default: qwen2.5-coder:32b\n• model.context_length: 131072\n• reasoning: none"]
        PublicEdge <--> Hermes
    end
```

---

## 🚀 Quickstart: Supercharging Hermes with Kaggle Dual-T4 in 3 Minutes

Most developer laptops (e.g. RTX 3050/4060 with 4GB–8GB VRAM) cannot run a 32B or 70B model locally. With this setup, Kaggle provides **29.2 GB VRAM**, and your local Hermes Agent commands the brain seamlessly.

### Step 1: Open Kaggle & Set Hardware
1. Create a new notebook on [Kaggle](https://www.kaggle.com).
2. In the right-hand **Notebook settings** panel:
   * **Accelerator:** `GPU T4 x2` (Dual Tesla T4 GPUs, 30 GB VRAM)
   * **Internet:** `ON`

### Step 2: Run the 4 Server Cells
Either import [`Hermes_Omni_Kaggle_Launcher.ipynb`](Hermes_Omni_Kaggle_Launcher.ipynb) directly into Kaggle, or paste these 4 cells into your notebook:

#### **Cell 1: Install System Prerequisites, SSH Client & Ollama**
*(Installs `zstd` and `openssh-client`, configures dual-GPU layer distribution, and starts Ollama in background)*
```python
import os, subprocess, time, shutil
from pathlib import Path

!pkill -9 -f "ollama" 2>/dev/null || true
!pkill -9 -f "ssh.*pinggy" 2>/dev/null || true
!DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd wget curl procps openssh-client
!curl -fsSL https://ollama.com/install.sh | sh

models_dir = Path("/kaggle/working/ollama_models")
models_dir.mkdir(parents=True, exist_ok=True)
ollama_bin = shutil.which("ollama") or "/usr/local/bin/ollama"

env = os.environ.copy()
env["PATH"] = f"/usr/local/bin:{os.environ.get('PATH', '')}"
env["CUDA_VISIBLE_DEVICES"] = "0,1"
env["OLLAMA_HOST"] = "0.0.0.0:11434"
env["OLLAMA_MODELS"] = str(models_dir)
env["OLLAMA_SCHED_SPREAD"] = "1"        # Balance layers across both T4 GPUs
env["OLLAMA_KEEP_ALIVE"] = "-1"          # Keep resident in VRAM indefinitely
env["OLLAMA_CONTEXT_LENGTH"] = "16384"   # 16k context window

log_file = open("/kaggle/working/ollama.log", "w")
subprocess.Popen([ollama_bin, "serve"], env=env, stdout=log_file, stderr=log_file)
time.sleep(6)
subprocess.run([ollama_bin, "--version"], check=True)
print("✅ Ollama successfully installed and running on Dual Tesla T4 GPUs!")
```

#### **Cell 2: Pull Qwen-2.5-Coder-32B**
*(Downloads the ~19.8 GB model into the 57.6 GB working directory)*
```python
import shutil, subprocess
ollama_bin = shutil.which("ollama") or "/usr/local/bin/ollama"
print("📥 Pulling Qwen-2.5-Coder-32B (~19.8 GB)...")
subprocess.run([ollama_bin, "pull", "qwen2.5-coder:32b"], check=True)
subprocess.run([ollama_bin, "list"], check=True)
```

#### **Cell 3: Launch Pinggy SSH Tunnel (Port 443)**
*(Exposes port 11434 over public HTTPS without an account/token and outputs your setup commands)*
```python
import os, subprocess, time, re, requests
!pkill -9 -f "ssh.*pinggy" 2>/dev/null || true

log_f = open("/kaggle/working/tunnel.log", "w")
tunnel_proc = subprocess.Popen(
    [
        "ssh", "-T", "-p", "443",
        "-o", "StrictHostKeyChecking=no",
        "-o", "ServerAliveInterval=30",
        "-R0:127.0.0.1:11434",
        "a.pinggy.io",
    ],
    stdin=subprocess.PIPE, stdout=log_f, stderr=log_f, start_new_session=True,
)

TUNNEL_URL = None
start_time = time.time()
while time.time() - start_time < 35:
    time.sleep(1)
    if os.path.exists("/kaggle/working/tunnel.log"):
        with open("/kaggle/working/tunnel.log", "r") as f:
            match = re.search(r"https://[a-zA-Z0-9.-]+\.(?:pinggy-free\.link|pinggy\.link|free\.pinggy\.net)", f.read())
            if match:
                TUNNEL_URL = match.group(0)
                break

if not TUNNEL_URL:
    raise RuntimeError("Failed to obtain Pinggy Tunnel URL. Check /kaggle/working/tunnel.log")

print("=" * 65)
print("🎉 OLLAMA 32B DUAL-GPU BRAIN IS LIVE!")
print(f"🌍 Public Endpoint : {TUNNEL_URL}")
print("=" * 65)
print("\nhermes config set model.provider custom")
print(f"hermes config set model.base_url {TUNNEL_URL}/v1")
print("hermes config set model.api_key ollama")
print("hermes config set model.default qwen2.5-coder:32b")
print("hermes config set model.context_length 131072")
print("\nhermes")
```

#### **Cell 4: 6-Hour Keep-Alive Monitor**
*(Prevents Kaggle from idling out during long coding sessions)*
```python
import time, requests
deadline = time.time() + 6 * 3600
while time.time() < deadline:
    remaining_mins = int((deadline - time.time()) / 60)
    try:
        requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
        print(f"[{time.strftime('%H:%M:%S')}] Health: OK | {remaining_mins} min remaining", flush=True)
    except Exception as e:
        print(f"Keep-alive ping warning: {e}", flush=True)
    time.sleep(120)
```

---

### Step 3: Connect Your Local Hermes Agent (PowerShell / Bash)

On your PC, open a terminal in this repository and run the 5 configuration commands printed by Cell 3:

```powershell
hermes config set model.provider custom
hermes config set model.base_url https://<YOUR-TUNNEL>.run.pinggy-free.link/v1
hermes config set model.api_key ollama
hermes config set model.default qwen2.5-coder:32b
hermes config set model.context_length 131072
```

Launch Hermes:
```powershell
hermes            # Interactive CLI
hermes --tui      # Full-screen Terminal UI
hermes dashboard  # Web Dashboard UI
```

> **Windows Application Control Note:** If Windows Smart App Control blocks `hermes.exe`, run Hermes using the Python interpreter inside your staged Hermes venv instead (find its path with `hermes doctor` or under `$env:LOCALAPPDATA\hermes\installs\...\environments\...\venv\Scripts\python.exe`):
> ```powershell
> function hermes { & "<YOUR-HERMES-VENV>\Scripts\python.exe" -m hermes_cli.main @args }
> ```

**Tip for maximum response speed:** Inside Hermes chat, run:
```text
/reasoning none --global
```
*(Qwen 2.5 Coder is an instruct model that does not need a chain-of-thought `<think>` delay; setting reasoning to `none` makes it answer instantly!)*

---

## 🧠 Model Scaling Playbook: Running Other Heavy Models

Because Kaggle gives you **29.2 GB VRAM**, you can easily swap models in Cell 2 (`ollama pull <model>`):

| Model Name | Parameter Size | Quantization | VRAM Required | Ideal Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen2.5-coder:32b`** *(Default)* | 32.8 Billion | `Q4_K_M` | $\sim 19.8\text{ GB}$ | **Frontier coding & agentic tool use.** Matches GPT-4 on code benchmarks. |
| **`deepseek-r1:14b`** | 14.7 Billion | `Q4_K_M` | $\sim 9.0\text{ GB}$ | **Deep mathematical and algorithmic reasoning** with full `<think>` chain-of-thought. |
| **`deepseek-coder-v2:16b`** | 16 Billion (MoE) | `Q4_K_M` | $\sim 10.0\text{ GB}$ | **High-speed Mixture-of-Experts (MoE)** with low active compute per token. |
| **`llama3.3:70b-instruct-q2_K`** | 70 Billion | `Q2_K` | $\sim 26.5\text{ GB}$ | **Ultra-large 70B parameter reasoning** packed tightly into dual T4 VRAM. |

> **Dual-Brain Architecture:** You can even pull **both** `deepseek-r1:14b` (for planning) and `qwen2.5-coder:14b` (for coding) simultaneously into VRAM ($9 + 9 = 18\text{ GB}$) and switch between them in Hermes using `/model`!

---

## 🛠️ Essential Invariants & Technical Fixes

* **The 64K Context Floor:** Hermes Agent enforces a 64,000-token safety floor for reliable multi-turn agent workflows. While Ollama reports 32,768 by default, Qwen-2.5-Coder natively supports **128,000 (131,072) tokens**. Running `hermes config set model.context_length 131072` informs Hermes of the model's true capability and bypasses the floor check cleanly.
* **Storage Redirection:** Kaggle's root drive (`/`) is limited to $\sim 15\text{ GB}$ free space. Setting `OLLAMA_MODELS=/kaggle/working/ollama_models` places models in the 57.6 GB scratch partition, preventing download failures.
* **Pinggy Over Port 443:** Uses SSH over TCP port 443 (`a.pinggy.io`) with `stdin=subprocess.PIPE` and `start_new_session=True`, avoiding Kaggle UDP/QUIC blocks and Cloudflare Quick Tunnel (`*.trycloudflare.com`) DNS propagation failures. Free Pinggy tunnels expire after 60 minutes — stop Cell 4, re-run Cell 3, and restart Cell 4 to get a fresh URL.

Detailed documentation is available in **[`docs/KAGGLE_DUAL_T4_32B_SETUP.md`](docs/KAGGLE_DUAL_T4_32B_SETUP.md)**.

---

## 🔒 Zero Secret Leak Architecture

* **No Static Credentials:** Pinggy generates ephemeral public subdomains on the fly over SSH without requiring account credentials or API tokens.
* **Strict `.gitignore`:** All secrets (`.env`, `.op.env`), user states (`~/.hermes/`), and local API keys are strictly excluded from git.
* **Pre-commit Sanitation:** All launcher notebooks are committed with cleared execution outputs (`outputs: []`).

---

## 💻 Standard Hermes Agent Features

```bash
hermes              # Interactive CLI — start conversation
hermes --tui        # Full-screen Terminal UI
hermes dashboard    # Local Web Dashboard UI
hermes model        # Choose your LLM provider and model
hermes tools        # Configure enabled tools (terminal, files, search)
hermes gateway      # Start multi-platform messaging gateway (Telegram, Discord, Slack)
hermes config show  # View effective configuration
hermes doctor       # Run system diagnostics
```

| Feature | Description |
| :--- | :--- |
| **Terminal & File Tools** | Read, edit, search, and run terminal commands with human-in-the-loop approvals. |
| **Self-Improving Skills** | Autonomous skill creation and refinement compatible with the [agentskills.io](https://agentskills.io) standard. |
| **Memory & User Modeling** | FTS5 cross-session recall and dialectic user modeling with [Honcho](https://github.com/plastic-labs/honcho). |
| **Context Compression** | Automatic in-place context summarization preventing VRAM exhaustion during long tasks. |
| **Messaging Gateway** | Control your agent over Telegram, Discord, WhatsApp, Slack, Signal, and Webhooks. |

---

## 📄 License & Attribution

* **License:** MIT — see [LICENSE](LICENSE).
* **Original Creator:** Built by [Nous Research](https://nousresearch.com).
* **Kaggle Dual-T4 & Heavy Model Integration:** Maintained by [Prathmesh Talhande](https://github.com/PRATHMESHTALHANDE).
