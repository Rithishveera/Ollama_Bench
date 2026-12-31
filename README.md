ollama-bench

A lightweight Python utility to benchmark local Ollama models—measuring generation speed (tokens/sec and tokens/min) and live NVIDIA GPU telemetry (load % and temperature °C) directly during token streaming, then logging each run to a JSON file.

Built and tested locally on an RTX 4060.

Features

Live streaming output from Ollama with think=False toggle support

Speed metrics: prompt tokens, output tokens, eval duration (seconds), tokens/sec, and tokens/min

Live GPU telemetry: polls NVIDIA GPU load (%) and temperature (°C) every 0.5s during generation using nvidia-ml-py (pynvml)

Persistent JSON logging: appends each benchmark run (metadata, response, speed metrics, and GPU samples) to bench_log.json

Prerequisites

Python 3.10+

Ollama installed and running locally with at least one model pulled

An NVIDIA GPU with up-to-date drivers

Setup

Clone the repository and enter the project folder:

git clone https://github.com/<your-username>/ollama-bench.git
cd ollama-bench


Create and activate a virtual environment:

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate


Install dependencies:

pip install ollama nvidia-ml-py


Usage

Open bench.py and set MODEL, PROMPT, and SAMPLE_INTERVAL as needed, then run:

python bench.py


The script will:

Stream the model's response to your terminal.

Print speed metrics and a GPU telemetry summary (average load, mid-run temperature, peak temperature, and raw samples).

Save the full run record to bench_log.json.

Roadmap

[x] Milestone 1: Streaming response & speed math (tokens/sec, tokens/min)

[x] Milestone 2: Live GPU load & temperature sampling during generation

[x] Milestone 3: Append benchmark runs to bench_log.json

[ ] Milestone 4: CLI arguments (--model, --prompt) and error handling

[ ] Milestone 5: Refactor into clean modules and add pytest unit tests
