from datetime import datetime, timezone
import time
import json
from pathlib import Path
import ollama
import pynvml

MODEL = "huihui_ai/qwen3.5-abliterated:9b"
PROMPT = "Explain what an API is in 5 clear sentences."
SAMPLE_INTERVAL = 0.5  # seconds between GPU readings

# 1. Connect to the NVIDIA driver
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

gpu_samples = []
last_sample_time = 0.0
full_response = ""
final_chunk = None

try:
    # 2. Stream the response from Ollama
    stream = ollama.generate(
        model=MODEL,
        prompt=PROMPT,
        stream=True,
        think=False,
    )

    for chunk in stream:
        # Take a GPU reading roughly every 0.5 seconds during generation
        now = time.monotonic()
        if now - last_sample_time >= SAMPLE_INTERVAL:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            gpu_samples.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "load_pct": util.gpu,
                "temp_c": temp,
            })
            last_sample_time = now

        # Print and collect each piece of text as it arrives
        full_response += chunk.response
        print(chunk.response, end="", flush=True)

        if chunk.done:
            final_chunk = chunk
finally:
    # 3. Disconnect from the NVIDIA driver even if an error interrupts the loop
    pynvml.nvmlShutdown()

# 4. Calculate speed metrics
if final_chunk and final_chunk.eval_duration and final_chunk.eval_count is not None:
    eval_seconds = final_chunk.eval_duration / 1_000_000_000
    tokens_per_sec = final_chunk.eval_count / eval_seconds
    tokens_per_min = tokens_per_sec * 60
else:
    eval_seconds = 0.0
    tokens_per_sec = 0.0
    tokens_per_min = 0.0

print("\n\n--- Speed ---")
print(f"Prompt tokens: {final_chunk.prompt_eval_count if final_chunk else 0}")
print(f"Output tokens: {final_chunk.eval_count if final_chunk else 0}")
print(f"Eval duration: {eval_seconds:.2f} s")
print(f"Tokens/sec:    {tokens_per_sec:.2f}")
print(f"Tokens/min:    {tokens_per_min:.2f}")

# 5. Summarize GPU readings captured during generation
print("\n--- GPU Telemetry ---")
if gpu_samples:
    mid_sample = gpu_samples[len(gpu_samples) // 2]
    avg_load = sum(s["load_pct"] for s in gpu_samples) / len(gpu_samples)
    peak_temp = max(s["temp_c"] for s in gpu_samples)

    print(f"Samples taken: {len(gpu_samples)}")
    print(f"Avg GPU load:  {avg_load:.1f}%")
    print(f"Mid-run temp:  {mid_sample['temp_c']} °C (at {mid_sample['timestamp']})")
    print(f"Peak temp:     {peak_temp} °C")
    print("\nRaw samples:")
    for i, s in enumerate(gpu_samples, start=1):
        print(f"  #{i}: {s['load_pct']}% load | {s['temp_c']} °C | {s['timestamp']}")
else:
    print("No GPU samples recorded.")
LOG_FILE = Path("bench_log.json")

# 1. Pack this single run into a Python dictionary
run_record = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "model": MODEL,
    "prompt": PROMPT,
    "response": full_response,
    "speed": {
        "prompt_tokens": final_chunk.prompt_eval_count if final_chunk else 0,
        "output_tokens": final_chunk.eval_count if final_chunk else 0,
        "eval_seconds": round(eval_seconds, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "tokens_per_min": round(tokens_per_min, 2),
    },
    "gpu": {
        "sample_count": len(gpu_samples),
        "avg_load_pct": round(avg_load, 1) if gpu_samples else 0.0,
        "mid_temp_c": mid_sample["temp_c"] if gpu_samples else None,
        "peak_temp_c": peak_temp if gpu_samples else None,
        "samples": gpu_samples,
    },
}

# 2. Load previous runs if bench_log.json exists; otherwise start empty
if LOG_FILE.exists():
    with LOG_FILE.open("r", encoding="utf-8") as f:
        history = json.load(f)
else:
    history = []

# 3. Append this run and write the updated list back to disk
history.append(run_record)

with LOG_FILE.open("w", encoding="utf-8") as f:
    json.dump(history, f, indent=2)

print(f"\nSaved run #{len(history)} to {LOG_FILE}")