import subprocess
import time
import re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="LLM Distillation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"]
)

MODEL = "mlx-community/gemma-3-1b-it-4bit"

MODELS = {
    "original": None,
    "sft": "./adapters",
    "distilled": "./distill_adapters"
}

class Request(BaseModel):
    prompt: str

@app.get("/")
def home():
    return {"status": "API is running"}

@app.get("/models")
def models():
    return list(MODELS.keys())

@app.post("/generate/{model_type}")
def generate(model_type: str, request: Request):
    if model_type not in MODELS:
        raise HTTPException(404, "Model not found")

    command = [
        "mlx_lm.generate",
        "--model", MODEL,
        "--prompt", request.prompt,
        "--extra-eos-token", "<end_of_turn>",
        "--max-tokens", "512"
    ]

    adapter = MODELS[model_type]

    if adapter:
        command += ["--adapter-path", adapter]

    start = time.perf_counter()

    try:
        raw = subprocess.check_output(
            command, text=True
        )
    except subprocess.CalledProcessError:
        raise HTTPException(500, "Model generation failed")

    elapsed = time.perf_counter() - start

    parts = raw.split("==========")
    answer = parts[1].strip() if len(parts) >= 3 else raw

    speed = re.search(
        r"Generation:\s*(\d+) tokens,\s*([\d.]+)",
        raw
    )

    memory = re.search(
        r"Peak memory:\s*([\d.]+)", raw
    )

    return {
        "model": model_type,
        "answer": answer,
        "latency_seconds": round(elapsed, 2),
        "generated_tokens": int(speed.group(1)) if speed else None,
        "tokens_per_second": float(speed.group(2)) if speed else None,
        "peak_memory_gb": float(memory.group(1)) if memory else None
    }
