import json
import re
import subprocess

MODEL = "mlx-community/gemma-3-1b-it-4bit"

with open("data/test.jsonl") as f:
    tests = [json.loads(line) for line in f]

models = {
    "Original Gemma": None,
    "SFT Gemma": "./adapters",
    "Distilled Gemma": "./distill_adapters"
}

results = {}
details = []

for name, adapter in models.items():
    print(f"\n===== {name} =====", flush=True)
    correct = 0
    unknown = 0

    for i, item in enumerate(tests, 1):
        question = item["messages"][0]["content"]
        reference = item["messages"][1]["content"]
        expected = int(re.findall(r"x\s*=\s*(\d+)", reference)[-1])

        command = [
            "mlx_lm.generate",
            "--model", MODEL,
            "--prompt", question + " End with: Final answer: x = NUMBER",
            "--extra-eos-token", "<end_of_turn>",
            "--max-tokens", "512"
        ]

        if adapter:
            command += ["--adapter-path", adapter]

        raw = subprocess.check_output(command, text=True)
        parts = raw.split("==========")
        output = parts[1].strip() if len(parts) >= 3 else raw

        clean = output.replace("$", "").replace("*", "")
        clean = clean.replace("\\boxed", "")
        clean = clean.replace("{", "").replace("}", "")

        matches = re.findall(
            r"final answer\s*:\s*x\s*=\s*(-?\d+)(?![\d./])",
            clean, re.I
        )

        predicted = int(matches[-1]) if matches else None

        if predicted is None:
            status = "REVIEW"
            unknown += 1
        elif predicted == expected:
            status = "PASS"
            correct += 1
        else:
            status = "FAIL"

        print(
            f"Q{i}: {status} | Expected: {expected} | "
            f"Predicted: {predicted}",
            flush=True
        )

        details.append({
            "model": name,
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "status": status,
            "output": output
        })

    results[name] = (correct, unknown)

print("\n===== FINAL RESULTS =====")

for name, (correct, unknown) in results.items():
    print(f"{name}: {correct}/{len(tests)} correct, "
          f"{unknown} need review")

with open("evaluation_results.json", "w") as f:
    json.dump(details, f, indent=2, ensure_ascii=False)

print("Full results saved to evaluation_results.json")
