import json
import re
import shutil
from pathlib import Path
from mlx_lm import load, generate

MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"

model, tokenizer = load(MODEL)

Path("distill_data").mkdir(exist_ok=True)

with open("data/train.jsonl") as f:
    samples = [json.loads(line) for line in f]

accepted = 0

with open("distill_data/train.jsonl", "w") as f:
    for i, item in enumerate(samples, 1):
        question = item["messages"][0]["content"]
        reference = item["messages"][1]["content"]

        expected = int(
            re.findall(r"x\s*=\s*(\d+)", reference)[-1]
        )

        prompt = tokenizer.apply_chat_template(
            [{
                "role": "user",
                "content": question + (
                    " Explain step by step. "
                    "End with: Final answer: x = NUMBER"
                )
            }],
            tokenize=False,
            add_generation_prompt=True
        )

        answer = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=256,
            verbose=False
        )

        answer = answer.split("<|im_end|>")[0].strip()
        matches = re.findall(
            r"x\s*=\s*(-?\d+)(?![\d./])", answer
        )

        if not matches or int(matches[-1]) != expected:
            print(f"{i}/{len(samples)}: Skipped")
            continue

        sample = {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer}
            ]
        }

        f.write(json.dumps(sample) + "\n")
        f.flush()
        accepted += 1

        print(f"{i}/{len(samples)}: Accepted")

shutil.copy("data/valid.jsonl", "distill_data/valid.jsonl")
shutil.copy("data/test.jsonl", "distill_data/test.jsonl")

print(f"\nAccepted samples: {accepted}")
print("Distillation dataset generated!")
