import json
import random
from pathlib import Path

random.seed(42)
Path("data").mkdir(exist_ok=True)

dataset = []

for x in range(1, 101):
    a = random.randint(2, 9)
    b = random.randint(1, 20)
    c = a * x + b

    question = f"Solve {a}x + {b} = {c}."

    answer = (
        f"Subtract {b} from both sides.\n"
        f"{a}x = {c - b}\n"
        f"Divide both sides by {a}.\n"
        f"x = {x}"
    )

    dataset.append({
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}
        ]
    })

random.shuffle(dataset)

splits = {
    "train": dataset[:80],
    "valid": dataset[80:90],
    "test": dataset[90:]
}

for name, samples in splits.items():
    with open(f"data/{name}.jsonl", "w") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")

    print(f"{name}: {len(samples)} samples")

print("Dataset generated successfully!")
