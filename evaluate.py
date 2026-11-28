import json
import re
from mlx_lm import load, generate

MODEL = "mlx-community/gemma-3-1b-it-4bit"

with open("data/test.jsonl") as f:
    tests = [json.loads(line) for line in f]

def evaluate(name, adapter=None):
    print(f"\n===== {name} =====")

    model, tokenizer = load(
        MODEL, adapter_path=adapter
    )

    correct = 0
    end_markers = 0

    for i, item in enumerate(tests, 1):
        question = item["messages"][0]["content"]
        answer = item["messages"][1]["content"]
        expected = int(re.findall(r"x\s*=\s*(\d+)", answer)[-1])

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True
        )

        output = generate(
            model, tokenizer,
            prompt=prompt,
            max_tokens=200,
            verbose=False
        )

        if "<end_of_turn>" in output:
            end_markers += 1

        clean = output.split("<end_of_turn>")[0]
        clean = clean.replace("$", "").replace("\\", "")
        clean = clean.replace("boxed", "")
        clean = clean.replace("{", "").replace("}", "")

        matches = re.findall(r"x\s*=\s*(-?\d+)(?![\d./])", clean)
        predicted = int(matches[-1]) if matches else None

        passed = predicted == expected
        correct += int(passed)

        print(f"\nQuestion {i}: {question}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    accuracy = correct / len(tests) * 100

    print(f"\nAccuracy: {accuracy:.1f}%")
    print(f"Visible end markers: {end_markers}/{len(tests)}")

    return accuracy

before = evaluate("Original Gemma")
after = evaluate("Fine-tuned Gemma", "./adapters")

print("\n===== FINAL RESULTS =====")
print(f"Before training: {before:.1f}%")
print(f"After training:  {after:.1f}%")
print(f"Improvement: {after - before:+.1f} percentage points")
