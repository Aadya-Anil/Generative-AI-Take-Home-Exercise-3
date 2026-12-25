"""One-time model download. This is the ONLY script that uses the network."""
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co/{}/resolve/main/{}"
MODELS = {
    "e5": ("Xenova/multilingual-e5-small", "onnx/model_quantized.onnx"),
    "reranker": ("Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model.onnx"),
}

for name, (repo, weights) in MODELS.items():
    folder = Path(__file__).resolve().parent / "models" / name
    folder.mkdir(parents=True, exist_ok=True)
    for source, target in ((weights, "model.onnx"), ("tokenizer.json", "tokenizer.json")):
        if (folder / target).exists():
            continue
        print(f"downloading {repo}/{source}")
        part = folder / (target + ".part")
        urllib.request.urlretrieve(HUB.format(repo, source), part)
        part.replace(folder / target)
print("Done. Now run: python shallowmail.py index")
