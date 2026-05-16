import pandas as pd
from pathlib import Path
import random
import sys
import time
import numpy as np
from sklearn.metrics import (
    f1_score,
    average_precision_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NEURONS_DIR = PROJECT_ROOT / "neurons"

for path in (PROJECT_ROOT, NEURONS_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from neurons.miner import Miner

miner = Miner(offline=True)

dataset_path = PROJECT_ROOT / "dataset" / "ai_vs_human_text.csv"
df = pd.read_csv(dataset_path)

human_df = df[df["label"] == "Human-written"]
ai_df = df[df["label"] == "AI-generated"]

human_texts = human_df["text"].tolist()
ai_texts = ai_df["text"].tolist()

def make_human_ai_sample(human, ai):
    h_words = human.split()
    a_words = ai.split()

    h_cut = random.randint(20, min(80, len(h_words)))
    a_cut = random.randint(20, min(80, len(a_words)))

    words = h_words[:h_cut] + a_words[:a_cut]

    labels = [0] * h_cut + [1] * a_cut

    return " ".join(words), labels

samples = []

for _ in range(50):
    h = random.choice(human_texts)
    a = random.choice(ai_texts)

    text, labels = make_human_ai_sample(h, a)

    samples.append((text, labels))

predictions = miner._build_segmented_predictions(
    [x[0] for x in samples],
    time.monotonic(),
)

for pred, (text, _) in zip(predictions, samples):
    assert len(pred) == len(text.split())
    assert all(0 <= p <= 1 for p in pred)

flat_preds = np.concatenate(predictions)
flat_labels = np.concatenate(
    [x[1] for x in samples]
)

binary = (flat_preds > 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(
    flat_labels,
    binary
).ravel()

f1 = f1_score(flat_labels, binary)

ap = average_precision_score(
    flat_labels,
    flat_preds
)

fp_score = 1 - fp / len(flat_preds)

reward = (f1 + ap + fp_score) / 3

print({
    "reward": reward,
    "f1": f1,
    "ap": ap,
    "fp_score": fp_score
})
