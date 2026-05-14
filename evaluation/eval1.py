import pandas as pd
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NEURONS_DIR = PROJECT_ROOT / "neurons"

for path in (PROJECT_ROOT, NEURONS_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from neurons.miner import Miner

miner = Miner()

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

for _ in range(2000):
    h = random.choice(human_texts)
    a = random.choice(ai_texts)

    text, labels = make_human_ai_sample(h, a)

    samples.append((text, labels))

predictions = miner.safe_predict_batch(
    [x[0] for x in samples]
)

print(predictions)
