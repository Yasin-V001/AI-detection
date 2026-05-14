import numpy as np
import torch
from pathlib import Path
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from torch.utils.data import Dataset
from tqdm import tqdm


class SimpleTestDataset(Dataset):
    def __init__(self, strings, tokenizer, max_sequence_length):
        self.Strings = strings
        self.Tokenizer = tokenizer
        self.MaxSequenceLength = max_sequence_length

    def __len__(self):
        return len(self.Strings)

    def __getitem__(self, idx):
        string = self.Strings[idx].strip()
        token_ids = self.Tokenizer(string, max_length=self.MaxSequenceLength, truncation=True).input_ids

        return {
            'input_ids': token_ids,
        }


def GeneratePredictions(model, tokenizer, test_dataset, device):
    data_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=1,
        collate_fn=DataCollatorWithPadding(tokenizer))

    all_predictions = []
    with torch.no_grad():
        for batch in data_loader:
            token_sequences = batch.input_ids.to(device)
            attention_masks = batch.attention_mask.to(device)

            with torch.cuda.amp.autocast():
                raw_predictions = model(token_sequences, attention_masks).logits

            scaled_predictions = raw_predictions.softmax(dim = 1)[:,1]
            all_predictions.append(scaled_predictions.cpu().numpy())

    all_predictions = np.concatenate(all_predictions)

    return all_predictions

class DebertaClassifier:
    def __init__(self, foundation_model_path=None, model_path=None, device="cuda"):
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        load_path = self._resolve_model_path(model_path or foundation_model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(load_path)
        model_kwargs = {}
        if self.device.type == "cpu":
            model_kwargs["dtype"] = torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(load_path, **model_kwargs)
        self._sanitize_nonfinite_weights()
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_model_path(model_path):
        if model_path is None:
            model_path = "models/paradetect-deberta-v3-merged"

        path = Path(model_path).expanduser()
        if path.exists():
            return str(path)

        candidates = [
            Path.cwd() / path,
            Path.cwd() / ".." / path,
            Path(__file__).resolve().parents[3] / path,
            Path(__file__).resolve().parents[3] / ".." / path,
        ]
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate.exists():
                return str(candidate)

        return str(path)

    def _sanitize_nonfinite_weights(self):
        with torch.no_grad():
            for parameter in self.model.parameters():
                if not torch.isfinite(parameter).all():
                    parameter.copy_(torch.nan_to_num(parameter, nan=0.0, posinf=0.0, neginf=0.0))

    def predict_batch(self, texts):
        if not texts:
            return []

        outputs = []
        batch_size = 16

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            ).to(self.device)

            with torch.inference_mode():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)

            # label 1 = AI
            ai_probs = probs[:, 1].detach().float().cpu().tolist()
            outputs.extend(ai_probs)

        return outputs
