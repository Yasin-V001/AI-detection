# The MIT License (MIT)
# Copyright © 2023 Nikita Dilman

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import hashlib
import math
from collections import OrderedDict
import re
import time
import typing
import bittensor as bt

# Bittensor Miner Template:
import detection

from detection.utils.weight_version import is_version_in_range

# import base miner class which takes care of most of the boilerplate
from detection.base.miner import BaseMinerNeuron
from miners.ppl_model import PPLModel

from transformers.utils import logging as hf_logging

from miners.deberta_classifier import DebertaClassifier

hf_logging.set_verbosity(40)


def clip_probability(value: float, low: float = 0.0, high: float = 1.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.35
    if not math.isfinite(value):
        return 0.35
    return max(low, min(high, value))


def normalize_prediction_length(text: str, probs: list[float]) -> list[float]:
    words = text.split()
    n = len(words)
    if n == 0:
        return []
    if not probs:
        return [0.35] * n
    clipped = [clip_probability(p) for p in probs]
    if len(clipped) == n:
        return clipped
    if len(clipped) > n:
        return clipped[:n]
    return clipped + [clipped[-1]] * (n - len(clipped))


def build_word_windows(words: list[str]) -> list[dict]:
    n = len(words)
    if n == 0:
        return []
    if n <= 80:
        return [{"start": 0, "end": n, "text": " ".join(words)}]

    if n <= 180:
        window_size, stride = 96, 48
    else:
        window_size, stride = 128, 64

    starts = list(range(0, max(1, n - window_size + 1), stride))
    starts.append(max(0, n - window_size))
    windows = []
    seen = set()
    for start in starts:
        end = min(n, start + window_size)
        key = (start, end)
        if key in seen or start >= end:
            continue
        seen.add(key)
        windows.append({"start": start, "end": end, "text": " ".join(words[start:end])})
    return windows


def build_word_spans(words: list[str]) -> list[dict]:
    n = len(words)
    if n == 0:
        return []

    raw_spans = []
    start = 0
    for i, word in enumerate(words):
        if re.search(r"[.!?;:][\"')\]]*$", word):
            raw_spans.append((start, i + 1))
            start = i + 1
    if start < n:
        raw_spans.append((start, n))
    if not raw_spans:
        raw_spans = [(0, n)]

    merged = []
    for start, end in raw_spans:
        if merged and end - start < 8:
            prev_start, _ = merged[-1]
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    spans = []
    for start, end in merged:
        length = end - start
        if length <= 96:
            spans.append({"start": start, "end": end, "text": " ".join(words[start:end])})
            continue
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(end, chunk_start + 80)
            spans.append({
                "start": chunk_start,
                "end": chunk_end,
                "text": " ".join(words[chunk_start:chunk_end]),
            })
            chunk_start = chunk_end
    return spans


def build_sentence_spans(words: list[str]) -> list[dict]:
    return build_word_spans(words)


def average_span_scores(n_words: int, spans: list[dict], score_lookup: dict[str, float], fallback: float) -> list[float]:
    sums = [0.0] * n_words
    counts = [0] * n_words
    for span in spans:
        score = clip_probability(score_lookup.get(span["text"], fallback))
        for idx in range(span["start"], span["end"]):
            if 0 <= idx < n_words:
                sums[idx] += score
                counts[idx] += 1
    return [sums[i] / counts[i] if counts[i] else fallback for i in range(n_words)]


def smooth_probs(probs: list[float], radius: int = 3) -> list[float]:
    if len(probs) <= 2:
        return [clip_probability(p) for p in probs]
    smoothed = []
    n = len(probs)
    for i, prob in enumerate(probs):
        start = max(0, i - radius)
        end = min(n, i + radius + 1)
        local_avg = sum(probs[start:end]) / (end - start)
        smoothed.append(clip_probability(0.70 * prob + 0.30 * local_avg))
    return smoothed


def refine_boundaries(probs: list[float], windows: list[dict], window_scores: list[float]) -> list[float]:
    if len(probs) < 8 or len(windows) < 2 or len(windows) != len(window_scores):
        return [clip_probability(prob) for prob in probs]

    refined = list(probs)
    n = len(refined)
    for left, right, left_score, right_score in zip(windows, windows[1:], window_scores, window_scores[1:]):
        if abs(right_score - left_score) <= 0.35:
            continue
        boundary = max(0, min(n - 1, (left["end"] + right["start"]) // 2))
        radius = max(5, min(15, (right["end"] - left["start"]) // 12))
        start = max(0, boundary - radius)
        end = min(n, boundary + radius + 1)
        for idx in range(start, end):
            mix = (idx - start) / max(1, end - start - 1)
            ramp_score = (1.0 - mix) * left_score + mix * right_score
            refined[idx] = clip_probability(0.65 * refined[idx] + 0.35 * ramp_score)
    return refined


def _clean_word(word: str) -> str:
    return re.sub(r"^\W+|\W+$", "", word).lower()


def _sentence_lengths_from_spans(spans: list[dict]) -> list[int]:
    return [max(1, span["end"] - span["start"]) for span in spans if span["end"] > span["start"]]


def compute_burstiness_signal(words: list[str], spans: list[dict]) -> float:
    if len(words) < 8:
        return 0.35

    lengths = _sentence_lengths_from_spans(spans) or [len(words)]
    mean_len = sum(lengths) / len(lengths)
    variance = sum((length - mean_len) ** 2 for length in lengths) / len(lengths)
    coeff_var = math.sqrt(variance) / max(1.0, mean_len)

    clean_words = [_clean_word(word) for word in words]
    clean_words = [word for word in clean_words if word]
    type_token = len(set(clean_words)) / max(1, len(clean_words))
    repetition = compute_repetition_rate(clean_words)
    punctuation_density = sum(1 for word in words if re.search(r"[,.!?;:]$", word)) / len(words)

    transitions = transition_phrase_density(" ".join(clean_words))
    uniformity_ai = max(0.0, min(1.0, 1.0 - coeff_var))
    lexical_ai = max(0.0, min(1.0, (0.72 - type_token) / 0.42))
    repetition_ai = max(0.0, min(1.0, repetition * 6.0))
    transition_ai = max(0.0, min(1.0, transitions * 12.0))
    punctuation_ai = 1.0 - min(1.0, abs(punctuation_density - 0.09) / 0.18)

    signal = (
        0.30 * uniformity_ai
        + 0.25 * lexical_ai
        + 0.20 * repetition_ai
        + 0.15 * transition_ai
        + 0.10 * punctuation_ai
    )
    return clip_probability(signal)


def compute_repetition_rate(clean_words: list[str]) -> float:
    if len(clean_words) < 6:
        return 0.0
    repeated = 0
    total = 0
    for ngram_size in (2, 3, 4):
        grams = [
            tuple(clean_words[i:i + ngram_size])
            for i in range(0, max(0, len(clean_words) - ngram_size + 1))
        ]
        if not grams:
            continue
        total += len(grams)
        counts = {}
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1
        repeated += sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(1, total)


def transition_phrase_density(clean_text: str) -> float:
    transitions = (
        "in conclusion", "moreover", "furthermore", "additionally", "it is important to note",
        "as a result", "therefore", "consequently", "in summary", "overall", "notably",
        "this demonstrates", "this highlights", "in this context"
    )
    hits = sum(clean_text.count(phrase) for phrase in transitions)
    return hits / max(1, len(clean_text.split()))


def compute_stylometric_signal(text: str, words: list[str]) -> float:
    if len(words) < 8:
        return 0.35
    clean_words = [_clean_word(word) for word in words]
    clean_words = [word for word in clean_words if word]
    if not clean_words:
        return 0.35

    type_token = len(set(clean_words)) / len(clean_words)
    repetition = compute_repetition_rate(clean_words)
    transitions = transition_phrase_density(" ".join(clean_words))
    avg_word_len = sum(len(word) for word in clean_words) / len(clean_words)
    word_len_var = sum((len(word) - avg_word_len) ** 2 for word in clean_words) / len(clean_words)
    paragraph_lengths = [len(part.split()) for part in re.split(r"\n\s*\n", text) if part.strip()]
    paragraph_uniformity = 0.0
    if len(paragraph_lengths) > 1:
        mean_para = sum(paragraph_lengths) / len(paragraph_lengths)
        para_var = sum((length - mean_para) ** 2 for length in paragraph_lengths) / len(paragraph_lengths)
        paragraph_uniformity = 1.0 - min(1.0, math.sqrt(para_var) / max(1.0, mean_para))

    templated = sum(
        1 for phrase in ("delve", "robust", "comprehensive", "underscore", "leverage", "paradigm")
        if phrase in clean_words
    ) / max(1, len(clean_words))

    signal = (
        0.30 * max(0.0, min(1.0, (0.70 - type_token) / 0.40))
        + 0.25 * max(0.0, min(1.0, repetition * 6.0))
        + 0.20 * max(0.0, min(1.0, transitions * 12.0))
        + 0.15 * paragraph_uniformity
        + 0.10 * max(0.0, min(1.0, (word_len_var - 4.0) / 12.0 + templated * 10.0))
    )
    return clip_probability(signal)


def detect_ood_safe_mode(text: str, words: list[str]) -> bool:
    if len(words) <= 5:
        return True

    ascii_letters = sum(1 for char in text if char.isascii() and char.isalpha())
    letters = sum(1 for char in text if char.isalpha())
    ascii_alpha_ratio = ascii_letters / max(1, letters)
    non_english_like = letters > 0 and ascii_alpha_ratio < 0.75

    code_keywords = ("def ", "class ", "import ", "from ", "function ", "var ", "const ", "let ", "return ", "#include")
    code_symbols = sum(text.count(symbol) for symbol in ("{", "}", "=>", "==", "!=", "::", "();", "</", "/>"))
    indented_lines = sum(1 for line in text.splitlines() if line.startswith(("    ", "\t")))
    code_like = any(keyword in text for keyword in code_keywords) or code_symbols >= 2 or indented_lines >= 2

    symbol_chars = sum(1 for char in text if not char.isalnum() and not char.isspace())
    url_or_table = "://" in text or "www." in text or "|" in text and "\n" in text
    symbol_heavy = symbol_chars / max(1, len(text)) > 0.18 or url_or_table
    return non_english_like or code_like or symbol_heavy


def detect_paraphrase_noisy_mode(text: str, words: list[str], burstiness: float, stylometric: float) -> bool:
    if len(words) < 25:
        return False
    clean_words = [_clean_word(word) for word in words]
    clean_words = [word for word in clean_words if word]
    if not clean_words:
        return False
    case_noise = sum(1 for word in words if re.search(r"[A-Z].*[A-Z]|[a-z][A-Z]", word)) / len(words)
    spelling_noise = sum(1 for word in clean_words if re.search(r"(.)\1\1", word) or len(word) > 16) / len(clean_words)
    punctuation_noise = sum(1 for char in text if char in "\"'`~^*_") / max(1, len(words))
    structural_regular = burstiness >= 0.55 or stylometric >= 0.55
    surface_noisy = case_noise >= 0.03 or spelling_noise >= 0.03 or punctuation_noise >= 0.08
    return structural_regular and surface_noisy


def calibration_context(text: str, words: list[str], doc_score: float, window_scores: list[float], burstiness: float, stylometric: float) -> dict:
    ood_safe = detect_ood_safe_mode(text, words)
    noisy = detect_paraphrase_noisy_mode(text, words, burstiness, stylometric)
    high_windows = sum(1 for score in window_scores if score >= 0.70)
    strong_ai = doc_score >= 0.78 or (window_scores and high_windows / len(window_scores) >= 0.50)
    human_shift = estimate_human_safe_shift(text, doc_score, window_scores)
    return {
        "ood_safe": ood_safe,
        "paraphrase_noisy": noisy,
        "strong_ai_evidence": strong_ai,
        "human_safe_shift": human_shift,
    }


def calibrate_probability(p: float, context: dict | None = None) -> float:
    p = clip_probability(p)
    if context and context.get("ood_safe") and not context.get("strong_ai_evidence"):
        if 0.35 <= p <= 0.70:
            p -= 0.06

    if p < 0.30:
        calibrated = max(0.01, p * 0.55)
    elif p < 0.50:
        calibrated = 0.22 + (p - 0.30) * 0.90
    elif p < 0.70:
        calibrated = 0.52 + (p - 0.50) * 0.80
    else:
        calibrated = min(0.97, 0.70 + (p - 0.70) * 0.90)

    if context and context.get("human_safe_shift") and not context.get("strong_ai_evidence"):
        calibrated -= context["human_safe_shift"]
    return clip_probability(calibrated)


def estimate_human_safe_shift(text: str, doc_score: float, window_scores: list[float]) -> float:
    if not 0.40 <= doc_score <= 0.60:
        return 0.0
    if window_scores:
        high_ratio = sum(1 for score in window_scores if score >= 0.62) / len(window_scores)
        if high_ratio > 0.45:
            return 0.0

    words = text.split()
    if len(words) < 20:
        return 0.0

    lower_words = [re.sub(r"^\W+|\W+$", "", word).lower() for word in words]
    lower_words = [word for word in lower_words if word]
    if not lower_words:
        return 0.0

    lexical_diversity = len(set(lower_words)) / len(lower_words)
    proper_or_numeric = sum(1 for word in words if re.search(r"\d", word) or re.match(r"[A-Z][a-z]{2,}", word))
    url_count = sum(1 for word in words if "://" in word or word.startswith("www."))
    punctuation_density = sum(1 for char in text if char in ",.;:!?()[]{}") / max(1, len(words))
    typo_like = sum(1 for word in lower_words if re.search(r"(.)\1\1", word) or "'" in word) / len(lower_words)

    web_like = (
        lexical_diversity >= 0.62
        or proper_or_numeric / len(words) >= 0.12
        or url_count > 0
        or punctuation_density >= 0.18
        or typo_like >= 0.02
    )
    if not web_like:
        return 0.0
    return 0.08 if 0.46 <= doc_score <= 0.55 else 0.05


class Miner(BaseMinerNeuron):
    """
    Your miner neuron class. You should use this class to define your miner's behavior. In particular, you should replace the forward function with your own logic. You may also want to override the blacklist and priority functions according to your needs.

    This class inherits from the BaseMinerNeuron class, which in turn inherits from BaseNeuron. The BaseNeuron class takes care of routine tasks such as setting up wallet, subtensor, metagraph, logging directory, parsing config, etc. You can override any of the methods in BaseNeuron if you need to customize the behavior.

    This class provides reasonable default behavior for a miner such as blacklisting unrecognized hotkeys, prioritizing requests based on stake, and forwarding requests to the forward function. If you need to define custom
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)

        if self.config.neuron.model_type == 'ppl':
            self.model = PPLModel(device=self.device)
            self.model.load_pretrained(self.config.neuron.ppl_model_path)
        else:
            self.model = DebertaClassifier(foundation_model_path=self.config.neuron.deberta_foundation_model_path,
                                           model_path=self.config.neuron.deberta_model_path,
                                           device=self.device)

        self.prediction_cache = OrderedDict()
        self.prediction_cache_max_size = 4096
        self.cache_hits = 0
        self.cache_misses = 0
        self.model_fallbacks = 0
        self.max_inference_texts_per_request = 384
        self.max_windows_per_text = 12
        self.max_spans_per_text = 16
        self.soft_forward_budget_seconds = 18.0
        self._ensure_model_eval()
        self._warmup_model()
        self.load_state()

    def _ensure_model_eval(self):
        model = getattr(self.model, "model", None)
        if model is not None and hasattr(model, "eval"):
            model.eval()

    def _warmup_model(self):
        try:
            if self.config.neuron.model_type != 'ppl':
                self.safe_predict_batch(["warmup"])
        except Exception as e:
            bt.logging.warning(f"Model warmup skipped: {e}")

    def _text_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _cache_get(self, text: str) -> list[float] | None:
        text_hash = self._text_hash(text)
        cached = self.prediction_cache.get(text_hash)
        if cached is None:
            self.cache_misses += 1
            return None
        self.prediction_cache.move_to_end(text_hash)
        self.cache_hits += 1
        return list(cached)

    def _cache_set(self, text: str, probs: list[float]) -> None:
        text_hash = self._text_hash(text)
        self.prediction_cache[text_hash] = list(probs)
        self.prediction_cache.move_to_end(text_hash)
        while len(self.prediction_cache) > self.prediction_cache_max_size:
            self.prediction_cache.popitem(last=False)

    def safe_predict_batch(self, texts: list[str]) -> list[float]:
        if not texts:
            return []

        cleaned = [text if isinstance(text, str) and text.strip() else " " for text in texts]
        unique_texts = []
        positions = {}
        for idx, text in enumerate(cleaned):
            if text not in positions:
                positions[text] = []
                unique_texts.append(text)
            positions[text].append(idx)

        unique_predictions = []
        try:
            self._ensure_model_eval()
            batch_size = 64
            for start in range(0, len(unique_texts), batch_size):
                batch = unique_texts[start:start + batch_size]
                raw_batch = self.model.predict_batch(batch)
                unique_predictions.extend([clip_probability(value) for value in raw_batch])
        except Exception as e:
            bt.logging.error(f"Model batch inference failed: {e}")
            self.model_fallbacks += len(texts)
            return [0.35] * len(texts)

        if len(unique_predictions) != len(unique_texts):
            bt.logging.warning(
                f"Model returned {len(unique_predictions)} predictions for {len(unique_texts)} texts; padding conservatively."
            )
            unique_predictions = unique_predictions[:len(unique_texts)]
            unique_predictions.extend([0.35] * (len(unique_texts) - len(unique_predictions)))

        score_by_text = dict(zip(unique_texts, unique_predictions))
        predictions = [0.35] * len(texts)
        for text, idxs in positions.items():
            score = score_by_text.get(text, 0.35)
            for idx in idxs:
                predictions[idx] = score
        return predictions

    def _collect_inference_plan(self, texts: list[str], request_start: float):
        plans = []
        document_texts = []
        window_texts = []
        span_texts = []

        for text in texts:
            words = text.split()
            windows = build_word_windows(words)[:self.max_windows_per_text]
            spans = []
            if time.monotonic() - request_start < self.soft_forward_budget_seconds * 0.55:
                spans = build_word_spans(words)[:self.max_spans_per_text]

            plans.append({"text": text, "words": words, "windows": windows, "spans": spans})
            if words:
                document_texts.append(text)
                window_texts.extend(window["text"] for window in windows)
                span_texts.extend(span["text"] for span in spans)

        # Document-first priority: every text gets a full-document score before
        # any request budget is spent on segmentation refinements.
        inference_texts = list(document_texts)
        remaining_budget = max(0, self.max_inference_texts_per_request - len(document_texts))
        if remaining_budget > 0:
            inference_texts.extend(window_texts[:remaining_budget])
            remaining_budget = max(0, self.max_inference_texts_per_request - len(inference_texts))
        if remaining_budget > 0:
            inference_texts.extend(span_texts[:remaining_budget])

        unique_texts = []
        seen = set()
        for item in inference_texts:
            if item in seen:
                continue
            seen.add(item)
            unique_texts.append(item)
            if len(unique_texts) >= self.max_inference_texts_per_request and len(unique_texts) >= len(document_texts):
                break

        return plans, unique_texts

    def _build_segmented_predictions(self, texts: list[str], request_start: float) -> list[list[float]]:
        plans, unique_texts = self._collect_inference_plan(texts, request_start)
        doc_count = sum(1 for plan in plans if plan["words"])
        window_count = sum(len(plan["windows"]) for plan in plans)
        span_count = sum(len(plan["spans"]) for plan in plans)
        bt.logging.debug(
            "inference_plan "
            f"new_texts={len(texts)} docs={doc_count} windows={window_count} "
            f"spans={span_count} unique_model_inputs={len(unique_texts)}"
        )
        scores = {}
        if time.monotonic() - request_start < self.soft_forward_budget_seconds:
            raw_scores = self.safe_predict_batch(unique_texts)
            scores = dict(zip(unique_texts, raw_scores))

        predictions = []
        for plan in plans:
            text = plan["text"]
            words = plan["words"]
            n_words = len(words)
            if n_words == 0:
                predictions.append([])
                continue

            doc_score = clip_probability(scores.get(text, 0.35))
            window_word_scores = average_span_scores(n_words, plan["windows"], scores, doc_score)
            spans_available = bool(plan["spans"] and any(span["text"] in scores for span in plan["spans"]))
            span_word_scores = average_span_scores(n_words, plan["spans"], scores, doc_score) if spans_available else window_word_scores
            burstiness = compute_burstiness_signal(words, plan["spans"] or build_sentence_spans(words))
            stylometric = compute_stylometric_signal(text, words)
            paraphrase_noisy = detect_paraphrase_noisy_mode(text, words, burstiness, stylometric)

            short_text = n_words <= 40
            combined = []
            for i in range(n_words):
                if not plan["windows"]:
                    score = doc_score
                elif not spans_available:
                    score = 0.75 * window_word_scores[i] + 0.25 * doc_score
                elif short_text:
                    score = 0.30 * window_word_scores[i] + 0.20 * span_word_scores[i] + 0.50 * doc_score
                else:
                    score = 0.55 * window_word_scores[i] + 0.30 * span_word_scores[i] + 0.15 * doc_score
                if paraphrase_noisy:
                    score = 0.85 * score + 0.10 * burstiness + 0.05 * stylometric
                else:
                    score = 0.90 * score + 0.06 * burstiness + 0.04 * stylometric
                combined.append(clip_probability(score))

            if time.monotonic() - request_start < self.soft_forward_budget_seconds * 0.85:
                combined = smooth_probs(combined, radius=3)

            window_scores = [clip_probability(scores.get(window["text"], doc_score)) for window in plan["windows"]]
            if time.monotonic() - request_start < self.soft_forward_budget_seconds * 0.80:
                combined = refine_boundaries(combined, plan["windows"], window_scores)

            context = calibration_context(text, words, doc_score, window_scores, burstiness, stylometric)
            calibrated = [calibrate_probability(prob, context) for prob in combined]
            predictions.append(normalize_prediction_length(text, calibrated))

        return predictions

    def compute_gltr_style_features(self, text: str, words: list[str], request_start: float) -> dict | None:
        if time.monotonic() - request_start > self.soft_forward_budget_seconds * 0.70:
            return None
        get_ppl = getattr(self.model, "getPPL", None)
        if get_ppl is None:
            return None
        # The PPL miner already uses this signal as its primary score. Re-running
        # it here would be expensive and would not add independent evidence.
        return None

    def _diagnose_predictions(self, texts: list[str], predictions: list[list[float]]) -> None:
        try:
            flat = [prob for probs in predictions for prob in probs]
            total_words = sum(len(text.split()) for text in texts)
            if flat:
                above = sum(1 for prob in flat if prob >= 0.5) / len(flat)
                bt.logging.info(
                    "request_prediction_summary "
                    f"texts={len(texts)} total_words={total_words} min={min(flat):.3f} "
                    f"max={max(flat):.3f} mean={sum(flat) / len(flat):.3f} "
                    f"above_0_5={above:.3f} cache_hits={self.cache_hits} "
                    f"cache_misses={self.cache_misses} model_fallbacks={self.model_fallbacks}"
                )
            else:
                bt.logging.info(
                    "request_prediction_summary "
                    f"texts={len(texts)} total_words={total_words} empty_predictions=1 "
                    f"cache_hits={self.cache_hits} cache_misses={self.cache_misses}"
                )
            for text, probs in zip(texts, predictions):
                text_hash = self._text_hash(text)[:12]
                if not probs:
                    bt.logging.debug(f"prediction_summary hash={text_hash} words=0")
                    continue
                above = sum(1 for prob in probs if prob >= 0.5) / len(probs)
                bt.logging.debug(
                    "prediction_summary "
                    f"hash={text_hash} words={len(probs)} min={min(probs):.3f} "
                    f"max={max(probs):.3f} mean={sum(probs) / len(probs):.3f} "
                    f"above_0_5={above:.3f} cache_hits={self.cache_hits} cache_misses={self.cache_misses}"
                )
        except Exception as e:
            bt.logging.debug(f"prediction diagnostics skipped: {e}")

    async def forward(
        self, synapse: detection.protocol.TextSynapse
    ) -> detection.protocol.TextSynapse:
        """
        Processes the incoming 'TextSynapse' synapse by performing a predefined operation on the input data.
        This method should be replaced with actual logic relevant to the miner's purpose.

        Args:
            synapse (detection.protocol.TextSynapse): The synapse object containing the 'texts' data.

        Returns:
            detection.protocol.TextSynapse: The synapse object with the 'predictions'.

        The 'forward' function is a placeholder and should be overridden with logic that is appropriate for
        the miner's intended operation. This method demonstrates a basic transformation of input data.
        """
        start_time = time.time()
        request_start = time.monotonic()

        # Check if the validators version is correct
        version_check = is_version_in_range(synapse.version, self.version, self.least_acceptable_version)

        if not version_check:
            bt.logging.info(
                f"Incompatible validator version={synapse.version}; "
                f"accepted_range=[{self.least_acceptable_version}, {self.version}]"
            )
            synapse.predictions = []
            return synapse

        input_data = synapse.texts
        total_words = sum(len(text.split()) for text in input_data)
        bt.logging.info(f"Amount of texts recieved: {len(input_data)} total_words={total_words}")

        preds = [None] * len(input_data)
        missing_indices = []
        missing_texts = []
        for idx, text in enumerate(input_data):
            cached = self._cache_get(text)
            if cached is not None:
                preds[idx] = normalize_prediction_length(text, cached)
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            bt.logging.debug(f"prediction_cache request_hits={len(input_data) - len(missing_texts)} request_misses={len(missing_texts)}")
            try:
                computed = self._build_segmented_predictions(missing_texts, request_start)
            except Exception as e:
                bt.logging.error(f"Couldnt proceed segmented prediction: {e}")
                computed = [normalize_prediction_length(text, [0.35] * len(text.split())) for text in missing_texts]

            for idx, text, prob_list in zip(missing_indices, missing_texts, computed):
                final_probs = normalize_prediction_length(text, prob_list)
                preds[idx] = final_probs
                self._cache_set(text, final_probs)

        preds = [normalize_prediction_length(text, pred or []) for text, pred in zip(input_data, preds)]
        self._diagnose_predictions(input_data, preds)
        bt.logging.info(f"Made predictions in {int(time.time() - start_time)}s")

        synapse.predictions = preds
        return synapse


    async def blacklist(
        self, synapse: detection.protocol.TextSynapse
    ) -> typing.Tuple[bool, str]:
        """
        Determines whether an incoming request should be blacklisted and thus ignored. Your implementation should
        define the logic for blacklisting requests based on your needs and desired security parameters.

        Blacklist runs before the synapse data has been deserialized (i.e. before synapse.data is available).
        The synapse is instead contructed via the headers of the request. It is important to blacklist
        requests before they are deserialized to avoid wasting resources on requests that will be ignored.

        Args:
            synapse (detection.protocol.TextSynapse): A synapse object constructed from the headers of the incoming request.

        Returns:
            Tuple[bool, str]: A tuple containing a boolean indicating whether the synapse's hotkey is blacklisted,
                            and a string providing the reason for the decision.

        This function is a security measure to prevent resource wastage on undesired requests. It should be enhanced
        to include checks against the metagraph for entity registration, validator status, and sufficient stake
        before deserialization of synapse data to minimize processing overhead.

        Example blacklist logic:
        - Reject if the hotkey is not a registered entity within the metagraph.
        - Consider blacklisting entities that are not validators or have insufficient stake.

        In practice it would be wise to blacklist requests from entities that are not validators, or do not have
        enough stake. This can be checked via metagraph.S and metagraph.validator_permit. You can always attain
        the uid of the sender via a metagraph.hotkeys.index( synapse.dendrite.hotkey ) call.

        Otherwise, allow the request to be processed further.
        """
        if synapse.dendrite.hotkey not in self.metagraph.hotkeys:
            # Ignore requests from unrecognized entities.
            bt.logging.trace(
                f"Blacklisting unrecognized hotkey {synapse.dendrite.hotkey}"
            )
            self.blacklist_hotkeys.add(synapse.dendrite.hotkey)
            bt.logging.info(f'List of blacklisted hotkeys: {self.blacklist_hotkeys}')
            return True, "Unrecognized hotkey"

        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)

        stake = self.metagraph.S[uid].item()
        if stake < self.config.blacklist.minimum_stake_requirement:
            self.blacklist_hotkeys.add(synapse.dendrite.hotkey)
            bt.logging.info(f'List of blacklisted hotkeys: {self.blacklist_hotkeys}')
            return True, "pubkey stake below min_allowed_stake"

        bt.logging.trace(
            f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}"
        )
        return False, "Hotkey recognized!"

    async def priority(self, synapse: detection.protocol.TextSynapse) -> float:
        """
        The priority function determines the order in which requests are handled. More valuable or higher-priority
        requests are processed before others. You should design your own priority mechanism with care.

        This implementation assigns priority to incoming requests based on the calling entity's stake in the metagraph.

        Args:
            synapse (detection.protocol.TextSynapse): The synapse object that contains metadata about the incoming request.

        Returns:
            float: A priority score derived from the stake of the calling entity.

        Miners may recieve messages from multiple entities at once. This function determines which request should be
        processed first. Higher values indicate that the request should be processed first. Lower values indicate
        that the request should be processed later.

        Example priority logic:
        - A higher stake results in a higher priority value.
        """
        caller_uid = self.metagraph.hotkeys.index(
            synapse.dendrite.hotkey
        )  # Get the caller index.
        prirority = float(
            self.metagraph.S[caller_uid]
        )  # Return the stake as the priority.
        bt.logging.trace(
            f"Prioritizing {synapse.dendrite.hotkey} with value: ", prirority
        )
        return prirority


# This is the main function, which runs the miner.
if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info("Miner running...", time.time())
            time.sleep(30)
