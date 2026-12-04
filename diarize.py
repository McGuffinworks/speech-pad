"""Speaker labels for a take (see GLOSSARY.md: take, speaker turn, speaker label).

diarize(audio)        -> [(start, end, cluster)]  who spoke when, sherpa-onnx on CPU (E-cores)
CallVoices            -> keeps cluster voices for one call so numbers stay the same across takes
label_text(sentences, spans, numbers, always) -> "Speaker N: ..." lines, or plain text for one voice
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models-diar"
SEG = MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMB = MODELS / "nemo_en_titanet_small.onnx"
THREADS = int(os.environ.get("DIAR_THREADS", "2"))
THRESHOLD = float(os.environ.get("DIAR_THRESHOLD", "0.5"))  # clustering cut; higher = fewer speakers
NEW_MIN_S = float(os.environ.get("DIAR_NEW_MIN_S", "3.0"))   # shortest sentence that may start a new speaker
SAME_VOICE = float(os.environ.get("DIAR_SAME", "0.42"))                                            # cosine to reuse a voice from earlier in the call

_LOCK = threading.Lock()
_SD = None
_EXT = None


def _models():
    global _SD, _EXT
    import sherpa_onnx as so
    if _SD is None:
        cfg = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEG)),
                num_threads=THREADS),
            embedding=so.SpeakerEmbeddingExtractorConfig(model=str(EMB), num_threads=THREADS),
            clustering=so.FastClusteringConfig(num_clusters=-1, threshold=THRESHOLD),
            min_duration_on=0.3, min_duration_off=0.5)
        if not cfg.validate():
            raise RuntimeError("diarization config invalid (models missing?)")
        _SD = so.OfflineSpeakerDiarization(cfg)
        _EXT = so.SpeakerEmbeddingExtractor(
            so.SpeakerEmbeddingExtractorConfig(model=str(EMB), num_threads=THREADS))
    return _SD, _EXT


def diarize(audio: np.ndarray) -> list[tuple[float, float, int]]:
    """audio: float32 mono 16 kHz. Returns sorted (start_s, end_s, cluster)."""
    with _LOCK:
        sd, _ = _models()
        result = sd.process(np.ascontiguousarray(audio, dtype=np.float32)).sort_by_start_time()
    return [(float(r.start), float(r.end), int(r.speaker)) for r in result]


def _voice(audio: np.ndarray, spans) -> np.ndarray:
    _, ext = _models()
    stream = ext.create_stream()
    for s, e, _ in spans:
        stream.accept_waveform(16000, audio[int(s * 16000):int(e * 16000)])
    stream.input_finished()
    v = np.array(ext.compute(stream), dtype=np.float32)
    return v / (np.linalg.norm(v) or 1.0)


def label_take(audio: np.ndarray, sentences, voices: "CallVoices", always: bool = False, words=None) -> str:
    """Embed each sentence, match it to the call's voices (new voice if none is close), then label.
    Under 0.6 s: borrow the previous speaker. Under NEW_MIN_S: may only join a known voice (closest),
    never start a new one: a short "Okay." gives a noisy voiceprint (real take 15:16 made a false Speaker 3)."""
    # Two passes: long sentences first decide who is in the take; short ones then join the closest voice.
    # (Real take 15:23: a first "Listo." became Speaker 1 and stole later short replies.)
    # Whisper sentence times can include silence (a 1-word "Thank you." spanned >3 s and made a false speaker):
    # with word times, a sentence's length is from its first to its last word.
    if words:
        tight = []
        for ss, se, tx in sentences:
            ws = [w for w in words if ss - 0.3 <= (w[0] + w[1]) / 2 <= se + 0.3]
            tight.append((ws[0][0], ws[-1][1], tx) if ws else (ss, se, tx))
        sentences = tight
    who: list = [None] * len(sentences)
    before = len(voices.voices)
    with _LOCK:
        for long_pass in (True, False):
            for i, (s, e, _) in enumerate(sentences):
                if who[i] is not None or (e - s >= NEW_MIN_S) != long_pass or e - s < 0.6:
                    continue
                who[i] = voices.match(_voice(audio, [(s, e, 0)]), allow_new=long_pass or not voices.voices)
    # Numbers follow who spoke first in the take, not which long sentence came first (real take 16:04:
    # Leo spoke first but his sister's long sentence made her Speaker 1). Only voices new in this take move.
    new = [i for i in range(before, len(voices.voices))]
    order = []
    for w in who:
        if w is not None and w >= before and w not in order:
            order.append(w)
    order += [i for i in new if i not in order]
    remap = {old: before + k for k, old in enumerate(order)}
    if any(k != v for k, v in remap.items()):
        moved = [voices.voices[old] for old in order]
        voices.voices[before:] = moved
        who = [remap.get(w, w) if w is not None else None for w in who]
    last = next((w for w in who if w is not None), 0)
    if words and voices.voices:
        return _label_words(audio, sentences, who, last, voices, always, words)
    spans = []
    for i, (s, e, _) in enumerate(sentences):
        last = who[i] if who[i] is not None else last
        spans.append((s, e, last))
    return label_text(sentences, spans, {n: n + 1 for n in range(len(voices.voices))}, always)


WIN_S, HOP_S, MIN_RUN_S = 1.5, 0.5, 1.2


def _label_words(audio, sentences, who, first, voices, always, words) -> str:
    """Speaker changes inside a Whisper sentence: 1.5 s voice windows every 0.5 s pick the closest known
    voice for each word; runs under 0.8 s are absorbed (one voice window is too noisy to trust alone)."""
    sent_label, last = [], first
    for i in range(len(sentences)):
        last = who[i] if who[i] is not None else last
        sent_label.append(last)
    lab = []
    with _LOCK:
        def home(w):  # the sentence nearest the word (word and sentence clocks differ slightly)
            mid = (w[0] + w[1]) / 2
            return min(range(len(sentences)), key=lambda i: max(sentences[i][0] - mid, 0, mid - sentences[i][1]))
        homes = [home(w) for w in words]
        for si, ((ss, se, _), sl) in enumerate(zip(sentences, sent_label)):
            ws = [w for w, h in zip(words, homes) if h == si]
            if se - ss < 2 * WIN_S:
                lab += [[w, sl] for w in ws]
                continue
            cents, labs = [], []
            t = ss
            while t + WIN_S <= se + 1e-6:
                v = _voice(audio, [(t, t + WIN_S, 0)])
                labs.append(voices.nearest(v)); cents.append(t + WIN_S / 2)
                t += HOP_S
            for w in ws:
                mid = (w[0] + w[1]) / 2
                j = min(range(len(cents)), key=lambda k: abs(cents[k] - mid))
                lab.append([w, labs[j]])
    seen, uniq = set(), []          # a word Whisper put in two sentences counts once
    for w, l in sorted(lab, key=lambda x: x[0][0]):
        if (w[0], w[2]) not in seen:
            seen.add((w[0], w[2])); uniq.append([w, l])
    changed = True                  # absorb short runs into the run before (or after, at the start)
    while changed:
        changed = False
        runs, i = [], 0
        while i < len(uniq):
            j = i
            while j + 1 < len(uniq) and uniq[j + 1][1] == uniq[i][1]:
                j += 1
            runs.append((i, j)); i = j + 1
        if len(runs) < 2:
            break
        for k, (i, j) in enumerate(runs):
            if uniq[j][0][1] - uniq[i][0][0] < MIN_RUN_S:
                to = uniq[runs[k - 1][1]][1] if k > 0 else uniq[runs[k + 1][0]][1]
                for x in range(i, j + 1):
                    uniq[x][1] = to
                changed = True
                break
    spans = [(w[0], w[1], l) for w, l in uniq]
    return label_text([(w[0], w[1], w[2]) for w, _ in uniq], spans,
                      {n: n + 1 for n in range(len(voices.voices))}, always)


class CallVoices:
    """Voices heard in one call. Never saved; forget() at hang-up."""

    def __init__(self):
        self.voices: list[np.ndarray] = []
        self.log: list = []

    def forget(self) -> None:
        self.voices = []

    def nearest(self, v: np.ndarray) -> int:
        return int(np.argmax([float(v @ k) for k in self.voices]))

    def match(self, v: np.ndarray, allow_new: bool = True) -> int:
        """0-based index of the closest voice, adding a new one if none reaches SAME_VOICE."""
        sims = [float(v @ k) for k in self.voices]
        self.log.append([round(x, 2) for x in sims])   # for tuning on real voices (pad.log)
        if sims and (max(sims) >= SAME_VOICE or not allow_new):
            i = int(np.argmax(sims))
            k = self.voices[i] * 0.8 + v * 0.2
            self.voices[i] = k / (np.linalg.norm(k) or 1.0)
            return i
        self.voices.append(v)
        return len(self.voices) - 1

    def numbers(self, audio: np.ndarray, spans) -> dict[int, int]:
        """Map this take's clusters to call-wide speaker numbers (1-based), in first-speaking order."""
        order: list[int] = []
        for _, _, c in spans:
            if c not in order:
                order.append(c)
        out: dict[int, int] = {}
        with _LOCK:
            for c in order:
                v = _voice(audio, [x for x in spans if x[2] == c])
                sims = [float(v @ k) for k in self.voices]
                taken = set(out.values())
                best = max((i for i in range(len(sims)) if i + 1 not in taken),
                           key=lambda i: sims[i], default=None)
                if best is not None and sims[best] >= SAME_VOICE:
                    out[c] = best + 1
                    self.voices[best] = self.voices[best] * 0.7 + v * 0.3
                    self.voices[best] /= np.linalg.norm(self.voices[best]) or 1.0
                else:
                    self.voices.append(v)
                    out[c] = len(self.voices)
        return out


def _who(start: float, end: float, spans) -> int | None:
    cover: dict[int, float] = {}
    for s, e, c in spans:
        o = min(end, e) - max(start, s)
        if o > 0:
            cover[c] = cover.get(c, 0.0) + o
    if not cover:  # nothing overlaps: nearest span
        mid = (start + end) / 2
        near = min(spans, key=lambda x: min(abs(mid - x[0]), abs(mid - x[1])), default=None)
        return near[2] if near else None
    return max(cover, key=cover.get)


def label_text(sentences, spans, numbers: dict[int, int] | None = None, always: bool = False) -> str:
    """sentences: [(start, end, text)]. Neighbouring sentences of one speaker merge into one turn."""
    numbers = numbers or {}
    turns: list[list] = []
    for s, e, text in sentences:
        text = text.strip()
        if not text:
            continue
        c = _who(s, e, spans)
        n = numbers.get(c, (c + 1) if c is not None else None)
        if turns and turns[-1][0] == n:
            turns[-1][1] += " " + text
        else:
            turns.append([n, text])
    if not turns:
        return ""
    if len({n for n, _ in turns}) <= 1 and not always:
        return " ".join(t for _, t in turns)
    return "\n".join(f"Speaker {n}: {t}" if n else t for n, t in turns)
