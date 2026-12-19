"""K2 + K3 + K4. K5 can consume one JSON-ready result at a time.

Run from the repository root: python -m src.pipeline --help
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from threading import RLock
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("textrank", "from_scratch", "v1", "v2", "v2_best4")
LENGTHS = ("kisa", "orta", "uzun")
STRATEGIES = ("beam", "greedy", "sampling", "beam_no_copy")
BASES = {"v1": "ozcangundes/mt5-small-turkish-summarization",
         "v2": "csebuetnlp/mT5_multilingual_XLSum"}
# Shared inference is serialized: K4 caches the current article's embeddings.
_LOCK = RLock()


def _folder(name: str) -> Path:
    if name == "from_scratch":
        return Path(os.getenv("K3_SCRATCH_DIR") or ROOT / "models/from_scratch")
    return Path(os.getenv(f"K3_{name.upper()}_DIR") or ROOT / f"models/k3_{name}_lora_adapter")


def _check_files(name: str) -> Path:
    folder = _folder(name)
    required = (("vocab.json", "idf.json", "model_mlp.npz") if name == "from_scratch"
                else ("adapter_config.json", "adapter_model.safetensors"))
    missing = [f for f in required if not (folder / f).is_file() or not (folder / f).stat().st_size]
    if missing:
        raise FileNotFoundError(f"{folder}: eksik dosya: {', '.join(missing)}")
    if name in BASES:
        config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8-sig"))
        if config.get("base_model_name_or_path") != BASES[name]:
            raise ValueError(f"{name}: yanlış adaptör. Beklenen model: {BASES[name]}")
    return folder


def model_status() -> dict[str, str]:
    """File preflight only. Does not load models, use the network or test K4."""
    status = {"textrank": "ok"}
    for name in ("from_scratch", "v1", "v2"):
        try:
            _check_files(name)
            status[name] = "ok"
        except (OSError, ValueError) as exc:
            status[name] = str(exc)
    status["v2_best4"] = status["v2"]
    return status


@lru_cache(maxsize=2)
def _load_model(name: str, folder: Path):
    if name == "from_scratch":
        from .from_scratch.inference_from_scratch import FromScratchSummarizer
        return FromScratchSummarizer(artifacts_dir=str(folder))
    from .summarization.inference import TurkishT5Summarizer
    return TurkishT5Summarizer(model_name=BASES[name], adapter_path=str(folder))


def _verifier():
    from .guardrail import get_default_verifier
    return get_default_verifier()


def _parts(text, summarizer, chunker):
    """K1 hook: chunker(text, tokenizer, max_tokens) -> iterable[str | TextChunk]."""
    limit = summarizer.max_input_length
    tokenizer = summarizer.tokenizer
    raw = [text] if chunker is None else chunker(text, tokenizer, limit)
    if isinstance(raw, str):
        raise TypeError("chunker bir liste veya üreteç döndürmeli.")
    parts = []
    for item in raw:
        value = item if isinstance(item, str) else item.text
        value = " ".join(value.split())
        if not value:
            continue
        ids = tokenizer(value, add_special_tokens=True, truncation=False)["input_ids"]
        if len(ids) > limit:
            raise ValueError(f"Metin {len(ids)} token, sınır {limit}. K1 chunker gerekli.")
        parts.append(value)
    if not parts:
        raise ValueError("Metin parçaları boş.")
    return parts


def _summarize(source, name, length, count, title, strategy, verify, chunker, verifier):
    if name == "textrank":
        from .baseline import summarize_textrank
        return summarize_textrank(source, sentence_count=count), None, []
    if name == "v2_best4" and not verify:
        raise ValueError("v2_best4 için K4 doğrulaması gerekli.")
    key = "v2" if name == "v2_best4" else name
    model = _load_model(key, _check_files(key))
    if key == "from_scratch":
        return model.summarize(source, title=title, top_k=count), None, []

    parts = _parts(source, model, chunker)
    summaries, candidates = [], []
    report = None
    for part in parts:
        if name == "v2_best4":
            best = model.summarize_best_of_n(
                part, verifier=verifier if verifier is not None else _verifier(),
                n_candidates=4, length_mode=length,
            )
            summary = best["summary"]
            if len(parts) == 1:
                report = best.get("report")
                # K3's raw candidates contain Python VerificationReport objects.
                candidates = [{k: v for k, v in c.items() if k != "report"}
                              for c in best.get("candidates", [])]
        else:
            summary = model.summarize(part, length_mode=length, decoding_strategy=strategy)
        if not summary.strip():
            raise ValueError("K3 boş özet döndürdü.")
        summaries.append(summary.strip())
    # For multiple chunks, verify the joined result against the COMPLETE source.
    return " ".join(dict.fromkeys(summaries)), report, candidates


def iter_pipeline(text: str, models: Sequence[str] | str = ("textrank",), *,
                  length: str = "orta", verify: bool = True, reference: str | None = None,
                  sentence_count: int | None = None, title: str = "", strategy: str = "beam",
                  chunker=None, verifier=None) -> Iterator[dict]:
    """Run in selection order. Invalid requests raise; a model error affects only its own row."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Haber metni boş olamaz.")
    if reference is not None and not isinstance(reference, str):
        raise TypeError("Referans metin olmalı.")
    selected = [models] if isinstance(models, str) else list(models)
    if not selected or any(m not in MODELS for m in selected):
        raise ValueError(f"En az bir geçerli model seçin: {MODELS}")
    if length not in LENGTHS or strategy not in STRATEGIES:
        raise ValueError("Geçersiz uzunluk veya çözümleme stratejisi.")
    count = sentence_count if sentence_count is not None else LENGTHS.index(length) + 1
    if type(count) is not int or count < 1:
        raise ValueError("sentence_count pozitif bir tam sayı olmalı.")

    source = text.strip()
    for name in dict.fromkeys(selected):
        row = dict(model=name, ok=False, summary=None, report=None, candidates=[],
                   metrics=None, error=None)
        start = perf_counter()
        try:
            with _LOCK:
                summary, report, candidates = _summarize(
                    source, name, length, count, title, strategy, verify, chunker, verifier)
                if not summary or not summary.strip():
                    raise ValueError("Özet boş.")
                row.update(summary=summary, candidates=candidates)
                if verify:
                    if report is None:
                        checker = verifier if verifier is not None else _verifier()
                        report = checker.verify(source, summary)
                    if not report.results:
                        raise ValueError("K4 doğrulanabilir cümle bulamadı.")
                    row.update(report=report.to_dict(), summary=report.summary)
                if reference and reference.strip():
                    from .baseline import bleu_score, rouge_scores
                    row["metrics"] = {**rouge_scores(row["summary"], reference),
                                      "BLEU": bleu_score(row["summary"], reference)}
                row["ok"] = True
        except Exception as exc:
            # An unavailable adapter must not be silently replaced by zero-shot output.
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_s"] = round(perf_counter() - start, 3)
        yield row


def run_pipeline(text: str, models: Sequence[str] | str = ("textrank",), **kwargs) -> list[dict]:
    return list(iter_pipeline(text, models, **kwargs))


def main() -> int:
    parser = argparse.ArgumentParser(description="Türkçe haber özeti ve kaynak denetimi")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--file", type=Path)
    inputs.add_argument("--demo", action="store_true")
    inputs.add_argument("--check", action="store_true", help="Yalnızca yerel ağırlık dosyaları")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["textrank"])
    parser.add_argument("--length", choices=LENGTHS, default="orta")
    parser.add_argument("--strategy", choices=STRATEGIES, default="beam")
    parser.add_argument("--sentence-count", type=int)
    parser.add_argument("--title", default="")
    parser.add_argument("--reference")
    parser.add_argument("--no-verify", action="store_true", help="K4 olmadan çalıştır")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(model_status(), ensure_ascii=False, indent=2))
        return 0
    source = args.text
    if args.demo:
        source = ("İzmir'de yeni bir kütüphane açıldı. Kütüphanede 12 bin kitap bulunuyor. "
                  "Öğrenciler ücretsiz internet kullanabilecek. Kütüphane pazar günleri de açık olacak.")
    errors = False
    try:
        if args.file:
            source = args.file.read_text(encoding="utf-8-sig")
        rows = iter_pipeline(source, args.models, length=args.length, verify=not args.no_verify,
                             reference=args.reference, sentence_count=args.sentence_count,
                             title=args.title, strategy=args.strategy)
        # K3 prints loading notices. Keep CLI stdout usable as JSON Lines.
        output = sys.stdout
        with redirect_stdout(sys.stderr):
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                errors |= not row["ok"]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return int(errors)


if __name__ == "__main__":
    sys.exit(main())
