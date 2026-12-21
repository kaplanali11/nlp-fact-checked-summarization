"""
Rol: K3 - Seq2Seq Model Uzmani
Gorev: Egitilmis mT5-small + LoRA modeli ile farkli uzunluk ve dekoder stratejilerinde
       (Greedy, Beam Search, Top-p Sampling) soyutlayici ozet uretimi,
       Hafta 12 hizlandirma (merge_and_unload + inference_mode) ve K4/K5 entegrasyonu.

K4 & K5 Entegrasyon Sozlesmesi:
    summarizer = TurkishT5Summarizer(adapter_path="...", merge_adapter=True)  # hizli demo modu
    ozet = summarizer.summarize(metin)                                        # K4/K5 uyumlu -> str
    ozet = summarizer.summarize(metin, length_mode="orta", decoding_strategy="beam")
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_MODEL = "ozcangundes/mt5-small-turkish-summarization"
V2_BASE_MODEL = "csebuetnlp/mT5_multilingual_XLSum"
DEFAULT_LOCAL_ADAPTER = Path(__file__).resolve().parents[2] / "models" / "k3_lora_adapter"
_WS_RE = re.compile(r"\s+")


def _clean_ws(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip())


def _detect_base_model_from_adapter(adapter_path: Optional[str], fallback: str) -> str:
    """Adaptorun adapter_config.json dosyasindan egitildigi baz modeli otomatik okur (v1 / v2 uyumu)."""
    if not adapter_path:
        return fallback
    cfg_file = Path(adapter_path) / "adapter_config.json"
    if cfg_file.exists():
        try:
            base = json.loads(cfg_file.read_text(encoding="utf-8")).get("base_model_name_or_path")
            if base:
                return str(base)
        except Exception:
            pass
    elif "/" in adapter_path and not Path(adapter_path).exists():
        try:
            from huggingface_hub import hf_hub_download

            dl = hf_hub_download(repo_id=adapter_path, filename="adapter_config.json")
            base = json.loads(Path(dl).read_text(encoding="utf-8")).get("base_model_name_or_path")
            if base:
                return str(base)
        except Exception:
            pass
    return fallback

# Farkli uzunluk profilleri (token cinsinden yaklasik hedefler)
LENGTH_PRESETS: Dict[str, Dict[str, float | int]] = {
    "kisa": {   # Tek cumlelik haber spotu (~15-25 kelime, TR-News dogal dagilimi)
        "min_length": 15,
        "max_length": 64,
        "length_penalty": 1.0,
        "num_beams": 4,
        "no_repeat_ngram_size": 2,
        "repetition_penalty": 1.2,
    },
    "orta": {   # Dengeli 1-2 cumle (~25-45 kelime, varsayilan K4/K5 modu)
        "min_length": 30,
        "max_length": 110,
        "length_penalty": 1.4,
        "num_beams": 4,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.8,
    },
    "uzun": {   # Kapsamli 2-3 cumle (~45-80 kelime, halusinasyon stres testi modu)
        "min_length": 50,
        "max_length": 150,
        "length_penalty": 2.0,
        "num_beams": 5,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 2.5,
    },
}

# Hafta 9: Dekoder stratejileri (Greedy vs. Beam Search vs. Beam+Kopyalama Kirici vs. Top-p Sampling)
DECODING_STRATEGIES: Dict[str, Dict[str, float | int | bool]] = {
    "greedy": {
        "num_beams": 1,
        "do_sample": False,
        "early_stopping": False,
    },
    "beam": {
        "num_beams": 4,
        "do_sample": False,
        "early_stopping": True,
    },
    "beam_no_copy": {
        "num_beams": 4,
        "do_sample": False,
        "encoder_no_repeat_ngram_size": 4,
        "early_stopping": True,
    },
    "sampling": {
        "num_beams": 1,
        "do_sample": True,
        "top_p": 0.9,
        "temperature": 0.7,
        "early_stopping": False,
    },
}


def resolve_adapter_path(adapter_path: Optional[str] = None) -> Optional[str]:
    """Adaptor yolunu cozer: acik parametre -> K3_ADAPTER_PATH -> models/k3_lora_adapter -> None."""
    if adapter_path:
        return adapter_path
    env_path = os.environ.get("K3_ADAPTER_PATH")
    if env_path:
        return env_path
    if (DEFAULT_LOCAL_ADAPTER / "adapter_config.json").exists():
        return str(DEFAULT_LOCAL_ADAPTER)
    return None


class TurkishT5Summarizer:
    def __init__(
        self,
        model_name: Optional[str] = None,
        adapter_path: Optional[str] = None,
        device: Optional[str] = None,
        max_input_length: int = 1024,
        merge_adapter: bool = False,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_input_length = max_input_length
        resolved_adapter = resolve_adapter_path(adapter_path)
        if model_name is None:
            model_name = _detect_base_model_from_adapter(resolved_adapter, BASE_MODEL)
        self.model_name = model_name

        print(f"[K3] Baz model yukleniyor: {model_name} ({self.device})")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as exc:
            print(f"[K3 UYARI] Fast tokenizer hatasi ({exc.__class__.__name__}), use_fast=False ile yukleniyor...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        self.adapter_path = resolved_adapter
        self.has_adapter = resolved_adapter is not None
        self.is_merged = False
        if self.has_adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, resolved_adapter)
            if merge_adapter:
                # Hafta 12 hizlandirma: LoRA katmanlarini baz agirliklara birlestirir (ekstra ileri gecis yukunu kaldirir)
                model = model.merge_and_unload()
                self.is_merged = True
                print(f"[K3] LoRA adaptoru baz modele birlestirildi (merge_and_unload): {resolved_adapter}")
            else:
                print(f"[K3] Egitilmis LoRA adaptoru aktif: {resolved_adapter}")
        else:
            print("[K3 UYARI] LoRA adaptoru verilmedi/bulunamadi -> sifir vurus (zero-shot) baz model kullaniliyor.")

        self.model = model.to(self.device).eval()

    def _build_gen_kwargs(
        self,
        length_mode: Optional[str] = None,
        decoding_strategy: Optional[str] = None,
        max_length: Optional[int] = None,
        min_length: Optional[int] = None,
        num_beams: Optional[int] = None,
        length_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        encoder_no_repeat_ngram_size: int = 0,
    ) -> Dict[str, float | int | bool]:
        if length_mode is not None:
            if length_mode not in LENGTH_PRESETS:
                raise ValueError(f"Gecersiz length_mode='{length_mode}'. Secenekler: {list(LENGTH_PRESETS)}")
            cfg: Dict[str, float | int | bool] = dict(LENGTH_PRESETS[length_mode])
        else:
            # Geriye donuk uyumluluk (Hafta 7-8 varsayilanlari)
            cfg = {
                "min_length": 20,
                "max_length": 128,
                "length_penalty": 1.0,
                "num_beams": 4,
                "no_repeat_ngram_size": 2,
                "repetition_penalty": 1.0,
            }

        if decoding_strategy is not None:
            if decoding_strategy not in DECODING_STRATEGIES:
                raise ValueError(
                    f"Gecersiz decoding_strategy='{decoding_strategy}'. Secenekler: {list(DECODING_STRATEGIES)}"
                )
            cfg.update(DECODING_STRATEGIES[decoding_strategy])

        overrides = {
            "max_length": max_length,
            "min_length": min_length,
            "num_beams": num_beams,
            "length_penalty": length_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "repetition_penalty": repetition_penalty,
        }
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
        if encoder_no_repeat_ngram_size > 0:
            cfg["encoder_no_repeat_ngram_size"] = encoder_no_repeat_ngram_size

        # num_beams == 1 iken beam'e ozgu parametreleri temizle (transformers uyarisini onler)
        if int(cfg.get("num_beams", 1)) == 1:
            cfg.pop("early_stopping", None)
            cfg.pop("length_penalty", None)
        else:
            cfg.setdefault("early_stopping", True)
        return cfg

    def summarize(
        self,
        text: str,
        max_length: Optional[int] = None,
        min_length: Optional[int] = None,
        length_mode: Optional[str] = None,
        decoding_strategy: Optional[str] = None,
        use_adapter: bool = True,
        num_beams: Optional[int] = None,
        length_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        encoder_no_repeat_ngram_size: int = 0,
    ) -> str:
        """Tek metin ozetler. K4 `summarize_and_verify(summarizer, text, ...)` ile tam uyumludur."""
        if not text or not text.strip():
            return ""
        return self.summarize_batch(
            [text],
            max_length=max_length,
            min_length=min_length,
            length_mode=length_mode,
            decoding_strategy=decoding_strategy,
            use_adapter=use_adapter,
            num_beams=num_beams,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
            encoder_no_repeat_ngram_size=encoder_no_repeat_ngram_size,
            batch_size=1,
        )[0]

    def summarize_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 8,
        max_length: Optional[int] = None,
        min_length: Optional[int] = None,
        length_mode: Optional[str] = None,
        decoding_strategy: Optional[str] = None,
        use_adapter: bool = True,
        num_beams: Optional[int] = None,
        length_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        encoder_no_repeat_ngram_size: int = 0,
    ) -> List[str]:
        """Coklu metinleri GPU'da toplu (batch) ozetler (inference_mode ile hizli)."""
        if self.is_merged and not use_adapter:
            raise ValueError("merge_adapter=True ile birlestirilen modelde use_adapter=False kullanilamaz.")

        gen_cfg = self._build_gen_kwargs(
            length_mode=length_mode,
            decoding_strategy=decoding_strategy,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
            encoder_no_repeat_ngram_size=encoder_no_repeat_ngram_size,
        )
        outputs: List[str] = []
        clean_texts = [_clean_ws(t) for t in texts]
        for start in range(0, len(clean_texts), batch_size):
            batch = clean_texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                max_length=self.max_input_length,
                padding=True,
                truncation=True,
            ).to(self.device)
            with torch.inference_mode():
                if self.has_adapter and not self.is_merged and not use_adapter:
                    with self.model.disable_adapter():
                        ids = self.model.generate(**inputs, **gen_cfg)
                else:
                    ids = self.model.generate(**inputs, **gen_cfg)
            outputs.extend(self.tokenizer.batch_decode(ids, skip_special_tokens=True))
        return [o.strip() for o in outputs]

    def benchmark_latency(
        self,
        texts: Sequence[str],
        batch_size: int = 1,
        **summarize_kwargs,
    ) -> Dict[str, float]:
        """Hafta 12: Ozet basina ortalama yanit suresini (ms) ve hizi (ozet/sn) olcer."""
        if not texts:
            return {"n": 0, "total_sec": 0.0, "avg_ms": 0.0, "summaries_per_sec": 0.0}
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.summarize_batch(texts, batch_size=batch_size, **summarize_kwargs)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return {
            "n": len(texts),
            "total_sec": round(elapsed, 3),
            "avg_ms": round(1000.0 * elapsed / len(texts), 1),
            "summaries_per_sec": round(len(texts) / max(elapsed, 1e-6), 2),
        }

    def summarize_best_of_n(
        self,
        text: str,
        verifier: Any = None,
        n_candidates: int = 4,
        length_mode: str = "orta",
        use_adapter: bool = True,
    ) -> Dict[str, Any]:
        """
        Canli Juri / Google Haber Demosu Modu (K3 + K4 Ortak Secici):
        Tek geciste `n_candidates` farkli aday ozet uretir; sayi sadakati (%100), K4 NLI sadakat skoru
        ve dogal soyutlama (ilk cumleyi kopyalamama) kriterlerine gore EN IYI adayi secer.
        """
        from .curate_dataset import compute_pair_quality

        clean_src = _clean_ws(text)
        if not clean_src:
            return {"summary": "", "candidates": []}

        gen_cfg = self._build_gen_kwargs(length_mode=length_mode, decoding_strategy="beam")
        beams = max(int(gen_cfg.get("num_beams", 4)), n_candidates + 1)
        gen_cfg["num_beams"] = beams
        gen_cfg["num_return_sequences"] = n_candidates

        inputs = self.tokenizer(
            [clean_src],
            return_tensors="pt",
            max_length=self.max_input_length,
            truncation=True,
        ).to(self.device)
        with torch.inference_mode():
            if self.has_adapter and not self.is_merged and not use_adapter:
                with self.model.disable_adapter():
                    ids = self.model.generate(**inputs, **gen_cfg)
            else:
                ids = self.model.generate(**inputs, **gen_cfg)

        raw_cands = [c.strip() for c in self.tokenizer.batch_decode(ids, skip_special_tokens=True) if c.strip()]
        # Tekillestir (sirayi koruyarak)
        cands = list(dict.fromkeys(raw_cands)) or [""]

        scored: List[Dict[str, Any]] = []
        for cand in cands:
            q = compute_pair_quality(clean_src, cand)
            num_ok = bool(q.get("numbers_faithful", True))
            novel3 = float(q.get("novel_3gram", 0.0))
            lead1_jac = float(q.get("lead1_jaccard", 1.0))

            rep = verifier.verify(clean_src, cand) if verifier is not None else None
            if rep is not None and rep.results:
                nli_faith = float(rep.faithfulness_score)
                mean_ent = sum(r.entailment for r in rep.results) / len(rep.results)
            else:
                nli_faith = 1.0 if num_ok else 0.0
                mean_ent = float(q.get("unigram_recall", 0.5))

            # Puanlama: 1) Sayi sadakati ve NLI sadakati en baskin, 2) Esit sadakatte dogal soyutlama secilir
            abstractive_reward = min(novel3, 0.70) * 0.25 - max(0.0, lead1_jac - 0.60) * 0.25
            total_score = (2.0 if num_ok else 0.0) + (1.5 * nli_faith) + (0.4 * mean_ent) + abstractive_reward
            scored.append({
                "summary": cand,
                "score": round(total_score, 4),
                "numbers_faithful": num_ok,
                "nli_faithfulness": round(100 * nli_faith, 1),
                "mean_entailment": round(mean_ent, 3),
                "novel_3gram_pct": round(100 * novel3, 1),
                "lead1_jaccard_pct": round(100 * lead1_jac, 1),
                "report": rep,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        best = scored[0]
        return {**best, "candidates": scored}


if __name__ == "__main__":
    import sys

    summarizer = TurkishT5Summarizer(adapter_path=sys.argv[1] if len(sys.argv) > 1 else None)
    test_text = (
        "Dokuz Eylül Üniversitesi Rektörlüğü, Tınaztepe Yerleşkesi bünyesinde ileri teknoloji ve yapay zeka "
        "araştırma merkezinin temellerinin atıldığını duyurdu. Merkezin inşaatının önümüzdeki ay başlayacağı "
        "ve 2027 yılı sonunda tamamlanarak faaliyete geçeceği bildirildi. Proje kapsamında lisansüstü "
        "araştırmacılara ve mühendislik öğrencilerine özel laboratuvar tahsisi yapılacağı açıklandı. "
        "Açılış protokolüne yalnızca mühendislik fakültesi öğretim üyeleri ve sanayi temsilcileri davet edildi."
    )
    for strat in ("greedy", "beam", "beam_no_copy"):
        print(f"\n--- [{strat.upper()}] ---")
        print(summarizer.summarize(test_text, length_mode="orta", decoding_strategy=strat))
