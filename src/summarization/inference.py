"""
Rol: K3 - Seq2Seq Model Uzmani
Gorev: Egitilmis mT5-small + LoRA modeli ile farkli uzunluk modlarinda soyutlayici ozet uretimi
       ve K4 (NLI Guardrail) / K5 (Streamlit UI) entegrasyonu.

K4 & K5 Entegrasyon Sozlesmesi:
    summarizer = TurkishT5Summarizer(adapter_path="...")   # veya K3_ADAPTER_PATH ortam degiskeni / models/k3_lora_adapter
    ozet = summarizer.summarize(metin)                     # K4 pipeline.summarize_and_verify ile birebir uyumlu -> str
    ozet_uzun = summarizer.summarize(metin, length_mode="uzun")
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_MODEL = "ozcangundes/mt5-small-turkish-summarization"
DEFAULT_LOCAL_ADAPTER = Path(__file__).resolve().parents[2] / "models" / "k3_lora_adapter"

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
    "uzun": {   # Kapsamli 2-3 cumle (~45-80 kelime, Hafta 7 halusinasyon stres testi modu)
        "min_length": 50,
        "max_length": 150,
        "length_penalty": 2.0,
        "num_beams": 5,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 2.5,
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
        model_name: str = BASE_MODEL,
        adapter_path: Optional[str] = None,
        device: Optional[str] = None,
        max_input_length: int = 1024,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_input_length = max_input_length
        self.model_name = model_name
        resolved_adapter = resolve_adapter_path(adapter_path)

        print(f"[K3] Baz model yukleniyor: {model_name} ({self.device})")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as exc:
            print(f"[K3 UYARI] Fast tokenizer hatasi ({exc.__class__.__name__}), use_fast=False ile yukleniyor...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        self.adapter_path = resolved_adapter
        self.has_adapter = resolved_adapter is not None
        if self.has_adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, resolved_adapter)
            print(f"[K3] Egitilmis LoRA adaptoru aktif: {resolved_adapter}")
        else:
            print("[K3 UYARI] LoRA adaptoru verilmedi/bulunamadi -> sifir vurus (zero-shot) baz model kullaniliyor.")

        self.model = model.to(self.device).eval()

    def _build_gen_kwargs(
        self,
        length_mode: Optional[str] = None,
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
            cfg = dict(LENGTH_PRESETS[length_mode])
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
        cfg["early_stopping"] = True
        return cfg

    def summarize(
        self,
        text: str,
        max_length: Optional[int] = None,
        min_length: Optional[int] = None,
        length_mode: Optional[str] = None,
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
        use_adapter: bool = True,
        num_beams: Optional[int] = None,
        length_penalty: Optional[float] = None,
        no_repeat_ngram_size: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        encoder_no_repeat_ngram_size: int = 0,
    ) -> List[str]:
        """Coklu metinleri GPU'da toplu (batch) ozetler (K4/K2 test seti uretimi icin hizli)."""
        gen_cfg = self._build_gen_kwargs(
            length_mode=length_mode,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
            encoder_no_repeat_ngram_size=encoder_no_repeat_ngram_size,
        )
        outputs: List[str] = []
        clean_texts = [t.strip() for t in texts]
        for start in range(0, len(clean_texts), batch_size):
            batch = clean_texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                max_length=self.max_input_length,
                padding=True,
                truncation=True,
            ).to(self.device)
            with torch.no_grad():
                if self.has_adapter and not use_adapter:
                    with self.model.disable_adapter():
                        ids = self.model.generate(**inputs, **gen_cfg)
                else:
                    ids = self.model.generate(**inputs, **gen_cfg)
            outputs.extend(self.tokenizer.batch_decode(ids, skip_special_tokens=True))
        return [o.strip() for o in outputs]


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
    for mode in ("kisa", "orta", "uzun"):
        print(f"\n--- [{mode.upper()}] ---")
        print(summarizer.summarize(test_text, length_mode=mode))
