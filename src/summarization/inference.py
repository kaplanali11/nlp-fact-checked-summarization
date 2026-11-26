"""
Rol: K3 - Seq2Seq Model Uzmani
Gorev: Turkce mT5 ozetleme modeli ile soyutlayici ozet (Hafta 6-7 sifir vurus, Hafta 8 LoRA ile fine-tune).

adapter_path verilirse egitilmis LoRA agirliklari yuklenir. Ayni nesne ile
`use_adapter=False` diyerek "egitim oncesi" (sifir vurus) cikti da alinabilir.
"""
from typing import Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_MODEL = "ozcangundes/mt5-small-turkish-summarization"


class TurkishT5Summarizer:
    def __init__(self, model_name: str = BASE_MODEL, adapter_path: Optional[str] = None,
                 device: Optional[str] = None, max_input_length: int = 1024):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_input_length = max_input_length
        print(f"[K3] Model yukleniyor: {model_name} ({self.device})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.has_adapter = adapter_path is not None
        if self.has_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
            print(f"[K3] LoRA adaptoru yuklendi: {adapter_path}")
        self.model = model.to(self.device).eval()

    def summarize(self, text: str, max_length: int = 128, min_length: int = 20,
                  use_adapter: bool = True, num_beams: int = 4, no_repeat_ngram_size: int = 2) -> str:
        # Hafta 7 ile ayni cikarim ayarlari (adil karsilastirma): on ek yok, beam=4, no_repeat=2
        inputs = self.tokenizer(text.strip(), return_tensors="pt",
                                max_length=self.max_input_length, truncation=True).to(self.device)
        gen = dict(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_length=max_length, min_length=min_length, num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size, early_stopping=True,
        )
        with torch.no_grad():
            if self.has_adapter and not use_adapter:
                with self.model.disable_adapter():
                    ids = self.model.generate(**gen)
            else:
                ids = self.model.generate(**gen)
        return self.tokenizer.decode(ids[0], skip_special_tokens=True)


if __name__ == "__main__":
    import sys
    summarizer = TurkishT5Summarizer(adapter_path=sys.argv[1] if len(sys.argv) > 1 else None)
    test_text = ("Dokuz Eylül Üniversitesi Rektörlüğü, Tınaztepe Yerleşkesi bünyesinde yeni yapay zeka "
                 "araştırma merkezi açılacağını duyurdu. İnşaat önümüzdeki ay başlayacak ve 2027 sonunda "
                 "tamamlanacak. Açılış törenine yalnızca mühendislik fakültesi öğretim üyeleri davet edildi.")
    print("\n--- TEST ÖZETİ ---")
    print(summarizer.summarize(test_text))
