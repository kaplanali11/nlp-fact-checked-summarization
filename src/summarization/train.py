"""
Rol: K3 - Seq2Seq Model Uzmani (Hafta 8)
Gorev: mT5-small Turkce ozetleme modelini K1'in temiz TR-News verisiyle LoRA (PEFT) ile fine-tune etmek.

Veri sozlesmesi (K1, main dali: src/utils/cleaning.py):
    train_clean.csv / val_clean.csv / test_clean.csv, sutunlar: clean_text, clean_summary
Hedef uzunluk 128 token. Giris uzunlugu: 512 / 768 / 1024 adaylari arasindan
veriye gore otomatik secilebilir (bkz. choose_max_input_length).

Notebook disindan da calisir:
    python src/summarization/train.py --data-dir data --output-dir runs/k3 --max-train-samples 100
"""
from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
from typing import Optional, Sequence, Union

import pandas as pd
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

BASE_MODEL = "ozcangundes/mt5-small-turkish-summarization"
SPLIT_FILES = {"train": "train_clean.csv", "val": "val_clean.csv", "test": "test_clean.csv"}
TEXT_COL, SUMMARY_COL = "clean_text", "clean_summary"  # K1 sutun adlari
INPUT_CANDIDATES = (512, 768, 1024)


# ----------------------------------------------------------------------------- VERI
def read_split(data_dir: Union[str, Path], split: str) -> pd.DataFrame:
    path = Path(data_dir) / SPLIT_FILES[split]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {TEXT_COL, SUMMARY_COL} - set(df.columns)
    if missing:
        raise ValueError(f"{path} icinde eksik sutunlar: {sorted(missing)}")
    return df


def choose_max_input_length(
    tokenizer,
    df: pd.DataFrame,
    candidates: Sequence[int] = INPUT_CANDIDATES,
    coverage_target: float = 95.0,
    sample: int = 2000,
    seed: int = 42,
) -> int:
    """
    Maliyet/kapsama dengesi: kaynak metinlerin >= %coverage_target'ini kirpmadan
    alan EN KISA adayi secer. Hicbiri yetmezse en buyugu doner.
    Tabloyu yazdirir (rapor icin kullanilabilir).
    """
    s = df.sample(min(sample, len(df)), random_state=seed)[TEXT_COL].tolist()
    lens = pd.Series([len(x) for x in tokenizer(s, add_special_tokens=True)["input_ids"]])
    print(f"Kaynak token uzunlugu: ort={lens.mean():.0f} medyan={lens.median():.0f} p90={lens.quantile(.9):.0f}")
    chosen = None
    for c in candidates:
        cov = (lens <= c).mean() * 100
        print(f"  max_input_length={c:<5} kapsama=%{cov:.1f}")
        if chosen is None and cov >= coverage_target:
            chosen = c
    chosen = chosen or max(candidates)
    print(f"-> Secilen max_input_length = {chosen}")
    return chosen


def build_tokenized(df: pd.DataFrame, tokenizer, n: Optional[int], max_in: int, max_out: int, seed: int) -> Dataset:
    """n: alt kume boyutu (None = tamami). Sadece secilen satirlar tokenize edilir."""
    if n is not None and n < len(df):
        df = df.sample(n, random_state=seed)
    ds = Dataset.from_pandas(df[[TEXT_COL, SUMMARY_COL]].reset_index(drop=True))

    def tok(batch):
        enc = tokenizer(batch[TEXT_COL], max_length=max_in, truncation=True)
        enc["labels"] = tokenizer(text_target=batch[SUMMARY_COL], max_length=max_out, truncation=True)["input_ids"]
        return enc

    return ds.map(tok, batched=True, remove_columns=[TEXT_COL, SUMMARY_COL], desc="Tokenize")


# ----------------------------------------------------------------------------- MODEL
def setup_lora_model(base_model, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    """mT5 attention projeksiyonlarina (q,k,v,o) LoRA ekler."""
    from peft import LoraConfig, TaskType, get_peft_model

    cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q", "k", "v", "o"],
    )
    model = get_peft_model(base_model, cfg)
    model.print_trainable_parameters()
    return model


def run_training(
    data_dir: str,
    output_dir: str,
    max_train_samples: Optional[int] = 100,
    max_eval_samples: int = 500,
    max_input_length: Union[int, str] = "auto",
    max_target_length: int = 128,
    num_train_epochs: float = 1.0,
    per_device_batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 5e-4,
    precision: str = "fp32",  # "fp32" (onerilen: mT5 fp16'da NaN'a meyilli, T4'te bf16 yok) | "fp16"
    save_steps: int = 500,
    eval_steps: int = 500,
    save_total_limit: int = 2,
    lora_r: int = 16,
    lora_alpha: int = 32,
    resume: bool = True,
    skip_if_done: bool = True,
    seed: int = 42,
    model_name: str = BASE_MODEL,
):
    """Egitimi calistirir; output_dir'de checkpoint varsa kaldigi yerden devam eder."""
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    final_dir = str(Path(output_dir) / "final_adapter")
    if skip_if_done and (Path(final_dir) / "adapter_config.json").exists():
        print(f"Bu egitim zaten tamamlanmis, tekrar egitilmiyor: {final_dir}\n"
              "(Yeniden egitmek icin final_adapter klasorunu sil ya da skip_if_done=False ver.)")
        return final_dir
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    train_df, val_df = read_split(data_dir, "train"), read_split(data_dir, "val")
    if max_input_length == "auto":
        max_input_length = choose_max_input_length(tokenizer, train_df, seed=seed)
    print(f"max_input_length={max_input_length} | max_target_length={max_target_length}")

    train_ds = build_tokenized(train_df, tokenizer, max_train_samples, max_input_length, max_target_length, seed)
    eval_ds = build_tokenized(val_df, tokenizer, max_eval_samples, max_input_length, max_target_length, seed)
    print(f"Egitim: {len(train_ds):,} | Dogrulama: {len(eval_ds):,}")

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)  # fp32 yuklenir (LoRA + AMP icin guvenli)
    model = setup_lora_model(model, lora_r, lora_alpha)

    steps_per_epoch = max(1, len(train_ds) // (per_device_batch_size * gradient_accumulation_steps))
    arg_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size * 2,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        lr_scheduler_type="linear",
        weight_decay=0.0,
        fp16=(precision == "fp16"),
        bf16=False,
        group_by_length=True,  # K1 ile ayni fikir: benzer uzunluklari ayni batch'e koy
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        logging_steps=max(1, min(25, steps_per_epoch)),
        report_to="none",
        seed=seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,  # PEFT sarmalayicisi imzayi gizler; sutunlar zaten temiz
    )
    # transformers surumleri arasi uyumluluk: yeni surumde warmup_ratio kalktı (warmup_steps<1 = oran)
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "warmup_ratio" in params:
        arg_kwargs["warmup_ratio"] = 0.03
    else:
        arg_kwargs["warmup_steps"] = 0.03
    if "group_by_length" not in params and "train_sampling_strategy" in params:
        arg_kwargs["train_sampling_strategy"] = "group_by_length"  # yeni surumdeki karsiligi
    for k in [k for k in arg_kwargs if k not in params]:
        print(f"[K3 UYARI] Bu transformers surumunde '{k}' yok, atlandi.")
        arg_kwargs.pop(k)
    args = Seq2SeqTrainingArguments(**arg_kwargs)
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8)
    kw = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collator)
    # transformers surumune gore tokenizer / processing_class
    if "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters:
        kw["processing_class"] = tokenizer
    else:
        kw["tokenizer"] = tokenizer
    trainer = Seq2SeqTrainer(**kw)

    last_ckpt = get_last_checkpoint(output_dir) if resume else None
    print(f"Checkpoint'ten devam: {last_ckpt}" if last_ckpt else "Sifirdan basliyor.")
    trainer.train(resume_from_checkpoint=last_ckpt)

    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    # Egitim gunlugu + calisma ozeti (Drive'da kalir; rapor/grafik icin)
    import json
    with open(Path(output_dir) / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, ensure_ascii=False, indent=1)
    with open(Path(output_dir) / "run_info.json", "w", encoding="utf-8") as f:
        json.dump({"model": model_name, "train_samples": len(train_ds), "eval_samples": len(eval_ds),
                   "max_input_length": max_input_length, "max_target_length": max_target_length,
                   "epochs": num_train_epochs, "batch": per_device_batch_size,
                   "grad_accum": gradient_accumulation_steps, "lr": learning_rate, "precision": precision,
                   "lora_r": lora_r, "lora_alpha": lora_alpha, "global_step": trainer.state.global_step},
                  f, ensure_ascii=False, indent=1)
    print(f"LoRA agirliklari kaydedildi: {final_dir}")
    return final_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="K3 LoRA fine-tuning")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="runs/k3_lora")
    p.add_argument("--max-train-samples", type=int, default=100, help="0 = tum veri")
    p.add_argument("--max-input-length", default="auto")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    a = p.parse_args()
    mil = a.max_input_length if a.max_input_length == "auto" else int(a.max_input_length)
    run_training(
        a.data_dir, a.output_dir, a.max_train_samples or None,
        max_input_length=mil, num_train_epochs=a.epochs, precision=a.precision,
    )
