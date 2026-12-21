"""No remote model downloads. The miniature fixtures are not production weights."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import pipeline as p
from src.guardrail import GuardrailConfig, GuardrailVerifier

SOURCE = "İzmir'de kütüphane açıldı. Binlerce kitap var. Salonlar ücretsiz."


def checker():
    backend = Mock()
    backend.predict_proba.side_effect = lambda pairs: [(0.95, 0.05, 0.0)] * len(pairs)
    guard = GuardrailVerifier(GuardrailConfig(retriever="lexical"), backend=backend)
    guard.verify = Mock(wraps=guard.verify)
    return guard


@pytest.mark.parametrize("text", ["", "   ", None, 1])
def test_empty_input(text):
    with pytest.raises(ValueError):
        p.run_pipeline(text)


@pytest.mark.parametrize("options", [dict(models=[]), dict(models="fake"), dict(length="hi"),
                                     dict(strategy="unknown"), dict(sentence_count=0)])
def test_request_validation(options):
    with pytest.raises(ValueError):
        p.run_pipeline(SOURCE, **options)


def test_textrank_metrics_and_no_guard(monkeypatch):
    monkeypatch.setattr(p, "_verifier", lambda: pytest.fail("Unexpected K4 load"))
    r, = p.run_pipeline(SOURCE, "textrank", length="uzun", reference=SOURCE, verify=False)
    assert r["ok"] and r["summary"] == SOURCE and r["report"] is None
    assert r["metrics"] == pytest.approx(dict.fromkeys(["ROUGE-1","ROUGE-2","ROUGE-L","BLEU"], 1.0))


def test_k4_rules_and_serialization():
    guard = checker()
    r, = p.run_pipeline("İzmir'de kütüphane açıldı.", verifier=guard)
    assert r["ok"] and r["metrics"] is None and r["report"]["n_sentences"] == 1
    assert r["report"]["results"][0]["verdict"] == "entailment"
    json.dumps(r, allow_nan=False)


def test_missing_weights_do_not_stop_other_rows_or_use_zero_shot(tmp_path, monkeypatch):
    monkeypatch.setenv("K3_V2_DIR",str(tmp_path))
    monkeypatch.setattr(p, "_load_model", lambda *a: pytest.fail("unexpected loading"))
    it = p.iter_pipeline(SOURCE, ["v2", "textrank", "textrank"], verify=False)
    first = next(it)
    assert not first["ok"] and "adapter_config.json" in first["error"]
    assert next(it)["ok"] and list(it) == []


def test_wrong_adapter_rejected(tmp_path, monkeypatch):
    (tmp_path/"adapter_config.json").write_text(json.dumps({"base_model_name_or_path":p.BASES["v1"]}))
    (tmp_path/"adapter_model.safetensors").write_bytes(b"test")
    monkeypatch.setenv("K3_V2_DIR", str(tmp_path))
    assert p.model_status()["v2_best4"] != "ok"
    assert p.BASES["v2"] in p.run_pipeline(SOURCE, "v2")[0]["error"]


def test_real_scratch_class_with_temporary_artifacts(tmp_path, monkeypatch):
    import numpy as np
    from src.from_scratch.tokenizer_bpe import BPETokenizer, split_sentences
    from src.from_scratch.vectorizer import SentenceVectorizer
    from src.from_scratch.model_mlp import MLP
    sents = split_sentences(SOURCE)
    tok = BPETokenizer().train(sents, vocab_size=90, min_freq=1)
    vec = SentenceVectorizer(tok).fit([sents])
    net = MLP(vec.n_features, hidden_dim=3, seed=7)
    net.fit(vec.transform(sents), np.array([1,0,1]), epochs=2, verbose=False)
    tok.save(str(tmp_path/"vocab.json"))
    vec.save(str(tmp_path/"idf.json"))
    net.save(str(tmp_path/"model_mlp.npz"))
    monkeypatch.setenv("K3_SCRATCH_DIR", str(tmp_path))
    row, = p.run_pipeline(SOURCE, "from_scratch", length="kisa", verifier=checker())
    assert row["ok"] and row["summary"] in sents and row["report"]["n_sentences"] == 1


@pytest.fixture
def tiny_mt5(monkeypatch):
    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                return Batch(input_ids=[[1,2]])
            return {"input_ids": [1] * (len(text.split())+1)}

        def batch_decode(self, ids, **kwargs):
            return ids

    from src.summarization.inference import TurkishT5Summarizer
    obj = TurkishT5Summarizer.__new__(TurkishT5Summarizer)
    obj.has_adapter, obj.is_merged, obj.device = True, False, "cpu"
    obj.max_input_length, obj.tokenizer = 1024, Tokenizer()
    obj.model = Mock()
    monkeypatch.setattr(p,"_check_files",lambda name:name)
    monkeypatch.setattr(p,"_load_model",Mock(return_value=obj))
    return obj


def test_best_of_four_actual_k3_and_k4_selection(tiny_mt5):
    guard = checker()
    tiny_mt5.model.generate.return_value = ["Binlerce kitap var.", "Salonlar ücretsiz.",
                                           "Kütüphane açıldı.", "Salonlar ücretsiz."]
    row, = p.run_pipeline(SOURCE, "v2_best4", verifier=guard)
    assert row["ok"], row["error"]
    assert tiny_mt5.model.generate.call_args.kwargs["num_return_sequences"] == 4
    assert guard.verify.call_count == 3 == len(row["candidates"])
    assert row["report"]["summary"] == row["summary"] == row["candidates"][0]["summary"]
    assert p._load_model.call_args.args[0] == "v2"
    json.dumps(row, allow_nan=False)


def test_best_of_four_needs_k4():
    r, = p.run_pipeline(SOURCE, "v2_best4", verify=False)
    assert not r["ok"] and "K4" in r["error"]


def test_lazy_order_and_variant_arguments(tiny_mt5):
    tiny_mt5.model.generate.return_value = ["Binlerce kitap var."]
    it = p.iter_pipeline(SOURCE, ("textrank","v1","v2"), verify=False, length="kisa", strategy="greedy")
    assert next(it)["model"] == "textrank"
    tiny_mt5.model.generate.assert_not_called()
    for row, key in zip(it, ["v1","v2"]):
        assert row["model"] == key and row["ok"]
        assert p._load_model.call_args.args[0] == key
        assert tiny_mt5.model.generate.call_args.kwargs["num_beams"] == 1
    assert tiny_mt5.model.generate.call_count == 2


def test_limit_and_k1_hook(tiny_mt5):
    tiny_mt5.max_input_length = 6
    # Even a custom chunker must respect the actual tokenizer limit.
    r, = p.run_pipeline(SOURCE, "v1", verify=False, chunker=lambda text, *_: [text])
    assert not r["ok"] and "chunker" in r["error"]
    tiny_mt5.model.generate.assert_not_called()
    raw = [SimpleNamespace(text="İzmir'de kütüphane açıldı."), "Binlerce kitap var. Salonlar ücretsiz."]
    tiny_mt5.model.generate.side_effect = [["Kütüphane açıldı."],["Salonlar ücretsiz."]]
    guard = checker()
    chunk = Mock(return_value=raw)
    row, = p.run_pipeline(SOURCE, "v1", verifier=guard, chunker=chunk)
    assert row["ok"], row["error"]
    chunk.assert_called_once_with(SOURCE,tiny_mt5.tokenizer,6)
    guard.verify.assert_called_once_with(SOURCE,"Kütüphane açıldı. Salonlar ücretsiz.")


def test_failure_does_not_look_like_verified_text():
    guard = Mock()
    guard.verify.side_effect = RuntimeError("offline")
    r, = p.run_pipeline(SOURCE, verifier=guard)
    assert not r["ok"] and r["report"] is None and "offline" in r["error"]


def test_cli_writes_one_json_row_per_selection(tmp_path, monkeypatch, capsys):
    article = tmp_path / "haber.txt"
    article.write_text(SOURCE, encoding="utf-8-sig")
    monkeypatch.setenv("K3_V1_DIR", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["pipeline", "--file", str(article), "--no-verify",
                                     "--models", "v1", "textrank"])
    assert p.main() == 1
    failure, success = map(json.loads, capsys.readouterr().out.splitlines())
    assert not failure["ok"] and failure["model"] == "v1"
    assert success["ok"] and success["model"] == "textrank"


def test_cli_keeps_loading_messages_out_of_json(monkeypatch, capsys):
    def load():
        print("Loading verifier")
        return checker()

    monkeypatch.setattr(p, "_verifier", load)
    monkeypatch.setattr("sys.argv", ["pipeline", "--demo"])
    assert p.main() == 0
    io = capsys.readouterr()
    assert "Loading verifier" in io.err and json.loads(io.out)["ok"]


def test_clean_input_before_summary_and_verification():
    guard = checker()
    dirty = "<p>İzmir'de   kütüphane açıldı.</p>  https://example.org\n a@example.org"
    clean = "İzmir'de kütüphane açıldı."
    row, = p.run_pipeline(dirty, "textrank", verifier=guard, reference=dirty)
    guard.verify.assert_called_once_with(clean, clean)
    assert row["ok"] and row["summary"] == clean and row["chunking"] is None
    assert row["metrics"]["ROUGE-1"] == 1.0


def test_scratch_receives_clean_text_and_title(monkeypatch):
    model = Mock()
    model.summarize.return_value = SOURCE
    monkeypatch.setattr(p, "_check_files", lambda name: name)
    monkeypatch.setattr(p, "_load_model", lambda *args: model)
    row, = p.run_pipeline(f"<b>{SOURCE}</b>", "from_scratch", title="<h1>Haber</h1>", verify=False)
    model.summarize.assert_called_once_with(SOURCE, title="Haber", top_k=2)
    assert row["ok"] and row["chunking"] is None


@pytest.mark.parametrize("raw", ["<p> </p>", "https://example.org", "a@example.org"])
def test_reject_empty_after_cleaning(raw):
    with pytest.raises(ValueError, match="Temizleme"):
        p.run_pipeline(raw, "v2")


def test_invalid_chunk_mode():
    with pytest.raises(ValueError, match="chunk_mode"):
        p.run_pipeline(SOURCE, chunk_mode="bad")


@pytest.fixture
def long_news(tiny_mt5):
    from src.utils.chunker import DummyTokenizer

    class Tokenizer(DummyTokenizer):
        def __call__(self, text, **kwargs):
            if kwargs.get("return_tensors"):
                return SimpleNamespace(to=lambda device: {"input_ids": [text]})
            return super().__call__(text, **kwargs)

        def batch_decode(self, ids, **kwargs):
            return ids

    tiny_mt5.tokenizer = Tokenizer()
    tiny_mt5.max_input_length = 16
    return ("Bugün hava çok güzel ve deniz sakin kaldı. "
            "Yarın sert bir rüzgar ve yağmur bekleniyor.")


@pytest.mark.parametrize("model", ["v1", "v2", "v2_best4"])
def test_default_k1_lead_checks_entire_article(tiny_mt5, long_news, model):
    guard = checker()
    tiny_mt5.model.generate.return_value = ["Bugün hava güzel."]
    row, = p.run_pipeline("<p>" + long_news + "</p>", model, verifier=guard)
    assert row["ok"], row["error"]
    info = row["chunking"]
    assert info["mode"] == "lead" and info["lead_only"] and info["part_count"] == 1
    assert info["token_counts"][0] <= info["max_tokens"] == 16
    guard.verify.assert_called_once_with(long_news, "Bugün hava güzel.")
    generated_from = tiny_mt5.model.generate.call_args.kwargs["input_ids"][0][0]
    assert generated_from == long_news.split(". ")[0] + "."


@pytest.mark.parametrize("model", ["v1", "v2", "v2_best4"])
def test_k1_all_parts_and_final_report(tiny_mt5, long_news, model):
    guard = checker()
    tiny_mt5.model.generate.side_effect = [["Hava güzel"], ["Yağmur bekleniyor."]]
    row, = p.run_pipeline(long_news, model, verifier=guard, chunk_mode="all")
    assert row["ok"], row["error"]
    info = row["chunking"]
    assert info["mode"] == "all" and not info["lead_only"] and info["part_count"] == 2
    assert max(info["token_counts"]) <= 16
    parts = [c.kwargs["input_ids"][0][0] for c in tiny_mt5.model.generate.call_args_list]
    assert " ".join(parts) == long_news
    assert row["report"]["n_sentences"] == 2
    guard.verify.assert_called_with(long_news, "Hava güzel. Yağmur bekleniyor.")


def test_exact_boundary_and_oversized_sentence(long_news, tiny_mt5):
    short = " ".join(["Haber"] * 15)
    pieces, info = p._parts(short, tiny_mt5, None, "lead")
    assert pieces == [short] and info["token_counts"] == [16] and not info["lead_only"]
    long = " ".join(["Haber"] * 48)
    pieces, info = p._parts(long, tiny_mt5, None, "all")
    assert " ".join(pieces) == long and max(info["token_counts"]) <= 16
