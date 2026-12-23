"""
Rol: K5 - Web Arayüzü & Raporlama
Görev: Streamlit canlı doğrulama paneli.

Arayüz yalnızca ortak giriş noktasını kullanır (README_PIPELINE.md, "K5 için kullanım"):
  - src.pipeline.iter_pipeline : K1 temizleme/parçalama + K2/K3 özet + K4 doğrulama
  - src.pipeline.model_status  : yerel ağırlık dosyalarının ön kontrolü
  - src.guardrail.get_default_verifier : tekil iddia doğrulama (K4)
Sonuç renkleri K4 raporundaki "ui_color" alanından gelir (yeşil: destekleniyor, kırmızı: işaretlendi).

Çalıştırma (proje kök dizininden):
  streamlit run app/app.py
"""
import json
import sys
from datetime import datetime
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP_DIR))

import components as ui  # noqa: E402
from theme import PALETTES, build_css  # noqa: E402

st.set_page_config(page_title="Hallu-NLI", page_icon="📄", layout="wide")

try:
    from src.pipeline import CHUNK_MODES, LENGTHS, MODELS, STRATEGIES, iter_pipeline, model_status
    PIPELINE_ERROR = None
except Exception as exc:  # bağımlılık eksikse arayüz yine açılsın, hata gösterilsin
    PIPELINE_ERROR = f"{type(exc).__name__}: {exc}"
    MODELS = ("textrank", "from_scratch", "v1", "v2", "v2_best4")
    LENGTHS = ("kisa", "orta", "uzun")
    STRATEGIES = ("beam", "greedy", "sampling", "beam_no_copy")
    CHUNK_MODES = ("lead", "all")

# README_PIPELINE.md "Model seçimi ve dosyalar" tablosundaki adlar
MODEL_LABELS = {
    "textrank": "TextRank",
    "from_scratch": "From Scratch (BPE + MLP)",
    "v1": "mT5 v1 (LoRA)",
    "v2": "mT5 v2 (LoRA)",
    "v2_best4": "mT5 v2 + Best-of-4",
}
LENGTH_LABELS = {"kisa": "Kısa", "orta": "Orta", "uzun": "Uzun"}
CHUNK_LABELS = {"lead": "İlk parça (lead)", "all": "Tüm parçalar (all)"}
MT5 = {"v1", "v2", "v2_best4"}

SAMPLES_PATH = ROOT / "data" / "samples.json"
BENCHMARK_PATH = ROOT / "data" / "k3_v2_jury_benchmark.csv"
K2_METRICS_PATH = ROOT / "results" / "k2" / "final_metrics.csv"


# =============================================================================
# Veriler
# =============================================================================
@st.cache_data(show_spinner=False)
def load_samples():
    if not SAMPLES_PATH.exists():
        return []
    with open(SAMPLES_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(path: str):
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p, encoding="utf-8-sig")


@st.cache_data(ttl=30, show_spinner=False)
def get_model_status():
    if PIPELINE_ERROR:
        return {m: PIPELINE_ERROR for m in MODELS}
    return model_status()


def word_count(text) -> int:
    return len(str(text or "").split())


# =============================================================================
# Oturum durumu
# =============================================================================
ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("last_id", None)
ss.setdefault("src_text", "")
ss.setdefault("title_text", "")
ss.setdefault("ref_text", "")
ss.setdefault("opt_length", "orta")
ss.setdefault("opt_strategy", "beam")
ss.setdefault("opt_chunk", "lead")
ss.setdefault("opt_verify", True)
if "opt_models" not in ss:
    _st = get_model_status()
    ss.opt_models = ["textrank"] + (["v2"] if _st.get("v2") == "ok" else [])
# Sayfa değişince Streamlit görünmeyen girdi alanlarının değerini siler; değerleri koru.
for _k in ("src_text", "title_text", "ref_text", "opt_models", "opt_length", "opt_strategy",
           "opt_chunk", "opt_verify", "sample_pick", "v_premise", "v_hypo", "verify_pick"):
    if _k in ss:
        ss[_k] = ss[_k]
if "dark" not in ss:
    try:
        ss.dark = st.context.theme.type == "dark"
    except Exception:
        ss.dark = False

C = PALETTES["dark" if ss.dark else "light"]
st.markdown(build_css(C), unsafe_allow_html=True)

CAT_COLORS = {"Destekleniyor": C["green"], "Desteklenmiyor": C["red"], "Çelişiyor": C["red_text"]}


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


# =============================================================================
# Pipeline sonuçlarından türetilen değerler
# =============================================================================
def row_counts(row: dict) -> dict:
    c = {"Destekleniyor": 0, "Desteklenmiyor": 0, "Çelişiyor": 0}
    rep = row.get("report") if row.get("ok") else None
    for item in (rep or {}).get("results", []):
        c[ui.verdict_view(item)[1]] = c.get(ui.verdict_view(item)[1], 0) + 1
    return c


def totals() -> dict:
    t = {"Destekleniyor": 0, "Desteklenmiyor": 0, "Çelişiyor": 0}
    for h in ss.history:
        for r in h["rows"]:
            for k, v in row_counts(r).items():
                t[k] += v
    return t


def all_runs():
    for h in ss.history:
        for r in h["rows"]:
            yield h, r


def last_entry():
    return next((h for h in ss.history if h["no"] == ss.last_id), None)


def fmt_pct(v) -> str:
    return f"%{v * 100:.1f}"


def run_analysis(status_box):
    text = ss.src_text
    selected = list(dict.fromkeys(ss.opt_models))
    rows = []
    selected_length = ss.opt_length or "orta"
    gen = iter_pipeline(
        text, models=selected, length=selected_length, verify=ss.opt_verify,
        reference=ss.ref_text.strip() or None, title=ss.title_text.strip(),
        strategy=ss.opt_strategy, chunk_mode=ss.opt_chunk,
    )
    for i, row in enumerate(gen, 1):
        rows.append(row)
        label = MODEL_LABELS.get(row["model"], row["model"])
        if row["ok"]:
            status_box.write(f"✓ {label} — {row['elapsed_s']:.1f} sn")
        else:
            status_box.write(f"✗ {label} — hata")
    entry = {
        "no": len(ss.history) + 1,
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "baslik": " ".join(text.split()[:6]) + ("…" if word_count(text) > 6 else ""),
        "text": text,
        "title": ss.title_text.strip(),
        "reference": ss.ref_text.strip(),
        "options": {"length": selected_length, "strategy": ss.opt_strategy,
                    "chunk_mode": ss.opt_chunk, "verify": ss.opt_verify},
        "rows": rows,
    }
    ss.history.append(entry)
    ss.last_id = entry["no"]


# =============================================================================
# Grafikler
# =============================================================================
def pie_chart(t: dict):
    df = pd.DataFrame({"Durum": list(t.keys()), "Adet": list(t.values())})
    df = df[df["Adet"] > 0]
    total = df["Adet"].sum()
    df["Oran"] = df["Adet"].apply(lambda v: f"%{v / total * 100:.1f}")
    base = alt.Chart(df).encode(
        theta=alt.Theta("Adet:Q", stack=True),
        color=alt.Color("Durum:N", scale=alt.Scale(domain=list(CAT_COLORS), range=list(CAT_COLORS.values())),
                        legend=None),
        tooltip=["Durum", "Adet", "Oran"],
    )
    arc = base.mark_arc(outerRadius=120, stroke=C["surface"], strokeWidth=2)
    text = base.mark_text(radius=82, fontSize=13, fontWeight="bold").encode(
        text="Oran:N", color=alt.value("#FFFFFF"))
    return (arc + text).properties(height=270).configure_view(stroke=None).configure(background="transparent")


def hbar_chart(df: pd.DataFrame, name_col: str, value_col: str, highlight=None, fmt=".1f", title=None):
    df = df.copy()
    df["Renk"] = df[name_col].map(lambda n: C["green"] if highlight and highlight(str(n)) else C["primary"])
    chart = alt.Chart(df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=22).encode(
        y=alt.Y(f"{name_col}:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X(f"{value_col}:Q", title=title or value_col),
        color=alt.Color("Renk:N", scale=None),
        tooltip=[name_col, alt.Tooltip(f"{value_col}:Q", format=fmt)],
    )
    labels = chart.mark_text(align="left", dx=6, fontSize=12).encode(
        text=alt.Text(f"{value_col}:Q", format=fmt), color=alt.value(C["text"]))
    return ((chart + labels).properties(height=max(160, 46 * len(df)))
            .configure(background="transparent").configure_view(stroke=None)
            .configure_axis(labelColor=C["text"], titleColor=C["muted"], gridColor=C["chart_grid"],
                            domainColor=C["border"], tickColor=C["border"], labelFontSize=12, titleFontSize=12))


def legend_html():
    return ui.legend([(k, v) for k, v in CAT_COLORS.items()])


# =============================================================================
# Kenar çubuğu
# =============================================================================
PAGES = {
    "Kontrol Paneli": ":material/home:",
    "Metin Analizi": ":material/description:",
    "Bilgi Doğrulama": ":material/verified_user:",
    "Raporlar ve İstatistikler": ":material/bar_chart:",
    "Proje Hakkında": ":material/info:",
}
with st.sidebar:
    html(f'<div class="hn-brand"><div class="logo">{ui.icon("file", 24)}</div>'
         f'<div><div class="name">Hallu-NLI</div><div class="sub">NLP Tabanlı<br>Doğrulanmış Özetleme</div></div></div>')
    html("<hr>")
    page = st.radio("Menü", list(PAGES.keys()), format_func=lambda p: f"{PAGES[p]} {p}",
                    label_visibility="collapsed", key="page")
    html("<hr>")
    st.toggle("Karanlık mod", key="dark")
    html("<hr>")
    html('<div class="hn-side-foot">Doğal Dil İşleme Dersi<br>Öğrenci Projesi · 5 Kişilik Ekip</div>')


# =============================================================================
# Ortak sonuç görünümleri
# =============================================================================
def note(color: str, text: str):
    html(f'<div class="hn-note {color}">{text}</div>')


def sentence_table(report: dict):
    rows = [[str(it["index"] + 1), escape(it["sentence"]), ui.badge(it)] for it in report["results"]]
    return ui.table(["#", "Özet Cümlesi", "Durum"], rows, num_cols=(0,), badge_cols=(2,))


def render_row(row: dict, entry: dict):
    label = MODEL_LABELS.get(row["model"], row["model"])
    if not row["ok"]:
        note("red", f'<b>{escape(label)} çalıştırılamadı.</b><br><span class="mono">{escape(row["error"] or "")}</span>')
        return
    ch = row.get("chunking")
    if ch and ch.get("lead_only"):
        note("amber", "Özet yalnızca haberin ilk bölümünden üretildi (metin model giriş sınırını aşıyor). "
                      "Tümü için “Tüm parçalar (all)” seçeneğini kullanın.")
    rep = row.get("report")
    html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("file", 20)}Oluşturulan Özet</div>'
         f'<div class="hn-panel-body">{escape(row["summary"] or "")}</div></div>')
    if rep:
        html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("shield", 20)}Doğrulama Sonuçları (K4)</div>'
             f'<div style="padding:12px">{sentence_table(rep)}</div></div>')
        st.caption("Kırmızı, kaynak desteğinin yetersiz görüldüğünü belirtir; tek başına yanlış bilgi kanıtı değildir. "
                   "Kanıt cümleleri için “Bilgi Doğrulama” sayfasına bakın.")
    else:
        note("amber", "Doğrulama kapalı: bu özet için doğrulanmış etiket gösterilmez.")
    src_w, sum_w = word_count(entry["text"]), word_count(row["summary"])
    cards = []
    if rep:
        cards += [("green", "check", "Kaynak Desteği", fmt_pct(rep["faithfulness_score"])),
                  ("red", "x", "İşaretlenen Cümle", f'{rep["n_hallucinated"]} / {rep["n_sentences"]}')]
    cards += [("blue", "percent", "Kısaltma Oranı",
               f"%{(1 - sum_w / src_w) * 100:.1f}" if src_w else "–"),
              ("amber", "chart", "Süre", f'{row["elapsed_s"]:.1f} sn')]
    html(ui.stat_cards(cards, cols=2))
    if row.get("metrics"):
        m = row["metrics"]
        html(ui.card_title("chart", "Referans özete göre metrikler (0–100)"))
        html(ui.table(list(m.keys()), [[f"{v * 100:.1f}" for v in m.values()]],
                      num_cols=tuple(range(len(m))), compact=True))
    cands = row.get("candidates") or []
    if cands:
        with st.expander(f"Best-of-4 adayları ({len(cands)})", icon=":material/format_list_numbered:"):
            keys = [k for k in cands[0].keys() if k != "summary"]
            rows = [[str(i + 1), escape(str(c.get("summary", "")))] + [escape(_fmt(c.get(k))) for k in keys]
                    for i, c in enumerate(cands)]
            html(ui.table(["#", "Aday özet"] + keys, rows, num_cols=(0,), compact=True))


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.2f}"
    return "" if v is None else str(v)


def comparison_table(entry: dict) -> str:
    rows = []
    for r in entry["rows"]:
        label = escape(MODEL_LABELS.get(r["model"], r["model"]))
        rep = r.get("report") if r["ok"] else None
        if not r["ok"]:
            sup = ui.plain_badge("red", "Hata")
        else:
            sup = ui.ratio_badge(rep["faithfulness_score"] * 100) if rep else "–"
        flag = f'{rep["n_hallucinated"]} / {rep["n_sentences"]}' if rep else "–"
        rl = f'{r["metrics"]["ROUGE-L"] * 100:.1f}' if r.get("metrics") else "–"
        rows.append([label, sup, flag, rl, f'{r["elapsed_s"]:.1f}'])
    return ui.table(["Model", "Kaynak Desteği", "İşaretlenen", "ROUGE‑L", "Süre (sn)"], rows,
                    num_cols=(2, 3, 4), badge_cols=(1,), compact=True)


# =============================================================================
# Sayfa: Kontrol Paneli
# =============================================================================
def page_dashboard():
    html(ui.page_head("chart", "Kontrol Paneli", "Hallu-NLI: Çıkarım Denetimi ile Halüsinasyonsuz Özetleme"))
    t = totals()
    runs = sum(1 for _, r in all_runs() if r["ok"])
    html(ui.stat_cards([
        ("blue", "file", "Analiz Edilen Metin", len(ss.history)),
        ("green", "list", "Üretilen Özet", runs),
        ("amber", "check", "Desteklenen Cümle", t["Destekleniyor"]),
        ("red", "x", "İşaretlenen Cümle", t["Desteklenmiyor"] + t["Çelişiyor"]),
    ]))
    left, right = st.columns([1, 1.25], gap="medium")
    with left:
        with st.container(border=True, key="card_d1"):
            html(ui.card_title("shield", "Bilgi Doğrulama Sonuçları"))
            if sum(t.values()):
                st.altair_chart(pie_chart(t), use_container_width=True)
                html(legend_html())
            else:
                html(ui.empty_state("Henüz doğrulama yok", "Metin Analizi sayfasından bir metin analiz edin."))
    with right:
        with st.container(border=True, key="card_d2"):
            html(ui.card_title("list", "Son Analizler"))
            rows = []
            for h, r in list(all_runs())[::-1][:6]:
                rep = r.get("report") if r["ok"] else None
                rows.append([str(h["no"]), escape(h["baslik"]), escape(MODEL_LABELS.get(r["model"], r["model"])),
                             ui.ratio_badge(rep["faithfulness_score"] * 100) if rep else
                             (ui.plain_badge("red", "Hata") if not r["ok"] else "–")])
            if rows:
                html(ui.table(["#", "Metin", "Model", "Kaynak Desteği"], rows, num_cols=(0,), badge_cols=(3,),
                              nowrap_cols=(2,), trunc_cols=(1,)))
            else:
                html(ui.empty_state("Kayıt bulunmuyor", "Yapılan analizler burada listelenir."))
    html(f'<div class="hn-info">{ui.icon("info", 26)}<div><b>Proje Hakkında</b>'
         f'<span>Bu sistem Türkçe haber metnini temizleyip özetler ve özetteki her cümleyi kaynak metinden '
         f'bulunan kanıtlarla NLI (Doğal Dil Çıkarımı) modeline denetletir.</span></div></div>')


# =============================================================================
# Sayfa: Metin Analizi
# =============================================================================
def _use_upload():
    f = ss.get("upload")
    if f is not None:
        raw = f.getvalue()
        for enc in ("utf-8-sig", "utf-8", "cp1254"):
            try:
                ss.src_text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue


def _use_sample():
    samples = load_samples()
    i = ss.get("sample_pick")
    if samples and i is not None:
        ss.src_text = samples[i]["text"]
        ss.ref_text = samples[i].get("summary", "")


def _clear():
    ss.src_text = ""
    ss.title_text = ""
    ss.ref_text = ""
    ss.last_id = None


def model_status_table(status: dict) -> str:
    rows = []
    for m in MODELS:
        ok = status.get(m) == "ok"
        rows.append([escape(MODEL_LABELS.get(m, m)), f'<span class="mono">{m}</span>',
                     ui.plain_badge("green", "Hazır") if ok else ui.plain_badge("red", "Eksik"),
                     "" if ok else f'<span class="hn-small">{escape(status.get(m, ""))}</span>'])
    return ui.table(["Model", "Anahtar", "Durum", "Açıklama"], rows, badge_cols=(2,), nowrap_cols=(0, 1),
                    compact=True)


def page_analysis():
    html(ui.page_head("file", "Metin Analizi",
                      "Bir Türkçe metni analiz ederek özetini oluşturun ve doğruluk durumunu inceleyin."))
    if PIPELINE_ERROR:
        note("red", f"<b>Pipeline yüklenemedi.</b> <code>pip install -r requirements.txt</code> ile bağımlılıkları "
                    f"kurun.<br><span class=\"mono\">{escape(PIPELINE_ERROR)}</span>")
    status = get_model_status()
    left, right = st.columns([1, 1.1], gap="medium")

    with left:
        with st.container(border=True, key="card_a1"):
            html(ui.card_title("file", "Metin Girişi"))
            tab1, tab2, tab3 = st.tabs([":material/edit: Metin Yaz", ":material/upload: Dosya Yükle (TXT)",
                                        ":material/dataset: Örnek Metin"])
            with tab1:
                st.text_area("Haber metni", key="src_text", height=260, label_visibility="collapsed",
                             placeholder="Özetlenecek Türkçe haber metnini buraya yazın (bağlantı değil, düz metin)...")
                txt = ss.src_text
                html(f'<div class="hn-counter"><span>Karakter: {len(txt)} &nbsp;|&nbsp; Kelime: {word_count(txt)}</span></div>')
            with tab2:
                st.file_uploader("TXT dosyası seçin", type=["txt"], key="upload")
                st.button("Dosyadaki metni kullan", on_click=_use_upload, disabled=ss.get("upload") is None,
                          use_container_width=True)
            with tab3:
                samples = load_samples()
                if samples:
                    st.selectbox("Örnek seçin (data/samples.json)", options=list(range(len(samples))),
                                 format_func=lambda i: f"Örnek {i + 1}: {samples[i]['text'][:60]}…", key="sample_pick")
                    st.button("Bu örneği kullan", on_click=_use_sample, use_container_width=True)
                    st.caption("Örneğin referans özeti, metrik hesabı için “Referans özet” alanına eklenir.")
                else:
                    st.info("data/samples.json bulunamadı.")

            st.multiselect("Modeller", list(MODELS), key="opt_models",
                           format_func=lambda m: MODEL_LABELS.get(m, m) + ("" if status.get(m) == "ok" else " (eksik)"),
                           help="Seçilen her model için ayrı özet ve doğrulama üretilir.")
            missing = [m for m in ss.opt_models if status.get(m) != "ok"]
            if missing:
                note("amber", "Ağırlık dosyası eksik: " + ", ".join(escape(MODEL_LABELS[m]) for m in missing)
                     + ". Bu modeller hata satırı döndürür; ayrıntı için “Model durumu”na bakın.")
            st.segmented_control("Özet uzunluğu", list(LENGTHS), key="opt_length",
                                 format_func=lambda v: LENGTH_LABELS.get(v, v))

            with st.expander("Gelişmiş ayarlar", icon=":material/tune:"):
                st.selectbox("Çözümleme stratejisi (v1 / v2)", list(STRATEGIES), key="opt_strategy",
                             help="v2 + Best-of-4 her zaman beam kullanır.")
                st.selectbox("Uzun metin (mT5 modelleri)", list(CHUNK_MODES), key="opt_chunk",
                             format_func=lambda v: CHUNK_LABELS.get(v, v))
                st.toggle("K4 doğrulaması", key="opt_verify",
                          help="Kapalıyken doğrulanmış etiket gösterilmez. Best-of-4 için gereklidir.")
                st.text_input("Başlık (isteğe bağlı, From Scratch modeli için)", key="title_text")
                st.text_area("Referans özet (isteğe bağlı, ROUGE / BLEU için)", key="ref_text", height=90)

            with st.expander("Model durumu", icon=":material/inventory_2:"):
                html(model_status_table(status))
                st.caption("Yalnızca yerel ağırlık dosyaları kontrol edilir (src.pipeline.model_status).")

            bad_best4 = "v2_best4" in ss.opt_models and not ss.opt_verify
            if bad_best4:
                note("amber", "Best-of-4 için K4 doğrulaması açık olmalıdır.")
            b1, b2 = st.columns([1.6, 1], gap="small")
            run = b1.button("Analiz Et", type="primary", icon=":material/play_arrow:", use_container_width=True,
                            disabled=bool(PIPELINE_ERROR) or not ss.src_text.strip() or not ss.opt_models or bad_best4)
            b2.button("Temizle", icon=":material/refresh:", on_click=_clear, use_container_width=True)

    with right:
        if run:
            with st.status("Analiz çalışıyor… İlk çalıştırmada modeller indirilir ve yüklenir.",
                           expanded=True) as box:
                try:
                    run_analysis(box)
                    box.update(label="Analiz tamamlandı", state="complete", expanded=False)
                except ValueError as e:
                    box.update(label="Geçersiz istek", state="error")
                    st.error(str(e))
                except Exception as e:
                    box.update(label="Analiz çalıştırılamadı", state="error")
                    st.error(f"{type(e).__name__}: {e}")
        with st.container(border=True, key="card_a2"):
            html(ui.card_title("chart", "Analiz Sonuçları"))
            entry = last_entry()
            if not entry:
                html(ui.empty_state("Sonuç bekleniyor", "Metni girip “Analiz Et” düğmesine basın."))
                return
            if len(entry["rows"]) > 1:
                html(comparison_table(entry))
            tabs = st.tabs([MODEL_LABELS.get(r["model"], r["model"]) for r in entry["rows"]])
            for tab, row in zip(tabs, entry["rows"]):
                with tab:
                    render_row(row, entry)
            if entry["reference"]:
                with st.expander("Referans özet", icon=":material/menu_book:"):
                    st.write(entry["reference"])


# =============================================================================
# Sayfa: Bilgi Doğrulama
# =============================================================================
def page_verify():
    html(ui.page_head("shield", "Bilgi Doğrulama",
                      "Özet cümlelerinin kaynak metinle tutarlılığını kanıtlarıyla birlikte inceleyin."))
    entry = last_entry()
    with st.container(border=True, key="card_v1"):
        html(ui.card_title("check", "Son Analizin Cümle Bazlı Doğrulaması"))
        verified = [r for r in (entry["rows"] if entry else []) if r["ok"] and r.get("report")]
        if not verified:
            html(ui.empty_state("Doğrulanmış sonuç yok",
                                "Metin Analizi sayfasında K4 doğrulaması açıkken bir analiz yapın."))
        else:
            names = [r["model"] for r in verified]
            if ss.get("verify_pick") not in names:
                ss.verify_pick = names[0]
            st.segmented_control("Model", names, key="verify_pick",
                                 format_func=lambda m: MODEL_LABELS.get(m, m))
            row = next(r for r in verified if r["model"] == ss.verify_pick) if ss.verify_pick else verified[0]
            rep = row["report"]
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("file", 20)}Kaynak Metin</div>'
                     f'<div class="hn-panel-body scroll">{escape(entry["text"])}</div></div>')
            with c2:
                cards = ""
                for it in rep["results"]:
                    color, _ = ui.verdict_view(it)
                    reason = (f'<div class="hn-ev-reason">Kural: {escape(it["reason"])}</div>'
                              if it.get("reason") else "")
                    probs = (f'<div class="hn-probs">entailment {it["entailment"]:.2f} · neutral {it["neutral"]:.2f}'
                             f' · contradiction {it["contradiction"]:.2f}</div>')
                    cards += (f'<div class="hn-sent {color}"><div>{escape(it["sentence"])}</div>'
                              f'<div style="margin-top:8px">{ui.badge(it, row=True)}</div>'
                              f'<div class="hn-evidence"><b>Kanıt:</b> {escape(it.get("evidence") or "–")}</div>'
                              f'{reason}{probs}</div>')
                html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("shield", 20)}'
                     f'Özet Cümleleri · Kaynak desteği {fmt_pct(rep["faithfulness_score"])}</div>'
                     f'<div class="hn-panel-body">{cards}</div></div>')

    with st.container(border=True, key="card_v2"):
        html(ui.card_title("shield", "Tekil İddia Doğrulama (K4)"))
        c1, c2 = st.columns(2, gap="medium")
        premise = c1.text_area("Kaynak metin", height=170, key="v_premise", placeholder="Kaynak metni yazın...")
        hypo = c2.text_area("İddia / özet cümlesi", height=170, key="v_hypo",
                            placeholder="Doğrulanacak cümleyi yazın...")
        if st.button("Doğrula", type="primary", icon=":material/verified:",
                     disabled=bool(PIPELINE_ERROR) or not (premise.strip() and hypo.strip())):
            try:
                with st.spinner("K4 doğruluyor..."):
                    from src.guardrail import get_default_verifier
                    rep = get_default_verifier().verify(premise, hypo).to_dict()
                if not rep["results"]:
                    note("amber", "K4 doğrulanabilir cümle bulamadı.")
                for it in rep["results"]:
                    color, _ = ui.verdict_view(it)
                    reason = (f'<div class="hn-ev-reason">Kural: {escape(it["reason"])}</div>'
                              if it.get("reason") else "")
                    html(f'<div class="hn-sent {color}"><div>{escape(it["sentence"])}</div>'
                         f'<div style="margin-top:8px">{ui.badge(it, row=True)}</div>'
                         f'<div class="hn-evidence"><b>Kanıt:</b> {escape(it.get("evidence") or "–")}</div>'
                         f'{reason}</div>')
            except Exception as e:
                st.error(f"Doğrulama çalıştırılamadı: {type(e).__name__}: {e}")


# =============================================================================
# Sayfa: Raporlar ve İstatistikler
# =============================================================================
def metric_table_card(key: str, title: str, df: pd.DataFrame, name_col: str, metrics: list, scale: float,
                      source: str, default_metric: str, highlight=None, ref_filter=None):
    with st.container(border=True, key=key):
        html(ui.card_title("chart", title))
        headers = [name_col] + [m.replace("-", "\u2011") for m in metrics]
        rows, hl = [], []
        for i, (_, r) in enumerate(df.iterrows()):
            if highlight and highlight(str(r[name_col])):
                hl.append(i)
            rows.append([escape(str(r[name_col]))] +
                        [f"{r[m] * scale:.1f}" if isinstance(r[m], (int, float)) else escape(str(r[m])) for m in metrics])
        html(ui.table(headers, rows, num_cols=tuple(range(1, len(headers))), nowrap_cols=(0,),
                      compact=True, highlight_rows=tuple(hl)))
        st.caption(f"Kaynak: {source}")
        c1, c2 = st.columns([1, 2.2], gap="medium")
        with c1:
            metric = st.selectbox("Grafikte gösterilecek metrik", metrics,
                                  index=metrics.index(default_metric) if default_metric in metrics else 0,
                                  key=f"{key}_metric")
            hide = st.toggle("İnsan referans satırını gizle", value=True, key=f"{key}_hide") if ref_filter else False
        plot = df[[name_col, metric]].copy()
        plot[metric] = plot[metric] * scale
        if hide:
            plot = plot[~plot[name_col].astype(str).str.contains(ref_filter, na=False)]
        with c2:
            st.altair_chart(hbar_chart(plot, name_col, metric, highlight=highlight), use_container_width=True)


def page_reports():
    html(ui.page_head("chart", "Raporlar ve İstatistikler", "Analiz sonuçlarına ait genel istatistikler ve raporlar"))
    t = totals()
    runs = [(h, r) for h, r in all_runs()]
    html(ui.stat_cards([
        ("blue", "file", "Toplam Analiz", len(ss.history)),
        ("green", "check", "Desteklenen", t["Destekleniyor"]),
        ("red", "x", "Desteklenmeyen", t["Desteklenmiyor"]),
        ("amber", "help", "Çelişen", t["Çelişiyor"]),
    ]))

    if not runs:
        with st.container(border=True, key="card_r0"):
            html(ui.empty_state("Rapor için veri yok", "Bu oturumda yapılan analizler burada raporlanır."))
    else:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True, key="card_r1"):
                html(ui.card_title("shield", "Doğrulama Sonuçlarının Dağılımı"))
                if sum(t.values()):
                    st.altair_chart(pie_chart(t), use_container_width=True)
                    html(legend_html())
                else:
                    html(ui.empty_state("Doğrulanmış cümle yok", "K4 doğrulaması açık analiz yapın."))
        with c2:
            with st.container(border=True, key="card_r2"):
                html(ui.card_title("chart", "Modele Göre Ortalama Kaynak Desteği (%)"))
                agg = {}
                for _, r in runs:
                    if r["ok"] and r.get("report"):
                        agg.setdefault(MODEL_LABELS.get(r["model"], r["model"]), []).append(
                            r["report"]["faithfulness_score"] * 100)
                if agg:
                    df = pd.DataFrame({"Model": list(agg), "Kaynak Desteği (%)": [sum(v) / len(v) for v in agg.values()]})
                    st.altair_chart(hbar_chart(df, "Model", "Kaynak Desteği (%)"), use_container_width=True)
                else:
                    html(ui.empty_state("Veri yok", "Doğrulanmış özet bulunmuyor."))

        with st.container(border=True, key="card_r3"):
            html(ui.card_title("list", "Tüm Analizler"))
            rows, recs = [], []
            for h, r in reversed(runs):
                rep = r.get("report") if r["ok"] else None
                m = r.get("metrics") or {}
                rows.append([str(h["no"]), h["tarih"], escape(MODEL_LABELS.get(r["model"], r["model"])),
                             str(word_count(h["text"])), str(word_count(r["summary"])) if r["ok"] else "–",
                             str(rep["n_sentences"]) if rep else "–", str(rep["n_hallucinated"]) if rep else "–",
                             f'{m["ROUGE-L"] * 100:.1f}' if m else "–", f'{r["elapsed_s"]:.1f}',
                             ui.ratio_badge(rep["faithfulness_score"] * 100) if rep else
                             (ui.plain_badge("red", "Hata") if not r["ok"] else "–")])
            html(ui.table(["No", "Tarih", "Model", "Metin", "Özet", "Cümle", "İşaretlenen", "ROUGE‑L", "Süre",
                           "Kaynak Desteği"], rows, num_cols=(0, 3, 4, 5, 6, 7, 8), badge_cols=(9,),
                          nowrap_cols=(1, 2), compact=True))
            st.caption("Metin ve özet uzunlukları kelime sayısıdır. Kayıtlar bu tarayıcı oturumu boyunca tutulur.")
            for h, r in runs:
                rep = r.get("report") if r["ok"] else None
                m = r.get("metrics") or {}
                recs.append({
                    "No": h["no"], "Tarih": h["tarih"], "Model": r["model"], "Başarılı": r["ok"],
                    "Hata": r.get("error"), "Uzunluk": h["options"]["length"],
                    "Strateji": h["options"]["strategy"], "Parçalama": h["options"]["chunk_mode"],
                    "Metin (kelime)": word_count(h["text"]), "Özet (kelime)": word_count(r["summary"]),
                    "Kaynak Desteği": rep["faithfulness_score"] if rep else None,
                    "Cümle": rep["n_sentences"] if rep else None,
                    "İşaretlenen": rep["n_hallucinated"] if rep else None,
                    "ROUGE-1": m.get("ROUGE-1"), "ROUGE-2": m.get("ROUGE-2"), "ROUGE-L": m.get("ROUGE-L"),
                    "BLEU": m.get("BLEU"), "Süre (sn)": r["elapsed_s"], "Özet": r["summary"],
                    "Kaynak Metin": h["text"],
                })
            st.download_button("Raporu İndir (CSV)", pd.DataFrame(recs).to_csv(index=False).encode("utf-8-sig"),
                               file_name="hallu_nli_rapor.csv", mime="text/csv", type="primary",
                               icon=":material/download:")

    k2 = load_csv(str(K2_METRICS_PATH))
    if k2 is not None:
        metric_table_card("card_k2", "Değerlendirme: ROUGE / BLEU (K2, 200 örnek, 0–100)", k2, "model",
                          ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU"], 100.0,
                          "results/k2/final_metrics.csv", "ROUGE-L",
                          highlight=lambda n: n.startswith("Fine-tuned"))
    bench = load_csv(str(BENCHMARK_PATH))
    if bench is not None:
        name_col = bench.columns[0]
        metric_table_card("card_k3", "Model Karşılaştırması (K3 Jüri Benchmark)", bench, name_col,
                          list(bench.columns[1:]), 1.0, BENCHMARK_PATH.name, "ROUGE-L",
                          highlight=lambda n: "Canlı Demo" in n, ref_filter="İnsan Referans")


# =============================================================================
# Sayfa: Proje Hakkında
# =============================================================================
def page_about():
    html(ui.page_head("info", "Proje Hakkında",
                      "Türkçe Metinler İçin Halüsinasyonsuz Otomatik Özetleme ve Çıkarımsal Tutarlılık Denetçisi"))
    with st.container(border=True, key="card_h1"):
        html(ui.card_title("info", "Projenin Amacı"))
        st.write(
            "Üretken seq2seq modelleri akıcı özetler üretse de kaynak metinde geçmeyen bilgiler (halüsinasyon) "
            "üretebilir. Bu proje, Türkçe haber metinlerini özetler ve üretilen özet cümlelerini kaynak metindeki "
            "kanıtlarla mantıksal çıkarım (NLI) üzerinden denetler. Referans: Stanford CS224N (HALLU-NLI)."
        )
    with st.container(border=True, key="card_h2"):
        html(ui.card_title("chart", "Sistem Akışı (src/pipeline.py)"))
        html('<div class="hn-step"><div class="n">1</div><div><b>Temizleme ve parçalama</b><span>Haber metni '
             'temizlenir; mT5 modelleri için model tokenizer\'ına göre cümle sınırlarında parçalanır '
             '(giriş bütçesi 1024 token).</span></div></div>'
             '<div class="hn-step"><div class="n">2</div><div><b>Özetleme</b><span>Seçilen yöntemle özet üretilir: '
             'TextRank, From Scratch, mT5 v1 / v2 (LoRA) veya v2 + Best-of-4.</span></div></div>'
             '<div class="hn-step"><div class="n">3</div><div><b>Kaynak denetimi</b><span>Her özet cümlesi için '
             'kaynak metinden kanıt aranır ve NLI modeliyle değerlendirilir; sayı ve özel isim kuralları uygulanır. '
             'Sonuç: destekleniyor (yeşil) veya işaretlendi (kırmızı), güven skoru ve kanıt.</span></div></div>')
    with st.container(border=True, key="card_h3"):
        html(ui.card_title("list", "Ekip Görev Dağılımı"))
        roles = [
            ("K1", "Veri & Tokenizer Mühendisi", "Veri hazırlığı, temizleme, tokenizasyon ve metin parçalama.", "src/utils/"),
            ("K2", "Baseline & Metrik Uzmanı", "TextRank özetleme ve ROUGE-1/2/L, BLEU değerlendirme hattı.", "src/baseline/"),
            ("K3", "Seq2Seq Model Uzmanı", "Türkçe mT5 modelleri, LoRA ince ayarı ve Best-of-4.", "src/summarization/"),
            ("K4", "NLI Güvenlik Denetçisi", "Kanıt arama, NLI çıkarım motoru ve güven skorlama.", "src/guardrail/"),
            ("K5", "Arayüz & Raporlama", "Streamlit canlı doğrulama paneli ve raporlama.", "app/"),
        ]
        html('<div class="hn-role">' + "".join(
            f'<div><div class="k">{k}</div><div class="t">{t}</div><div class="d">{d}</div><div class="p">{p}</div></div>'
            for k, t, d, p in roles) + "</div>")


{
    "Kontrol Paneli": page_dashboard,
    "Metin Analizi": page_analysis,
    "Bilgi Doğrulama": page_verify,
    "Raporlar ve İstatistikler": page_reports,
    "Proje Hakkında": page_about,
}[page]()
