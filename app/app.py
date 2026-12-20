"""
Rol: K5 - Web Arayüzü & Raporlama
Görev: Streamlit canlı doğrulama paneli.
  - K3 Özet Modülü      : src/summarization/inference.py  (TurkishT5Summarizer.summarize)
  - K4 NLI Denetleyicisi: src/guardrail/berturk_nli.py    (FactCheckNLI.verify_claim)
  - Örnek veriler       : data/samples.json
Doğrulanmış cümleler yeşil, çelişkili (halüsinasyon) cümleler kırmızı gösterilir.

Çalıştırma (proje kök dizininden):
  streamlit run app/app.py
"""
import json
import re
import sys
from datetime import datetime
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

import components as ui  # noqa: E402
from theme import PALETTES, build_css  # noqa: E402

st.set_page_config(page_title="Hallu-NLI", page_icon="📄", layout="wide")


# =============================================================================
# K3 / K4 modülleri ve veriler
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_summarizer():
    from summarization.inference import TurkishT5Summarizer  # K3
    return TurkishT5Summarizer()


@st.cache_resource(show_spinner=False)
def load_nli():
    from guardrail.berturk_nli import FactCheckNLI  # K4
    return FactCheckNLI()


@st.cache_data(show_spinner=False)
def load_samples():
    path = ROOT / "data" / "samples.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


BENCHMARK_PATH = ROOT / "data" / "k3_v2_jury_benchmark.csv"  # K3 değerlendirme sonuçları


@st.cache_data(show_spinner=False)
def load_benchmark():
    if not BENCHMARK_PATH.exists():
        return None
    return pd.read_csv(BENCHMARK_PATH, encoding="utf-8-sig")


def split_sentences(text: str) -> list:
    """Özet metnini cümlelere ayırır (. ! ? ve ardından boşluk)."""
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def word_count(text: str) -> int:
    return len(text.split())


# =============================================================================
# Oturum durumu
# =============================================================================
ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("last_result", None)
ss.setdefault("src_text", "")
ss.setdefault("sample_idx", None)
ss.setdefault("max_len", 128)  # K3 summarize() varsayılanı
ss.setdefault("min_len", 25)   # K3 summarize() varsayılanı
# Sayfa değişince Streamlit görünmeyen girdi alanlarının değerini siler; değerleri koru.
for _k in ("src_text", "max_len", "min_len", "v_premise", "v_hypo", "sample_pick"):
    if _k in ss:
        ss[_k] = ss[_k]
if "dark" not in ss:
    try:
        ss.dark = st.context.theme.type == "dark"
    except Exception:
        ss.dark = False

C = PALETTES["dark" if ss.dark else "light"]
st.markdown(build_css(C), unsafe_allow_html=True)

STATUS_COLORS = {"Destekleniyor": C["green"], "Çelişiyor": C["red"], "Belirsiz": C["amber"]}


# =============================================================================
# Analiz hattı: K3 özet -> cümlelere ayırma -> K4 doğrulama
# =============================================================================
def run_analysis(text: str, max_len: int, min_len: int):
    summarizer = load_summarizer()
    nli = load_nli()
    summary = summarizer.summarize(text, max_length=max_len, min_length=min_len)
    results = []
    for sent in split_sentences(summary):
        r = nli.verify_claim(premise=text, hypothesis=sent)
        results.append({"text": sent, "label": r.get("label", ""), "confidence": float(r.get("confidence", 0.0))})

    counts = {"Destekleniyor": 0, "Çelişiyor": 0, "Belirsiz": 0}
    for r in results:
        counts[ui.status_of(r["label"])[1]] += 1
    total = len(results)
    src_w, sum_w = word_count(text), word_count(summary)
    title_words = text.split()[:6]
    entry = {
        "no": len(ss.history) + 1,
        "tarih": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "baslik": " ".join(title_words) + ("…" if word_count(text) > 6 else ""),
        "text": text,
        "summary": summary,
        "sentences": results,
        "src_words": src_w,
        "sum_words": sum_w,
        "src_chars": len(text),
        "sum_chars": len(summary),
        "counts": counts,
        "total": total,
        "accuracy": (counts["Destekleniyor"] / total * 100) if total else 0.0,
        "reduction": (1 - sum_w / src_w) * 100 if src_w else 0.0,
        "sample_idx": ss.sample_idx,
    }
    ss.history.append(entry)
    ss.last_result = entry


def totals():
    t = {"Destekleniyor": 0, "Çelişiyor": 0, "Belirsiz": 0}
    for h in ss.history:
        for k in t:
            t[k] += h["counts"][k]
    return t


# =============================================================================
# Grafikler
# =============================================================================
def pie_chart(t: dict):
    df = pd.DataFrame({"Durum": list(t.keys()), "Adet": list(t.values())})
    df = df[df["Adet"] > 0]
    total = df["Adet"].sum()
    df["Oran"] = df["Adet"].apply(lambda v: f"%{v / total * 100:.1f}")
    df["Yazi"] = df["Durum"].map(lambda d: "#1B2333" if d == "Belirsiz" else "#FFFFFF")
    domain = list(STATUS_COLORS.keys())
    base = alt.Chart(df).encode(
        theta=alt.Theta("Adet:Q", stack=True),
        color=alt.Color("Durum:N", scale=alt.Scale(domain=domain, range=list(STATUS_COLORS.values())), legend=None),
        tooltip=["Durum", "Adet", "Oran"],
    )
    arc = base.mark_arc(outerRadius=120, innerRadius=0, stroke=C["surface"], strokeWidth=2)
    text = base.mark_text(radius=82, fontSize=13, fontWeight="bold").encode(
        text="Oran:N",
        color=alt.Color("Yazi:N", scale=None),
    )
    return (arc + text).properties(height=270).configure_view(stroke=None).configure(background="transparent")


def bar_chart():
    df = pd.DataFrame({"Analiz No": [str(h["no"]) for h in ss.history], "Cümle Sayısı": [h["total"] for h in ss.history]})
    return (
        alt.Chart(df)
        .mark_bar(color=C["primary"], opacity=0.85, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
        .encode(
            x=alt.X("Analiz No:N", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Cümle Sayısı:Q", axis=alt.Axis(tickMinStep=1)),
            tooltip=["Analiz No", "Cümle Sayısı"],
        )
        .properties(height=270)
        .configure(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(labelColor=C["muted"], titleColor=C["muted"], gridColor=C["chart_grid"],
                        domainColor=C["border"], tickColor=C["border"], labelFontSize=12, titleFontSize=12)
    )


def legend_html():
    return ui.legend([(k, v) for k, v in STATUS_COLORS.items()])


def history_rows(items, detailed=False):
    rows = []
    for h in items:
        base = [str(h["no"]), escape(h["baslik"]) if not detailed else h["tarih"]]
        if detailed:
            base += [str(h["src_words"]), str(h["sum_words"]), str(h["counts"]["Destekleniyor"]),
                     str(h["counts"]["Çelişiyor"]), str(h["counts"]["Belirsiz"])]
        else:
            base += [h["tarih"]]
        base.append(ui.ratio_badge(h["accuracy"]))
        rows.append(base)
    return rows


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
    st.markdown(
        f'<div class="hn-brand"><div class="logo">{ui.icon("file", 24)}</div>'
        f'<div><div class="name">Hallu-NLI</div><div class="sub">NLP Tabanlı<br>Doğrulanmış Özetleme</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    page = st.radio(
        "Menü", list(PAGES.keys()), format_func=lambda p: f"{PAGES[p]} {p}",
        label_visibility="collapsed", key="page",
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    st.toggle("Karanlık mod", key="dark")
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        '<div class="hn-side-foot">Doğal Dil İşleme Dersi<br>Öğrenci Projesi · 5 Kişilik Ekip</div>',
        unsafe_allow_html=True,
    )


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


# =============================================================================
# Sayfa: Kontrol Paneli
# =============================================================================
def page_dashboard():
    html(ui.page_head("chart", "Kontrol Paneli", "Hallu-NLI: Çıkarım Denetimi ile Halüsinasyonsuz Özetleme"))
    t = totals()
    html(ui.stat_cards([
        ("blue", "file", "Analiz Edilen Metin", len(ss.history)),
        ("green", "list", "Üretilen Özet", sum(1 for h in ss.history if h["summary"])),
        ("amber", "check", "Desteklenen Cümle", t["Destekleniyor"]),
        ("red", "x", "Çelişen Cümle", t["Çelişiyor"]),
    ]))

    left, right = st.columns([1, 1.25], gap="medium")
    with left:
        with st.container(border=True, key="card_1"):
            html(ui.card_title("shield", "Bilgi Doğrulama Sonuçları"))
            if sum(t.values()):
                st.altair_chart(pie_chart(t), use_container_width=True)
                html(legend_html())
            else:
                html(ui.empty_state("Henüz analiz yok", "Metin Analizi sayfasından bir metin analiz edin."))
    with right:
        with st.container(border=True, key="card_2"):
            html(ui.card_title("list", "Son Analizler"))
            if ss.history:
                recent = list(reversed(ss.history))[:5]
                html(ui.table(["#", "Metin Başlığı", "Tarih", "Doğruluk (%)"], history_rows(recent),
                              num_cols=(0,), badge_cols=(3,), nowrap_cols=(2,)))
            else:
                html(ui.empty_state("Kayıt bulunmuyor", "Yapılan analizler burada listelenir."))

    html(
        f'<div class="hn-info">{ui.icon("info", 26)}<div><b>Proje Hakkında</b>'
        f'<span>Bu sistem, Türkçe metinleri Türkçe T5 modeliyle özetler ve üretilen özetteki her cümleyi '
        f'BERTurk tabanlı NLI (Doğal Dil Çıkarımı) modeliyle kaynak metne göre doğrular.</span></div></div>'
    )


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
        ss.sample_idx = None


def _use_sample():
    samples = load_samples()
    i = ss.get("sample_pick")
    if samples and i is not None:
        ss.src_text = samples[i]["text"]
        ss.sample_idx = i


def _clear():
    ss.src_text = ""
    ss.sample_idx = None
    ss.last_result = None


def page_analysis():
    html(ui.page_head("file", "Metin Analizi",
                      "Bir Türkçe metni analiz ederek özetini oluşturun ve doğruluk durumunu inceleyin."))
    left, right = st.columns([1, 1.1], gap="medium")

    with left:
        with st.container(border=True, key="card_3"):
            html(ui.card_title("file", "Metin Girişi"))
            tab1, tab2, tab3 = st.tabs([":material/edit: Metin Yaz", ":material/upload: Dosya Yükle (TXT)",
                                        ":material/dataset: Örnek Metin"])
            with tab1:
                st.text_area("Kaynak metin", key="src_text", height=300, label_visibility="collapsed",
                             placeholder="Özetlenecek Türkçe haber veya duyuru metnini buraya yazın...")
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
                else:
                    st.info("data/samples.json bulunamadı.")

            with st.expander("Özet parametreleri (K3)", icon=":material/tune:"):
                max_len = st.slider("Maksimum özet uzunluğu (token)", 32, 256, step=8, key="max_len")
                min_len = st.slider("Minimum özet uzunluğu (token)", 5, 120, step=5, key="min_len")
                if min_len >= max_len:
                    st.warning("Minimum uzunluk, maksimum uzunluktan küçük olmalıdır.")

            b1, b2 = st.columns([1.6, 1], gap="small")
            run = b1.button("Analiz Et", type="primary", icon=":material/play_arrow:", use_container_width=True,
                            disabled=not ss.src_text.strip() or min_len >= max_len)
            b2.button("Temizle", icon=":material/refresh:", on_click=_clear, use_container_width=True)

    if run:
        with right:
            with st.spinner("K3 özet üretiyor, K4 cümleleri doğruluyor..."):
                try:
                    run_analysis(ss.src_text, max_len, min_len)
                except Exception as e:  # model yüklenemezse arayüz çökmesin
                    st.error(f"Analiz çalıştırılamadı: {e}")

    with right:
        with st.container(border=True, key="card_4"):
            html(ui.card_title("chart", "Analiz Sonuçları"))
            r = ss.last_result
            if not r:
                html(ui.empty_state("Sonuç bekleniyor", "Metni girip “Analiz Et” düğmesine basın."))
                return
            html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("file", 20)}Oluşturulan Özet</div>'
                 f'<div class="hn-panel-body">{escape(r["summary"])}</div></div>')
            rows = [[str(i + 1), escape(s["text"]), ui.badge(s["label"], s["confidence"])]
                    for i, s in enumerate(r["sentences"])]
            html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("shield", 20)}Doğrulama Sonuçları</div>'
                 f'<div style="padding:12px">{ui.table(["#", "Özet Cümlesi", "Durum"], rows, num_cols=(0,), badge_cols=(2,))}</div></div>')
            html(ui.stat_cards([
                ("blue", "file", "Özgün Metin", f'{r["src_words"]} Kelime'),
                ("blue", "list", "Özet", f'{r["sum_words"]} Kelime'),
                ("green", "percent", "Kısaltma Oranı", f'%{r["reduction"]:.1f}'),
            ], cols=3))
            samples = load_samples()
            if r.get("sample_idx") is not None and samples:
                with st.expander("Referans özet (data/samples.json)", icon=":material/menu_book:"):
                    st.write(samples[r["sample_idx"]]["summary"])


# =============================================================================
# Sayfa: Bilgi Doğrulama
# =============================================================================
def page_verify():
    html(ui.page_head("shield", "Bilgi Doğrulama",
                      "Özet cümlelerinin kaynak metinle tutarlılığını cümle bazında inceleyin."))
    r = ss.last_result

    with st.container(border=True, key="card_5"):
        html(ui.card_title("check", "Son Analizin Cümle Bazlı Doğrulaması"))
        if not r:
            html(ui.empty_state("Henüz analiz yok", "Metin Analizi sayfasında bir metin analiz edildiğinde sonuçlar burada görünür."))
        else:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("file", 20)}Kaynak Metin</div>'
                     f'<div class="hn-panel-body scroll">{escape(r["text"])}</div></div>')
            with c2:
                cards = ""
                for s in r["sentences"]:
                    color, _ = ui.status_of(s["label"])
                    cards += (f'<div class="hn-sent {color}"><div>{escape(s["text"])}</div>'
                              f'<div style="margin-top:8px">{ui.badge(s["label"], s["confidence"], row=True)}</div></div>')
                html(f'<div class="hn-panel"><div class="hn-panel-head">{ui.icon("shield", 20)}Özet Cümleleri</div>'
                     f'<div class="hn-panel-body">{cards}</div></div>')

    with st.container(border=True, key="card_6"):
        html(ui.card_title("shield", "Tekil İddia Doğrulama (K4 NLI)"))
        c1, c2 = st.columns(2, gap="medium")
        premise = c1.text_area("Kaynak metin (öncül)", height=180, key="v_premise",
                               placeholder="Kaynak metni yazın...")
        hypo = c2.text_area("İddia / özet cümlesi (hipotez)", height=180, key="v_hypo",
                            placeholder="Doğrulanacak cümleyi yazın...")
        if st.button("Doğrula", type="primary", icon=":material/verified:",
                     disabled=not (premise.strip() and hypo.strip())):
            try:
                res = load_nli().verify_claim(premise=premise, hypothesis=hypo)
                color, _ = ui.status_of(res.get("label", ""))
                html(f'<div class="hn-sent {color}"><div>{escape(hypo)}</div>'
                     f'<div style="margin-top:8px">{ui.badge(res.get("label", ""), res.get("confidence", 0.0), row=True)}</div></div>')
            except Exception as e:
                st.error(f"Doğrulama çalıştırılamadı: {e}")


# =============================================================================
# Sayfa: Raporlar ve İstatistikler
# =============================================================================
def page_reports():
    html(ui.page_head("chart", "Raporlar ve İstatistikler", "Analiz sonuçlarına ait genel istatistikler ve raporlar"))
    t = totals()
    html(ui.stat_cards([
        ("blue", "file", "Toplam Analiz", len(ss.history)),
        ("green", "check", "Desteklenen", t["Destekleniyor"]),
        ("red", "x", "Çelişkili", t["Çelişiyor"]),
        ("amber", "help", "Belirsiz", t["Belirsiz"]),
    ]))

    if not ss.history:
        with st.container(border=True, key="card_7"):
            html(ui.empty_state("Rapor için veri yok", "Bu oturumda yapılan analizler burada raporlanır."))
    else:
        session_report()
    benchmark_report()


def session_report():
    t = totals()

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True, key="card_8"):
            html(ui.card_title("shield", "Doğrulama Sonuçlarının Dağılımı"))
            if sum(t.values()):
                st.altair_chart(pie_chart(t), use_container_width=True)
                html(legend_html())
            else:
                html(ui.empty_state("Cümle yok", "Özetlerde doğrulanacak cümle bulunamadı."))
    with c2:
        with st.container(border=True, key="card_9"):
            html(ui.card_title("chart", "Analiz Başına Cümle Sayısı"))
            st.altair_chart(bar_chart(), use_container_width=True)

    with st.container(border=True, key="card_10"):
        html(ui.card_title("list", "Son Analizler"))
        html(ui.table(
            ["No", "Tarih", "Metin Uzunluğu", "Özet Uzunluğu", "Desteklenen", "Çelişkili", "Belirsiz", "Doğruluk Oranı"],
            history_rows(list(reversed(ss.history)), detailed=True),
            num_cols=(0, 2, 3, 4, 5, 6), badge_cols=(7,), nowrap_cols=(1,),
        ))
        st.caption("Metin ve özet uzunlukları kelime sayısıdır. Kayıtlar bu tarayıcı oturumu boyunca tutulur.")
        df = pd.DataFrame([{
            "No": h["no"], "Tarih": h["tarih"], "Metin (kelime)": h["src_words"], "Özet (kelime)": h["sum_words"],
            "Desteklenen": h["counts"]["Destekleniyor"], "Çelişkili": h["counts"]["Çelişiyor"],
            "Belirsiz": h["counts"]["Belirsiz"], "Doğruluk (%)": round(h["accuracy"], 1),
            "Kısaltma (%)": round(h["reduction"], 1), "Özet": h["summary"], "Kaynak Metin": h["text"],
        } for h in ss.history])
        st.download_button("Raporu İndir (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="hallu_nli_rapor.csv", mime="text/csv", type="primary",
                           icon=":material/download:")


# =============================================================================
# Sayfa: Proje Hakkında
# =============================================================================
def benchmark_report():
    with st.container(border=True, key="card_bench"):
        html(ui.card_title("chart", "Model Karşılaştırması (K3 Jüri Benchmark)"))
        df = load_benchmark()
        if df is None:
            html(ui.empty_state("Benchmark dosyası bulunamadı",
                                "K3 sonuç dosyasını data/k3_v2_jury_benchmark.csv konumuna ekleyin."))
            return
        name_col = df.columns[0]
        metrics = [c for c in df.columns[1:]]

        # Tablo
        headers = [name_col] + [m.replace("-", "\u2011") for m in metrics]  # tire kırılmasın
        rows, demo_rows = [], []
        for i, (_, r) in enumerate(df.iterrows()):
            name = escape(str(r[name_col]))
            if "Canlı Demo" in name:
                demo_rows.append(i)
            rows.append([name] + [f"{r[m]:.1f}" if isinstance(r[m], float) else escape(str(r[m])) for m in metrics])
        html(ui.table(headers, rows, num_cols=tuple(range(1, len(headers))), nowrap_cols=(0,),
                      compact=True, highlight_rows=tuple(demo_rows)))
        st.caption(f"Kaynak: K3 değerlendirme çıktısı ({BENCHMARK_PATH.name}).")

        # Grafik: seçilen metriğe göre sistemler
        c1, c2 = st.columns([1, 2.2], gap="medium")
        with c1:
            metric = st.selectbox("Grafikte gösterilecek metrik", metrics,
                                  index=metrics.index("ROUGE-L") if "ROUGE-L" in metrics else 0, key="bench_metric")
            hide_ref = st.toggle("İnsan referans satırını gizle", value=True, key="bench_hide_ref")
        plot = df[[name_col, metric]].copy()
        if hide_ref:
            plot = plot[~plot[name_col].str.contains("İnsan Referans", na=False)]
        plot["Renk"] = plot[name_col].map(lambda n: C["green"] if "Canlı Demo" in str(n) else C["primary"])
        chart = (
            alt.Chart(plot)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=22)
            .encode(
                y=alt.Y(f"{name_col}:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
                x=alt.X(f"{metric}:Q", title=metric),
                color=alt.Color("Renk:N", scale=None),
                tooltip=[name_col, metric],
            )
        )
        labels = chart.mark_text(align="left", dx=6, fontSize=12, color=C["text"]).encode(
            text=alt.Text(f"{metric}:Q", format=".1f"), color=alt.value(C["text"]))
        with c2:
            st.altair_chart(
                (chart + labels).properties(height=max(200, 46 * len(plot)))
                .configure(background="transparent").configure_view(stroke=None)
                .configure_axis(labelColor=C["text"], titleColor=C["muted"], gridColor=C["chart_grid"],
                                domainColor=C["border"], tickColor=C["border"], labelFontSize=12, titleFontSize=12),
                use_container_width=True,
            )


def page_about():
    html(ui.page_head("info", "Proje Hakkında",
                      "Türkçe Metinler İçin Halüsinasyonsuz Otomatik Özetleme ve Çıkarımsal Tutarlılık Denetçisi"))
    with st.container(border=True, key="card_11"):
        html(ui.card_title("info", "Projenin Amacı"))
        st.write(
            "Üretken seq2seq modelleri akıcı özetler üretse de kaynak metinde geçmeyen bilgiler (halüsinasyon) "
            "üretebilir. Bu proje, Türkçe haber ve duyuru metinlerini soyutlayarak (abstractive) özetler ve "
            "üretilen özet iddialarını cümle bazında kaynak metin üzerinden mantıksal çıkarım (NLI) ile denetler. "
            "Referans: Stanford CS224N (HALLU-NLI)."
        )
    with st.container(border=True, key="card_12"):
        html(ui.card_title("chart", "İki Kademeli Hibrit Mimari"))
        html('<div class="hn-step"><div class="n">1</div><div><b>Üretim Katmanı</b><span>Türkçe T5 / mT5 modeli, '
             'MLSum Türkçe ve TR-News veri setleri üzerinde uzun metinleri soyutlayarak özetler.</span></div></div>'
             '<div class="hn-step"><div class="n">2</div><div><b>NLI Guardrail Katmanı</b><span>Özet cümleleri ayrıştırılır; '
             'BERTurk tabanlı NLI modeli her iddiayı kaynak metinle karşılaştırarak Doğrulanıyor (Entailment) veya '
             'Çelişiyor (Contradiction) etiketi ve güven skoru üretir.</span></div></div>')
    with st.container(border=True, key="card_13"):
        html(ui.card_title("list", "Ekip Görev Dağılımı"))
        roles = [
            ("K1", "Veri & Tokenizer Mühendisi", "MLSum, TR-News veri hazırlığı, tokenizasyon ve metin parçalama.", "src/utils/"),
            ("K2", "Baseline & Metrik Uzmanı", "TextRank klasik özetleme ve ROUGE-1/2/L, BLEU değerlendirme hattı.", "src/baseline/"),
            ("K3", "Seq2Seq Model Uzmanı", "Türkçe T5 mimarisi, sıfır vuruş testleri ve fine-tuning.", "src/summarization/"),
            ("K4", "NLI Güvenlik Denetçisi", "BERTurk NLI çıkarım motoru, anlamsal eşleme ve güven skorlama.", "src/guardrail/"),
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
