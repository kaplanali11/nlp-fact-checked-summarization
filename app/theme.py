"""
Rol: K5 - Web Arayüzü & Raporlama
Görev: Açık / koyu tema renkleri ve arayüz stil dosyası (CSS).
"""

PALETTES = {
    "light": {
        "bg": "#F4F6FB",
        "surface": "#FFFFFF",
        "surface_alt": "#F8FAFD",
        "border": "#E3E8F0",
        "text": "#1B2333",
        "muted": "#5B6578",
        "primary": "#2563EB",
        "primary_soft": "#E8F0FE",
        "primary_text": "#FFFFFF",
        "sidebar": "#16203A",
        "sidebar_text": "#D7DEEC",
        "sidebar_active": "#2563EB",
        "sidebar_hover": "#233056",
        "green": "#16A34A", "green_soft": "#E7F6EC", "green_text": "#166534",
        "red": "#DC2626", "red_soft": "#FDECEC", "red_text": "#991B1B",
        "amber": "#D97706", "amber_soft": "#FEF5E1", "amber_text": "#92400E",
        "blue_soft": "#E8F0FE", "blue_text": "#1E40AF",
        "chart_grid": "#E3E8F0",
    },
    "dark": {
        "bg": "#0E1320",
        "surface": "#171E2E",
        "surface_alt": "#1D2638",
        "border": "#2A3449",
        "text": "#E6EAF2",
        "muted": "#9AA4B8",
        "primary": "#3B82F6",
        "primary_soft": "#1B2A4A",
        "primary_text": "#FFFFFF",
        "sidebar": "#0A0F1A",
        "sidebar_text": "#C9D1E0",
        "sidebar_active": "#2563EB",
        "sidebar_hover": "#18213A",
        "green": "#22C55E", "green_soft": "#13301F", "green_text": "#86EFAC",
        "red": "#F87171", "red_soft": "#3A1A1C", "red_text": "#FCA5A5",
        "amber": "#FBBF24", "amber_soft": "#3A2E12", "amber_text": "#FCD34D",
        "blue_soft": "#1B2A4A", "blue_text": "#93C5FD",
        "chart_grid": "#2A3449",
    },
}


def build_css(c: dict) -> str:
    return f"""
<style>
:root {{ color-scheme: {'dark' if c['bg'].startswith('#0') else 'light'}; }}

/* ---- Genel zemin ve yazı ---- */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background: {c['bg']} !important;
    color: {c['text']} !important;
}}
[data-testid="stHeader"] {{ background: transparent !important; }}
[data-testid="stMainBlockContainer"], .block-container {{
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1320px;
}}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2,
.stApp h3, .stApp h4, [data-testid="stMarkdownContainer"] {{
    color: {c['text']};
}}
[data-testid="stWidgetLabel"] p {{ color: {c['text']} !important; font-weight: 600; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {c['muted']} !important; }}

/* ---- Kenar çubuğu ---- */
[data-testid="stSidebar"] {{
    background: {c['sidebar']} !important;
    border-right: 1px solid {c['border']};
}}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] div,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ color: {c['sidebar_text']} !important; }}
[data-testid="stSidebarHeader"] {{ margin-bottom: 0; }}
[data-testid="stSidebarCollapseButton"] span, [data-testid="stSidebarCollapseButton"] button {{ color: {c['sidebar_text']} !important; }}
[data-testid="stSidebar"] [data-testid="stElementContainer"], [data-testid="stSidebar"] [data-testid="stRadio"] {{ width: 100% !important; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{ gap: 4px; width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {{ width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
    display: flex; width: 100%; padding: 11px 14px; border-radius: 10px; margin: 0;
    cursor: pointer; transition: background .15s ease;
}}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {{ width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid]) {{ display: none !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-hovered="true"] {{ background: {c['sidebar_hover']}; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{ background: {c['sidebar_active']}; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] span {{ color: #FFFFFF !important; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{ font-size: 15px; font-weight: 500; margin: 0; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p > span[role="img"] {{ margin-right: 10px; font-size: 20px; }}
[data-testid="stSidebar"] hr {{ border: none; border-top: 1px solid rgba(255,255,255,.12); margin: 1rem 0; }}

/* Tema anahtarı (toggle) */
[data-testid="stCheckbox"] label {{ align-items: center; gap: 10px; }}
[data-testid="stCheckbox"] label > span + div {{
    background: {c['border']} !important; border: none !important;
}}
[data-testid="stSidebar"] [data-testid="stCheckbox"] label > span + div {{ background: #3A4766 !important; }}
[data-testid="stCheckbox"] label:has(input:checked) > span + div {{ background: {c['primary']} !important; }}
[data-testid="stCheckbox"] label > span + div > div {{ background: #FFFFFF !important; }}
[data-testid="stSidebar"] [data-testid="stCheckbox"] p {{ font-size: 15px; }}

/* ---- Düzen: eşit boşluklar, yan yana kartlar eşit yükseklikte ---- */
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{ gap: 1.25rem; }}
[class*="st-key-card"] [data-testid="stVerticalBlock"] {{ gap: 1rem; }}
[data-testid="stMarkdownContainer"]:has(> [class^="hn-"]) {{ margin-bottom: 0 !important; }}
[data-testid="stHorizontalBlock"] {{ align-items: stretch !important; }}
[data-testid="stColumn"] {{ align-self: stretch !important; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{ height: 100%; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:last-child {{ flex: 1 1 auto; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:last-child > [class*="st-key-card"] {{ height: 100%; }}

/* ---- Kart (anahtarlı border=True container) ---- */
[class*="st-key-card"] {{
    background: {c['surface']} !important;
    border: 1px solid {c['border']} !important;
    border-radius: 14px !important;
    padding: 22px 22px 22px !important;
    box-shadow: 0 1px 2px rgba(16,24,40,.04);
}}

/* ---- Girdi alanları ---- */
[data-testid="stTextAreaRootElement"], [data-testid="stTextInputRootElement"] {{
    background: {c['surface_alt']} !important;
    border: 1px solid {c['border']} !important;
    border-radius: 10px !important;
}}
[data-testid="stTextAreaRootElement"]:focus-within {{ border-color: {c['primary']} !important; box-shadow: 0 0 0 3px {c['primary_soft']}; }}
[data-testid="stTextArea"] textarea {{
    background: transparent !important; color: {c['text']} !important;
    font-size: 15px; line-height: 1.65; padding: 12px 14px !important; caret-color: {c['primary']};
}}
[data-testid="stTextArea"] textarea::placeholder {{ color: {c['muted']} !important; opacity: 1; }}

[data-testid="stSelectbox"] [role="group"] {{
    background: {c['surface_alt']} !important;
    border: 1px solid {c['border']} !important; border-radius: 10px !important;
}}
[data-testid="stSelectbox"] input {{ color: {c['text']} !important; background: transparent !important; }}
[data-testid="stSelectbox"] button svg {{ fill: {c['muted']} !important; }}
[data-testid="stSelectboxVirtualDropdown"] {{
    background: {c['surface']} !important; border: 1px solid {c['border']} !important;
    border-radius: 10px !important; box-shadow: 0 10px 30px rgba(0,0,0,.18) !important;
}}
[data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {{ background: {c['surface']} !important; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {{ background: {c['surface']} !important; color: {c['text']} !important; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] * {{ color: {c['text']} !important; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered="true"] {{ background: {c['primary_soft']} !important; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-selected="true"] * {{ color: {c['primary']} !important; font-weight: 600; }}

[data-testid="stFileUploaderDropzone"] {{
    background: {c['surface_alt']} !important;
    border: 1.5px dashed {c['border']} !important; border-radius: 10px !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] * {{ color: {c['muted']} !important; }}
[data-testid="stFileUploaderFile"] * {{ color: {c['text']} !important; }}

/* Kaydırıcı */
[data-testid="stSlider"] [data-testid="stSliderTickBarMin"], [data-testid="stSlider"] [data-testid="stSliderTickBarMax"],
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] {{ color: {c['muted']} !important; }}
[data-testid="stSliderThumbValue"] * {{ color: {c['primary']} !important; }}

/* ---- Düğmeler ---- */
[data-testid^="stBaseButton"] {{
    border-radius: 10px !important; padding: 0.55rem 1.2rem !important;
    font-weight: 600 !important; min-height: 46px;
}}
[data-testid="stBaseButton-secondary"] {{
    background: {c['surface']} !important; color: {c['text']} !important;
    border: 1px solid {c['border']} !important;
}}
[data-testid="stBaseButton-secondary"] p, [data-testid="stBaseButton-secondary"] span {{ color: {c['text']} !important; }}
[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {{ border-color: {c['primary']} !important; }}
[data-testid="stBaseButton-secondary"]:hover:not(:disabled) p,
[data-testid="stBaseButton-secondary"]:hover:not(:disabled) span {{ color: {c['primary']} !important; }}
[data-testid="stBaseButton-primary"] {{
    background: {c['primary']} !important; border: 1px solid {c['primary']} !important; color: #FFFFFF !important;
}}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primary"] span {{ color: #FFFFFF !important; }}
[data-testid="stBaseButton-primary"]:hover:not(:disabled) {{ filter: brightness(1.08); }}
[data-testid^="stBaseButton"]:disabled {{ opacity: .5 !important; cursor: not-allowed; }}
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {{ min-height: 38px; padding: .3rem .9rem !important; }}

/* ---- Sekmeler ---- */
[data-testid="stTabs"] [role="tablist"] {{
    gap: 4px; background: {c['surface_alt']}; padding: 5px;
    border-radius: 10px; border: 1px solid {c['border']}; width: 100%;
}}
[data-testid="stTab"] {{
    flex: 1 1 0; justify-content: center; min-height: 40px; padding: 0 12px !important;
    border-radius: 8px; background: transparent; margin: 0 !important;
}}
[data-testid="stTab"] p {{ color: {c['muted']} !important; font-weight: 600; font-size: 14px; white-space: nowrap; }}
[data-testid="stTab"][aria-selected="true"] {{ background: {c['surface']} !important; box-shadow: 0 1px 3px rgba(0,0,0,.14); }}
[data-testid="stTab"][aria-selected="true"] p, [data-testid="stTab"][aria-selected="true"] span {{ color: {c['primary']} !important; }}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none !important; }}
[data-testid="stTabs"] [role="tablist"]::after, [data-testid="stTabs"] [role="tablist"]::before {{ display: none !important; }}
[data-testid="stTabs"] [role="tabpanel"] {{ padding-top: 14px; }}

/* Uyarılar & expander */
[data-testid="stAlert"] {{ border-radius: 10px; }}
[data-testid="stExpander"] details {{
    background: {c['surface_alt']} !important; border: 1px solid {c['border']} !important; border-radius: 10px !important;
}}
[data-testid="stExpander"] summary {{ padding: 12px 14px !important; }}
[data-testid="stExpander"] summary * {{ color: {c['text']} !important; }}
[data-testid="stExpanderDetails"] {{ border: none !important; padding: 4px 16px 14px !important; }}
[data-testid="stSpinner"] * {{ color: {c['muted']} !important; }}
[data-testid="stToolbar"] *, [data-testid="stHeader"] button span {{ color: {c['muted']} !important; }}

/* ---- Özel bileşenler ---- */
.hn-page-head {{ display:flex; align-items:center; gap:16px; margin-bottom: 6px; }}
.hn-page-head .ico {{ width:48px; height:48px; border-radius:12px; display:flex; align-items:center; justify-content:center;
    background:{c['primary_soft']}; color:{c['primary']}; flex-shrink:0; }}
.hn-page-head h1 {{ margin:0; padding:0; font-size: 30px; font-weight: 700; line-height:1.2; color:{c['text']}; }}
.hn-page-head p {{ margin:4px 0 0; color:{c['muted']} !important; font-size:15px; }}
.hn-divider {{ height:1px; background:{c['border']}; margin: 18px 0 2px; }}

.hn-brand {{ display:flex; align-items:center; gap:12px; padding: 4px 6px 6px; }}
.hn-brand .logo {{ width:42px; height:42px; border-radius:10px; background:{c['sidebar_active']};
    display:flex; align-items:center; justify-content:center; flex-shrink:0; }}
.hn-brand .logo svg {{ color:#fff; stroke:#fff; }}
.hn-brand .name {{ font-size:22px; font-weight:700; color:#FFFFFF !important; line-height:1.1; }}
.hn-brand .sub {{ font-size:12.5px; opacity:.75; margin-top:3px; line-height:1.3; }}
.hn-side-foot {{ font-size:12.5px; opacity:.7; line-height:1.5; padding: 0 6px; }}

.hn-stats {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:16px; }}
.hn-stats.three {{ grid-template-columns: repeat(3, minmax(0,1fr)); }}
@media (max-width: 1100px) {{ .hn-stats {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} }}
.hn-stats.three {{ grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap:12px; }}
.hn-stats.three .hn-stat {{ flex-direction:column; align-items:flex-start; gap:10px; padding:14px 16px; }}
.hn-stats.three .hn-stat .ico {{ width:36px; height:36px; }}
.hn-stats.three .hn-stat .ico svg {{ width:20px; height:20px; }}
.hn-stats.three .hn-stat .lbl {{ white-space:normal; font-size:13px; }}
.hn-stats.three .hn-stat .val {{ font-size:21px; }}
@media (max-width: 640px)  {{ .hn-stats {{ grid-template-columns: 1fr; }} }}
.hn-stat {{ display:flex; align-items:center; gap:14px; padding:18px 20px; border-radius:14px;
    border:1px solid {c['border']}; min-width:0; }}
.hn-stat .ico {{ width:46px; height:46px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex-shrink:0; }}
.hn-stat .lbl {{ font-size:14px; font-weight:600; color:{c['muted']} !important; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.hn-stat .val {{ font-size:28px; font-weight:700; line-height:1.15; margin-top:2px; color:{c['text']} !important; }}
.hn-stat.blue  {{ background:{c['blue_soft']}; }}  .hn-stat.blue .ico  {{ color:{c['primary']}; background:{c['surface']}; }}
.hn-stat.green {{ background:{c['green_soft']}; }} .hn-stat.green .ico {{ color:{c['green']}; background:{c['surface']}; }}
.hn-stat.amber {{ background:{c['amber_soft']}; }} .hn-stat.amber .ico {{ color:{c['amber']}; background:{c['surface']}; }}
.hn-stat.red   {{ background:{c['red_soft']}; }}   .hn-stat.red .ico   {{ color:{c['red']}; background:{c['surface']}; }}

.hn-card-title {{ display:flex; align-items:center; gap:10px; font-size:18px; font-weight:700;
    color:{c['text']}; margin: 0; }}
.hn-card-title svg {{ color:{c['primary']}; flex-shrink:0; }}

.hn-panel {{ background:{c['surface_alt']}; border:1px solid {c['border']}; border-radius:12px; overflow:hidden; }}
.hn-panel-head {{ display:flex; align-items:center; gap:10px; padding:12px 16px; background:{c['primary_soft']};
    font-weight:700; font-size:16px; color:{c['text']}; }}
.hn-panel-head svg {{ color:{c['primary']}; }}
.hn-panel .hn-table-wrap {{ border-radius:10px; }}
.hn-panel-body.scroll {{ max-height: 560px; overflow-y: auto; }}
.hn-panel-body {{ padding:14px 16px; font-size:15.5px; line-height:1.65; color:{c['text']}; }}

.hn-table-wrap {{ width:100%; overflow-x:auto; border:1px solid {c['border']}; border-radius:12px; }}
table.hn-table {{ width:100%; border-collapse:separate; border-spacing:0; font-size:14.5px; margin:0 !important; border:none !important; }}
table.hn-table th, table.hn-table td {{ border-left:none !important; border-right:none !important; border-top:none !important; }}
table.hn-table th + th, table.hn-table td + td {{ border-left:1px solid {c['border']} !important; }}
table.hn-table td.nw {{ white-space:nowrap; }}
.hn-compact table.hn-table {{ font-size:13.5px; }}
.hn-compact table.hn-table th {{ white-space:normal !important; line-height:1.3; padding:10px 10px; vertical-align:bottom; }}
.hn-compact table.hn-table th.num {{ min-width:72px; max-width:110px; width:auto; }}
.hn-compact table.hn-table td.num {{ width:auto; }}
.hn-compact table.hn-table td {{ padding:10px 10px; }}
.hn-compact table.hn-table tr.hl td {{ background:{c['green_soft']}; font-weight:600; }}
table.hn-table th {{ background:{c['surface_alt']}; color:{c['muted']}; font-weight:700; text-align:left;
    padding:11px 14px; border-bottom:1px solid {c['border']}; white-space:nowrap; }}
table.hn-table td {{ padding:11px 14px; border-bottom:1px solid {c['border']}; color:{c['text']}; vertical-align:middle; }}
table.hn-table tr:last-child td {{ border-bottom:none; }}
table.hn-table td.num, table.hn-table th.num {{ text-align:center; white-space:nowrap; }}
table.hn-table td.w-badge, table.hn-table th.w-badge {{ white-space:nowrap; width:1%; }}
table.hn-table td.num, table.hn-table th.num {{ width:1%; }}

.hn-badge {{ display:inline-flex; align-items:center; gap:6px; padding:4px 11px; border-radius:999px;
    font-size:13px; font-weight:600; white-space:nowrap; }}
.hn-badge.green {{ background:{c['green_soft']}; color:{c['green_text']}; }}
.hn-badge.red   {{ background:{c['red_soft']};   color:{c['red_text']}; }}
.hn-badge.amber {{ background:{c['amber_soft']}; color:{c['amber_text']}; }}
.hn-badge .dot {{ width:8px; height:8px; border-radius:50%; background:currentColor; }}
.hn-conf {{ color:{c['muted']}; font-size:12.5px; white-space:nowrap; }}
.hn-badge-wrap {{ display:inline-flex; flex-direction:column; align-items:flex-start; gap:4px; }}
.hn-badge-wrap.row {{ flex-direction:row; align-items:center; gap:10px; }}

.hn-sent {{ border-left:4px solid; border-radius:10px; padding:12px 16px; margin-bottom:10px; line-height:1.6; }}
.hn-sent.green {{ background:{c['green_soft']}; border-color:{c['green']}; }}
.hn-sent.red   {{ background:{c['red_soft']};   border-color:{c['red']}; }}
.hn-sent.amber {{ background:{c['amber_soft']}; border-color:{c['amber']}; }}

.hn-counter {{ display:flex; justify-content:flex-end; margin: -6px 0 0; }}
.hn-counter span {{ background:{c['surface_alt']}; border:1px solid {c['border']}; border-radius:8px;
    padding:4px 10px; font-size:13px; color:{c['muted']} !important; }}

.hn-empty {{ text-align:center; padding:38px 20px; color:{c['muted']}; }}
.hn-empty svg {{ color:{c['muted']}; opacity:.7; margin-bottom:10px; }}
.hn-empty b {{ display:block; color:{c['text']}; font-size:16px; margin-bottom:4px; }}

.hn-info {{ display:flex; gap:16px; align-items:flex-start; padding:18px 22px; border-radius:14px;
    background:{c['primary_soft']}; border:1px solid {c['border']}; margin-top: 4px; }}
.hn-info svg {{ color:{c['primary']}; flex-shrink:0; margin-top:2px; }}
.hn-info b {{ display:block; font-size:16.5px; margin-bottom:4px; color:{c['text']}; }}
.hn-info span {{ color:{c['text']}; line-height:1.6; }}

.hn-legend {{ display:flex; flex-wrap:wrap; gap:18px; justify-content:center; margin-top:6px; }}
.hn-legend div {{ display:flex; align-items:center; gap:8px; font-size:14px; color:{c['text']}; }}
.hn-legend i {{ width:12px; height:12px; border-radius:50%; display:inline-block; }}

.hn-role {{ display:grid; grid-template-columns: repeat(5, minmax(0,1fr)); gap:14px; }}
@media (max-width: 1100px) {{ .hn-role {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} }}
@media (max-width: 640px)  {{ .hn-role {{ grid-template-columns: 1fr; }} }}
.hn-role > div {{ background:{c['surface_alt']}; border:1px solid {c['border']}; border-radius:12px; padding:14px 16px; min-width:0; }}
.hn-role .k {{ font-size:12.5px; font-weight:700; color:{c['primary']}; letter-spacing:.4px; }}
.hn-role .t {{ font-weight:700; margin:4px 0 6px; color:{c['text']}; }}
.hn-role .d {{ font-size:13.5px; color:{c['muted']}; line-height:1.55; }}
.hn-role .p {{ font-size:12.5px; margin-top:8px; color:{c['muted']}; font-family: ui-monospace, monospace; word-break: break-all; }}
.hn-step {{ display:flex; gap:14px; padding:14px 16px; border:1px solid {c['border']}; border-radius:12px;
    background:{c['surface_alt']}; margin-bottom:12px; }}
.hn-step .n {{ width:32px; height:32px; border-radius:50%; background:{c['primary']}; color:#fff; font-weight:700;
    display:flex; align-items:center; justify-content:center; flex-shrink:0; }}
.hn-step b {{ display:block; color:{c['text']}; margin-bottom:3px; }}
.hn-step span {{ color:{c['muted']}; line-height:1.55; font-size:14.5px; }}

.hn-note {{ border-radius:10px; padding:10px 14px; font-size:14px; line-height:1.55; border-left:4px solid; margin: 0; }}
.hn-note.red   {{ background:{c['red_soft']};   border-color:{c['red']};   color:{c['text']}; }}
.hn-note.amber {{ background:{c['amber_soft']}; border-color:{c['amber']}; color:{c['text']}; }}
.hn-note.blue  {{ background:{c['primary_soft']}; border-color:{c['primary']}; color:{c['text']}; }}
.hn-note .mono, .mono {{ font-family: ui-monospace, monospace; font-size: 12.5px; word-break: break-word; }}
.hn-small {{ font-size: 12.5px; color:{c['muted']}; word-break: break-word; }}
.hn-evidence {{ margin-top:8px; font-size:13.5px; color:{c['muted']}; line-height:1.55;
    border-top:1px dashed {c['border']}; padding-top:7px; }}
.hn-evidence b {{ color:{c['text']}; }}
.hn-ev-reason {{ margin-top:4px; font-size:12.5px; color:{c['amber_text']}; }}
.hn-probs {{ margin-top:4px; font-size:12px; color:{c['muted']}; font-family: ui-monospace, monospace; }}

/* Çoklu seçim, metin kutusu, segment kontrolü, durum kutusu */
[data-testid="stMultiSelect"] [role="group"], [data-testid="stMultiSelect"] > div > div:has(input) {{
    background: {c['surface_alt']} !important; border-color: {c['border']} !important; border-radius: 10px !important;
}}
[data-testid="stMultiSelect"] input {{ color: {c['text']} !important; background: transparent !important; }}
[data-testid="stTextInputRootElement"] input {{ background: transparent !important; color: {c['text']} !important; }}
[data-testid="stButtonGroup"] button {{ border-radius: 8px !important; min-height: 38px; }}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] p {{ color: {c['text']}; }}

[data-testid="stMultiSelect"] [data-tag] {{
    background: {c['primary_soft']} !important; border: 1px solid {c['primary']} !important; border-radius: 8px !important;
}}
[data-testid="stMultiSelect"] [data-tag] span {{ color: {c['primary']} !important; font-weight: 600; }}
[data-testid="stMultiSelect"] [data-tag] button svg {{ fill: {c['primary']} !important; color: {c['primary']} !important; }}
[data-testid="stMultiSelect"] button svg {{ fill: {c['muted']}; }}
[data-testid="stMultiSelectDropdown"] {{
    background: {c['surface']} !important; border: 1px solid {c['border']} !important;
    border-radius: 10px !important; box-shadow: 0 10px 30px rgba(0,0,0,.18) !important;
}}
[data-testid="stMultiSelectDropdown"] [role="listbox"], [data-testid="stMultiSelectDropdown"] [role="option"] {{
    background: {c['surface']} !important; color: {c['text']} !important;
}}
[data-testid="stMultiSelectDropdown"] [role="option"] * {{ color: {c['text']} !important; }}
[data-testid="stMultiSelectDropdown"] [role="option"][data-focused="true"],
[data-testid="stMultiSelectDropdown"] [role="option"][data-hovered="true"] {{ background: {c['primary_soft']} !important; }}
[data-testid="stButtonGroup"] button {{
    background: {c['surface']} !important; border: 1px solid {c['border']} !important;
}}
[data-testid="stButtonGroup"] button p {{ color: {c['text']} !important; font-weight: 500; }}
[data-testid="stButtonGroup"] button[data-selected="true"] {{
    background: {c['primary_soft']} !important; border-color: {c['primary']} !important;
}}
[data-testid="stButtonGroup"] button[data-selected="true"] p {{ color: {c['primary']} !important; font-weight: 700; }}

.hn-stats.three.two {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
[data-testid="stTooltipIcon"] svg {{ fill: none !important; stroke: {c['muted']} !important; color: {c['muted']} !important; }}
[data-testid="stTooltipIcon"] button {{ background: transparent !important; }}
[data-testid="stStatusWidget"], [data-testid="stExpander"] details summary svg {{ color: {c['muted']}; }}

table.hn-table td.trunc {{ max-width: 0; width: 45%; }}
table.hn-table td.trunc span {{ display:block; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
[class*="st-key-card_a2"] [data-testid="stTabs"] [role="tablist"] {{ flex-wrap: wrap; }}
[class*="st-key-card_a2"] [data-testid="stTab"] {{ flex: 1 1 auto; }}
[class*="st-key-card_a2"] [data-testid="stTabs"] button[aria-label*="croll"], [data-testid="stTabs"] [data-testid="stTabScrollButton"] {{ display:none !important; }}
</style>
"""
