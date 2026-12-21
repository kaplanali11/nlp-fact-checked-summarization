"""
Rol: K5 - Web Arayüzü & Raporlama
Görev: Tekrar kullanılan arayüz parçaları (ikonlar, kartlar, tablolar, rozetler).
"""
from html import escape

_ICON_PATHS = {
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "list": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M7 8h10"/><path d="M7 12h10"/><path d="M7 16h6"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/>',
    "x": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M8 17V11"/><path d="M13 17V7"/><path d="M18 17v-4"/>',
    "home": '<path d="m3 10 9-7 9 7v10a2 2 0 0 1-2 2h-4v-7H9v7H5a2 2 0 0 1-2-2z"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "percent": '<path d="M19 5 5 19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "inbox": '<path d="M22 12h-6l-2 3h-4l-2-3H2"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
}


def icon(name: str, size: int = 22) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[name]}</svg>'
    )


# K4 raporu (src/guardrail/schemas.py) -> arayüz durumu.
# Renk her zaman K4'ün "ui_color" alanından gelir; metin "verdict" alanından.
VERDICT_TEXT = {
    "entailment": "Destekleniyor",
    "neutral": "Desteklenmiyor",
    "contradiction": "Çelişiyor",
}


def verdict_view(item: dict):
    color = "green" if item.get("ui_color") == "green" else "red"
    return color, VERDICT_TEXT.get(item.get("verdict"), str(item.get("verdict", "")))


def page_head(ico: str, title: str, subtitle: str) -> str:
    return (
        f'<div class="hn-page-head"><div class="ico">{icon(ico, 26)}</div>'
        f'<div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div></div>'
        f'<div class="hn-divider"></div>'
    )


def stat_cards(items: list, cols: int = 4) -> str:
    """items: [(renk, ikon, etiket, değer), ...]"""
    cls = {3: "hn-stats three", 2: "hn-stats three two"}.get(cols, "hn-stats")
    cards = "".join(
        f'<div class="hn-stat {color}"><div class="ico">{icon(ico, 24)}</div>'
        f'<div style="min-width:0"><div class="lbl">{escape(label)}</div><div class="val">{escape(str(value))}</div></div></div>'
        for color, ico, label, value in items
    )
    return f'<div class="{cls}">{cards}</div>'


def card_title(ico: str, title: str) -> str:
    return f'<div class="hn-card-title">{icon(ico, 22)}<span>{escape(title)}</span></div>'


def badge(item: dict, row: bool = False, show_conf: bool = True) -> str:
    color, text = verdict_view(item)
    confidence = item.get("confidence") if show_conf else None
    conf = ""
    if confidence is not None:
        conf = f'<span class="hn-conf">Güven: %{float(confidence) * 100:.1f}</span>'
    return (f'<span class="hn-badge-wrap{" row" if row else ""}"><span class="hn-badge {color}">'
            f'<span class="dot"></span>{text}</span>{conf}</span>')


def plain_badge(color: str, text: str) -> str:
    return f'<span class="hn-badge {color}"><span class="dot"></span>{escape(text)}</span>'


def ratio_badge(value: float) -> str:
    color = "green" if value >= 70 else ("amber" if value >= 40 else "red")
    return f'<span class="hn-badge {color}">%{value:.1f}</span>'


def table(headers: list, rows: list, num_cols=(), badge_cols=(), nowrap_cols=(), compact=False, highlight_rows=(), trunc_cols=()) -> str:
    """rows içindeki hücreler HTML olarak kabul edilir; düz metinleri çağıran escape etmelidir."""
    th = "".join(
        f'<th class="{"num" if i in num_cols else ("w-badge" if i in badge_cols else "")}">{escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    body = ""
    for ri, r in enumerate(rows):
        tds = ""
        for i, cell in enumerate(r):
            cls = "num" if i in num_cols else ("w-badge" if i in badge_cols else ("nw" if i in nowrap_cols else ""))
            if i in trunc_cols:
                cls = "trunc"
                cell = f'<span title="{cell}">{cell}</span>'

            tds += f'<td class="{cls}">{cell}</td>'
        body += f'<tr class="{"hl" if ri in highlight_rows else ""}">{tds}</tr>'
    wrap = "hn-table-wrap hn-compact" if compact else "hn-table-wrap"
    return f'<div class="{wrap}"><table class="hn-table"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def empty_state(title: str, text: str) -> str:
    return f'<div class="hn-empty">{icon("inbox", 40)}<b>{escape(title)}</b>{escape(text)}</div>'


def legend(items: list) -> str:
    return '<div class="hn-legend">' + "".join(
        f'<div><i style="background:{col}"></i>{escape(name)}</div>' for name, col in items
    ) + "</div>"
