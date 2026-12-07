"""
Composants d'interface réutilisables (CSS, en-têtes, cartes, badges).
Icônes : SVG Lucide intégrés (pas d'emoji, cf. checklist ui-ux-pro-max).
"""

from __future__ import annotations

import html

import streamlit as st

from src.theme import COLORS, FONT_FAMILY, MONO_FAMILY

# Icônes Lucide (https://lucide.dev, licence ISC) - tracés SVG
_ICONS = {
    "landmark": '<line x1="3" x2="21" y1="22" y2="22"/><line x1="6" x2="6" y1="18" y2="11"/><line x1="10" x2="10" y1="18" y2="11"/><line x1="14" x2="14" y1="18" y2="11"/><line x1="18" x2="18" y1="18" y2="11"/><polygon points="12 2 20 7 4 7"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "brain": '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "sparkles": '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "lightbulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "arrow": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "user": '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
}


def icon(name: str, size: int = 20, color: str = "currentColor") -> str:
    """Renvoie une icône SVG décorative (aria-hidden)."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" focusable="false">{_ICONS[name]}</svg>'
    )


def inject_css() -> None:
    """Feuille de style globale (polices, cartes, métriques, navigation)."""
    c = COLORS
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&family=Fira+Sans:wght@400;500;600;700&display=swap');

/* La police principale est définie dans .streamlit/config.toml ;
   on protège ici la police des icônes Material (sinon le nom de l'icône s'affiche en texte). */
[data-testid="stIconMaterial"], span[role="img"][translate="no"] {{
    font-family: "Material Symbols Rounded" !important;
}}
code, pre, .mono {{ font-family: {MONO_FAMILY} !important; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3 {{ color: {c['foreground']}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 700 !important; }}
h2 {{ font-weight: 600 !important; font-size: 1.45rem !important; }}
h3 {{ font-weight: 600 !important; font-size: 1.15rem !important; }}

/* ---------- Barre latérale ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #1E1B4B 0%, #2E1065 100%);
}}
section[data-testid="stSidebar"] * {{ color: #EDE9FE; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; width: 100%; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div {{ width: 100%; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child:not([data-testid]) {{ display: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 1rem; }}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] span {{ color: #EDE9FE !important; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
    padding: 10px 14px; border-radius: 10px; margin: 0; width: 100%; display: flex;
    min-height: 44px; align-items: center; cursor: pointer; align-self: stretch; box-sizing: border-box;
    transition: background-color 180ms ease;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(167,139,250,0.16); }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background: {c['primary']}; box-shadow: 0 4px 14px rgba(124,58,237,0.35);
}}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {{ color: #FFFFFF; font-weight: 600; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {{ outline: 2px solid #C4B5FD; outline-offset: 2px; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(221,214,254,0.18); }}

/* ---------- Métriques (st.metric) en cartes ---------- */
div[data-testid="stMetric"] {{
    background: {c['card']}; border: 1px solid {c['border']}; border-radius: 14px;
    padding: 16px 18px; box-shadow: 0 1px 2px rgba(30,27,75,0.04);
}}
div[data-testid="stMetricLabel"] p {{ color: {c['muted_fg']}; font-weight: 500; font-size: 0.9rem; }}
div[data-testid="stMetricValue"] {{ color: {c['foreground']}; font-weight: 700; font-variant-numeric: tabular-nums; }}

/* ---------- Boutons ---------- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
    border-radius: 10px; min-height: 44px; font-weight: 600; cursor: pointer;
    transition: transform 150ms ease, box-shadow 150ms ease, background-color 150ms ease;
}}
.stButton > button:hover, .stFormSubmitButton > button:hover {{ box-shadow: 0 4px 14px rgba(124,58,237,0.25); }}
.stButton > button:active, .stFormSubmitButton > button:active {{ transform: scale(0.98); }}

/* ---------- Conteneurs, graphiques, tableaux ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px; }}
div[data-testid="stPlotlyChart"] {{
    background: {c['card']}; border: 1px solid {c['border']}; border-radius: 14px; padding: 8px;
}}
div[data-testid="stExpander"] details {{ border-radius: 12px; border-color: {c['border']}; background: {c['card']}; }}

/* ---------- Composants maison ---------- */
.hero {{
    background: linear-gradient(120deg, #2E1065 0%, {c['primary']} 55%, {c['accent']} 120%);
    color: #FFFFFF; border-radius: 20px; padding: 32px 36px; margin-bottom: 24px;
    position: relative; overflow: hidden;
}}
.hero::after {{
    content: ""; position: absolute; right: -60px; top: -60px; width: 240px; height: 240px;
    border-radius: 50%; background: rgba(255,255,255,0.08);
}}
.hero .eyebrow {{ display: inline-flex; gap: 8px; align-items: center; font-size: 0.85rem;
    font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; opacity: 0.9; }}
.hero h1 {{ color: #FFFFFF !important; margin: 8px 0 6px 0; font-size: 2.1rem; padding: 0; }}
.hero p {{ color: #EDE9FE; margin: 0; font-size: 1.05rem; max-width: 760px; line-height: 1.55; }}

.page-head {{ display: flex; gap: 14px; align-items: center; margin-bottom: 4px; }}
.page-head .badge-icon {{
    width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center;
    background: #EDE9FE; color: {c['primary']}; flex-shrink: 0;
}}
.page-head h1 {{ margin: 0; padding: 0; font-size: 1.9rem; }}
.page-sub {{ color: {c['muted_fg']}; margin: 2px 0 18px 58px; font-size: 1rem; }}

.card {{
    background: {c['card']}; border: 1px solid {c['border']}; border-radius: 14px;
    padding: 18px 20px; height: 100%;
}}
.card h4 {{ margin: 10px 0 6px 0; font-size: 1.02rem; color: {c['foreground']}; }}
.card p {{ margin: 0; color: {c['muted_fg']}; font-size: 0.95rem; line-height: 1.5; }}
.card .step {{ font-family: {MONO_FAMILY}; font-size: 0.8rem; color: {c['primary']}; font-weight: 600; }}

.answer {{
    background: #F5F3FF; border-left: 4px solid {c['primary']}; border-radius: 0 12px 12px 0;
    padding: 14px 18px; margin: 8px 0; color: {c['foreground']}; line-height: 1.55;
}}
.answer .q {{ display: flex; gap: 8px; align-items: center; font-weight: 600; margin-bottom: 4px; color: {c['primary_dark']}; }}

.pipeline {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 6px 0 14px 0; }}
.pipeline .chip {{
    background: {c['card']}; border: 1px solid {c['border']}; border-radius: 999px;
    padding: 8px 14px; font-size: 0.9rem; color: {c['foreground']}; font-weight: 500;
}}
.pipeline .chip.strong {{ background: {c['primary']}; color: #FFFFFF; border-color: {c['primary']}; }}
.pipeline .sep {{ color: {c['secondary']}; display: inline-flex; }}

.result {{
    border-radius: 16px; padding: 22px 24px; color: #FFFFFF; height: 100%;
}}
.result.yes {{ background: linear-gradient(135deg, {c['primary']} 0%, #5B21B6 100%); }}
.result.no {{ background: linear-gradient(135deg, {c['accent']} 0%, #155E75 100%); }}
.result .label {{ opacity: 0.85; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }}
.result .value {{ font-size: 2.2rem; font-weight: 700; margin: 4px 0; }}
.result p {{ margin: 0; color: #F5F3FF; line-height: 1.5; }}

.side-brand {{ display: flex; gap: 12px; align-items: center; padding: 4px 4px 12px 4px; }}
.side-brand .logo {{ width: 42px; height: 42px; border-radius: 12px; background: {c['primary']};
    display: grid; place-items: center; }}
.side-brand .t {{ font-weight: 700; font-size: 1.05rem; line-height: 1.2; }}
.side-brand .s {{ font-size: 0.8rem; opacity: 0.75; }}
.side-status {{ font-size: 0.88rem; line-height: 1.9; }}
.dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; }}
.dot.on {{ background: #34D399; }}
.dot.off {{ background: rgba(237,233,254,0.35); }}

@media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; animation: none !important; }}
}}
@media (max-width: 768px) {{
    .hero {{ padding: 24px 20px; }}
    .hero h1 {{ font-size: 1.6rem; }}
    .page-sub {{ margin-left: 0; }}
}}
</style>
""",
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""<div class="hero">
  <span class="eyebrow">{icon('sparkles', 16)} {html.escape(eyebrow)}</span>
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(subtitle)}</p>
</div>""",
        unsafe_allow_html=True,
    )


def page_header(icon_name: str, title: str, subtitle: str) -> None:
    """En-tête de page. Le titre principal passe par st.title() (exigé par le TP)
    mais on l'habille d'une icône via HTML pour la cohérence visuelle."""
    st.markdown(
        f"""<div class="page-head"><div class="badge-icon">{icon(icon_name, 22)}</div>
<h1>{html.escape(title)}</h1></div><p class="page-sub">{html.escape(subtitle)}</p>""",
        unsafe_allow_html=True,
    )


def card(step: str, icon_name: str, title: str, text: str) -> str:
    return (
        f'<div class="card"><span class="step">{html.escape(step)}</span>'
        f'<div style="color:{COLORS["primary"]};margin-top:8px">{icon(icon_name, 22)}</div>'
        f"<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>"
    )


def answer(question: str, text_html: str) -> None:
    """Encadré « Réponse à la question » (le texte peut contenir du HTML simple)."""
    st.markdown(
        f'<div class="answer"><div class="q">{icon("lightbulb", 18)} {html.escape(question)}</div>{text_html}</div>',
        unsafe_allow_html=True,
    )


def pipeline(steps: list[str], strong_last: bool = True) -> None:
    parts = []
    for i, s in enumerate(steps):
        cls = "chip strong" if (strong_last and i == len(steps) - 1) else "chip"
        parts.append(f'<span class="{cls}">{html.escape(s)}</span>')
        if i < len(steps) - 1:
            parts.append(f'<span class="sep">{icon("arrow", 16)}</span>')
    st.markdown(f'<div class="pipeline">{"".join(parts)}</div>', unsafe_allow_html=True)


def fmt_int(n: int) -> str:
    """45211 -> '45 211' (format français)."""
    return f"{n:,}".replace(",", " ")
