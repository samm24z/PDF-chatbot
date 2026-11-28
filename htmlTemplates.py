from html import escape


css = """
<style>
:root {
  color-scheme: dark;
  --canvas: #111415;
  --panel: #171b1c;
  --panel-raised: #1d2223;
  --panel-soft: #202627;
  --line: #2d3535;
  --line-soft: #252c2c;
  --ink: #edf1ed;
  --muted: #9da8a3;
  --quiet: #697572;
  --accent: #b9d1c1;
  --accent-strong: #d3e4d8;
  --accent-wash: rgba(161, 197, 174, .11);
  --warning: #d8b27f;
  --danger: #e19a8d;
  --radius: 14px;
}

html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
.stApp, [data-testid="stAppViewContainer"] { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"] { height: 0; background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
section.main > div.block-container { max-width: 1540px; padding: 1.6rem 2rem 4rem; }
[data-testid="stSidebar"] { background: #15191a; border-right: 1px solid var(--line-soft); }
[data-testid="stSidebar"] > div:first-child { padding: 1.25rem 1rem 2rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .55rem; }
[data-testid="stSidebar"] hr { border-color: var(--line-soft); margin: .55rem 0; }

h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -.035em; }
h1 { font-size: clamp(1.7rem, 3vw, 2.45rem) !important; font-weight: 610 !important; }
h2 { font-size: 1.48rem !important; font-weight: 590 !important; }
h3 { font-size: 1.1rem !important; font-weight: 600 !important; }
p, li, label, [data-testid="stMarkdownContainer"] { color: var(--ink); }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
div[data-testid="stMarkdownContainer"] p { line-height: 1.65; }

[data-testid="stHorizontalBlock"] { gap: 1rem; align-items: stretch; }
[data-testid="column"] { min-width: 0; }
.stButton > button, .stDownloadButton > button, .stLinkButton > a {
  min-height: 2.45rem; border-radius: 9px; border: 1px solid #384141;
  background: #202626; color: #e6ece8; font-weight: 550; font-size: .88rem;
  transition: background .16s ease, border-color .16s ease, transform .16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {
  border-color: #718078; background: #29312f; color: #f7faf7; transform: translateY(-1px);
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
.stLinkButton > a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.stButton > button[kind="primary"] { background: #bdd2c4; border-color: #bdd2c4; color: #15201a; }
.stButton > button[kind="primary"]:hover { background: #d2e2d7; border-color: #d2e2d7; color: #111814; }

[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
[data-testid="stChatInput"] textarea, [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  background: #1b2021 !important; border-color: #343c3c !important; color: var(--ink) !important;
  border-radius: 9px !important;
}
[data-testid="stTextInput"] input:focus, [data-testid="stChatInput"] textarea:focus {
  border-color: #8ca897 !important; box-shadow: 0 0 0 1px #8ca897 !important;
}
[data-testid="stChatInput"] { border-color: #384140 !important; background: #191e1f !important; }
[data-testid="stChatInput"] button { color: #d5e5d9 !important; }
[data-testid="stFileUploader"] section { border: 1px dashed #46514d; border-radius: 12px; background: rgba(255,255,255,.015); }
[data-testid="stFileUploader"] section:hover { border-color: #9bb9a8; background: rgba(185,209,193,.045); }
[data-testid="stProgressBar"] > div > div { background: #a7c3b0; }
[data-testid="stExpander"] { border: 1px solid var(--line-soft); border-radius: 10px; background: transparent; }
[data-testid="stMetric"] { background: transparent; }
[data-testid="stAlert"] { border-radius: 10px; border: 1px solid var(--line); background: #1b2021; }
[data-testid="stChatMessage"] { border: 1px solid var(--line-soft); border-radius: 14px; background: #171c1d; padding: 1rem 1.1rem; }

.brand-lockup { display:flex; align-items:center; gap: .72rem; padding:.2rem .15rem .85rem; }
.brand-mark { width: 34px; height: 34px; display:grid; place-items:center; border-radius:10px; background:#bdcfbf; color:#15201a; font-weight:800; font-size:1.08rem; }
.brand-name { color:#f2f5f1; font-weight:720; letter-spacing:.075em; font-size:.86rem; line-height:1.15; }
.brand-name > span { color:#bcd3c4; }
.brand-name small { display:block; margin-top:.28rem; color:#7f8c86; font-size:.55rem; letter-spacing:.12em; font-weight:600; }
.eyebrow { color:#9fb8a7; text-transform:uppercase; font-size:.66rem; font-weight:700; letter-spacing:.13em; }
.page-heading { margin:.25rem 0 .45rem; font-size:2rem; font-weight:610; letter-spacing:-.04em; }
.page-subtitle { color:var(--muted); font-size:.92rem; margin:0 0 1.25rem; }
.section-label { display:flex; justify-content:space-between; align-items:center; color:#b7c1bc; text-transform:uppercase; letter-spacing:.1em; font-size:.66rem; font-weight:700; margin:.8rem 0 .42rem; }
.section-trailing { color:#78847f; font-size:.65rem; letter-spacing:.02em; text-transform:none; font-weight:500; }
.metric-card, .surface-card { background:var(--panel); border:1px solid var(--line-soft); border-radius:var(--radius); }
.metric-card { padding:1rem 1.05rem .95rem; min-height:112px; }
.metric-top { display:flex; align-items:center; justify-content:space-between; color:var(--muted); font-size:.77rem; }
.metric-symbol { color:#b8cdbd; font-size:1rem; }
.metric-value { font-size:1.8rem; letter-spacing:-.04em; color:#f0f3f0; font-weight:620; margin:.38rem 0 .05rem; }
.metric-detail { color:#7f8a85; font-size:.72rem; }
.surface-card { padding:1rem 1.1rem; }
.soft-divider { height:1px; border:0; background:var(--line-soft); margin:.7rem 0; }
.context-strip { display:flex; align-items:center; flex-wrap:wrap; gap:.45rem; padding:.65rem .8rem; margin:.4rem 0 1rem; border:1px solid var(--line-soft); border-radius:10px; background:#171c1d; color:var(--muted); font-size:.76rem; }
.context-chip { padding:.23rem .52rem; background:#242d29; color:#c7d7cc; border-radius:999px; font-size:.7rem; }
.status-pill { display:inline-flex; align-items:center; border-radius:999px; padding:.18rem .5rem; font-size:.65rem; text-transform:capitalize; border:1px solid #414a46; color:#bac5bf; background:#202524; }
.status-ready, .status-completed { color:#b9d7c3; border-color:#3d5a48; background:#1b2a21; }
.status-processing, .status-in_progress, .status-pending { color:#e0c18f; border-color:#5c4d36; background:#29241c; }
.status-failed { color:#e7a89d; border-color:#67413c; background:#2b201f; }
.document-row, .conversation-row { padding:.75rem .85rem; background:#191e1f; border:1px solid var(--line-soft); border-radius:11px; margin:.35rem 0; }
.document-row-title { font-size:.86rem; font-weight:580; color:#e8ede9; overflow-wrap:anywhere; }
.document-row-meta { color:#87928d; font-size:.7rem; margin-top:.25rem; }
.evidence-card { border:1px solid #343d3a; background:#1a201e; border-radius:11px; padding:.8rem .85rem; margin:.45rem 0; }
.evidence-card-title { color:#e3eae5; font-size:.8rem; font-weight:600; line-height:1.35; }
.evidence-card-meta { color:#98a59e; font-size:.68rem; margin:.28rem 0 .48rem; }
.evidence-card-quote { color:#c1cbc4; font-size:.76rem; line-height:1.5; border-left:2px solid #75927d; padding-left:.65rem; }
.evidence-trail-heading { display:flex; align-items:flex-end; justify-content:space-between; gap:.8rem; margin:1rem 0 .35rem; }
.evidence-trail-title { color:#e4ece6; font-size:1.12rem; font-weight:650; letter-spacing:-.02em; }
.evidence-trail-note { color:#84928a; font-size:.68rem; text-align:right; }
.evidence-trail-flow { display:flex; align-items:center; flex-wrap:wrap; gap:.28rem; padding:.75rem; margin:.35rem 0 .55rem; border:1px solid #33403a; border-radius:12px; background:linear-gradient(110deg,#17201c,#1a1d21); }
.trail-node { display:inline-flex; align-items:center; min-height:1.7rem; padding:.3rem .52rem; border:1px solid #3c5547; border-radius:999px; background:#1c2a22; color:#c5dccb; font-size:.65rem; line-height:1.2; }
.trail-arrow { color:#71877a; font-size:.9rem; }
.answer-actions { color:#8d9993; font-size:.7rem; }
.empty-state { text-align:center; padding:2.2rem 1rem; border:1px dashed #394341; border-radius:14px; background:rgba(255,255,255,.012); }
.empty-state-title { color:#e4eae5; font-weight:600; margin-bottom:.35rem; }
.empty-state-copy { color:#8e9a94; font-size:.82rem; }
.topline { display:flex; justify-content:space-between; align-items:center; gap:1rem; padding-bottom:.8rem; border-bottom:1px solid var(--line-soft); margin-bottom:1rem; }
.topline-meta { color:#89958f; font-size:.75rem; }

@media (max-width: 1050px) {
  section.main > div.block-container { padding:1.1rem 1rem 3rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
  [data-testid="stHorizontalBlock"] > [data-testid="column"] { min-width: min(100%, 360px) !important; flex:1 1 min(100%, 360px); }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior:auto !important; transition:none !important; animation:none !important; }
}
</style>
"""

bot_template = '''
<div class="chat-message bot">
    <div class="avatar" aria-hidden="true">EVIDENCE AI</div>
    <div class="message">{{MSG}}</div>
</div>
'''

user_template = '''
<div class="chat-message user">
    <div class="avatar" aria-hidden="true">YOU</div>
    <div class="message">{{MSG}}</div>
</div>
'''


def render_message(template: str, message: str) -> str:
    return template.replace("{{MSG}}", escape(message, quote=True))
