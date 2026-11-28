import html
import json
import re

import streamlit as st
import streamlit.components.v1 as components


def render_brand(compact: bool = False) -> None:
    subtitle = "" if compact else "<small>DOCUMENT INTELLIGENCE</small>"
    st.markdown(
        f"""
        <div class="brand-lockup">
            <span class="brand-mark" aria-hidden="true">E</span>
            <span class="brand-name">EVIDENCE<span>AI</span>{subtitle}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_label(label: str, trailing: str | None = None) -> None:
    trailing_html = (
        f'<span class="section-trailing">{html.escape(trailing)}</span>'
        if trailing
        else ""
    )
    st.markdown(
        f'<div class="section-label"><span>{html.escape(label)}</span>{trailing_html}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str | int, detail: str, symbol: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">
                <span>{html.escape(label)}</span>
                <span class="metric-symbol" aria-hidden="true">{html.escape(symbol)}</span>
            </div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-detail">{html.escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill(label: str, status: str) -> None:
    safe_status = re.sub(r"[^a-z0-9_-]", "", status.casefold())
    st.markdown(
        f'<span class="status-pill status-{safe_status}">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def copy_button(text: str, key: str) -> None:
    element_id = f"copy-{re.sub(r'[^a-zA-Z0-9_-]', '', key)}"
    payload = json.dumps(text, ensure_ascii=True).replace("</", "<\\/")
    components.html(
        f"""
        <button id="{element_id}" class="copy-control" type="button"
            aria-label="Copy answer to clipboard">
            Copy answer
        </button>
        <script>
        const copyButton = document.getElementById({json.dumps(element_id)});
        copyButton.addEventListener("click", async () => {{
            const original = copyButton.innerHTML;
            try {{
                await navigator.clipboard.writeText({payload});
                copyButton.innerHTML = "Copied";
                setTimeout(() => copyButton.innerHTML = original, 1400);
            }} catch (error) {{
                copyButton.innerHTML = "Clipboard unavailable";
                setTimeout(() => copyButton.innerHTML = original, 1800);
            }}
        }});
        </script>
        <style>
            body {{ margin: 0; background: transparent; }}
            .copy-control {{
                border: 1px solid #343b3c; border-radius: 8px;
                background: #1b2021; color: #b6c0bd; padding: 7px 10px;
                font: 500 12px/1.2 system-ui, sans-serif; cursor: pointer;
            }}
            .copy-control:hover {{ color: #f1f3ef; border-color: #697572; }}
            .copy-control:focus-visible {{ outline: 2px solid #9bb9a8; }}
        </style>
        """,
        height=38,
        scrolling=False,
    )
