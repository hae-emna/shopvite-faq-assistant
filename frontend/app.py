import json
import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
HEALTH_PATH = "/health"
ASK_PATH = "/ask"
REQUEST_TIMEOUT_S = 120.0


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');
        html, body, [class*="css"] { font-family: 'DM Sans', system-ui, sans-serif; }
        .block-container { padding-top: 1.25rem; max-width: 52rem; }
        .sv-header { margin-bottom: 1rem; }
        .sv-title { font-size: 1.35rem; font-weight: 600; letter-spacing: -0.02em; color: #0f172a; margin: 0 0 0.25rem 0; }
        .sv-sub { font-size: 0.875rem; color: #64748b; margin: 0; }
        .sv-status-row { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; margin-bottom: 1rem; }
        .sv-pill {
            display: inline-flex; align-items: center; gap: 0.35rem;
            font-size: 0.75rem; font-weight: 500; padding: 0.25rem 0.65rem; border-radius: 9999px;
            border: 1px solid #e2e8f0; background: #f8fafc; color: #334155;
        }
        .sv-pill-ok { border-color: #bbf7d0; background: #f0fdf4; color: #166534; }
        .sv-pill-warn { border-color: #fde68a; background: #fffbeb; color: #92400e; }
        .sv-pill-err { border-color: #fecaca; background: #fef2f2; color: #991b1b; }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px !important;
            border-color: #e2e8f0 !important;
            background: #ffffff !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 0.5rem 0.75rem !important;
        }
        div[data-testid="stChatMessage"] { background: transparent; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def check_api_health() -> tuple[str, str, dict[str, Any] | None]:
    """Returns (css_class_suffix, label, optional_json_body)."""
    url = f"{API_URL}{HEALTH_PATH}"
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(url)
    except httpx.ConnectError:
        return "err", "API: unreachable", None
    except httpx.TimeoutException:
        return "warn", "API: timeout", None
    except OSError:
        return "err", "API: connection error", None

    if r.status_code != 200:
        return "warn", f"API: HTTP {r.status_code}", None

    try:
        data = r.json()
    except json.JSONDecodeError:
        return "warn", "API: invalid JSON", None

    if data.get("status") == "ok":
        name = data.get("service", "API")
        return "ok", f"API: healthy ({name})", data
    return "warn", "API: unexpected response", data


def post_question(question: str) -> tuple[bool, str, dict[str, Any] | None]:
    url = f"{API_URL}{ASK_PATH}"
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_S) as client:
            r = client.post(url, json={"question": question})
    except httpx.ConnectError:
        return False, "Could not reach the API. Check that the backend is running.", None
    except httpx.TimeoutException:
        return False, "The request timed out. Try again in a moment.", None
    except OSError as e:
        return False, f"Network error: {e}", None

    if r.status_code == 400:
        try:
            detail = r.json().get("detail", r.text)
        except json.JSONDecodeError:
            detail = r.text
        return False, str(detail), None

    if r.status_code >= 500:
        try:
            detail = r.json().get("detail", r.text)
        except json.JSONDecodeError:
            detail = r.text
        return False, str(detail), None

    if r.status_code != 200:
        return False, f"Unexpected response (HTTP {r.status_code}).", None

    try:
        data = r.json()
    except json.JSONDecodeError:
        return False, "Invalid JSON from API.", None

    return True, "", data


def main() -> None:
    st.set_page_config(
        page_title="ShopVite FAQ Assistant",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()

    st.markdown(
        '<div class="sv-header"><p class="sv-title">ShopVite FAQ Assistant</p>'
        '<p class="sv-sub">Ask questions about policies and support. Answers use the document-backed RAG API.</p></div>',
        unsafe_allow_html=True,
    )

    if st.button("Refresh health"):
        st.rerun()

    css_suffix, api_label, _health_json = check_api_health()
    pill_class = f"sv-pill sv-pill-{css_suffix}"

    st.markdown(
        f'<div class="sv-status-row">'
        f'<span class="{pill_class}">{api_label}</span>'
        f'<span class="sv-pill sv-pill-ok">Interface: running</span>'
        f'<span class="sv-pill">Endpoint: <code style="font-size:0.7rem">{API_URL}</code></span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.container(border=True):
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("meta"):
                    meta = msg["meta"]
                    with st.expander("Sources and confidence", expanded=False):
                        st.write("**Confidence:**", meta.get("confidence", "n/a"))
                        src = meta.get("sources") or []
                        if src:
                            st.write("**Sources:**")
                            for s in src:
                                st.write(f"- {s}")
                        else:
                            st.write("**Sources:** none")

    if prompt := st.chat_input("Type your question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        ok, err_msg, data = post_question(prompt)
        if not ok:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {err_msg}", "meta": None}
            )
        else:
            answer = (data or {}).get("answer", "")
            meta = {
                "sources": (data or {}).get("sources", []),
                "confidence": (data or {}).get("confidence", ""),
            }
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "meta": meta}
            )

        st.rerun()


if __name__ == "__main__":
    main()
