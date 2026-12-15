"""Ask AI: chat about the current results with Ollama (local), Claude or Gemini, or copy the summary for Claude."""

from __future__ import annotations

import streamlit as st

from labseq import assistant as AI
from labseq import settings
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

CHAT = "ai_chat"
_KEY_VALUE = {"claude": "_claude_key_value", "gemini": "_gemini_key_value"}
_KEY_HELP = {
    "claude": ("Anthropic API key", "sk-ant-…", "[console.anthropic.com](https://console.anthropic.com/settings/keys)"),
    "gemini": ("Gemini API key", "AIza…", "[aistudio.google.com](https://aistudio.google.com/apikey)"),
}


def api_key(provider: str) -> str:
    if provider not in _KEY_VALUE:
        return ""
    return st.session_state.get(_KEY_VALUE[provider]) or AI.env_key(provider) or AI.saved_key(provider)


def _save(**kw) -> None:
    try:
        settings.save(**kw)
    except OSError:
        pass


def provider_settings() -> tuple[str, dict, bool]:
    """Provider choice and its settings. Returns (provider, cfg for AI.ask_any, ready)."""
    saved = settings.load()
    ss = st.session_state
    if "ai_provider" not in ss:
        ss["ai_provider"] = saved.get("ai_provider", "ollama") if saved.get("ai_provider") in AI.PROVIDERS \
            else "ollama"
    provider = st.segmented_control("Assistant", list(AI.PROVIDERS), key="ai_provider",
                                    format_func=lambda p: AI.PROVIDERS[p].split(" (")[0],
                                    on_change=lambda: _save(ai_provider=ss.get("ai_provider") or "ollama"),
                                    help="Ollama runs a model on this computer: free, and nothing leaves the "
                                         "computer. Claude and Gemini run in the cloud with your own API key.")
    provider = provider or "ollama"
    st.caption(AI.PROVIDERS[provider])
    if provider == "ollama":
        return provider, *_ollama_settings(saved)
    return provider, *_cloud_settings(provider, saved)


def _ollama_settings(saved: dict) -> tuple[dict, bool]:
    ss = st.session_state
    url = saved.get("ollama_url") or AI.OLLAMA_URL
    models = AI.ollama_models(url)
    with st.expander("Ollama settings" + ("" if models else " (not running)"), expanded=not models,
                     icon=":material/computer:"):
        if models is None:
            st.markdown("Ollama is not running on this computer. To use it (free, private):\n\n"
                        "1. Install it from [ollama.com](https://ollama.com/download) and start it.\n"
                        f"2. Download a model in a terminal: `ollama pull {AI.OLLAMA_SUGGESTED[0]}` "
                        "(about 5 GB; needs 16 GB of memory). Smaller: `ollama pull gemma3:4b`.\n"
                        "3. Come back to this page.")
        elif not models:
            st.markdown(f"Ollama is running but has no models yet. In a terminal: `ollama pull "
                        f"{AI.OLLAMA_SUGGESTED[0]}`, then reload this page.")
        new_url = st.text_input("Ollama address", value=url, key="ollama_url",
                                help="Change only if Ollama runs on another computer in your lab network.")
        if new_url.strip() and new_url.strip() != url:
            _save(ollama_url=new_url.strip())
            st.rerun()
        if st.button("Check again", key="ollama_refresh", icon=":material/refresh:"):
            st.rerun()
    if not models:
        return {"url": url}, False
    want = saved.get("ollama_model")
    if ss.get("ollama_model") not in models:
        ss["ollama_model"] = want if want in models else next((m for s in AI.OLLAMA_SUGGESTED for m in models
                                                                if m.startswith(s)), models[0])
    model = st.selectbox("Model", models, key="ollama_model",
                         on_change=lambda: _save(ollama_model=ss.get("ollama_model")),
                         help="Models you have downloaded in Ollama. Larger models answer better but slower.")
    return {"url": url, "model": model}, True


def _cloud_settings(provider: str, saved: dict) -> tuple[dict, bool]:
    ss = st.session_state
    have = api_key(provider)
    label, placeholder, where = _KEY_HELP[provider]
    with st.expander(f"{label}" + (" (set)" if have else ""), expanded=not have, icon=":material/key:"):
        if provider == "claude":
            st.markdown(f"Uses **your own Anthropic API key**; usage is billed to your Anthropic account. Create "
                        f"one at {where}. The app also picks up `ANTHROPIC_API_KEY` if it is set.")
        else:
            st.markdown(f"Uses **your own Google Gemini API key**. Create one at {where}. The app also picks up "
                        "`GEMINI_API_KEY` if it is set.")
            st.warning("On Gemini's free tier Google may use your prompts (the summary of your results) to "
                       "improve its products. Use a paid key, Ollama or Claude for unpublished data.",
                       icon=":material/policy:")
        k = st.text_input(label, type="password", key=f"{provider}_key", placeholder=placeholder,
                          help="Kept in memory for this session. Never saved in project or view files.")
        remember = st.checkbox("Remember on this computer", key=f"{provider}_remember",
                               help="Saves the key in your user settings file (~/.labseq/settings.json), "
                                    "readable only by your user account.")
        c = st.columns(2)
        if c[0].button("Use this key", key=f"{provider}_key_set", type="primary", disabled=not k):
            ss[_KEY_VALUE[provider]] = k.strip()
            if remember:
                AI.save_key(k.strip(), provider)
            ss.pop(f"{provider}_key", None)
            st.rerun()
        if c[1].button("Forget the key", key=f"{provider}_key_forget",
                       disabled=not (have and not AI.env_key(provider))):
            ss.pop(_KEY_VALUE[provider], None)
            AI.forget_key(provider)
            st.rerun()
    cfg = {"key": have}
    if provider == "gemini":
        if "gemini_model" not in ss:
            ss["gemini_model"] = saved.get("gemini_model") or AI.GEMINI_MODEL
        cfg["model"] = st.text_input("Gemini model", key="gemini_model",
                                     on_change=lambda: _save(gemini_model=ss.get("gemini_model")),
                                     help=f"Default {AI.GEMINI_MODEL}. Any model name from Google AI Studio.")
    else:
        st.caption(f"Model: Claude Opus 5.5 (`{AI.MODEL}`)")
    return cfg, bool(have)


def focus_box() -> dict | None:
    focus = st.session_state.get("ai_focus")
    if not focus:
        return None
    with st.container(border=True):
        c = st.columns([5, 1])
        c[0].markdown(f"**Asking about the plot:** {focus.get('title', '')}"
                      + (f"  \n:small[{focus['page']}]" if focus.get("page") else ""))
        if c[1].button("Clear", key="ai_focus_clear", icon=":material/close:", width="stretch",
                       help="Ask about the whole analysis instead"):
            st.session_state.pop("ai_focus", None)
            st.rerun()
    return focus


def copy_for_claude(ctx: str, focus: dict | None) -> None:
    with st.expander("Copy for Claude (or any chat assistant)", icon=":material/content_copy:"):
        st.markdown("No API key needed: copy this text (icon at the top right of the box) and paste it into "
                    "[claude.ai](https://claude.ai/new) with your own question. It holds the same summary the "
                    "assistant would see, never your count data.")
        q = st.text_input("Your question (optional)", key="ai_copy_q",
                          placeholder="e.g. Which pathways should I follow up?")
        st.code(AI.copy_text(ctx, q), language="markdown", height=260)
        static = (focus or {}).get("static")
        if static is not None:
            from labseq.static_plots import to_bytes

            st.download_button("Download the plot as PNG (to attach to the chat)",
                               data=lambda: to_bytes(static(), "png"), file_name="plot.png", mime="image/png",
                               key="ai_copy_png", icon=":material/image:")
        st.link_button("Open claude.ai", "https://claude.ai/new", icon=":material/open_in_new:")


class AskAI(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Ask AI")
        st.write("Ask about your results and plots in plain words: what a plot shows, which genes stand out, what "
                 "the pathways suggest, what to do next. The assistant sees a short text summary of your analysis "
                 "(groups, comparisons, top genes and terms), never your count data.")
        provider, cfg, ready = provider_settings()
        focus = focus_box()
        page = ws.ui.get("last_page", "")
        ctx = AI.context(ws, page, focus=focus)
        with st.expander("What the assistant sees (sent with each question)", icon=":material/visibility:"):
            st.code(ctx, language="markdown")
        copy_for_claude(ctx, focus)
        chat = st.session_state.setdefault(CHAT, [])
        for m in chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        prompt = st.chat_input("Ask about your results…", key="ai_input", disabled=not ready)
        if not chat:
            sugg = (["What does this plot show?", "Which points stand out, and why?",
                     "How should I describe this plot in a figure legend?", "What should I check next?"]
                    if focus else list(AI.suggestions(ws)))
            cols = st.columns(2)
            for i, s in enumerate(sugg):
                if cols[i % 2].button(s, key=f"ai_sug_{i}", width="stretch", disabled=not ready):
                    prompt = s
        if chat and st.button("New conversation", key="ai_clear", icon=":material/refresh:"):
            st.session_state[CHAT] = []
            st.rerun()
        if not prompt:
            if not ready:
                st.caption("Set up the assistant above to start, or use Copy for Claude.")
            return
        chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            box = st.empty()
            box.markdown("_Thinking…_")
            try:
                answer = AI.ask_any(provider, cfg, [{"role": m["role"], "content": m["content"]} for m in chat],
                                    ctx, on_text=lambda t: box.markdown(t + " ▌"))
            except AI.AskError as e:
                chat.pop()
                box.error(str(e))
                return
            box.markdown(answer)
        chat.append({"role": "assistant", "content": answer})
        st.caption("AI assistants can make mistakes: check important conclusions against the tables and plots.")


MODULE = AskAI(
    id="ask_ai",
    name="Ask AI",
    category="Output",
    description="Chat about your results and plots with Ollama (local), Claude or Gemini, or copy them for Claude.",
    icon=":material/forum:",
    order=5,
)
