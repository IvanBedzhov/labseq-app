"""Ask Claude: chat about the current results with Claude (your own Anthropic API key)."""

from __future__ import annotations

import streamlit as st

from labseq import assistant as AI
from labseq.core.registry import Module
from labseq.core.workspace import Workspace

CHAT = "claude_chat"


def api_key() -> str:
    return st.session_state.get("_claude_key_value") or AI.env_key() or AI.saved_key()


def key_settings() -> None:
    have = api_key()
    with st.expander("API key" + (" (set)" if have else ""), expanded=not have, icon=":material/key:"):
        st.markdown("Ask Claude uses **your own Anthropic API key**; usage is billed to your Anthropic account. "
                    "Create one at [console.anthropic.com](https://console.anthropic.com/settings/keys). The "
                    "app also picks up `ANTHROPIC_API_KEY` if it is set.")
        k = st.text_input("Anthropic API key", type="password", key="claude_key", placeholder="sk-ant-…",
                          help="Kept in memory for this session. Never saved in project or view files.")
        remember = st.checkbox("Remember on this computer", key="claude_remember",
                               help="Saves the key in your user settings file (~/.labseq/settings.json), readable "
                                    "only by your user account.")
        c = st.columns(2)
        if c[0].button("Use this key", key="claude_key_set", type="primary", disabled=not k):
            st.session_state["_claude_key_value"] = k.strip()
            if remember:
                AI.save_key(k.strip())
            st.session_state["claude_key"] = ""
            st.rerun()
        if c[1].button("Forget the key", key="claude_key_forget", disabled=not (have and not AI.env_key())):
            st.session_state.pop("_claude_key_value", None)
            AI.forget_key()
            st.rerun()


class AskClaude(Module):
    def render(self, ws: Workspace) -> None:
        st.title("Ask Claude")
        st.write("Ask about your results and plots in plain words: what a plot shows, which genes stand out, what "
                 "the pathways suggest, what to do next. Claude sees a short text summary of your analysis "
                 "(groups, comparisons, top genes and terms), never your count data.")
        key_settings()
        page = ws.ui.get("last_page", "")
        ctx = AI.context(ws, page)
        with st.expander("What Claude sees (sent with each question)", icon=":material/visibility:"):
            st.code(ctx, language="markdown")
        chat = st.session_state.setdefault(CHAT, [])
        for m in chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        prompt = st.chat_input("Ask about your results…", key="claude_input", disabled=not api_key())
        if not chat:
            cols = st.columns(2)
            for i, s in enumerate(AI.suggestions(ws)):
                if cols[i % 2].button(s, key=f"claude_sug_{i}", width="stretch", disabled=not api_key()):
                    prompt = s
        if chat and st.button("New conversation", key="claude_clear", icon=":material/refresh:"):
            st.session_state[CHAT] = []
            st.rerun()
        if not prompt:
            if not api_key():
                st.caption("Add your API key above to start.")
            return
        chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            box = st.empty()
            box.markdown("_Thinking…_")
            try:
                answer = AI.ask(api_key(), [{"role": m["role"], "content": m["content"]} for m in chat], ctx,
                                on_text=lambda t: box.markdown(t + " ▌"))
            except AI.AskError as e:
                chat.pop()
                box.error(str(e))
                return
            box.markdown(answer)
        chat.append({"role": "assistant", "content": answer})
        st.caption("Claude can make mistakes: check important conclusions against the tables and plots.")


MODULE = AskClaude(
    id="ask_claude",
    name="Ask Claude",
    category="Output",
    description="Chat with Claude about your results and plots (uses your own Anthropic API key).",
    icon=":material/forum:",
    order=5,
)
