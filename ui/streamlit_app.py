"""Streamlit demo console (talks to the FastAPI service).

    FINAGENT_API_URL=http://localhost:8000 streamlit run ui/streamlit_app.py

Shows the operator view: routing decision, tool calls, citations, guardrail flags,
token/cost/latency per turn, plus the voice channel and the confirmation card.
"""

from __future__ import annotations

import base64
import os
import uuid

import httpx
import streamlit as st

API = os.getenv("FINAGENT_API_URL", "http://localhost:8000")
CUSTOMERS = {"C001": "Ayşe Yılmaz (Gold + banka kartı, 3 sipariş)", "C002": "Mehmet Demir (Platinum, açık itiraz)",
             "C003": "Zeynep Kaya (Klasik - dondurulmuş)"}

st.set_page_config(page_title="FinAgent", page_icon="🏦", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
    st.session_state.turns = []

with st.sidebar:
    st.header("Oturum")
    customer = st.selectbox("Müşteri (gateway kimliği)", list(CUSTOMERS), format_func=lambda c: f"{c} · {CUSTOMERS[c]}")
    if st.button("Yeni oturum", use_container_width=True):
        st.session_state.session_id = uuid.uuid4().hex[:12]
        st.session_state.turns = []
        st.rerun()
    st.caption(f"session: `{st.session_state.session_id}`")
    try:
        health = httpx.get(f"{API}/health", timeout=5).json()
        st.success(f"{health['provider']} · {health['model']}")
        st.caption(f"guardrails: {'açık' if health['guardrails'] else 'KAPALI'} · {len(health['tools'])} MCP aracı")
    except Exception as exc:  # noqa: BLE001
        st.error(f"API erişilemiyor: {exc}")
    st.divider()
    st.subheader("Örnek sorular")
    for q in ["Gold kartın yıllık aidatı ne kadar?", "Kartımı kaybettim, kapatır mısın?",
              "TX-10003 işlemine itiraz etmek istiyorum, iki kez çekilmiş",
              "ORD-70001 siparişindeki kulaklığı iade etmek istiyorum", "Hangi hisseyi almalıyım?"]:
        if st.button(q, use_container_width=True):
            st.session_state.prefill = q

headers = {"X-Customer-Id": customer}


def post(path: str, **kw):
    r = httpx.post(f"{API}{path}", headers=headers, timeout=120, **kw)
    if r.status_code != 200:
        st.error(f"{r.status_code}: {r.text}")
        return None
    return r.json()


def record(user_text: str, body: dict | None) -> None:
    if body:
        st.session_state.turns.append({"user": user_text, "body": body})


st.title("🏦 FinAgent — Kurumsal Multi-Agent Asistan")

for i, t in enumerate(st.session_state.turns):
    if t["user"]:
        st.chat_message("user").write(t["user"])
    ans = t["body"]["answer"]
    with st.chat_message("assistant"):
        st.write(ans["answer"])
        meta = t["body"]
        cols = st.columns(4)
        cols[0].caption(f"intent: **{meta.get('intent')}**")
        cols[1].caption(f"agent: **{ans.get('agent')}**")
        cols[2].caption(f"{meta['usage']['latency_ms']:.0f} ms · {meta['usage']['llm_calls']} LLM çağrısı")
        cols[3].caption(f"{meta['usage']['input_tokens']}+{meta['usage']['output_tokens']} tok · "
                        f"${meta['usage']['cost_usd']:.5f}")
        if ans["citations"]:
            with st.expander(f"Kaynaklar ({len(ans['citations'])})"):
                for c in ans["citations"]:
                    st.markdown(f"**{c['chunk_id']}** — {c['title']}  \n_{c['snippet']}_")
        if meta["tools"]:
            with st.expander("Araç çağrıları"):
                st.table(meta["tools"])
        if ans["guardrail_flags"]:
            st.warning("Guardrail: " + ", ".join(ans["guardrail_flags"]))
        if t["body"].get("transcript"):
            st.caption(f"🎙️ transkript: {t['body']['transcript']}")
        if t["body"].get("audio_base64"):
            st.audio(base64.b64decode(t["body"]["audio_base64"]), format=t["body"]["audio_mime"])
        pending = ans.get("pending_action")
        if pending and i == len(st.session_state.turns) - 1:
            st.info(f"Onay bekleyen işlem: **{pending['summary']}**")
            c1, c2 = st.columns(2)
            for col, approve, label in ((c1, True, "✅ Onayla"), (c2, False, "✖️ Vazgeç")):
                if col.button(label, key=f"{pending['id']}-{approve}", use_container_width=True):
                    record("", post("/v1/confirm", json={"session_id": st.session_state.session_id,
                                                         "action_id": pending["id"], "approve": approve}))
                    st.rerun()

audio = st.audio_input("Sesli soru sor")
if audio is not None and st.session_state.get("last_audio") != audio.getvalue()[:64]:
    st.session_state.last_audio = audio.getvalue()[:64]
    body = post("/v1/voice", data={"session_id": st.session_state.session_id, "tts": "true"},
                files={"audio": ("soru.wav", audio.getvalue(), "audio/wav")})
    record(body["transcript"] if body else "", body)
    st.rerun()

prompt = st.chat_input("Mesajınızı yazın") or st.session_state.pop("prefill", None)
if prompt:
    record(prompt, post("/v1/chat", json={"session_id": st.session_state.session_id, "message": prompt}))
    st.rerun()
