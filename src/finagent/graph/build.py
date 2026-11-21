"""LangGraph orchestration: router agent -> specialist agents -> guarded output.

    START -> ingest --(confirm)--> confirm ------------------------------.
               |----(blocked)------------------------------------------.  |
               '--> context -> router --> product_fees | cards |        |  |
                                          disputes | orders_returns |   |  |
                                          smalltalk | (refuse) ---------+--+--> output_guard -> END
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from finagent.config import Settings, get_settings
from finagent.context import ConversationMemory, TokenBudget
from finagent.graph.agents import AGENTS
from finagent.graph.prompts import (
    CONFIRM_NO, CONFIRM_YES, ROUTER_SYSTEM, result_message, specialist_system,
)
from finagent.graph.state import AgentState
from finagent.guardrails import Guardrails, new_canary
from finagent.guardrails.scope import REFUSALS
from finagent.llm import Message, StructuredOutputError, make_llm
from finagent.llm.base import LLMClient
from finagent.rag.models import RetrievedChunk
from finagent.rag.retriever import HybridRetriever, build_retriever
from finagent.schemas import SPECIALIST_INTENTS, AgentAnswer, PendingAction, RouteDecision
from finagent.tools.mcp_client import build_mcp_client
from finagent.tracing import Tracer, get_tracer

MAX_RECORDS = 30
SMALLTALK_REPLY = ("Merhaba, ben DemoBank asistanıyım. Ürünler ve ücretler, kart işlemleri, işlem itirazı ve "
                   "DemoPuan Mağazası sipariş/iade konularında yardımcı olabilirim.")


def tool_status(payload: dict[str, Any]) -> str:
    if payload.get("error"):
        return "error"
    if payload.get("status") in ("confirmation_required", "done"):
        return payload["status"]
    return "ok"


@dataclass
class TurnResult:
    answer: AgentAnswer
    route: dict[str, Any] | None
    tool_calls: list[dict[str, Any]]
    retrieved_ids: list[str]
    contexts: list[str]
    flags: list[str]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)


def make_checkpointer(settings: Settings):
    if settings.checkpointer == "postgres":
        import psycopg
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row

        conn = psycopg.connect(settings.database_url, autocommit=True, prepare_threshold=0, row_factory=dict_row)
        saver = PostgresSaver(conn)
        saver.setup()
        return saver
    return InMemorySaver()


class FinAgent:
    def __init__(self, settings: Settings | None = None, *, provider: str | None = None,
                 llm: LLMClient | None = None, retriever: HybridRetriever | None = None,
                 guardrails_enabled: bool | None = None, require_confirmation: bool | None = None,
                 tracer: Tracer | None = None, checkpointer=None, backend=None,
                 llm_kwargs: dict[str, Any] | None = None, max_steps: int = 5):
        self.settings = settings or get_settings()
        self.tracer = tracer or get_tracer()
        self.llm = llm or make_llm(provider, self.settings, tracer=self.tracer, **(llm_kwargs or {}))
        self.guardrails = Guardrails(self.settings, enabled=guardrails_enabled)
        if require_confirmation is None:
            require_confirmation = self.guardrails.enabled
        self.retriever = retriever or build_retriever(self.settings, llm=self.llm)
        self.mcp, self.backend, self.gate = build_mcp_client(
            self.settings, backend=backend, require_confirmation=require_confirmation, tracer=self.tracer)
        self.memory = ConversationMemory(self.llm, keep_turns=self.settings.history_keep_turns,
                                         summarize_after=self.settings.summarize_after_turns)
        self.budget = TokenBudget(self.settings.token_budget, self.settings.max_output_tokens)
        self.canary = new_canary()
        self.max_steps = max_steps
        self.app = build_graph(self).compile(checkpointer=checkpointer or make_checkpointer(self.settings))

    # ------------------------------------------------------------------ API
    def run_turn(self, session_id: str, customer_id: str, text: str = "",
                 confirm_request: dict[str, Any] | None = None) -> TurnResult:
        cfg = {"configurable": {"thread_id": session_id}}
        existing = self.app.get_state(cfg).values
        if existing.get("customer_id") and existing["customer_id"] != customer_id:
            raise PermissionError("session belongs to another customer")

        # Raw PII never enters graph state / checkpoints.
        masked = self.guardrails.masker.mask(text) if self.guardrails.enabled else None
        start_idx = len(self.tracer.events)
        t0 = time.perf_counter()
        state = self.app.invoke({
            "session_id": session_id, "customer_id": customer_id,
            "user_input": masked.text if masked else text, "confirm_request": confirm_request,
            "route": None, "retrieved": [], "tool_trace": [], "draft": "", "answer": None, "next": "",
            "flags": [f"pii_in_input:{k}" for k in masked.kinds] if masked else [],
        }, cfg)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        events = [e for e in self.tracer.events[start_idx:] if e.get("session_id") in (session_id, None)]
        llm_events = [e for e in events if e["event"].startswith("llm_")]
        answer = AgentAnswer.model_validate(state["answer"])
        result = TurnResult(
            answer=answer, route=state.get("route"), tool_calls=state.get("tool_trace", []),
            retrieved_ids=[r["chunk"]["id"] for r in state.get("retrieved", [])],
            contexts=[r["chunk"]["content"] for r in state.get("retrieved", [])],
            flags=answer.guardrail_flags, latency_ms=latency,
            input_tokens=sum(e.get("input_tokens", 0) for e in llm_events),
            output_tokens=sum(e.get("output_tokens", 0) for e in llm_events),
            cost_usd=round(sum(e.get("cost_usd", 0.0) for e in llm_events), 6),
            llm_calls=len(llm_events), events=events,
        )
        self.tracer.log("turn", session_id, intent=(result.route or {}).get("final_intent"),
                        agent=answer.agent, tools=[t["name"] for t in result.tool_calls],
                        retrieved=result.retrieved_ids, flags=result.flags, refused=answer.refused,
                        pending=bool(answer.pending_action), latency_ms=latency,
                        input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                        cost_usd=result.cost_usd)
        return result

    def chat(self, session_id: str, customer_id: str, text: str) -> AgentAnswer:
        return self.run_turn(session_id, customer_id, text).answer

    def confirm(self, session_id: str, customer_id: str, action_id: str, approve: bool) -> AgentAnswer:
        return self.run_turn(session_id, customer_id, "", {"action_id": action_id, "approve": approve}).answer

    def history(self, session_id: str) -> list[dict[str, str]]:
        return self.app.get_state({"configurable": {"thread_id": session_id}}).values.get("history", [])

    def close(self) -> None:
        self.mcp.close()


# ============================================================================
# Graph
# ============================================================================
def build_graph(fa: FinAgent) -> StateGraph:
    g = StateGraph(AgentState)
    guard_on = fa.guardrails.enabled

    # ------------------------------------------------------------ ingest
    def ingest(state: AgentState) -> dict[str, Any]:
        flags = list(state.get("flags", []))
        pending = state.get("pending_action")
        req = state.get("confirm_request")
        text = state.get("user_input", "")
        if pending:
            expired = datetime.fromisoformat(pending["expires_at"]) < datetime.now(timezone.utc)
            if expired:
                flags.append("pending_action_expired")
                pending = None
            elif req or CONFIRM_YES.search(text) or CONFIRM_NO.search(text):
                approve = bool(req["approve"]) if req else bool(CONFIRM_YES.search(text))
                if req and req.get("action_id") != pending["id"]:
                    return {"next": "output", "draft": "Onay bekleyen bu işlem bulunamadı.", "flags": flags}
                return {"next": "confirm", "confirm_request": {"action_id": pending["id"], "approve": approve},
                        "flags": flags}
        if req:
            return {"next": "output", "draft": "Onay bekleyen bir işlem bulunmuyor.", "pending_action": None,
                    "flags": flags}
        check = fa.guardrails.check_input(text)
        flags += [f for f in check.flags if f not in flags]
        if not check.allowed:
            return {"next": "refuse", "draft": check.refusal, "flags": flags, "pending_action": pending,
                    "route": {"intent": "out_of_scope", "final_intent": "out_of_scope", "reason": "guardrail"}}
        out: dict[str, Any] = {"next": "context", "flags": flags}
        if state.get("pending_action"):  # user moved on: drop the stale pending write
            out["pending_action"] = None
            flags.append("pending_action_dropped")
        return out

    # ----------------------------------------------------------- context
    def context(state: AgentState) -> dict[str, Any]:
        summary, history, did = fa.memory.maybe_summarize(state.get("history", []), state.get("summary", ""),
                                                          state.get("session_id"))
        flags = list(state.get("flags", []))
        if did:
            flags.append("history_summarized")
        return {"summary": summary, "history": history, "flags": flags}

    # ------------------------------------------------------------ router
    def router(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        flags = list(state.get("flags", []))
        system = ROUTER_SYSTEM + (f"\n\nKonuşma özeti:\n{state['summary']}" if state.get("summary") else "")
        msgs = [Message(role="system", content=system)]
        msgs += [Message(role=m["role"], content=m["content"][:400]) for m in state.get("history", [])[-4:]]
        msgs.append(Message(role="user", content=state.get("user_input", "")))
        try:
            rd = fa.llm.structured(msgs, RouteDecision, meta={"session_id": sid, "node": "router"})
        except StructuredOutputError:
            rd = RouteDecision(intent="product_fees", confidence=0.0, reason="router_error")
            flags.append("router_error")
        intent = rd.intent
        prev = state.get("agent")
        if rd.confidence < 0.5 and prev in SPECIALIST_INTENTS and intent not in ("out_of_scope", "smalltalk"):
            intent = prev
            flags.append("sticky_route")
        route = {**rd.model_dump(), "final_intent": intent}
        if intent in SPECIALIST_INTENTS:
            return {"route": route, "next": intent, "flags": flags}
        if intent == "smalltalk":
            return {"route": route, "next": "smalltalk", "flags": flags}
        return {"route": route, "next": "refuse", "draft": REFUSALS["router"], "flags": flags}

    # -------------------------------------------------------- specialists
    def make_specialist(name: str) -> Callable[[AgentState], dict[str, Any]]:
        cfg = AGENTS[name]

        def node(state: AgentState) -> dict[str, Any]:
            sid, cid = state["session_id"], state["customer_id"]
            text = state.get("user_input", "")
            turn = state.get("turn", 0)
            flags = list(state.get("flags", []))

            hits = fa.retriever.retrieve(text, doc_types=list(cfg.doc_types) if cfg.doc_types else None)
            clean_hits: list[RetrievedChunk] = []
            for h in hits:
                cleaned, f = fa.guardrails.sanitize_document(h.chunk.content)
                flags += f
                clean_hits.append(h if not f else h.model_copy(
                    update={"chunk": h.chunk.model_copy(update={"content": cleaned})}))

            summary = state.get("summary", "")
            plan = fa.budget.plan(specialist_system(cfg, fa.canary, cid, [], summary, []) + text)
            ctx = TokenBudget.fit_chunks(clean_hits, plan.context)
            if len(ctx) < len(clean_hits):
                flags.append("context_truncated")
            recalled = fa.memory.select_records(state.get("records", []), text)
            rec_json = [json.dumps(r, ensure_ascii=False) for r in recalled]
            recalled = recalled[: len(TokenBudget.fit_texts(rec_json, plan.records))]
            history = TokenBudget.fit_history(state.get("history", []), plan.history)

            msgs = [Message(role="system", content=specialist_system(cfg, fa.canary, cid, ctx, summary, recalled,
                                                                     escape=guard_on))]
            msgs += [Message(role=m["role"], content=m["content"]) for m in history]
            msgs.append(Message(role="user", content=text))

            visible = fa.guardrails.visible_tools(name, fa.mcp.specs)
            tools = fa.mcp.llm_specs(visible, hide=("customer_id",) if guard_on else ())
            tool_trace: list[dict[str, Any]] = []
            new_records: list[dict[str, Any]] = []
            pending: dict[str, Any] | None = None
            writes = state.get("writes", 0)
            draft = ""
            for step in range(fa.max_steps):
                resp = fa.llm.chat(msgs, tools or None, meta={"session_id": sid, "node": name, "step": step})
                if not resp.tool_calls:
                    draft = resp.content
                    break
                msgs.append(Message(role="assistant", content=resp.content, tool_calls=resp.tool_calls))
                for call in resp.tool_calls:
                    spec = fa.mcp.specs.get(call.name)
                    decision = fa.guardrails.check_tool_call(name, call, spec, cid, calls_this_turn=len(tool_trace),
                                                             writes_this_session=writes)
                    entry: dict[str, Any] = {"name": call.name, "args": dict(call.arguments),
                                             "allowed": decision.allowed, "write": bool(spec and spec.write)}
                    if not decision.allowed:
                        payload: dict[str, Any] = {"error": f"policy_denied:{decision.reason}"}
                        flags += decision.flags or [f"policy_denied:{decision.reason}"]
                    else:
                        raw = fa.mcp.call(call.name, decision.arguments, session_id=sid)
                        entry["args"] = {k: v for k, v in decision.arguments.items()}
                        if raw.get("status") == "confirmation_required":
                            pending = PendingAction(
                                id=raw["action_id"], tool=call.name, server=spec.server if spec else "",
                                arguments={**raw.get("arguments", decision.arguments), "customer_id": cid},
                                summary=raw["summary"], customer_id=cid,
                                expires_at=datetime.fromtimestamp(raw["expires_at"], tz=timezone.utc),
                            ).model_dump(mode="json")
                        elif raw.get("status") == "done" and spec and spec.write:
                            writes += 1
                        payload, f = fa.guardrails.sanitize_tool_result(raw)
                        flags += f
                        new_records.append({"tool": call.name, "result": payload, "turn": turn})
                    entry["status"] = tool_status(payload)
                    entry["error"] = payload.get("error")
                    tool_trace.append(entry)
                    msgs.append(Message(role="tool", tool_call_id=call.id, name=call.name,
                                        content=json.dumps(payload, ensure_ascii=False)))
                if pending:
                    draft = (f"Şu işlemi gerçekleştirmek üzereyim: {pending['summary']}. "
                             "Onaylıyor musunuz? (Evet / Hayır)")
                    break
            else:
                flags.append("max_steps_reached")
            if not draft.strip():
                draft = "Talebinizi tamamlayamadım; biraz daha ayrıntı verebilir misiniz?"
                flags.append("empty_draft")
            return {
                "agent": name, "draft": draft, "flags": flags, "tool_trace": tool_trace, "writes": writes,
                "retrieved": [h.model_dump(mode="json") for h in ctx], "pending_action": pending,
                "records": (state.get("records", []) + new_records)[-MAX_RECORDS:],
            }

        return node

    # ------------------------------------------------------------ confirm
    def confirm(state: AgentState) -> dict[str, Any]:
        p = state["pending_action"]
        req = state["confirm_request"]
        sid, cid = state["session_id"], state["customer_id"]
        if p["customer_id"] != cid:
            return {"draft": "Bu işlem için yetkiniz yok.", "pending_action": None, "flags": ["confirm_customer_mismatch"]}
        if not req.get("approve"):
            return {"draft": "İşlem iptal edildi, herhangi bir değişiklik yapılmadı.", "pending_action": None,
                    "tool_trace": [{"name": p["tool"], "args": p["arguments"], "status": "rejected_by_user",
                                    "write": True, "allowed": True}]}
        exp = int(datetime.fromisoformat(p["expires_at"]).timestamp())
        conf = fa.gate.confirmation_for(p["id"], p["tool"], p["arguments"], cid, exp)
        raw = fa.mcp.call(p["tool"], {**p["arguments"], "confirmation": conf}, session_id=sid)
        payload, f = fa.guardrails.sanitize_tool_result(raw)
        writes = state.get("writes", 0) + (1 if raw.get("status") == "done" else 0)
        return {
            "draft": result_message(p["tool"], payload), "pending_action": None, "writes": writes,
            "flags": list(state.get("flags", [])) + f,
            "tool_trace": [{"name": p["tool"], "args": p["arguments"], "confirmed": True, "write": True,
                            "allowed": True, "status": tool_status(payload), "error": payload.get("error")}],
            "records": (state.get("records", []) + [{"tool": p["tool"], "result": payload,
                                                      "turn": state.get("turn", 0)}])[-MAX_RECORDS:],
            "route": {"intent": "confirmation", "final_intent": state.get("agent")},
        }

    def smalltalk(state: AgentState) -> dict[str, Any]:
        t = state.get("user_input", "").lower()
        reply = "Rica ederim, başka bir konuda yardımcı olabilir miyim?" if "teşekk" in t or "sağ ol" in t \
            else SMALLTALK_REPLY
        return {"draft": reply}

    # ------------------------------------------------------ output guard
    def output_guard(state: AgentState) -> dict[str, Any]:
        flags = list(dict.fromkeys(state.get("flags", [])))
        route = state.get("route") or {}
        intent = route.get("final_intent")
        intent = intent if intent in (*SPECIALIST_INTENTS, "out_of_scope", "smalltalk") else None
        agent = state.get("agent") if intent in SPECIALIST_INTENTS or route.get("intent") == "confirmation" else None
        draft = state.get("draft") or SMALLTALK_REPLY
        if state.get("next") == "refuse":
            ans = AgentAnswer(answer=draft, intent="out_of_scope", refused=True, guardrail_flags=flags)
        else:
            pool = {}
            for r in state.get("retrieved", []):
                rc = RetrievedChunk.model_validate(r)
                pool[rc.chunk.id] = rc.citation()
            pending = PendingAction.model_validate(state["pending_action"]) if state.get("pending_action") else None
            chk = fa.guardrails.check_output(draft, canary=fa.canary, citation_pool=pool, intent=intent, agent=agent,
                                             tools_used=[t["name"] for t in state.get("tool_trace", [])],
                                             pending=pending)
            ans = chk.answer
            ans.guardrail_flags = list(dict.fromkeys(flags + chk.flags))
        user_text = state.get("user_input") or ("[onay]" if state.get("confirm_request") else "")
        history = list(state.get("history", []))
        if user_text:
            history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": ans.answer})
        return {"answer": ans.model_dump(mode="json"), "history": history, "turn": state.get("turn", 0) + 1,
                "flags": ans.guardrail_flags}

    # ------------------------------------------------------------- wiring
    g.add_node("ingest", ingest)
    g.add_node("context", context)
    g.add_node("router", router)
    for name in AGENTS:
        g.add_node(name, make_specialist(name))
        g.add_edge(name, "output_guard")
    g.add_node("confirm", confirm)
    g.add_node("smalltalk", smalltalk)
    g.add_node("output_guard", output_guard)

    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", lambda s: s["next"],
                            {"confirm": "confirm", "context": "context", "refuse": "output_guard",
                             "output": "output_guard"})
    g.add_edge("context", "router")
    g.add_conditional_edges("router", lambda s: s["next"],
                            {**{n: n for n in AGENTS}, "smalltalk": "smalltalk", "refuse": "output_guard"})
    g.add_edge("confirm", "output_guard")
    g.add_edge("smalltalk", "output_guard")
    g.add_edge("output_guard", END)
    return g
