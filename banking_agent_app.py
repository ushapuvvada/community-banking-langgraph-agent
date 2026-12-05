"""
Consumer & Community Banking Service AI Agent (LangGraph + Streamlit)

Features demonstrated:
1. AI Routing & Structured Output (Pydantic triage of banking intents, amount, urgency)
2. Conditional Routing (Fast-path FAQ vs. Full Verification Pipeline)
3. Parallel Execution (Core Banking, Fraud/AML Risk, and Community Policy checks run concurrently)
4. Cycles & Self-Correction Loop (Compliance & Tone Reviewer loops back for rewrites if score < 8)
5. Human-in-the-Loop (interrupt / Command(resume=...)) for high-value fee waivers, disputes, or escalations
6. Checkpointing (MemorySaver persisted across Streamlit reruns via @st.cache_resource)
7. Streamlit Cloud ready (reads st.secrets first, falls back to .env)
"""

import operator
import os
import time
from typing import Annotated, Literal

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CommunityTrust Bank — AI Service Agent",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load local .env if present (ignored on Streamlit Cloud where st.secrets is used)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)

GROQ_MODEL = "openai/gpt-oss-120b"
DEEPSEEK_MODEL = "deepseek-chat"

FEE_AUTO_LIMIT = 100
DISPUTE_AUTO_LIMIT = 500
COMPLIANCE_PASS_MARK = 8
MAX_REWRITES = 2


# ---------------------------------------------------------------------------
# Secrets & Provider Resolution (Streamlit Cloud + Local .env compatible)
# ---------------------------------------------------------------------------
def _get_secret(key: str) -> str:
    """Read a secret from st.secrets first, then fall back to environment variables."""
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, "").strip()


def which_provider() -> str:
    if _get_secret("GROQ_API_KEY"):
        return "Groq"
    if _get_secret("DEEPSEEK_API_KEY"):
        return "DeepSeek"
    return "none"


def get_llm(temperature: float = 0.0, max_tokens: int = 450):
    provider = which_provider()
    if provider == "Groq":
        os.environ["GROQ_API_KEY"] = _get_secret("GROQ_API_KEY")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=GROQ_MODEL,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )
    if provider == "DeepSeek":
        os.environ["DEEPSEEK_API_KEY"] = _get_secret("DEEPSEEK_API_KEY")
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    return None


# ---------------------------------------------------------------------------
# Customer Personas (Simulated Core Banking Context)
# ---------------------------------------------------------------------------
CUSTOMER_PROFILES = {
    "Maya Lin — Community Checking (5 yrs, Direct Deposit)": {
        "tier": "Community Plus",
        "tenure_years": 5,
        "avg_balance": 3450,
        "direct_deposit": True,
        "prior_waivers_12m": 0,
        "risk_flag": "Low",
    },
    "Jordan Brooks — Student Starter (8 mos, No Direct Deposit)": {
        "tier": "Student Starter",
        "tenure_years": 0.7,
        "avg_balance": 420,
        "direct_deposit": False,
        "prior_waivers_12m": 1,
        "risk_flag": "Low",
    },
    "Elena Vance — Senior Community Saver (12 yrs, High Balance)": {
        "tier": "Community Premier",
        "tenure_years": 12,
        "avg_balance": 28500,
        "direct_deposit": True,
        "prior_waivers_12m": 0,
        "risk_flag": "Low",
    },
}


# ---------------------------------------------------------------------------
# Structured Output Schemas
# ---------------------------------------------------------------------------
class BankingTriage(BaseModel):
    intent: Literal[
        "card_dispute",
        "fee_waiver",
        "wire_or_transfer",
        "loan_or_mortgage",
        "account_inquiry",
    ] = Field(description="Primary consumer banking intent category")
    amount: int = Field(
        default=0,
        description="Dollar amount mentioned as a whole number (0 if none mentioned)",
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="Urgency level: high for fraud/locked card/missing wire, medium for fees/disputes, low for general questions"
    )
    summary: str = Field(description="One-sentence summary of the customer's request")


class ComplianceReview(BaseModel):
    score: int = Field(description="Compliance and empathy quality score from 1 to 10")
    feedback: str = Field(
        description="Concise feedback on tone, policy accuracy, or missing disclosures"
    )


# ---------------------------------------------------------------------------
# LangGraph State
# ---------------------------------------------------------------------------
class BankingState(TypedDict):
    user_message: str
    customer_name: str
    customer_profile: dict
    intent: str
    amount: int
    urgency: str
    summary: str
    checks: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    draft_reply: str
    compliance_score: int
    compliance_feedback: str
    rewrites: Annotated[int, operator.add]
    human_decision: str
    manager_note: str
    final_response: str


# ---------------------------------------------------------------------------
# Build & Cache the LangGraph Workflow
# ---------------------------------------------------------------------------
@st.cache_resource
def build_banking_graph():
    llm = get_llm(temperature=0.0, max_tokens=450)
    triager = llm.with_structured_output(BankingTriage)
    reviewer = llm.with_structured_output(ComplianceReview)

    def triage_node(state: BankingState):
        result = triager.invoke(
            "You are a Consumer & Community Banking triage specialist.\n"
            "Classify the customer message into one intent:\n"
            "- card_dispute: unauthorized charge, duplicate debit/credit card charge, merchant dispute\n"
            "- fee_waiver: overdraft fee, monthly maintenance fee, ATM fee refund request\n"
            "- wire_or_transfer: ACH, Zelle/P2P, or wire transfer delay/issue\n"
            "- loan_or_mortgage: personal loan, auto loan, home equity, community lending\n"
            "- account_inquiry: general questions about hours, routing number, savings APY, direct deposit\n\n"
            f"Customer message: {state['user_message']}"
        )
        return {
            "intent": result.intent,
            "amount": max(0, result.amount),
            "urgency": result.urgency,
            "summary": result.summary,
            "trace": [
                f"Triage: intent={result.intent}, amount=${result.amount}, urgency={result.urgency}"
            ],
        }

    def route_after_triage(state: BankingState) -> str:
        if state["intent"] == "account_inquiry":
            return "fast_faq"
        return "full_pipeline"

    # Fast-path node for simple inquiries
    def fast_faq_node(state: BankingState):
        profile = state["customer_profile"]
        reply = llm.invoke(
            "You are a warm, helpful Consumer & Community Banking Service Agent at CommunityTrust Bank.\n"
            f"Customer: {state['customer_name']} (Tier: {profile['tier']})\n"
            f"Question: {state['user_message']}\n\n"
            "Give a clear, friendly, accurate 2-3 sentence answer. Do not invent specific unverified account numbers."
        )
        return {
            "final_response": reply.content.strip(),
            "checks": ["Fast-path inquiry: no ledger/risk hold required"],
            "trace": ["Fast-path FAQ answered directly"],
        }

    # Fan-out barrier node for parallel banking checks
    def dispatch_checks_node(state: BankingState):
        return {"trace": ["Dispatching 3 parallel banking verification checks"]}

    def check_core_banking(state: BankingState):
        time.sleep(0.4)
        p = state["customer_profile"]
        dd_status = "Active Direct Deposit" if p["direct_deposit"] else "No Direct Deposit"
        note = (
            f"Core Banking: {p['tier']} tier | {p['tenure_years']} yrs tenure | "
            f"Avg Bal ${p['avg_balance']:,} | {dd_status}"
        )
        return {"checks": [note], "trace": ["Core Banking ledger checked"]}

    def check_fraud_risk(state: BankingState):
        time.sleep(0.4)
        p = state["customer_profile"]
        if state["intent"] == "card_dispute" and state["amount"] > DISPUTE_AUTO_LIMIT:
            risk = "Elevated (High-value dispute requires Reg E review)"
        elif state["urgency"] == "high":
            risk = "Elevated (High-urgency flag)"
        else:
            risk = f"{p['risk_flag']} (No suspicious velocity)"
        return {
            "checks": [f"Fraud & AML Risk: {risk}"],
            "trace": ["Fraud & AML risk scored"],
        }

    def check_community_policy(state: BankingState):
        time.sleep(0.4)
        p = state["customer_profile"]
        intent = state["intent"]
        if intent == "fee_waiver":
            if p["prior_waivers_12m"] == 0:
                policy = "Eligible for 1st-time Community Courtesy Fee Waiver"
            else:
                policy = f"Already used {p['prior_waivers_12m']} courtesy waiver(s) in 12m"
        elif intent == "card_dispute":
            policy = "Covered under Regulation E Consumer Liability Protection"
        elif intent == "loan_or_mortgage":
            policy = "Eligible for Community First-Time Borrower Rate Review"
        else:
            policy = "Standard Consumer Banking SLA applies (1-2 business days)"
        return {
            "checks": [f"Community Policy: {policy}"],
            "trace": ["Community Banking policy evaluated"],
        }

    def draft_response_node(state: BankingState):
        checks_text = "\n".join(f"- {c}" for c in state.get("checks", []))
        feedback = state.get("compliance_feedback", "")
        prompt = (
            "You are a Consumer & Community Banking Service Agent at CommunityTrust Bank.\n"
            "Write a clear, empathetic, policy-compliant response (3-4 sentences) to the customer.\n"
            "Rules:\n"
            "- Address the customer by first name.\n"
            "- Reference the relevant verification findings naturally.\n"
            "- If the request exceeds auto-approval limits (Fee > $100, Dispute > $500, or High-urgency Wire/Loan), "
            "state that it is queued for immediate Branch Manager review rather than promising instant credit.\n"
            "- Never invent fake reference numbers.\n\n"
            f"Customer: {state['customer_name']}\n"
            f"Intent: {state['intent']} | Amount: ${state['amount']} | Urgency: {state['urgency']}\n"
            f"Customer Message: {state['user_message']}\n"
            f"Verification Checks:\n{checks_text}\n"
        )
        if feedback:
            prompt += f"\nPrevious draft feedback to fix: {feedback}\n"

        reply = llm.invoke(prompt)
        return {
            "draft_reply": reply.content.strip(),
            "rewrites": 1,
            "trace": [f"Drafted response (attempt {state.get('rewrites', 0) + 1})"],
        }

    def compliance_review_node(state: BankingState):
        result = reviewer.invoke(
            "You are a Banking Compliance Officer reviewing a draft customer reply.\n"
            "Score from 1 to 10 based on: empathy, accuracy to consumer banking policy, "
            "and avoiding unauthorized instant-refund promises on large amounts.\n\n"
            f"Intent: {state['intent']} | Amount: ${state['amount']}\n"
            f"Draft:\n{state['draft_reply']}"
        )
        return {
            "compliance_score": result.score,
            "compliance_feedback": result.feedback,
            "trace": [f"Compliance review: score {result.score}/10"],
        }

    def route_after_compliance(state: BankingState) -> str:
        if state["compliance_score"] >= COMPLIANCE_PASS_MARK:
            return "proceed"
        if state.get("rewrites", 0) >= MAX_REWRITES:
            return "proceed"
        return "rewrite"

    def approval_gate_node(state: BankingState):
        return {}

    def needs_human_approval(state: BankingState) -> str:
        intent = state["intent"]
        amount = state["amount"]
        urgency = state["urgency"]
        if intent == "fee_waiver" and amount > FEE_AUTO_LIMIT:
            return "ask_human"
        if intent == "card_dispute" and amount > DISPUTE_AUTO_LIMIT:
            return "ask_human"
        if intent in ("wire_or_transfer", "loan_or_mortgage") and (amount > 1000 or urgency == "high"):
            return "ask_human"
        return "auto_execute"

    def human_approval_node(state: BankingState):
        decision_payload = interrupt(
            {
                "customer_name": state["customer_name"],
                "intent": state["intent"],
                "amount": state["amount"],
                "urgency": state["urgency"],
                "checks": state["checks"],
                "draft_reply": state["draft_reply"],
            }
        )
        # decision_payload is expected to be {"decision": "approve"|"reject", "note": "..."}
        decision = decision_payload.get("decision", "reject")
        note = decision_payload.get("note", "").strip()
        return {
            "human_decision": decision,
            "manager_note": note,
            "trace": [f"Branch Manager decision: {decision}"],
        }

    def route_after_human(state: BankingState) -> str:
        if state.get("human_decision") == "approve":
            return "approved"
        return "declined"

    def auto_execute_node(state: BankingState):
        return {
            "final_response": state["draft_reply"],
            "trace": ["Auto-approved within Consumer Banking policy limits"],
        }

    def manager_approved_node(state: BankingState):
        note = state.get("manager_note", "")
        extra = f"\n\n**Branch Manager Note:** {note}" if note else ""
        return {
            "final_response": state["draft_reply"] + extra,
            "trace": ["Case finalized after Branch Manager approval"],
        }

    def manager_declined_node(state: BankingState):
        note = state.get("manager_note", "")
        reason = note if note else "Additional documentation or branch verification is required."
        first_name = state["customer_name"].split()[0]
        msg = (
            f"Hi {first_name}, thank you for banking with CommunityTrust Bank. "
            f"After senior review of your {state['intent'].replace('_', ' ')} request "
            f"(${state['amount']:,}), we are unable to approve it automatically at this time: {reason} "
            "Please visit your nearest community branch or reply with supporting documentation."
        )
        return {
            "final_response": msg,
            "trace": ["Case declined / escalated for documentation after Branch Manager review"],
        }

    # Assemble Graph
    builder = StateGraph(BankingState)
    builder.add_node("triage", triage_node)
    builder.add_node("fast_faq", fast_faq_node)
    builder.add_node("dispatch_checks", dispatch_checks_node)
    builder.add_node("core_banking", check_core_banking)
    builder.add_node("fraud_risk", check_fraud_risk)
    builder.add_node("community_policy", check_community_policy)
    builder.add_node("draft", draft_response_node)
    builder.add_node("compliance", compliance_review_node)
    builder.add_node("approval_gate", approval_gate_node)
    builder.add_node("ask_human", human_approval_node)
    builder.add_node("auto_execute", auto_execute_node)
    builder.add_node("manager_approved", manager_approved_node)
    builder.add_node("manager_declined", manager_declined_node)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {"fast_faq": "fast_faq", "full_pipeline": "dispatch_checks"},
    )
    builder.add_edge("fast_faq", END)

    # Parallel Fan-out / Fan-in
    builder.add_edge("dispatch_checks", "core_banking")
    builder.add_edge("dispatch_checks", "fraud_risk")
    builder.add_edge("dispatch_checks", "community_policy")
    builder.add_edge("core_banking", "draft")
    builder.add_edge("fraud_risk", "draft")
    builder.add_edge("community_policy", "draft")

    # Compliance self-correction loop
    builder.add_edge("draft", "compliance")
    builder.add_conditional_edges(
        "compliance",
        route_after_compliance,
        {"rewrite": "draft", "proceed": "approval_gate"},
    )

    # Human-in-the-loop gate
    builder.add_conditional_edges(
        "approval_gate",
        needs_human_approval,
        {"ask_human": "ask_human", "auto_execute": "auto_execute"},
    )
    builder.add_conditional_edges(
        "ask_human",
        route_after_human,
        {"approved": "manager_approved", "declined": "manager_declined"},
    )
    builder.add_edge("auto_execute", END)
    builder.add_edge("manager_approved", END)
    builder.add_edge("manager_declined", END)

    return builder.compile(checkpointer=MemorySaver())


@st.cache_data
def get_workflow_diagram(_graph):
    """Render the LangGraph workflow as PNG bytes, or fall back to ASCII."""
    try:
        return ("png", _graph.get_graph().draw_mermaid_png())
    except Exception:
        try:
            return ("ascii", _graph.get_graph().draw_ascii())
        except Exception:
            return ("mermaid", _graph.get_graph().draw_mermaid())


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Welcome to **CommunityTrust Bank**! I'm your Consumer & Community Banking Service Agent. "
                "I can help with card disputes, fee waivers, wire/ACH transfers, community loans, or general account questions."
            ),
        }
    ]
if "case_counter" not in st.session_state:
    st.session_state.case_counter = 1
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None


# ---------------------------------------------------------------------------
# Sidebar: Configuration, Personas, Quick Prompts, Workflow Graph
# ---------------------------------------------------------------------------
provider = which_provider()

with st.sidebar:
    st.title("🏦 CommunityTrust Bank")
    st.caption("Consumer & Community Banking AI Agent")

    if provider == "none":
        st.error(
            "No API key found. Add `GROQ_API_KEY` or `DEEPSEEK_API_KEY` to "
            "`.streamlit/secrets.toml` (or `.env` locally)."
        )
        st.stop()
    else:
        st.success(f"LLM Provider: **{provider}**")

    selected_persona = st.selectbox(
        "Active Customer Profile",
        list(CUSTOMER_PROFILES.keys()),
    )
    profile = CUSTOMER_PROFILES[selected_persona]
    st.caption(
        f"Tier: **{profile['tier']}** · Balance: **${profile['avg_balance']:,}** · "
        f"Prior Waivers: **{profile['prior_waivers_12m']}**"
    )

    st.divider()
    st.subheader("Try a Banking Scenario")
    sample_prompts = [
        ("💬 General Inquiry (Fast-Path)", "What are your weekend branch hours and savings APY?"),
        ("💳 Small Fee Waiver (Auto-Approved)", "I was charged a $35 overdraft fee yesterday. Can you waive it?"),
        ("🚨 Large Card Dispute (Human Approval)", "Someone charged $1,250 on my debit card at an electronics store I never visited."),
        ("🏦 Wire Transfer Issue (Human Approval)", "My $2,400 wire transfer for rent hasn't arrived after 2 days. Please help urgently!"),
    ]
    queued_prompt = None
    for label, text in sample_prompts:
        if st.button(label, width="stretch", disabled=st.session_state.pending_interrupt is not None):
            queued_prompt = text

    if st.button("🗑️ Clear Conversation", width="stretch"):
        st.session_state.messages = st.session_state.messages[:1]
        st.session_state.pending_interrupt = None
        st.rerun()

    st.divider()
    graph = build_banking_graph()
    with st.expander("🗺️ View LangGraph Architecture", expanded=False):
        kind, diagram = get_workflow_diagram(graph)
        if kind == "png":
            st.image(diagram, width="stretch")
        elif kind == "ascii":
            st.code(diagram, language="text")
        else:
            st.code(diagram, language="mermaid")


# ---------------------------------------------------------------------------
# Main Chat Interface
# ---------------------------------------------------------------------------
st.header("Consumer & Community Banking Service Desk")
st.caption(
    f"Auto-approval limits: Fee Waivers ≤ ${FEE_AUTO_LIMIT} · Card Disputes ≤ ${DISPUTE_AUTO_LIMIT} · "
    "Higher-value or urgent cases pause for Branch Manager approval."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("checks") or msg.get("trace"):
            with st.expander("🔍 Agent Verification & Execution Trace", expanded=False):
                if msg.get("checks"):
                    st.markdown("**Parallel Banking Checks:**")
                    for c in msg["checks"]:
                        st.markdown(f"- {c}")
                if msg.get("trace"):
                    st.markdown("**Graph Execution Trace:**")
                    for t in msg["trace"]:
                        st.markdown(f"- `{t}`")


# ---------------------------------------------------------------------------
# Human-in-the-Loop Approval Panel (when paused at interrupt)
# ---------------------------------------------------------------------------
if st.session_state.pending_interrupt is not None:
    pending = st.session_state.pending_interrupt
    payload = pending["payload"]
    with st.container(border=True):
        st.warning(
            f"⏸️ **Branch Manager Approval Required** — `{payload['intent']}` "
            f"for **${payload['amount']:,}** (Urgency: `{payload['urgency']}`)"
        )
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**Verification Findings:**")
            for chk in payload["checks"]:
                st.markdown(f"- {chk}")
        with col2:
            st.markdown("**Proposed Customer Reply:**")
            st.info(payload["draft_reply"])

        manager_note = st.text_input(
            "Optional Branch Manager Note (included in final customer message):",
            placeholder="e.g., Provisional credit issued under Reg E while merchant responds.",
        )
        bcol1, bcol2, _ = st.columns([1, 1, 3])
        approve_clicked = bcol1.button("✅ Approve", type="primary", width="stretch")
        reject_clicked = bcol2.button("❌ Decline / Escalate", width="stretch")

        if approve_clicked or reject_clicked:
            decision = "approve" if approve_clicked else "reject"
            config = {"configurable": {"thread_id": pending["thread_id"]}}
            with st.spinner("Resuming checkpointed LangGraph workflow..."):
                resumed = graph.invoke(
                    Command(resume={"decision": decision, "note": manager_note}),
                    config,
                )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": resumed["final_response"],
                    "checks": resumed.get("checks", []),
                    "trace": resumed.get("trace", []),
                }
            )
            st.session_state.pending_interrupt = None
            st.rerun()


# ---------------------------------------------------------------------------
# Handle New Customer Input
# ---------------------------------------------------------------------------
user_input = st.chat_input(
    "Ask about a card dispute, fee waiver, transfer, loan, or account question...",
    disabled=st.session_state.pending_interrupt is not None,
)
prompt_to_run = queued_prompt or user_input

if prompt_to_run:
    st.session_state.messages.append({"role": "user", "content": prompt_to_run})
    customer_name = selected_persona.split("—")[0].strip()
    thread_id = f"banking-case-{st.session_state.case_counter}"
    st.session_state.case_counter += 1
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: BankingState = {
        "user_message": prompt_to_run,
        "customer_name": customer_name,
        "customer_profile": profile,
        "intent": "",
        "amount": 0,
        "urgency": "low",
        "summary": "",
        "checks": [],
        "trace": [],
        "draft_reply": "",
        "compliance_score": 0,
        "compliance_feedback": "",
        "rewrites": 0,
        "human_decision": "",
        "manager_note": "",
        "final_response": "",
    }

    with st.chat_message("user"):
        st.markdown(prompt_to_run)

    with st.spinner("Running LangGraph Consumer Banking workflow..."):
        result = graph.invoke(initial_state, config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        st.session_state.pending_interrupt = {
            "thread_id": thread_id,
            "payload": payload,
        }
        st.rerun()
    else:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["final_response"],
                "checks": result.get("checks", []),
                "trace": result.get("trace", []),
            }
        )
        st.rerun()

