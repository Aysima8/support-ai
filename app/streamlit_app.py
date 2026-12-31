import time
from html import escape
import streamlit as st

from src.pipeline import run_pipeline
from groq import RateLimitError, APIConnectionError

from src.database import (
    init_db,
    create_conversation,
    save_message,
    get_conversations,
    load_messages
)


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="SupportAI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# Custom CSS
# --------------------------------------------------

st.markdown("""
<style>
    :root {
        --ink: #20243D;
        --muted: #626980;
        --indigo: #6152D6;
        --lavender: #F0EDFF;
        --line: #E2E3EF;
        --navy: #171A33;
    }

    /* Canvas and typography */
    .stApp {
        background: #F7F7FC;
        color: var(--ink);
        font-family: "Inter", "Segoe UI", sans-serif;
    }
    [data-testid="stMainBlockContainer"], .block-container {
        max-width: 1040px;
        padding-top: 2.25rem;
        padding-bottom: 2rem;
    }
    [data-testid="stHeader"] {
        background: rgba(247,247,252,.95);
    }
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3 {
        color: var(--ink);
        letter-spacing: -.025em;
    }
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
        color: var(--muted);
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }
    hr { border-color: var(--line) !important; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #171A33 0%, #25234B 100%);
        border-right: 1px solid #35345A;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1rem;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: .65rem;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] summary {
        color: #F0EFFB;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #BCBAD7;
    }
    [data-testid="stSidebar"] hr {
        margin: .65rem 0 !important;
        border-color: #41405F !important;
    }
    .brand {
        display: flex; align-items: center; gap: 12px;
        padding: .4rem 0 .75rem;
    }
    .brand-logo, .welcome-icon {
        display: grid; place-items: center;
        color: #FFFFFF;
        background: linear-gradient(145deg, #8172F5, #6650CE 68%, #9A6BE4);
        border-radius: 15px;
        box-shadow: 0 6px 20px rgba(99,82,214,.30);
        font-size: 26px; font-weight: 750; line-height: 1;
        flex-shrink: 0;
        width: 48px; height: 48px;
    }
    .brand-name { font-size: 23px; font-weight: 750; letter-spacing: -.8px; color: #FFF; }
    .brand-subtitle { font-size: 12px; color: #BCBAD7; }
    .sidebar-label {
        font-size: 12px; font-weight: 650; color: #C4BDE9;
        margin: .35rem 0 0;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        background: #292A49;
        color: #F6F5FF;
        border: 1px solid #41415F;
        border-radius: 10px;
        min-height: 2.65rem;
        padding: .5rem .75rem;
        justify-content: flex-start;
        text-align: left;
        box-shadow: none;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button p {
        font-size: .84rem;
        font-weight: 500;
        text-align: left;
        overflow-wrap: anywhere;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        background: #3A375E;
        border-color: #A59AFA;
        color: #FFF;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(105deg, #6251DB, #8061DA);
        border-color: #9B8AF4;
        color: #FFF;
        min-height: 2.85rem;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover {
        background: #7865E8;
    }
    .kb-card {
        border: 1px solid #46436B;
        border-radius: 13px;
        background: #252643;
        padding: 13px 14px;
        color: #F5F2FF;
    }
    .kb-value { font-size: 26px; font-weight: 750; letter-spacing: -.5px; }
    .kb-note { font-size: 12px; color: #C4BEDD; margin-top: 2px; }
    .kb-topics { font-size: 12px; color: #E2DDF5; line-height: 1.6; margin-top: 10px; }

    /* Compact main heading and welcome */
    .main-heading {
        display: flex; align-items: center; justify-content: space-between;
        gap: 16px; padding: .15rem 0 1rem;
        border-bottom: 1px solid #E1E1EF;
    }
    .main-heading h1 {
        font-size: clamp(25px, 3vw, 34px); line-height: 1.2;
        margin: 0; padding: 0; font-weight: 750; color: var(--ink);
    }
    .main-heading p { margin: 7px 0 0; font-size: 14px; color: var(--muted); }
    .welcome-section {
        position: relative;
        overflow: hidden;
        border: 1px solid #DED9FB;
        border-radius: 24px;
        padding: 2.2rem 1.5rem 2rem;
        text-align: center;
        background:
            radial-gradient(ellipse at 10% 0%, #E4DEFF 0, transparent 50%),
            radial-gradient(ellipse at 100% 100%, #F2E6FF 0, transparent 52%),
            #FFFFFF;
    }
    .welcome-icon {
        width: 70px; height: 70px; margin: 0 auto 18px;
        border-radius: 22px; font-size: 38px;
    }
    .welcome-title {
        font-size: clamp(24px, 3.6vw, 38px);
        font-weight: 750; line-height: 1.2; letter-spacing: -1px;
        color: #25223F; margin-bottom: 10px;
    }
    .welcome-description {
        color: #59556F; font-size: 15px; line-height: 1.6;
        max-width: 480px; margin: 0 auto;
    }
    .suggested-heading {
        font-weight: 650; font-size: 13px; color: var(--muted);
        margin: 6px 0 0;
    }
    [class*="st-key-suggestion_"] button {
        min-height: 3.7rem;
        border: 1px solid #DEDAF0;
        border-radius: 14px;
        background: #FFFFFF;
        color: #373252;
        font-weight: 600;
        justify-content: flex-start;
        padding: .8rem 1rem;
        box-shadow: 0 2px 6px rgba(42,36,85,.04);
        transition: border-color .15s, background .15s, box-shadow .15s;
    }
    [class*="st-key-suggestion_"] button p {
        font-weight: 600; text-align: left;
    }
    [class*="st-key-suggestion_"] button:hover {
        color: #4E3BC5;
        background: #F2EFFF;
        border-color: #8A78E9;
        box-shadow: 0 3px 12px rgba(92,76,185,.11);
    }

    /* Conversation, input and source cards */
    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        color: var(--ink);
        border: 1px solid #E1E1EF;
        border-radius: 18px;
        padding: 1rem 1.15rem;
        margin-bottom: .45rem;
        box-shadow: 0 2px 9px rgba(38,32,78,.035);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #F0EDFF;
        border-color: #DAD3FA;
    }
    [data-testid="stChatMessageAvatarUser"] {
        background: #DCD6FC !important;
        color: #4936AE !important;
    }
    [data-testid="stChatMessageAvatarAssistant"] {
        background: #6652D6 !important;
        color: white !important;
    }
    [data-testid="stChatInput"] {
        background: #FFFFFF;
        border-radius: 18px;
        box-shadow: 0 5px 22px rgba(47,37,100,.08);
    }
    [data-testid="stChatInput"] textarea {
        color: var(--ink);
        caret-color: var(--indigo);
    }
    [data-testid="stChatInput"] textarea::placeholder { color: #74748D; }
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] [data-baseweb="base-input"] {
        background: #FFFFFF !important;
    }
    [data-testid="stChatInput"]:focus-within {
        outline: 2px solid #9181EE;
        outline-offset: 2px;
    }
    [data-testid="stChatInputSubmitButton"]:not(:disabled) {
        background: #6652D6 !important;
        color: white !important;
        border-radius: 10px;
    }
    [data-testid="stBottomBlockContainer"],
    [data-testid="stBottom"] { background: #F7F7FC !important; }
    [data-testid="stMain"] [data-testid="stExpander"] details {
        background: #FBFAFF;
        border: 1px solid #E1DDF3;
        border-radius: 13px;
    }
    [data-testid="stMain"] [data-testid="stExpander"] summary {
        background: #F2EFFF;
        color: #433777;
        border-radius: 12px;
    }
    .source-card {
        border-left: 3px solid #8A78E9;
        background: #FFFFFF;
        border-radius: 8px;
        padding: 11px 13px;
        margin: 4px 0;
    }
    .source-name { font-weight: 650; color: #322958; font-size: 14px; }
    .source-id { font-size: 12px; color: #64647A; margin-top: 4px; }

    /* Developer mode */
    .insight-grid {
        display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 9px; margin: 4px 0;
    }
    .insight-card {
        border: 1px solid #E2DEF2;
        border-radius: 10px; padding: 10px 12px; background: #FFFFFF;
        min-width: 0;
    }
    .insight-label { color: #66627E; font-size: 12px; margin-bottom: 3px; }
    .insight-value { color: #342957; font-weight: 650; font-size: 14px; overflow-wrap: anywhere; }
    .insight-success { color: #08764B; }
    .insight-warning { color: #925213; }
    [data-testid="stMain"] [data-testid="stMetric"] {
        border: 1px solid #E0DBF4;
        border-radius: 13px; background: #FFFFFF;
        padding: .75rem;
    }
    [data-testid="stMain"] [data-testid="stMetricLabel"] { color: #62617D; }
    [data-testid="stMain"] [data-testid="stMetricValue"] {
        color: #5441C4; font-size: clamp(1.05rem, 2.2vw, 1.75rem);
        font-weight: 750;
    }
    button:focus-visible { outline: 2px solid #9A8AF5 !important; outline-offset: 2px; }

    @media (max-width: 640px) {
        .welcome-section { padding: 1.5rem 1rem; }
        .insight-grid { grid-template-columns: 1fr; }
        [data-testid="stMainBlockContainer"] { padding-top: 1.5rem; }
    }

    /* Premium layout refinements */
    [data-testid="stSidebarUserContent"] { padding-top: .5rem; }
    [data-testid="stSidebar"] hr { margin: .3rem 0 !important; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .5rem; }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        min-height: 2.4rem; border-radius: 9px;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button p {
        margin: 0; text-align: left; font-size: .82rem;
    }
    [data-testid="stSidebar"] [class*="st-key-chat_"] button[kind="primary"] {
        background: #393660; border: 1px solid #9C8DF3;
    }
    [data-testid="stSidebar"] [class*="st-key-chat_"] button {
        justify-content: flex-start !important;
        text-align: left !important; padding: .5rem .65rem;
    }
    [data-testid="stSidebar"] [class*="st-key-new_chat"] button {
        justify-content: center !important;
    }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] {
        padding: .45rem .6rem;
        border: 1px solid #424264;
        border-radius: 10px;
        background: #292A49;
    }
    .sidebar-label { font-size: 12px; letter-spacing: .015em; margin: .1rem 0 .25rem; }
    .kb-card { padding: 11px 13px; }
    .kb-value { font-size: 24px; }
    .kb-note { font-size: 12px; }
    .kb-topics { margin-top: 6px; }
    .tech-stack {
        display: grid; grid-template-columns: 1fr; gap: 7px;
        padding: 10px 12px; border-radius: 10px;
        background: #21213C; border: 1px solid #454365;
    }
    .tech-entry { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 3px 12px; font-size: 12px; }
    .tech-entry span:first-child { color: #BDB6DF; }
    .tech-entry span:last-child { color: #FFF; font-weight: 600; }

    .main-heading { padding-bottom: .7rem; }
    .main-heading h1 { font-size: clamp(24px, 2.7vw, 31px); }
    .main-heading p { font-size: 14px; }
    .welcome-section {
        display: grid; grid-template-columns: minmax(0,1.25fr) minmax(0,1fr);
        align-items: center; text-align: left;
        padding: 0; min-height: 238px;
        background: linear-gradient(112deg, #FFFFFF 5%, #F5F2FF 57%, #EDE6FF 100%);
        border: 1px solid #DFDAF6; border-radius: 24px;
        box-shadow: 0 10px 32px rgba(67,48,148,.06);
    }
    .welcome-copy { padding: 30px 12px 30px 30px; position: relative; z-index: 1; }
    .welcome-title { font-size: clamp(25px, 3.2vw, 39px); line-height: 1.13; max-width: 420px; margin: 0 0 12px; }
    .welcome-description { margin: 0; max-width: 360px; font-size: 15px; line-height: 1.55; }
    .welcome-title em { display: block; font-style: normal; color: #6850D6; }
    .hero-visual {
        align-self: stretch; min-height: 230px; display: grid; place-items: center;
        position: relative; overflow: hidden;
        background: radial-gradient(ellipse at center,#E6DFFF,transparent 73%);
    }
    .hero-visual img {
        display: block; width: 100%; height: 100%; max-height: 285px;
        object-fit: contain; object-position: center; mix-blend-mode: multiply;
        mask-image: linear-gradient(to right, transparent 0%, black 9%, black 91%, transparent 100%);
    }
    .suggested-heading { font-size: 15px; color: #3A3557; font-weight: 650; margin: .6rem 0 .15rem; }
    [class*="st-key-suggestion_"] button,
    [data-testid="stMain"] [data-testid="stButton"] button {
        min-height: 66px !important; border-radius: 13px !important;
        padding: 12px 15px !important; background: #FFFFFF !important;
        border: 1px solid #DDD8F0 !important;
        box-shadow: 0 3px 12px rgba(53,40,115,.045);
        color: #373252 !important; justify-content: flex-start !important;
        text-align: left !important;
    }
    [class*="st-key-suggestion_"] button [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stButton"] button [data-testid="stMarkdownContainer"] {
        flex: 1; min-width: 0; text-align: left;
    }
    [class*="st-key-suggestion_"] button p,
    [data-testid="stMain"] [data-testid="stButton"] button p {
        text-align: left !important; font-weight: 650 !important;
        letter-spacing: -.01em; margin: 0;
    }
    [class*="st-key-suggestion_"] button::after {
        content: "↗"; color: #7663D8; margin-left: auto;
        font-size: 16px; font-weight: 600;
    }
    [class*="st-key-suggestion_"] button:hover,
    [data-testid="stMain"] [data-testid="stButton"] button:hover {
        background: #F1EEFF !important; border-color: #8B76E9 !important;
        color: #5140BB !important;
    }
    .how-it-works {
        display: grid; grid-template-columns: repeat(3, minmax(0,1fr));
        gap: 9px; padding: 13px 0 3px;
        border-top: 1px solid #E5E2F1; margin-top: 8px;
    }
    .process-step {
        display: flex; align-items: flex-start; gap: 9px; min-width: 0;
        padding: 5px 2px;
    }
    .step-icon {
        flex: 0 0 32px; width: 32px; height: 32px; display: grid; place-items: center;
        background: #EDE8FF; color: #6450CD; border-radius: 9px;
        font-size: 16px; font-weight: 750;
    }
    .step-title { font-size: 13px; font-weight: 650; color: #383451; line-height: 1.3; }
    .step-description { font-size: 12px; color: #65627A; line-height: 1.4; margin-top: 3px; }
    .scope-note { color: #77738B; font-size: 12px; line-height: 1.45; margin: .25rem 0 0; }
    .response-heading {
        display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
        font-size: 14px; font-weight: 700; color: #302B4C; margin-bottom: .55rem;
    }
    .response-tag {
        border-radius: 999px; background: #EDE8FF; color: #5542BA;
        padding: 4px 9px; font-size: 11px; font-weight: 650;
    }
    .response-tag.limited { background: #FFF2DD; color: #795112; }
    .response-tag.fallback { background: #F1EEF4; color: #615971; }
    .insight-grid { gap: 8px; }
    .insight-card { background: #FFFFFF; border-color: #E3DDF3; }
    .source-card { box-shadow: 0 2px 6px rgba(61,44,124,.045); }

    @media (max-width: 680px) {
        .welcome-section { grid-template-columns: 1fr; text-align: center; }
        .welcome-copy { padding: 23px 20px 8px; }
        .welcome-title, .welcome-description { margin-left: auto; margin-right: auto; }
        .hero-visual { min-height: 140px; height: 160px; }
        .how-it-works { grid-template-columns: 1fr; gap: 3px; }
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Database Initialization
# --------------------------------------------------

init_db()


# --------------------------------------------------
# Session State
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-logo" aria-hidden="true">✦</div>
        <div>
            <div class="brand-name">SupportAI</div>
            <div class="brand-subtitle">E-commerce assistant</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # New Chat

    if st.button(
        "＋ New Chat",
        key="new_chat",
        type="primary",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.session_state.conversation_id = None

        st.rerun()

    st.divider()

    developer_mode = st.checkbox(
        "Developer Mode",
        value=False,
        help="Show technical details for each response."
    )

    if developer_mode:
        st.markdown("""
        <div class="tech-stack">
            <div class="tech-entry"><span>Classifier</span><span>Linear SVM</span></div>
            <div class="tech-entry"><span>Embedding</span><span>all-MiniLM-L6-v2</span></div>
            <div class="tech-entry"><span>Retrieval</span><span>Hybrid Search</span></div>
            <div class="tech-entry"><span>Filtering</span><span>Metadata Filtering</span></div>
            <div class="tech-entry"><span>LLM</span><span>GPT-OSS 120B</span></div>
            <div class="tech-entry"><span>Provider</span><span>Groq</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="kb-card">
        <div class="sidebar-label">Knowledge Base</div>
        <div class="kb-value">30,115</div>
        <div class="kb-note">Knowledge documents</div>
        <div class="kb-topics">Orders &amp; delivery · Returns &amp; refunds ·
        Payments · Accounts · Products</div>
    </div>
    """, unsafe_allow_html=True)

    # Keep long history lists from pushing demo controls off screen.
    st.divider()
    st.markdown('<div class="sidebar-label">Chat History</div>', unsafe_allow_html=True)
    conversations = get_conversations()

    if not conversations:
        st.caption("No previous conversations.")
    else:
        # Older Streamlit builds do not support a fixed-height container.
        try:
            history_panel = st.container(height=235, border=False) if len(conversations) > 4 else st.container()
        except TypeError:
            history_panel = st.container()

        with history_panel:
            for conversation in conversations:
                is_active = st.session_state.conversation_id == conversation["id"]

                if st.button(
                    ("› " if is_active else "") + conversation["title"],
                    key=f"chat_{conversation['id']}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True
                ):
                    st.session_state.conversation_id = conversation["id"]
                    st.session_state.messages = load_messages(conversation["id"])
                    st.rerun()

    st.divider()

    st.caption(
        "SupportAI | Data Science Capstone Project"
    )


# --------------------------------------------------
# Main Header
# --------------------------------------------------

st.markdown("""
<div class="main-heading">
    <div>
        <h1>Customer Support</h1>
        <p>AI assistance powered by Machine Learning &amp; RAG.</p>
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Welcome Screen & Example Questions
# --------------------------------------------------

starter_query = None
welcome = st.empty()

if not st.session_state.messages:

    with welcome.container():

        hero_art = (
            "data:image/webp;base64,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"
        )

        st.markdown(f"""
        <div class="welcome-section">
            <div class="welcome-copy">
                <div class="welcome-title">How can we <em>help you today?</em></div>
                <div class="welcome-description">
                    Ask about orders, returns, invoices or product information.
                </div>
            </div>
            <div class="hero-visual">
                <img src="{hero_art}" alt="Illustration of a purple support headset and chat bubbles">
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="suggested-heading">Suggested questions</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "🚚 Track my order",
                key="suggestion_track",
                use_container_width=True
            ):
                starter_query = "How can I track my order?"

            if st.button(
                "📦 Returns & refunds",
                key="suggestion_returns",
                use_container_width=True
            ):
                starter_query = "What is your return policy?"

        with col2:

            if st.button(
                "🧾 Get an invoice",
                key="suggestion_invoice",
                use_container_width=True
            ):
                starter_query = (
                    "How can I get a copy of my invoice?"
                )

            if st.button(
                "🔐 Reset my password",
                key="suggestion_password",
                use_container_width=True
            ):
                starter_query = (
                    "How can I reset my password?"
                )

        st.markdown("""
        <div class="how-it-works">
            <div class="process-step">
                <div class="step-icon" aria-hidden="true">⌁</div>
                <div><div class="step-title">Understand intent</div>
                <div class="step-description">Recognizes your request</div></div>
            </div>
            <div class="process-step">
                <div class="step-icon" aria-hidden="true">▤</div>
                <div><div class="step-title">Retrieve knowledge</div>
                <div class="step-description">Finds relevant sources when available</div></div>
            </div>
            <div class="process-step">
                <div class="step-icon" aria-hidden="true">✦</div>
                <div><div class="step-title">Respond</div>
                <div class="step-description">Provides guidance or a fallback</div></div>
            </div>
        </div>
        <div class="scope-note">SupportAI cannot access personal accounts or live order data.</div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# Display Assistant Response
# --------------------------------------------------

def display_response(result, response_time):

    sources = result.get("sources") or []
    status = result.get("status")

    if status == "success" and result.get("limitation_applied"):
        response_tag = '<span class="response-tag limited">Limited guidance</span>'
    elif status == "success" and sources:
        response_tag = '<span class="response-tag">Source-based response</span>'
    elif status and status != "success":
        response_tag = f'<span class="response-tag fallback">{escape(str(status))}</span>'
    else:
        response_tag = ""

    st.markdown(
        '<div class="response-heading">SupportAI' + response_tag + '</div>',
        unsafe_allow_html=True
    )

    st.markdown(result["answer"])

    # Sources

    if result.get("status") == "success" and sources:

        with st.expander(f"Knowledge Sources · {len(sources)}"):

            for source in sources:

                source_number = source.get("source_number")
                document_id = source.get("document_id", "N/A")

                document_title = (
                    source.get("document_title")
                    or source.get("title")
                    or "Knowledge Document"
                )

                source_label = (
                    f"Source {source_number}"
                    if source_number is not None
                    else "Source"
                )

                st.markdown(
                    f'<div class="source-card">'
                    f'<div class="source-name">{escape(str(source_label))} — {escape(str(document_title))}</div>'
                    f'<div class="source-id">Document ID: {escape(str(document_id))}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    # Technical Details

    if developer_mode:

        with st.expander("AI Decision Insights · Technical Details"):

            details = [
                ("Intent", result.get("intent")),
                ("Category", result.get("category")),
                ("Routing", result.get("routing")),
                ("Status", result.get("status")),
                ("Knowledge Type", result.get("knowledge_type")),
                ("Retrieved Documents", result.get("retrieved_document_count", 0)),
                ("Limitation Applied", result.get("limitation_applied", False)),
                ("LLM Model", result.get("model") or "Not used"),
            ]

            if result.get("fallback_reason"):
                details.append(("Fallback Reason", result["fallback_reason"]))

            cards = []
            for label, value in details:
                value_class = ""
                if label == "Status":
                    value_class = "insight-success" if value == "success" else "insight-warning"
                display_value = "N/A" if value is None else str(value)
                cards.append(
                    f'<div class="insight-card">'
                    f'<div class="insight-label">{escape(label)}</div>'
                    f'<div class="insight-value {value_class}">{escape(display_value)}</div>'
                    f'</div>'
                )

            st.markdown(
                '<div class="insight-grid">' + "".join(cards) + '</div>',
                unsafe_allow_html=True
            )

            semantic_score = result.get("semantic_score")
            token_usage = result.get("token_usage") or {}

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Semantic Score",
                f"{semantic_score:.4f}"
                if semantic_score is not None
                else "N/A"
            )

            metric2.metric(
                "Total Tokens",
                token_usage.get("total_tokens", 0)
            )

            metric3.metric(
                "Response Time",
                f"{response_time:.2f}s"
            )


# --------------------------------------------------
# Display Chat History
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.write(message["content"])

        elif "error" in message:

            st.warning(message["error"])

        else:

            display_response(
                message["result"],
                message["response_time"]
            )


# --------------------------------------------------
# User Input
# --------------------------------------------------

typed_query = st.chat_input(
    "How can we help you?"
)

query = typed_query or starter_query


# --------------------------------------------------
# Pipeline Integration
# --------------------------------------------------

if query and query.strip():

    query = query.strip()

    welcome.empty()

    with st.chat_message("user"):

        st.write(query)

    # Create conversation if needed

    if st.session_state.conversation_id is None:

        st.session_state.conversation_id = create_conversation(
            title=query
        )

    # Save user message

    user_message = {
        "role": "user",
        "content": query
    }

    save_message(
        st.session_state.conversation_id,
        user_message
    )

    st.session_state.messages.append(user_message)

    with st.chat_message("assistant"):

        error_message = None

        try:

            with st.spinner(
                "Analyzing your question and preparing a response..."
            ):

                start_time = time.perf_counter()

                result = run_pipeline(query)

                response_time = (
                    time.perf_counter() - start_time
                )

            display_response(result, response_time)

            # Save assistant message

            assistant_message = {
                "role": "assistant",
                "result": result,
                "response_time": response_time
            }

            save_message(
                st.session_state.conversation_id,
                assistant_message
            )

            st.session_state.messages.append(
                assistant_message
            )

        except RateLimitError:

            error_message = (
                "The AI service is temporarily busy. "
                "Please try again in a moment."
            )

        except APIConnectionError:

            error_message = (
                "Unable to connect to the AI service. "
                "Please try again later."
            )

        except Exception as e:

            print(type(e).__name__)

            error_message = (
                "Something went wrong while processing "
                "your request. Please try again."
            )

        if error_message:

            st.warning(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "error": error_message
            })


    # Refresh chat history

    st.rerun()