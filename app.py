import os
import tempfile

import streamlit as st
import whisper

from audio_recorder_streamlit import audio_recorder
from dotenv import load_dotenv
from ddgs import DDGS
from langchain_groq import ChatGroq

from sql_agent import build_sqlite_agent
from rag_engine import RAGEngine


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

DATABASE_PATH = "sales.db"
DEFAULT_PDF = "documents_FireSafety.pdf"

GROQ_MODEL = "openai/gpt-oss-20b"


# ============================================================
# HELPERS
# ============================================================

def render_html(html: str):
    """
    Render HTML directly using Streamlit's native HTML renderer.
    """
    st.html(html.strip())
# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def get_llm():
    """Load the Groq language model once."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. "
            "Add it to your .env file."
        )

    return ChatGroq(
        temperature=0.3,
        model_name=GROQ_MODEL,
        groq_api_key=api_key,
    )


@st.cache_resource
def load_whisper_model():
    """Load Whisper once for voice transcription."""

    return whisper.load_model("base")


# ============================================================
# DOCUMENT INTELLIGENCE AGENT
# ============================================================

def document_agent(query: str, context: str) -> str:
    """
    Generate a grounded answer using only the passages
    retrieved by the RAG pipeline.
    """

    if not context.strip():
        return (
            "The document does not contain enough "
            "information to answer this question."
        )

    try:

        llm = get_llm()

        prompt = f"""
You are QueryPilot's Document Intelligence Agent.

Your task is to answer the user's question using ONLY
the retrieved passages from the uploaded document.

STRICT GROUNDING RULES:

1. Use only information contained in the supplied passages.
2. Never invent or assume facts.
3. Do not use outside knowledge.
4. If the passages do not contain enough information,
   respond exactly:

"The document does not contain enough information
to answer this question."

5. Cite supporting pages using [Page X].
6. If multiple pages support the answer, cite each
   relevant page.
7. Keep the answer concise, clear, and factual.
8. Do not mention RAG, embeddings, vector databases,
   reranking, retrieval, or internal implementation
   details unless the user explicitly asks about them.
9. Do not say that information is present merely because
   it seems generally plausible. It must be supported by
   the supplied passages.

RETRIEVED DOCUMENT PASSAGES:

{context}

USER QUESTION:

{query}

ANSWER:
"""

        response = llm.invoke(prompt)

        return response.content.strip()

    except Exception as exc:

        return f"Document Intelligence error: {exc}"


# ============================================================
# SQL ANALYTICS AGENT
# ============================================================

def sales_data_agent(query: str) -> str:
    """
    Answer questions about the SQLite analytics database.
    """

    try:

        agent, _ = build_sqlite_agent(
            DATABASE_PATH,
            return_intermediate_steps=False,
        )

        result = agent.invoke(
            {
                "input": query,
            }
        )

        return result.get(
            "output",
            "No result returned.",
        )

    except Exception as exc:

        return f"SQL Analytics error: {exc}"


# ============================================================
# WEB RESEARCH AGENT
# ============================================================

def web_search_agent(query):
    """
    Search the web, then use Groq to turn raw search results
    into a clean, concise answer.
    """
    try:
        # 1. Search the web
        results = DDGS().text(
            query,
            max_results=5,
        )

        if not results:
            return "I couldn't find any relevant information on the web."

        # 2. Prepare search results for the LLM
        search_context = []

        for i, result in enumerate(results, 1):
            title = result.get("title", "").strip()
            body = result.get("body", "").strip()
            href = result.get("href", "").strip()

            search_context.append(
                f"[Source {i}]\n"
                f"Title: {title}\n"
                f"Content: {body}\n"
                f"URL: {href}"
            )

        context = "\n\n".join(search_context)

        # 3. Ask Groq to synthesize the results
        llm = get_llm()

        prompt = f"""
You are QueryPilot's Web Research Agent.

Answer the user's question using ONLY the web search results provided below.

USER QUESTION:
{query}

WEB SEARCH RESULTS:
{context}

INSTRUCTIONS:
- Give a direct answer to the user's question.
- Do not dump raw search results.
- Do not repeat irrelevant text.
- Do not mention that you are an AI.
- If the answer is simple, keep it to 1-3 sentences.
- If the question needs explanation, use short paragraphs or bullet points.
- Do not invent information that is not supported by the search results.
- Add source references like [Source 1] when useful.
- If the search results do not contain enough information, clearly say so.

Return ONLY the final answer.
"""

        response = llm.invoke(prompt)

        answer = response.content.strip()

        # 4. Add compact source list
        sources = []
        for i, result in enumerate(results, 1):
            title = result.get("title", "").strip()
            href = result.get("href", "").strip()

            if title and href:
                sources.append(f"[Source {i}] {title}")

        if sources:
            answer += "\n\n**Sources**\n" + "\n".join(sources)

        return answer

    except Exception as exc:
        return f"Web Research error: {exc}"

# ============================================================
# INTELLIGENT ROUTER
# ============================================================

def router_agent(
    query: str,
    document_available: bool = True,
) -> str:
    """
    Route the user's query to:

    - document
    - sql
    - web

    The routing logic prioritizes explicit document
    and structured-data signals.
    """

    q = query.lower().strip()

    # --------------------------------------------------------
    # DOCUMENT SIGNALS
    # --------------------------------------------------------

    document_keywords = [
        "document",
        "pdf",
        "manual",
        "policy",
        "report",
        "according to",
        "according",
        "section",
        "page",
        "file",
        "chapter",
        "paragraph",
        "uploaded",
        "this document",
        "this pdf",
        "fire safety",
        "fire",
        "fires",
        "safety",
        "fire hazard",
        "fire hazards",
        "fire protection",
        "fire prevention",
        "evacuation",
        "emergency",
        "extinguisher",
        "flammable",
    ]

    # --------------------------------------------------------
    # SQL SIGNALS
    # --------------------------------------------------------

    strong_sql_keywords = [
        "sales",
        "revenue",
        "customer",
        "customers",
        "product",
        "products",
        "region",
        "regions",
        "order",
        "orders",
        "database",
        "sql",
        "table",
        "row",
        "rows",
        "record",
        "records",
        "profit",
        "transaction",
        "transactions",
    ]

    sql_metric_keywords = [
        "total",
        "sum",
        "average",
        "avg",
        "count",
        "maximum",
        "minimum",
        "max",
        "min",
        "highest",
        "lowest",
        "percentage",
        "percent",
    ]

    # --------------------------------------------------------
    # DOCUMENT HAS PRIORITY WHEN EXPLICITLY REFERENCED
    # --------------------------------------------------------

    if document_available and any(
        keyword in q
        for keyword in document_keywords
    ):
        return "document"

    # --------------------------------------------------------
    # SQL
    # --------------------------------------------------------

    has_sql_subject = any(
        keyword in q
        for keyword in strong_sql_keywords
    )

    has_sql_metric = any(
        keyword in q
        for keyword in sql_metric_keywords
    )

    if has_sql_subject or (
        has_sql_metric
        and any(
            word in q
            for word in [
                "amount",
                "quantity",
                "price",
                "sales",
                "revenue",
                "orders",
            ]
        )
    ):
        return "sql"

    # --------------------------------------------------------
    # DEFAULT
    # --------------------------------------------------------

    return "web"


# ============================================================
# VOICE TRANSCRIPTION
# ============================================================

def transcribe_audio(audio_bytes: bytes) -> str:
    """
    Convert recorded audio into English text using Whisper.
    """

    tmp_path = None

    try:

        model = load_whisper_model()

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
        ) as tmp:

            tmp.write(audio_bytes)
            tmp_path = tmp.name

        result = model.transcribe(
            tmp_path,
            language="en",
        )

        return result.get(
            "text",
            "",
        ).strip()

    except Exception:

        return ""

    finally:

        if tmp_path and os.path.exists(tmp_path):

            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ============================================================
# PAGE CONFIGURATION
# ============================================================

def configure_page():

    st.set_page_config(
        page_title="QueryPilot",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ============================================================
# DESIGN SYSTEM
# ============================================================

def inject_styles():

    render_html(
        """
        <style>

        /* ==================================================
           GLOBAL
           ================================================== */

        .stApp {
            background:
                radial-gradient(
                    circle at 85% 10%,
                    rgba(99, 102, 241, 0.08),
                    transparent 28%
                ),
                #0b0d12;

            color: #f4f4f5;
        }

        .main .block-container {
            max-width: 1180px;
            padding-top: 2.5rem;
            padding-bottom: 5rem;
        }


        /* ==================================================
           SIDEBAR
           ================================================== */

        section[data-testid="stSidebar"] {
            background: #111319;
            border-right: 1px solid rgba(255,255,255,0.07);
        }

        section[data-testid="stSidebar"] .block-container {
            padding: 2rem 1.25rem;
        }

        .sidebar-brand {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            margin-bottom: 0.25rem;
        }

        .sidebar-subtitle {
            color: #8f96a3;
            font-size: 0.82rem;
            line-height: 1.5;
            margin-bottom: 1.8rem;
        }

        .section-label {
            color: #8f96a3;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.68rem;
            font-weight: 700;
            margin-top: 1.5rem;
            margin-bottom: 0.65rem;
        }

        .source-card {
            background: #181b23;
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 12px;
            padding: 0.85rem;
            margin-bottom: 0.6rem;
        }

        .source-title {
            font-size: 0.86rem;
            font-weight: 600;
        }

        .source-status {
            color: #67e8a5;
            font-size: 0.72rem;
            margin-top: 0.25rem;
        }

        .agent-card {
            background: #151820;
            border: 1px solid rgba(255,255,255,0.06);
            border-radius: 10px;
            padding: 0.75rem;
            margin-bottom: 0.5rem;
        }

        .agent-name {
            font-size: 0.82rem;
            font-weight: 600;
        }

        .agent-description {
            color: #858c99;
            font-size: 0.7rem;
            margin-top: 0.2rem;
        }


        /* ==================================================
           HEADER
           ================================================== */

        .brand-row {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.25rem;
        }

        .brand-mark {
            width: 38px;
            height: 38px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #f4f4f5;
            color: #0b0d12;
            border-radius: 11px;
            font-size: 1.15rem;
            font-weight: 900;
        }

        .brand-name {
            font-size: 2.1rem;
            font-weight: 750;
            letter-spacing: -0.05em;
        }

        .tagline {
            color: #858c99;
            font-size: 0.92rem;
            margin-left: 3.1rem;
            margin-bottom: 2rem;
        }


        /* ==================================================
           WELCOME
           ================================================== */

        .welcome-card {
            background: linear-gradient(
                135deg,
                rgba(255,255,255,0.045),
                rgba(255,255,255,0.015)
            );

            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 18px;
            padding: 2.2rem;
            margin: 1rem 0 1.5rem 0;
        }

        .welcome-title {
            font-size: 1.5rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            margin-bottom: 0.45rem;
        }

        .welcome-text {
            color: #9299a6;
            font-size: 0.9rem;
            line-height: 1.6;
            max-width: 700px;
        }


        /* ==================================================
           AGENT BADGE
           ================================================== */

        .agent-badge {
            display: inline-block;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.08);
            color: #aeb4bf;
            font-size: 0.68rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }


        /* ==================================================
           CHAT
           ================================================== */

        [data-testid="stChatMessage"] {
            background: transparent;
            border: none;
        }


        /* ==================================================
           CHAT INPUT
           ================================================== */

        [data-testid="stChatInput"] {
            border-radius: 16px;
        }

        [data-testid="stChatInput"] textarea {
            background: #151820;
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 15px;
        }


        /* ==================================================
           BUTTONS
           ================================================== */

        .stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.08);
            background: #151820;
            color: #d9dce2;
            transition: 0.2s ease;
        }

        .stButton > button:hover {
            border-color: rgba(255,255,255,0.18);
            background: #1c2029;
        }


        /* ==================================================
           FILE UPLOADER
           ================================================== */

        [data-testid="stFileUploader"] {
            background: #151820;
            border-radius: 12px;
            padding: 0.4rem;
        }


        /* ==================================================
           FOOTER
           ================================================== */

        .footer {
            text-align: center;
            color: #555b66;
            font-size: 0.68rem;
            margin-top: 3rem;
        }

        </style>
        """
    )


# ============================================================
# SESSION STATE
# ============================================================

def initialize_session():

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "last_agent" not in st.session_state:
        st.session_state.last_agent = None


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():

    with st.sidebar:

        # ----------------------------------------------------
        # BRAND
        # ----------------------------------------------------

        render_html(
            """
            <div class="sidebar-brand">
                ◆ QueryPilot
            </div>

            <div class="sidebar-subtitle">
                Multimodal AI Data & Document Intelligence
            </div>
            """
        )

        # ----------------------------------------------------
        # CONNECTED SOURCES
        # ----------------------------------------------------

        render_html(
            """
            <div class="section-label">
                Connected Sources
            </div>
            """
        )

        render_html(
            """
            <div class="source-card">

                <div class="source-title">
                    ▣ SQLite Analytics
                </div>

                <div class="source-status">
                    ● Connected
                </div>

            </div>
            """
        )

        # ----------------------------------------------------
        # DOCUMENT UPLOAD
        # ----------------------------------------------------

        render_html(
            """
            <div class="section-label">
                Document Intelligence
            </div>
            """
        )

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            label_visibility="collapsed",
        )

        if uploaded_file:

            pdf_path = "uploaded_document.pdf"

            # Detect whether the user uploaded a new document.
            current_document = uploaded_file.name

            if (
                st.session_state.get("active_document")
                != current_document
            ):
                st.session_state.active_document = current_document

                # A new document means a new conversation context.
                st.session_state.messages = []
                st.session_state.last_agent = None

            with open(
                 pdf_path,
                "wb",
            ) as file:

                file.write(
                    uploaded_file.getbuffer()
                )

            st.success(
                f"✓ {uploaded_file.name} loaded",
                icon="📄",
            )

        else:

             pdf_path = DEFAULT_PDF

             if "active_document" not in st.session_state:
                st.session_state.active_document = DEFAULT_PDF

        # ----------------------------------------------------
        # AI AGENTS
        # ----------------------------------------------------

        render_html(
            """
            <div class="section-label">
                AI Agents
            </div>
            """
        )

        render_html(
            """
            <div class="agent-card">

                <div class="agent-name">
                    ▣ SQL Analytics
                </div>

                <div class="agent-description">
                    Queries structured business data
                </div>

            </div>

            <div class="agent-card">

                <div class="agent-name">
                    ▤ Document Intelligence
                </div>

                <div class="agent-description">
                    Retrieves and understands documents
                </div>

            </div>

            <div class="agent-card">

                <div class="agent-name">
                    ⌕ Web Research
                </div>

                <div class="agent-description">
                    Searches the live web
                </div>

            </div>

            <div class="agent-card">

                <div class="agent-name">
                    ◉ Voice Transcription
                </div>

                <div class="agent-description">
                    Converts speech into queries
                </div>

            </div>
            """
        )

        # ----------------------------------------------------
        # SESSION
        # ----------------------------------------------------

        if st.session_state.messages:

            render_html(
                """
                <div class="section-label">
                    Session
                </div>
                """
            )

            if st.button(
                "Clear conversation",
                use_container_width=True,
            ):

                st.session_state.messages = []
                st.session_state.last_agent = None

                st.rerun()

    return pdf_path


# ============================================================
# MAIN HEADER
# ============================================================

def render_header():

    render_html(
        """
        <div class="brand-row">

            <div class="brand-mark">
                ◆
            </div>

            <div class="brand-name">
                QueryPilot
            </div>

        </div>

        <div class="tagline">
            Multimodal AI Data & Document Intelligence
        </div>
        """
    )


# ============================================================
# WELCOME SCREEN
# ============================================================

def render_welcome():

    if st.session_state.messages:
        return

    render_html(
        """
        <div class="welcome-card">

            <div class="welcome-title">
                Ask your data. Documents. Or the web.
            </div>

            <div class="welcome-text">
                QueryPilot automatically routes your
                question to the right AI agent — whether
                you need database analytics, document
                understanding, web research, or voice input.
            </div>

        </div>
        """
    )

    st.markdown("##### Try QueryPilot")

    example_cols = st.columns(3)

    examples = [
        (
            "▣ Data",
            "What is the total sales amount?",
        ),
        (
            "▤ Document",
            "What is this document about?",
        ),
        (
            "⌕ Research",
            "What are the latest AI trends?",
        ),
    ]

    for col, (label, question) in zip(
        example_cols,
        examples,
    ):

        with col:

            if st.button(
                f"{label}\n\n{question}",
                use_container_width=True,
            ):

                st.session_state.pending_query = question

                st.rerun()


# ============================================================
# CHAT HISTORY
# ============================================================

def render_chat_history():

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            # ------------------------------------------------
            # AGENT BADGE
            # ------------------------------------------------

            if (
                message["role"] == "assistant"
                and message.get("agent")
            ):

                render_html(
                    f"""
                    <div class="agent-badge">
                        ◆ {message["agent"]}
                    </div>
                    """
                )

            # ------------------------------------------------
            # MESSAGE
            # ------------------------------------------------

            st.markdown(
                message["content"]
            )

            # ------------------------------------------------
            # DOCUMENT SOURCES
            # ------------------------------------------------

            if (
                message["role"] == "assistant"
                and message.get("pages")
            ):

                pages = message["pages"]

                st.caption(
                    "Sources · Pages "
                    + ", ".join(
                        map(str, pages)
                    )
                )


# ============================================================
# INPUT
# ============================================================

def get_user_input():

    pending_query = st.session_state.pop(
        "pending_query",
        None,
    )

    user_text = st.chat_input(
        "Ask QueryPilot anything..."
    )

    audio_bytes = audio_recorder(
        text="",
        icon_name="microphone",
        icon_size="2x",
        neutral_color="#8b92a0",
        recording_color="#ef4444",
    )

    user_input = (
        pending_query
        or user_text
    )

    # --------------------------------------------------------
    # VOICE
    # --------------------------------------------------------

    if audio_bytes:

        transcription = transcribe_audio(
            audio_bytes
        )

        if transcription:

            user_input = transcription

    return user_input


# ============================================================
# PROCESS QUERY
# ============================================================

def process_query(
    user_input: str,
    pdf_path: str,
):

    # --------------------------------------------------------
    # SAVE USER MESSAGE
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):

        st.markdown(
            user_input
        )

    # --------------------------------------------------------
    # ROUTING
    # --------------------------------------------------------

    document_available = os.path.exists(
        pdf_path
    )

    agent_type = router_agent(
        user_input,
        document_available=document_available,
    )

    pages = []
    results = []

    # ========================================================
    # DOCUMENT INTELLIGENCE
    # ========================================================

    if agent_type == "document":

        agent_name = "Document Intelligence"

        try:

            if not document_available:

                response = (
                    "No PDF document is currently available."
                )

            else:

                # --------------------------------------------
                # INITIALIZE RAG
                # --------------------------------------------

                rag_engine = RAGEngine(
                    pdf_path
                )

                # --------------------------------------------
                # DENSE RETRIEVAL + RERANKING
                # --------------------------------------------

                results = rag_engine.retrieve(
                    user_input,
                    retrieval_k=12,
                    final_k=4,
                )

                # --------------------------------------------
                # NO RELEVANT RESULTS
                # --------------------------------------------

                if not results:

                    response = (
                        "The document does not contain enough "
                        "information to answer this question."
                    )

                else:

                    # ----------------------------------------
                    # BUILD GROUNDED CONTEXT
                    # ----------------------------------------

                    context = (
                        rag_engine.build_context(
                            results
                        )
                    )

                    # ----------------------------------------
                    # GENERATE ANSWER
                    # ----------------------------------------

                    response = document_agent(
                        user_input,
                        context,
                    )

                    # ----------------------------------------
                    # PAGE SOURCES
                    # ----------------------------------------

                    pages = (
                        rag_engine.get_sources(
                            results
                        )
                    )

        except Exception as exc:

            response = (
                "Document Intelligence error: "
                f"{exc}"
            )

    # ========================================================
    # SQL ANALYTICS
    # ========================================================

    elif agent_type == "sql":

        agent_name = "SQL Analytics"

        response = sales_data_agent(
            user_input
        )

    # ========================================================
    # WEB RESEARCH
    # ========================================================

    else:

        agent_name = "Web Research"

        response = web_search_agent(
            user_input
        )

    # ========================================================
    # SAVE ASSISTANT MESSAGE
    # ========================================================

    st.session_state.last_agent = (
        agent_name
    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "agent": agent_name,
            "pages": pages,
        }
    )

    # ========================================================
    # DISPLAY ASSISTANT RESPONSE
    # ========================================================

    with st.chat_message("assistant"):

        render_html(
            f"""
            <div class="agent-badge">
                ◆ {agent_name}
            </div>
            """
        )

        st.markdown(
            response
        )

        if (
            agent_type == "document"
            and pages
        ):

            st.caption(
                f"Retrieved {len(results)} "
                f"relevant passages · Pages "
                + ", ".join(
                    map(str, pages)
                )
            )

    st.rerun()


# ============================================================
# FOOTER
# ============================================================

def render_footer():

    render_html(
        """
        <div class="footer">
            QueryPilot · Multimodal AI Data & Document Intelligence
        </div>
        """
    )


# ============================================================
# APPLICATION
# ============================================================

def main():

    configure_page()

    inject_styles()

    initialize_session()

    # --------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------

    pdf_path = render_sidebar()

    # --------------------------------------------------------
    # MAIN AREA
    # --------------------------------------------------------

    render_header()

    render_welcome()

    render_chat_history()

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    user_input = get_user_input()

    # --------------------------------------------------------
    # QUERY PROCESSING
    # --------------------------------------------------------

    if user_input:

        process_query(
            user_input,
            pdf_path,
        )

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    render_footer()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()