import re

import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

load_dotenv()

# --- RAG Configuration (Validated in candidatev3.json) ---
CHATBOT_MODEL = "gemini-3.1-flash-lite"  # Change to "gemini-2.5-flash" if needed
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
FETCH_K = 10
TOP_K = 6

st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎬",
    layout="wide",
)


def extract_video_id(raw_input: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or raw ID."""
    text = raw_input.strip()
    patterns = [
        r"(?:v=|\/embed\/|\/shorts\/|youtu\.be\/)([a-zA-Z0-9_-]{11})",
        r"^([a-zA-Z0-9_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return text


@st.cache_resource(show_spinner="Loading embedding & cross-encoder models...")
def load_local_models():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    reranker = CrossEncoder(RERANKER_MODEL)
    return embeddings, reranker


@st.cache_resource(show_spinner=False)
def build_rag_chain(video_id: str):
    """Fetch transcript, index in FAISS, and build the Retrieve-Then-Rerank chain."""
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.fetch(video_id=video_id, languages=["en", "hi"])
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable):
        raise ValueError(
            "Transcript is not available in English or Hindi for this video (or the video ID is invalid)."
        )

    transcript = " ".join(doc.text for doc in transcript_list)
    if not transcript.strip():
        raise ValueError("Transcript is empty for this video.")

    embeddings, reranker = load_local_models()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    documents = splitter.create_documents([transcript])
    vectorstore = FAISS.from_documents(documents=documents, embedding=embeddings)

    base_retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": FETCH_K}
    )

    def retrieve_and_rerank(query: str):
        docs = base_retriever.invoke(query)
        if not docs:
            return []
        pairs = [(query, doc.page_content) for doc in docs]
        scores = reranker.predict(pairs)
        ranked_docs = [
            doc
            for doc, _ in sorted(
                zip(docs, scores), key=lambda x: float(x[1]), reverse=True
            )
        ]
        return ranked_docs[:TOP_K]

    reranking_retriever = RunnableLambda(retrieve_and_rerank)

    rewrite_model = ChatGoogleGenerativeAI(
        model=CHATBOT_MODEL, temperature=0, max_retries=2
    )
    answer_model = ChatGoogleGenerativeAI(
        model=CHATBOT_MODEL, temperature=0.2, max_retries=2
    )

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rephrase the latest user question into a standalone question using "
                "the chat history. Do not answer it.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        rewrite_model, reranking_retriever, contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the question using only this video transcript context:\n\n{context}",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    qa_chain = create_stuff_documents_chain(answer_model, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    return rag_chain, len(documents)


# --- Session State Initialization ---
if "video_id" not in st.session_state:
    st.session_state.video_id = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "messages" not in st.session_state:
    st.session_state.messages = []
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"


def _select_starter(question: str):
    st.session_state["pending_prompt"] = question


# --- Sidebar: Video Loader & Pipeline Info ---
with st.sidebar:
    st.title("🎬 YT RAG Chatbot")
    st.radio("Appearance", ["Light", "Dark"], horizontal=True, key="theme_mode")
    st.caption("Two-Stage Retrieve-Then-Rerank (DeepEval Validated)")

    url_input = st.text_input(
        "YouTube URL or Video ID",
        placeholder="https://youtube.com/watch?v=... or video ID",
    )

    col1, col2 = st.columns(2)
    load_clicked = col1.button("Load Video", type="primary", use_container_width=True)
    clear_clicked = col2.button("Clear Chat", use_container_width=True)

    if clear_clicked:
        st.session_state.messages = []
        st.session_state.pop("pending_prompt", None)
        st.rerun()

    if load_clicked:
        if not url_input.strip():
            st.warning("Please enter a YouTube URL or video ID.")
        else:
            vid = extract_video_id(url_input)
            st.session_state.pop("pending_prompt", None)
            with st.spinner("Fetching transcript & building FAISS index..."):
                try:
                    _, num_chunks = build_rag_chain(vid)
                    st.session_state.video_id = vid
                    st.session_state.chunk_count = num_chunks
                    st.session_state.messages = []
                    st.success(f"Loaded! Indexed {num_chunks} chunks.")
                except Exception as e:
                    st.error(str(e))

    if st.session_state.video_id:
        st.divider()
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")
        st.caption(
            f"Video ID: `{st.session_state.video_id}` | Chunks: `{st.session_state.chunk_count}`"
        )

    st.divider()
    with st.expander("Pipeline Settings (candidatev3)", expanded=False):
        st.markdown(
            f"""
            - **LLM:** `{CHATBOT_MODEL}`
            - **Chunking:** `{CHUNK_SIZE}` chars / `{CHUNK_OVERLAP}` overlap
            - **Retrieval:** FAISS `Fetch K={FETCH_K}` → Cross-Encoder → `Top K={TOP_K}`
            - **Reranker:** `ms-marco-MiniLM-L-6-v2`
            - **DeepEval Benchmark:** Faithfulness `0.96`, Relevancy `0.90`, Precision `0.61`, Recall `0.79`
            """
        )

if st.session_state.theme_mode == "Dark":
    st.markdown(
        """
        <style>
        .stApp {
            color-scheme: dark;
            background: #0D0F14;
            color: #F3F4F6;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {
            background: #0D0F14;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stHeader"] button svg,
        [data-testid="stToolbar"] button svg,
        [data-testid="stSidebar"] button svg {
            color: #9CA3AF;
            fill: #9CA3AF;
            stroke: #9CA3AF;
        }
        [data-testid="stHeader"] button:hover svg,
        [data-testid="stToolbar"] button:hover svg,
        [data-testid="stSidebar"] button:hover svg {
            color: #F3F4F6;
            fill: #F3F4F6;
            stroke: #F3F4F6;
        }
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {
            background-color: #0D0F14 !important;
        }
        [data-testid="stSidebar"] {
            background: #12151C;
            border-right: 1px solid #222736;
        }
        .stApp,
        .stApp p,
        .stApp li,
        .stApp label,
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4,
        [data-testid="stSidebar"] {
            color: #F3F4F6;
        }
        .stCaption,
        [data-testid="stCaption"],
        [data-testid="stSidebar"] small {
            color: #9CA3AF;
        }
        hr {
            border-color: #222736;
        }
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {
            background-color: #181C26 !important;
            border: 1px solid #333C54 !important;
            border-radius: 14px !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInputTextArea"] {
            background-color: #181C26 !important;
            color: #F8FAFC !important;
            -webkit-text-fill-color: #F8FAFC !important;
            caret-color: #818CF8 !important;
        }
        [data-testid="stChatInput"] textarea::placeholder,
        [data-testid="stTextInput"] input::placeholder {
            color: #9CA3AF !important;
            -webkit-text-fill-color: #9CA3AF !important;
            opacity: 1 !important;
        }
        [data-testid="stChatInput"] textarea:disabled {
            color: #9CA3AF !important;
            -webkit-text-fill-color: #9CA3AF !important;
            opacity: 0.7 !important;
        }
        [data-testid="stChatInput"]:focus-within,
        [data-testid="stChatInput"] > div:focus-within,
        [data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within,
        [data-testid="stChatInput"] [data-baseweb="base-input"]:focus-within,
        [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
        [data-testid="stTextInput"] div[data-baseweb="base-input"]:focus-within,
        [data-testid="stTextInput"] input:focus {
            border-color: #6366F1 !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
            outline: none;
        }
        [data-testid="stChatInputSubmitButton"],
        [data-testid="stChatInput"] button,
        [data-testid="stChatInput"] button svg {
            background-color: transparent !important;
            color: #F8FAFC !important;
            fill: #F8FAFC !important;
        }
        [data-testid="stChatInputSubmitButton"]:hover,
        [data-testid="stChatInput"] button:hover,
        [data-testid="stChatInput"] button:hover svg {
            color: #818CF8 !important;
            fill: #818CF8 !important;
        }
        [data-testid="stTextInput"] div[data-baseweb="input"],
        [data-testid="stTextInput"] div[data-baseweb="base-input"],
        [data-testid="stTextInput"] input {
            background-color: #181C26 !important;
            border: 1px solid #262C3D;
            border-radius: 10px;
            color: #F8FAFC !important;
            -webkit-text-fill-color: #F8FAFC !important;
            caret-color: #F3F4F6;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stTextInput"] input:-webkit-autofill,
        [data-testid="stTextInput"] input:-webkit-autofill:hover,
        [data-testid="stTextInput"] input:-webkit-autofill:focus,
        [data-testid="stTextInput"] input:-webkit-autofill:active {
            background-color: #181C26 !important;
            color: #F8FAFC !important;
            -webkit-text-fill-color: #F8FAFC !important;
            -webkit-box-shadow: 0 0 0 1000px #181C26 inset !important;
        }
        [data-testid="stRadio"] [role="radiogroup"] label {
            background: #181C26;
            border: 1px solid #262C3D;
            border-radius: 10px;
            color: #9CA3AF;
            transition: background-color 0.15s ease, color 0.15s ease,
                border-color 0.15s ease;
        }
        [data-testid="stRadio"] [role="radiogroup"] label:hover {
            border-color: #3B4259;
            color: #F3F4F6;
        }
        [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
            background: #6366F1;
            border-color: #6366F1;
            color: #FFFFFF;
        }
        [data-testid="stBaseButton-primary"],
        button[kind="primary"] {
            background: #6366F1;
            border: 0;
            border-radius: 10px;
            color: #FFFFFF;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stBaseButton-primary"]:hover,
        button[kind="primary"]:hover {
            background: #4F46E5;
        }
        [data-testid="stBaseButton-secondary"],
        button[kind="secondary"] {
            background: #181C26;
            border: 1px solid #262C3D;
            border-radius: 10px;
            color: #E5E7EB;
            transition: background-color 0.15s ease, border-color 0.15s ease,
                color 0.15s ease;
        }
        [data-testid="stBaseButton-secondary"]:hover,
        button[kind="secondary"]:hover {
            background: #1F2533;
            border-color: #6366F1;
            color: #F3F4F6;
        }
        [data-testid="stChatMessage"] {
            background: #13161F;
            border: 1px solid #202534;
            border-radius: 14px;
            margin-bottom: 0.75rem;
            padding: 1rem 1.25rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background: #1B2030;
            border-color: #2C344A;
        }
        [data-testid="stChatMessage"],
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] strong,
        [data-testid="stChatMessage"] code,
        [data-testid="stChatMessage"] pre {
            color: #F3F4F6;
        }
        [data-testid="stExpander"],
        details {
            border-radius: 10px;
        }
        [data-testid="stExpander"],
        details {
            background: #141821;
            border: 1px solid #242A3A;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary *,
        details summary,
        details summary * {
            color: #F8FAFC !important;
            opacity: 1 !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover,
        details summary,
        details summary:hover,
        details[open] > summary {
            background-color: #141821 !important;
        }
        [data-testid="stExpander"] summary *,
        details summary * {
            background-color: transparent !important;
        }
        [data-testid="stExpander"] summary svg,
        details summary svg {
            color: #9CA3AF;
            fill: #9CA3AF;
            stroke: #9CA3AF;
        }
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        [data-testid="stNotification"],
        div[role="alert"] {
            background: #1A2234 !important;
            border: 1px solid #334155 !important;
            border-radius: 10px !important;
            color: #F8FAFC !important;
        }
        [data-testid="stAlert"][kind="success"],
        [data-testid="stAlert"]:has([data-testid="stSuccessIcon"]) {
            background: #102A22 !important;
            border-color: #10B981 !important;
        }
        [data-testid="stAlert"]:has([data-testid="stInfoIcon"]) {
            background: #152038 !important;
            border-color: #6366F1 !important;
        }
        [data-testid="stAlert"][kind="warning"],
        [data-testid="stAlert"]:has([data-testid="stWarningIcon"]) {
            background: #2A2012 !important;
            border-color: #F59E0B !important;
        }
        [data-testid="stAlert"][kind="error"],
        [data-testid="stAlert"]:has([data-testid="stErrorIcon"]) {
            background: #2D161D !important;
            border-color: #F43F5E !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] div,
        [data-testid="stAlert"] strong,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
        [data-testid="stAlertContainer"] *,
        [data-testid="stNotification"] *,
        div[role="alert"] *,
        [data-testid="stAlert"] svg,
        [data-testid="stAlertContainer"] svg,
        [data-testid="stNotification"] svg,
        div[role="alert"] svg {
            color: #F8FAFC !important;
        }
        [data-testid="stAlert"] svg,
        [data-testid="stAlertContainer"] svg,
        [data-testid="stNotification"] svg,
        div[role="alert"] svg {
            fill: #F8FAFC !important;
        }
        a,
        [data-testid="stMarkdownContainer"] a {
            color: #818CF8;
        }
        code {
            background: #11141D;
            border: 1px solid #232838;
            color: #818CF8;
        }
        pre {
            background: #11141D;
            border: 1px solid #232838;
            color: #818CF8;
        }
        pre code {
            background: transparent;
            border: 0;
            color: #818CF8;
        }
        * {
            scrollbar-color: #3B4259 #0D0F14;
            scrollbar-width: thin;
        }
        *::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        *::-webkit-scrollbar-track {
            background: #0D0F14;
        }
        *::-webkit-scrollbar-thumb {
            background: #3B4259;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# Keep chat_input at the script's top level so Streamlit pins it to the viewport bottom.
typed_prompt = st.chat_input("Ask a question about this video...")

# --- Main Chat Area ---
st.header("Chat with any YouTube Video")

if not st.session_state.video_id:
    st.info("Paste a YouTube URL or Video ID in the sidebar and click **Load Video** to start.")
else:
    if (
        st.session_state.video_id
        and len(st.session_state.messages) == 0
        and not st.session_state.get("pending_prompt")
    ):
        starter_questions = [
            "Summarize the main points",
            "List the key takeaways",
            "Explain the core concept",
        ]
        starter_columns = st.columns(3)
        for column, question in zip(starter_columns, starter_questions):
            column.button(
                question,
                use_container_width=True,
                on_click=_select_starter,
                args=(question,),
            )

    prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander(f"Retrieved Context ({len(msg['sources'])} reranked chunks)"):
                    for i, chunk in enumerate(msg["sources"], 1):
                        st.markdown(f"**Chunk {i}:** {chunk}")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Convert prior turns into LangChain message objects for history-aware retrieval
        chat_history = [
            HumanMessage(content=m["content"])
            if m["role"] == "user"
            else AIMessage(content=m["content"])
            for m in st.session_state.messages[:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Searching transcript & generating answer..."):
                try:
                    rag_chain, _ = build_rag_chain(st.session_state.video_id)
                    res = rag_chain.invoke(
                        {"input": prompt, "chat_history": chat_history}
                    )
                    answer = res["answer"]
                    sources = [doc.page_content for doc in res.get("context", [])]

                    st.markdown(answer)
                    if sources:
                        with st.expander(f"Retrieved Context ({len(sources)} reranked chunks)"):
                            for i, chunk in enumerate(sources, 1):
                                st.markdown(f"**Chunk {i}:** {chunk}")

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as e:
                    st.error(f"Error generating response: {e}")