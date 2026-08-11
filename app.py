import streamlit as st

from secure_rag.config import Config
from secure_rag.embeddings import Embedder
from secure_rag.llm import GroqClient
from secure_rag.pipeline import RAGPipeline
from secure_rag.vectorstore import VectorStore

st.set_page_config(page_title="Secure RAG", page_icon="🛡️")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes floatY {
    0%, 100% { transform: translateY(0px) rotate(0deg); }
    50% { transform: translateY(-10px) rotate(4deg); }
}
@keyframes glowPulse {
    0%, 100% { text-shadow: 0 0 12px rgba(34,211,238,0.6), 0 0 24px rgba(139,92,246,0.35); }
    50% { text-shadow: 0 0 22px rgba(34,211,238,0.95), 0 0 40px rgba(139,92,246,0.6); }
}
@keyframes badgeGlowRed {
    0%, 100% { box-shadow: 0 0 6px rgba(248,113,113,0.5); }
    50% { box-shadow: 0 0 16px rgba(248,113,113,0.9); }
}
@keyframes badgeGlowGreen {
    0%, 100% { box-shadow: 0 0 6px rgba(52,211,153,0.5); }
    50% { box-shadow: 0 0 14px rgba(52,211,153,0.8); }
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

.stApp {
    background: radial-gradient(circle at 20% 20%, #131c31 0%, #05070d 45%),
                radial-gradient(circle at 80% 0%, #1e1147 0%, transparent 55%),
                radial-gradient(circle at 90% 90%, #0c2b2e 0%, transparent 50%),
                linear-gradient(120deg, #05070d, #0a0f1f, #05070d);
    background-size: 200% 200%, 200% 200%, 200% 200%, 300% 300%;
    animation: gradientShift 22s ease infinite;
}

.srag-header { text-align: center; padding: 1.6rem 0 0.6rem 0; }
.srag-icon {
    font-size: 3.2rem;
    display: inline-block;
    animation: floatY 4s ease-in-out infinite;
    filter: drop-shadow(0 0 18px rgba(34,211,238,0.55));
}
.srag-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #22d3ee, #8b5cf6, #22d3ee);
    background-size: 200% auto;
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    animation: gradientShift 6s linear infinite, glowPulse 3s ease-in-out infinite;
    margin: 0.2rem 0 0.1rem 0;
}
.srag-subtitle {
    color: #94a3b8;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    letter-spacing: 0.03em;
}

[data-testid="stChatMessage"] {
    background: rgba(15, 23, 42, 0.55);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 16px;
    padding: 0.4rem 0.6rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04);
    animation: fadeSlideUp 0.35s ease-out;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
[data-testid="stChatMessage"]:hover {
    transform: translateY(-3px) scale(1.005);
    box-shadow: 0 14px 34px rgba(0,0,0,0.55), 0 0 18px rgba(34,211,238,0.15);
}

[data-testid="stExpander"] {
    background: rgba(10, 15, 31, 0.6);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 14px;
    overflow: hidden;
}

.srag-badge {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.04em;
}
.srag-badge-flagged {
    background: rgba(248, 113, 113, 0.12);
    color: #fca5a5;
    border: 1px solid rgba(248, 113, 113, 0.5);
    animation: badgeGlowRed 2s ease-in-out infinite;
}
.srag-badge-clean {
    background: rgba(52, 211, 153, 0.12);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.5);
    animation: badgeGlowGreen 2.5s ease-in-out infinite;
}

.srag-chunk-card {
    background: rgba(255,255,255,0.02);
    border-left: 3px solid rgba(34,211,238,0.5);
    border-radius: 8px;
    padding: 0.5rem 0.8rem;
    margin: 0.4rem 0;
    transition: transform 0.2s ease;
}
.srag-chunk-card:hover { transform: translateX(4px); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="srag-header">
        <div class="srag-icon">🛡️</div>
        <div class="srag-title">SECURE RAG</div>
        <div class="srag-subtitle">// retrieval-augmented Q&amp;A &middot; indirect-prompt-injection guardrails //</div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline() -> RAGPipeline:
    config = Config.load()
    embedder = Embedder(config.embedding_model)
    store = VectorStore(config.qdrant_path, config.collection_name)
    llm = GroqClient(config.groq_api_key, config.groq_model)
    return RAGPipeline(embedder, store, llm, config.top_k)


config = Config.load()
if not config.groq_api_key:
    st.error("GROQ_API_KEY is not set. Set it in your environment and restart the app.")
    st.stop()

pipeline = load_pipeline()

if "history" not in st.session_state:
    st.session_state.history = []

USER_AVATAR = "🧑"
BOT_AVATAR = "🛡️"

for turn in st.session_state.history:
    avatar = USER_AVATAR if turn["role"] == "user" else BOT_AVATAR
    with st.chat_message(turn["role"], avatar=avatar):
        st.markdown(turn["content"])

query = st.chat_input("Ask a question about the indexed documents...")
if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(query)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.spinner("Scanning documents & running guardrail checks..."):
            response = pipeline.answer(query)
        st.markdown(response.answer)

        with st.expander("🔍 Retrieved sources & guardrail report"):
            for chunk in response.retrieved:
                badge_class = "srag-badge-flagged" if chunk.flagged else "srag-badge-clean"
                badge_text = "⚠ FLAGGED" if chunk.flagged else "✓ CLEAN"
                st.markdown(
                    f"""
                    <div class="srag-chunk-card">
                        <strong>{chunk.source}</strong> &middot; chunk {chunk.chunk_id}
                        &middot; score {chunk.score:.3f}
                        &nbsp; <span class="srag-badge {badge_class}">{badge_text}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if chunk.flagged:
                    st.caption(f"Matched patterns: {', '.join(chunk.matches)}")
                st.text(chunk.text)

    st.session_state.history.append({"role": "assistant", "content": response.answer})
