"""
Medical RAG Chatbot — Standalone Deployment App
================================================
Deploy on: Hugging Face Spaces | Render | Railway | any Python server

File Structure Expected:
  app.py                  ← this file
  faiss_index/            ← FAISS index folder (generated in Colab notebook)
    index.faiss
    index.pkl
  medquad_2000.csv        ← cleaned dataset (generated in Colab notebook)
  requirements.txt        ← dependencies

Setup:
  1. Run the Colab notebook to generate faiss_index/ and medquad_2000.csv
  2. Download them from Colab: Files panel → right-click → Download
  3. Place them alongside this app.py
  4. Set env variable: GEMINI_API_KEY=your_key
  5. Run: python app.py
"""

import os
import html
import time
from statistics import mean
import gradio as gr
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding

try:
    from langchain.chains import RetrievalQA
except ImportError:
    from langchain_classic.chains import RetrievalQA

try:
    from langchain.prompts import PromptTemplate
except ImportError:
    from langchain_core.prompts import PromptTemplate

try:
    from langchain.schema import Document
except ImportError:
    from langchain_core.documents import Document

# Load environment variables from .env file if present
from pathlib import Path
try:
    env_file = Path('.env')
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file)
            print("✅ Loaded environment variables from .env")
        except ImportError:
            print("⚠️  python-dotenv not installed. Install with: pip install python-dotenv")
except Exception as e:
    print(f"⚠️  Could not load .env file: {e}")

# ════════════════════════════════════════════════════════
#  CONFIGURATION
# ════════════════════════════════════════════════════════
GEMINI_API_KEY  = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
FAISS_INDEX_DIR = os.environ.get("FAISS_INDEX_DIR", "./faiss_index")
DATASET_PATH    = os.environ.get("DATASET_PATH",    "./medquad_2000.csv")
EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K           = 4

# ════════════════════════════════════════════════════════
#  RESPONSE CACHING (Reduces quota usage)
# ════════════════════════════════════════════════════════
response_cache = {}  # Store {query_hash: (answer, sources)}

def get_cache_key(user_message):
    """Normalize query for caching (case-insensitive, whitespace-trimmed)"""
    return user_message.strip().lower()

# ════════════════════════════════════════════════════════
#  LOAD EMBEDDINGS + VECTOR STORE
# ════════════════════════════════════════════════════════
class FastEmbedEmbeddings(Embeddings):
    """all-MiniLM-L6-v2 on ONNX Runtime. Produces the same vectors as the
    sentence-transformers model the index was built with, without torch,
    so the app fits in a 512 MB instance."""

    def __init__(self, model_name):
        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts):
        return [vec.tolist() for vec in self.model.embed(list(texts))]

    def embed_query(self, text):
        return next(iter(self.model.embed([text]))).tolist()


print("⏳ Loading embedding model...")
embeddings = FastEmbedEmbeddings(EMBED_MODEL)
print("✅ Embeddings loaded")


def build_or_load_vectorstore():
    """Load existing FAISS index, or build from CSV if index not found."""
    if os.path.exists(FAISS_INDEX_DIR):
        print(f"📂 Loading FAISS index from: {FAISS_INDEX_DIR}")
        vs = FAISS.load_local(
            FAISS_INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"✅ FAISS loaded — {vs.index.ntotal} vectors")
        return vs

    # Fallback: build from CSV
    print(f"⚠️  FAISS index not found. Building from: {DATASET_PATH}")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Neither {FAISS_INDEX_DIR}/ nor {DATASET_PATH} found. "
            "Please run the Colab notebook first to generate these files."
        )

    df = pd.read_csv(DATASET_PATH)
    docs = [
        Document(
            page_content=f"Question: {row['question']}\nAnswer: {row['answer']}",
            metadata={"index": i, "question": row["question"]}
        )
        for i, row in df.iterrows()
    ]
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(FAISS_INDEX_DIR)
    print(f"✅ FAISS index built & saved — {vs.index.ntotal} vectors")
    return vs


vectorstore = build_or_load_vectorstore()

# ════════════════════════════════════════════════════════
#  MEDICAL PROMPT TEMPLATE
# ════════════════════════════════════════════════════════
MEDICAL_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a highly knowledgeable and empathetic medical assistant. \
Use ONLY the provided context from the MedQuAD medical database to answer the question. \
If the context does not contain enough information, say so clearly and recommend consulting a healthcare professional.

Guidelines:
- Be precise, factual, and medically accurate
- Use simple language when possible
- Always remind users to consult a doctor for personal medical advice
- Structure your answer clearly if it is lengthy

Context from MedQuAD:
{context}

Patient Question: {question}

Medical Answer:"""
)

# ════════════════════════════════════════════════════════
#  LLM INITIALIZATION WITH FALLBACK
# ════════════════════════════════════════════════════════

# Model fallback chain
AVAILABLE_MODELS = [
    'gemini-2.5-flash',
    'gemini-2.0-flash',
    'gemini-1.5-flash',
    'gemini-1.5-pro',
]

# Global state for current LLM
current_llm = None
current_model = None
model_index = 0

def init_llm(model_name):
    """Initialize LLM with the given model name."""
    global current_llm, current_model
    try:
        current_llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=GEMINI_API_KEY,
            temperature=0.2,
            max_output_tokens=1024
        )
        current_model = model_name
        print(f"✅ LLM initialized: {model_name}")
        return True
    except Exception as e:
        print(f"⚠️ Failed to initialize {model_name}: {e}")
        return False

def switch_to_next_model():
    """Switch to the next available model when rate limited."""
    global model_index, current_llm, current_model, qa_chain
    
    model_index += 1
    if model_index >= len(AVAILABLE_MODELS):
        print("⚠️ All models exhausted!")
        return False
    
    model_name = AVAILABLE_MODELS[model_index]
    print(f"\n🔄 Switching model from {current_model} → {model_name}")
    
    if init_llm(model_name):
        # Rebuild the chain with new LLM
        qa_chain = RetrievalQA.from_chain_type(
            llm=current_llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": MEDICAL_PROMPT},
            return_source_documents=True,
        )
        print(f"✅ Switched to {model_name}")
        return True
    return False

def manual_switch_model(selected_model):
    """Manually switch to a user-selected model."""
    global model_index, current_llm, current_model, qa_chain
    
    if selected_model == current_model:
        return f"Already using {current_model}"
    
    # Find the index of selected model
    try:
        model_index = AVAILABLE_MODELS.index(selected_model)
    except ValueError:
        return f"Model {selected_model} not found"
    
    print(f"\n👤 User switching model: {current_model} → {selected_model}")
    
    if init_llm(selected_model):
        # Rebuild the chain with new LLM
        qa_chain = RetrievalQA.from_chain_type(
            llm=current_llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": MEDICAL_PROMPT},
            return_source_documents=True,
        )
        print(f"✅ Manually switched to {selected_model}")
        return f"Successfully switched to {selected_model}"
    return f"Failed to switch to {selected_model}"


# Initialize with first model
print("⏳ Initializing Gemini LLM...")
for model in AVAILABLE_MODELS:
    if init_llm(model):
        break
else:
    raise RuntimeError(f"Failed to initialize any Gemini model")

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": TOP_K}
)

qa_chain = RetrievalQA.from_chain_type(
    llm=current_llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": MEDICAL_PROMPT},
    return_source_documents=True,
)

print("✅ RAG chain ready")


def benchmark_retrieval_latency(sample_size=50):
    """Measure average FAISS retrieval latency over a sample of MedQuAD questions."""
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    question_column = "question" if "question" in df.columns else "Question"
    queries = df[question_column].dropna().astype(str)
    if queries.empty:
        raise ValueError("No questions available for retrieval benchmarking")

    sample_count = min(sample_size, len(queries))
    sampled_queries = queries.sample(n=sample_count, random_state=42).tolist()

    # Warm up once so the timed loop focuses on retrieval rather than lazy loading.
    vectorstore.similarity_search(sampled_queries[0], k=TOP_K)

    elapsed_times = []
    for query in sampled_queries:
        start_time = time.perf_counter()
        vectorstore.similarity_search(query, k=TOP_K)
        elapsed_times.append(time.perf_counter() - start_time)

    return {
        "sample_size": sample_count,
        "average_seconds": mean(elapsed_times),
        "median_seconds": sorted(elapsed_times)[len(elapsed_times) // 2],
        "min_seconds": min(elapsed_times),
        "max_seconds": max(elapsed_times),
    }


if os.environ.get("BENCHMARK_RETRIEVAL") == "1":
    metrics = benchmark_retrieval_latency()
    print(
        f"⏱️ Average retrieval time over {metrics['sample_size']} queries: "
        f"{metrics['average_seconds']:.4f}s ({metrics['average_seconds'] * 1000:.1f} ms)"
    )
    print(
        f"Median: {metrics['median_seconds']:.4f}s, "
        f"Min: {metrics['min_seconds']:.4f}s, Max: {metrics['max_seconds']:.4f}s"
    )


# ════════════════════════════════════════════════════════
#  CHAT FUNCTION (Gradio 6.0 messages format)
# ════════════════════════════════════════════════════════
def format_sources(sources, limit=2):
    """Render retrieved passages as numbered references under the answer."""
    seen, items = set(), []
    for doc in sources:
        q = " ".join(str(doc.metadata.get("question", "")).split()).replace(" ?", "?")
        if not q or q in seen:
            continue
        seen.add(q)
        q = q[:1].upper() + q[1:]
        if len(q) > 96:
            q = q[:95].rstrip() + "…"
        items.append(
            f"<li><span class='ref-n'>{len(items) + 1}</span><span>{html.escape(q)}</span></li>"
        )
        if len(items) == limit:
            break
    if not items:
        return ""
    return (
        "\n\n<div class='refs'><div class='refs-label'>Sources from MedQuAD</div>"
        f"<ol>{''.join(items)}</ol></div>"
    )


def medical_chat(user_message: str, history: list):
    global qa_chain
    
    if not user_message.strip():
        return history

    if not GEMINI_API_KEY or GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        error_msg = "**GEMINI_API_KEY is not set.** Add it as an environment variable or in `.env`, then restart the app."
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": error_msg})
        return history

    answer = None
    exc = None
    
    # Check response cache first
    cache_key = get_cache_key(user_message)
    if cache_key in response_cache:
        print(f"✅ Cache hit: {cache_key[:40]}...")
        answer, sources = response_cache[cache_key]
    else:
        try:
            result  = qa_chain.invoke({"query": user_message})
            answer  = result["result"]
            sources = result.get("source_documents", [])
            # Cache the successful response
            response_cache[cache_key] = (answer, sources)
        except Exception as outer_exc:
            answer = None
            exc = outer_exc
    
    # Format answer with sources if available
    if answer is not None:
        sources = response_cache[cache_key][1] if cache_key in response_cache else []
        answer += format_sources(sources)

    # Handle errors if API call failed
    if answer is None and exc is not None:
        error_str = str(exc)
        # Check for quota exceeded error
        if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "quota" in error_str.lower():
            print(f"\n🔴 Rate limit hit for {current_model}!")
            
            # Try to switch to next model
            if switch_to_next_model():
                # Retry with the new model
                try:
                    result = qa_chain.invoke({"query": user_message})
                    answer = result["result"]
                    sources = result.get("source_documents", [])
                    
                    answer += format_sources(sources)
                    answer = f"Switched to **{current_model}** because the previous model reached its quota.\n\n{answer}"
                except Exception as retry_exc:
                    answer = f"**{current_model} returned an error.** {retry_exc}"
            else:
                # Show available models to try
                remaining_models = [m for i, m in enumerate(AVAILABLE_MODELS) if i > model_index]
                models_list = ", ".join(f"`{m}`" for m in remaining_models) if remaining_models else "none left"

                answer = (
                    f"**{current_model} has reached its quota.** You can:\n\n"
                    f"1. Pick another model in the sidebar. Still available: {models_list}\n"
                    "2. Wait for the daily quota to reset\n"
                    "3. [Enable billing](https://console.cloud.google.com/billing) on the Google Cloud project\n"
                    "4. Use a different API key"
                )
        else:
            answer = f"**The request failed.** {error_str}\n\nCheck the API key and the network connection."

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": answer})
    return history


# ════════════════════════════════════════════════════════
#  GRADIO UI
# ════════════════════════════════════════════════════════
# Questions the MedQuAD 2K index can actually answer
SAMPLE_QS = [
    "How can I keep my nerves healthy with diabetes?",
    "How is high blood pressure linked to kidney disease?",
    "What is Alzheimer's disease?",
    "What are the treatments for Alzheimer's disease?",
    "What are marine toxins?",
]

# lucide icons, 1.5 stroke
ICON_BOOK = (
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
    'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 '
    '4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/></svg>'
)
ICON_INFO = (
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
    'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>'
)


def status_html(note=None):
    text = note or f"In use · {current_model}"
    return f"<div class='model-status'><span class='dot'></span><span>{text}</span></div>"


def handle_model_switch(selected_model):
    result = manual_switch_model(selected_model)
    if result.startswith("Failed") or result.startswith("Model "):
        return status_html(f"{result}, still using {current_model}")
    return status_html()


BRAND_HTML = f"""
<div class="brand">
  <span class="brand-mark">{ICON_BOOK}</span>
  <span class="brand-name">Medical RAG Chatbot</span>
</div>
"""

INDEX_HTML = f"""
<dl class="index-meta">
  <div><dt>Dataset</dt><dd>MedQuAD</dd></div>
  <div><dt>Indexed</dt><dd>{vectorstore.index.ntotal:,} passages</dd></div>
  <div><dt>Embeddings</dt><dd>MiniLM-L6-v2</dd></div>
  <div><dt>Retrieval</dt><dd>FAISS, top {TOP_K}</dd></div>
</dl>
"""

HEADER_HTML = f"""
<header class="page-head">
  <h1>Ask about a condition, symptom or treatment</h1>
  <p class="lede">Answers are written only from the MedQuAD reference set and list the passages they used</p>
  <div class="notice">
    <span class="notice-icon">{ICON_INFO}</span>
    <p>General medical information only. It is not a substitute for professional advice, diagnosis or
    treatment, so talk to a qualified healthcare provider about your own health.</p>
  </div>
</header>
"""

# Empty state: a real MedQuAD entry, shown the way answers cite their sources
EMPTY_HTML = """
<div class="empty">
  <article class="index-card">
    <div class="index-card-top"><span>MedQuAD</span><span class="mono">Entry 17 of 2,000</span></div>
    <h3>What are marine toxins?</h3>
    <p>Marine toxins are naturally occurring chemicals that can contaminate certain seafood. The seafood
    contaminated with these chemicals frequently looks, smells, and tastes normal.</p>
    <div class="index-card-foot"><span class="ref-n">1</span><span>Cited under the answer it supports</span></div>
  </article>
  <p class="empty-hint">Ask in your own words. Each answer lists the reference entries it was built from</p>
</div>
"""

THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#fcfcfb",
    body_background_fill_dark="#141415",
    body_text_color="#1b1b19",
    body_text_color_dark="#ededed",
    body_text_color_subdued="#55554f",
    body_text_color_subdued_dark="#a1a1a6",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#19191b",
    background_fill_secondary="#f4f4f1",
    background_fill_secondary_dark="#0f0f10",
    border_color_primary="rgba(27,27,25,0.10)",
    border_color_primary_dark="rgba(237,237,237,0.09)",
    block_background_fill="transparent",
    block_background_fill_dark="transparent",
    block_border_width="0px",
    block_shadow="none",
    block_padding="0px",
    layout_gap="0px",
    input_background_fill="#ffffff",
    input_background_fill_dark="#19191b",
    input_border_color="rgba(27,27,25,0.12)",
    input_border_color_dark="rgba(237,237,237,0.10)",
    input_border_color_focus="#0e6b63",
    input_border_color_focus_dark="#4fb3a6",
    input_shadow="none",
    input_shadow_focus="0 0 0 3px rgba(14,107,99,0.14)",
    input_shadow_focus_dark="0 0 0 3px rgba(79,179,166,0.18)",
    input_radius="10px",
    button_primary_background_fill="#0e6b63",
    button_primary_background_fill_hover="#0b5c55",
    button_primary_background_fill_dark="#4fb3a6",
    button_primary_background_fill_hover_dark="#62c2b5",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#0f1412",
    button_primary_border_color="transparent",
    button_primary_border_color_dark="transparent",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#efefec",
    button_secondary_background_fill_dark="#19191b",
    button_secondary_background_fill_hover_dark="#232325",
    button_secondary_text_color="#1b1b19",
    button_secondary_text_color_dark="#ededed",
    button_secondary_border_color="rgba(27,27,25,0.12)",
    button_secondary_border_color_dark="rgba(237,237,237,0.10)",
    button_large_radius="10px",
    button_small_radius="8px",
    button_large_text_weight="500",
    button_small_text_weight="500",
    button_transition="background-color 150ms cubic-bezier(0.22,1,0.36,1), border-color 150ms cubic-bezier(0.22,1,0.36,1), color 150ms cubic-bezier(0.22,1,0.36,1)",
    color_accent="#0e6b63",
    color_accent_soft="rgba(14,107,99,0.08)",
    color_accent_soft_dark="rgba(79,179,166,0.12)",
    link_text_color="#0e6b63",
    link_text_color_dark="#4fb3a6",
)

CSS = """
:root {
  --ink: #1b1b19; --ink-2: #55554f; --ink-3: #6f6f68;
  --paper: #fcfcfb; --side: #f4f4f1; --card: #ffffff; --raised: #efefec;
  --line: rgba(27,27,25,0.10);
  --accent: #0e6b63; --accent-soft: rgba(14,107,99,0.08);
  --ease: cubic-bezier(0.22,1,0.36,1);
  --mono: 'IBM Plex Mono', ui-monospace, monospace;
}
.dark {
  --ink: #ededed; --ink-2: #a1a1a6; --ink-3: #85858b;
  --paper: #141415; --side: #0f0f10; --card: #19191b; --raised: #232325;
  --line: rgba(237,237,237,0.09);
  --accent: #4fb3a6; --accent-soft: rgba(79,179,166,0.12);
}

footer { display: none !important; }
.gradio-container { padding: 0 !important; max-width: none !important; background: var(--paper) !important; }
.gradio-container > .main, .gradio-container .wrap.main { padding: 0 !important; }
.gradio-container .contain { padding: 0 !important; }

/* ── Shell ───────────────────────────── */
#shell { min-height: 100vh; gap: 0 !important; flex-wrap: nowrap !important; align-items: stretch; }

#side {
  background: var(--side); border-right: 1px solid var(--line);
  padding: 20px 16px !important; gap: 0 !important;
  position: sticky; top: 0; height: 100vh; overflow-y: auto;
  flex: 0 0 280px !important; max-width: 280px;
}
.brand { display: flex; align-items: center; gap: 10px; height: 32px; padding: 0 4px; }
.brand-mark {
  width: 28px; height: 28px; border-radius: 8px; display: grid; place-items: center;
  background: var(--accent); color: #fff;
}
.dark .brand-mark { color: #0f1412; }
.brand-name { font-size: 16px; font-weight: 500; color: var(--ink); }

#new-chat { margin-top: 20px; height: 36px; min-height: 36px; justify-content: flex-start !important; padding: 0 12px !important; font-size: 14px !important; box-shadow: none !important; }

.side-label {
  margin: 24px 0 8px; padding: 0 12px;
  font-size: 12px; line-height: 16px; color: var(--ink-3);
}
#side .side-label.first { margin-top: 28px; }

.sample-q {
  justify-content: flex-start !important; text-align: left !important;
  background: transparent !important; border: 1px solid transparent !important;
  box-shadow: none !important;
  font-size: 14px !important; line-height: 20px !important; font-weight: 400 !important;
  color: var(--ink-2) !important; padding: 8px 12px !important; min-height: 36px;
  margin-bottom: 2px; white-space: normal !important;
}
.sample-q:hover { background: var(--raised) !important; color: var(--ink) !important; }
.sample-q:active { transform: scale(0.98); }

#model-row { gap: 8px !important; flex-wrap: nowrap !important; align-items: center; }
#model-row > * { min-width: 0 !important; }
#model-select input { font-size: 13px !important; padding-right: 28px !important; text-overflow: ellipsis; }
#model-select { flex: 1 1 auto !important; }
#switch-btn { flex: 0 0 auto !important; height: 40px; min-height: 40px; min-width: 0 !important; padding: 0 14px !important; font-size: 13px !important; box-shadow: none !important; }

.model-status { display: flex; align-items: baseline; gap: 8px; margin-top: 8px; padding: 0 12px;
  font-size: 12px; line-height: 16px; color: var(--ink-3); font-family: var(--mono); }
.model-status .dot { position: relative; top: -1px; width: 6px; height: 6px; border-radius: 3px; background: #16a34a; flex: none; }
.dark .model-status .dot { background: #4cc38a; }

.index-meta { margin: 32px 0 0; padding: 16px 12px 0; border-top: 1px solid var(--line); display: grid; gap: 6px; }
.index-meta div { display: flex; justify-content: space-between; gap: 12px; font-size: 12px; line-height: 16px; }
.index-meta dt { color: var(--ink-3); margin: 0; }
.index-meta dd { color: var(--ink-2); margin: 0; font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* ── Main column ─────────────────────── */
#main { padding: 40px 48px 24px !important; gap: 0 !important; min-width: 0 !important; }
#main > * { width: 100%; max-width: 820px; margin-left: auto; margin-right: auto; }

.page-head h1 { font-size: 28px; line-height: 1.2; font-weight: 500; letter-spacing: -0.01em; color: var(--ink); margin: 0; }
.page-head .lede { font-size: 15px; line-height: 22px; color: var(--ink-2); margin: 8px 0 0; }
.notice {
  display: flex; gap: 10px; align-items: flex-start; margin-top: 20px;
  padding: 12px 16px; border-radius: 10px; background: var(--side); border: 1px solid var(--line);
}
.notice-icon { color: var(--ink-3); display: flex; padding-top: 2px; }
.notice p { margin: 0; font-size: 13px; line-height: 20px; color: var(--ink-2); }

#chatbot { margin-top: 24px; border: none !important; background: transparent !important; flex-grow: 1; }
#chatbot .bubble-wrap { background: transparent !important; padding: 40px 0 0 !important; }
#chatbot .top-panel { top: 0 !important; right: 0 !important; }

/* messages */
#chatbot .message-row { margin: 0 0 20px !important; padding: 0 !important; }
#chatbot .message { font-size: 15px !important; line-height: 24px !important; border-radius: 12px !important; box-shadow: none !important; }
#chatbot .role > .message.user {
  background: var(--raised) !important; border: 1px solid var(--line) !important; color: var(--ink) !important;
  padding: 10px 16px !important; max-width: 80%;
}
#chatbot .role > .message.bot {
  background: var(--card) !important; border: 1px solid var(--line) !important; color: var(--ink) !important;
  padding: 20px 24px !important;
}
#chatbot .message .message { background: transparent !important; border: none !important; padding: 0 !important; border-radius: 0 !important; max-width: none !important; }
#chatbot .user-row .role { justify-content: flex-end; width: 100% !important; max-width: 100% !important; }
#chatbot .role > .message.user { width: fit-content !important; max-width: min(80%, 560px) !important; }
#chatbot .message-buttons .icon-button-wrapper { border: none !important; }
#chatbot .prose p, #chatbot .prose li { font-size: 15px; line-height: 24px; color: var(--ink); }
#chatbot .prose em { font-style: normal; color: var(--ink-2); }
#chatbot .prose strong { font-weight: 600; }
#chatbot .prose hr { display: none; }

/* signature: numbered references */
.refs { margin-top: 20px; padding-top: 16px; border-top: 1px solid var(--line); }
.refs-label { font-size: 12px; line-height: 16px; color: var(--ink-3); margin-bottom: 8px; }
.refs ol { list-style: none; margin: 0 !important; padding: 0 !important; display: grid; gap: 6px; }
.refs li { display: flex; gap: 10px; align-items: baseline; margin: 0 !important; padding: 0 !important;
  font-size: 13px !important; line-height: 20px !important; color: var(--ink-2) !important; }
.refs li::marker { content: none; }
.ref-n {
  flex: none; display: inline-grid; place-items: center; width: 20px; height: 20px; border-radius: 4px;
  font-family: var(--mono); font-size: 11px; line-height: 1; color: var(--accent);
  background: var(--accent-soft); font-variant-numeric: tabular-nums;
}

/* empty state */
.empty { display: flex; flex-direction: column; align-items: center; padding: 48px 0 24px; }
.index-card {
  width: 100%; max-width: 440px; background: var(--card); border: 1px solid var(--line);
  border-top: 3px solid var(--accent); border-radius: 12px; padding: 20px 24px 16px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.06); text-align: left;
}
.dark .index-card { box-shadow: none; }
.index-card-top { display: flex; justify-content: space-between; font-size: 12px; line-height: 16px; color: var(--ink-3); }
.index-card-top .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.index-card h3 { margin: 16px 0 4px !important; font-size: 17px !important; line-height: 24px !important; font-weight: 500 !important; color: var(--ink) !important; }
.index-card p { margin: 0 !important; font-size: 14px !important; line-height: 24px !important; color: var(--ink-2) !important; }
.index-card-foot { display: flex; align-items: center; gap: 8px; margin-top: 16px; padding-top: 12px;
  border-top: 1px solid var(--line); font-size: 12px; line-height: 16px; color: var(--ink-3); }
.empty-hint { margin: 20px 0 0 !important; font-size: 13px !important; line-height: 20px; color: var(--ink-3) !important; text-align: center; }

/* composer */
#composer {
  position: sticky; bottom: 16px; margin-top: 8px; gap: 8px !important; align-items: flex-end;
  padding: 8px !important; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.06); flex-wrap: nowrap !important;
}
.dark #composer { box-shadow: none; }
#composer:focus-within { border-color: var(--accent); }
#msg-box { flex: 1 1 auto !important; min-width: 0 !important; }
#msg-box textarea {
  border: none !important; box-shadow: none !important; background: transparent !important;
  font-size: 15px !important; line-height: 24px !important; padding: 8px 8px !important; color: var(--ink) !important;
}
#msg-box textarea::placeholder { color: var(--ink-3); }
#send-btn { flex: 0 0 auto !important; height: 40px; min-height: 40px; min-width: 72px !important; padding: 0 16px; border-radius: 6px !important; font-size: 14px; }
#send-btn:active { transform: scale(0.98); }

button:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

/* entrance */
.page-head, #chatbot { animation: rise 400ms var(--ease) both; }
#chatbot { animation-delay: 60ms; }
@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .page-head, #chatbot { animation: none; } }

/* small screens */
@media (max-width: 860px) {
  #shell { flex-direction: column !important; }
  #side { position: static; height: auto; flex: none !important; max-width: none; border-right: none; border-bottom: 1px solid var(--line); }
  #main { padding: 24px 16px 16px !important; }
  .page-head h1 { font-size: 24px; }
}
"""

with gr.Blocks(title="Medical RAG Chatbot", fill_height=True, fill_width=True) as demo:

    with gr.Row(elem_id="shell", equal_height=False):

        # ── Sidebar ──
        with gr.Column(elem_id="side", scale=0, min_width=280):
            gr.HTML(BRAND_HTML)
            clear_btn = gr.Button("New conversation", elem_id="new-chat", variant="secondary")

            gr.HTML("<div class='side-label first'>Questions the index covers</div>")
            sample_btns = [gr.Button(q, elem_classes="sample-q", variant="secondary") for q in SAMPLE_QS]

            gr.HTML("<div class='side-label'>Gemini model</div>")
            with gr.Row(elem_id="model-row"):
                model_selector = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value=current_model,
                    show_label=False,
                    container=False,
                    interactive=True,
                    elem_id="model-select",
                )
                switch_btn = gr.Button("Switch", variant="secondary", elem_id="switch-btn")
            model_status = gr.HTML(status_html())

            gr.HTML(INDEX_HTML)

        # ── Conversation ──
        with gr.Column(elem_id="main", scale=1):
            gr.HTML(HEADER_HTML)
            chatbot = gr.Chatbot(
                elem_id="chatbot",
                show_label=False,
                placeholder=EMPTY_HTML,
                avatar_images=(None, None),
                scale=1,
            )
            with gr.Row(elem_id="composer"):
                msg_box = gr.Textbox(
                    placeholder="Ask a medical question",
                    show_label=False,
                    container=False,
                    lines=1,
                    max_lines=6,
                    elem_id="msg-box",
                    scale=1,
                )
                send_btn = gr.Button("Ask", variant="primary", elem_id="send-btn", scale=0)

    for btn, q in zip(sample_btns, SAMPLE_QS):
        btn.click(fn=lambda x=q: x, outputs=msg_box)

    switch_btn.click(
        fn=handle_model_switch,
        inputs=[model_selector],
        outputs=[model_status]
    )

    # Keep the model picker and status in step after an automatic fallback
    def sync_model():
        return status_html(), gr.update(value=current_model)

    for trigger in (send_btn.click, msg_box.submit):
        trigger(
            fn=medical_chat,
            inputs=[msg_box, chatbot],
            outputs=[chatbot]
        ).then(
            lambda: "",
            None,
            [msg_box]
        ).then(sync_model, None, [model_status, model_selector])

    clear_btn.click(lambda: [], None, [chatbot])

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7865)),
        share=False,  # keep false for cloud deployments
        debug=False,
        css=CSS,
        theme=THEME,
    )
