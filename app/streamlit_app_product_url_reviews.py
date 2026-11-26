import os
import re
import json
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# 🔐 Load API Key
try:
    key_from_secrets = None
    try:
        key_from_secrets = st.secrets["OPENAI_API_KEY"]
    except Exception:
        key_from_secrets = None

    if key_from_secrets and not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = key_from_secrets
except Exception:
    pass

# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Sentiment Analysis Pro",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look with better chat visibility
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #888;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    .stButton>button {
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(255,107,107,0.4);
    }
    .prediction-positive {
        background: linear-gradient(135deg, #4CAF50, #8BC34A);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .prediction-negative {
        background: linear-gradient(135deg, #F44336, #E91E63);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    /* Better chat bubble visibility */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 15px 15px 5px 15px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 10px rgba(102, 126, 234, 0.3);
        font-size: 1rem;
        line-height: 1.5;
    }
    .bot-message {
        background: linear-gradient(135deg, #4ECDC4 0%, #44A08D 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 15px 15px 15px 5px;
        margin: 0.5rem 0;
        box-shadow: 0 2px 10px rgba(78, 205, 196, 0.3);
        font-size: 1rem;
        line-height: 1.5;
    }
    .chat-label {
        font-weight: 700;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .user-label {
        color: #667eea;
    }
    .bot-label {
        color: #4ECDC4;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
</style>
""", unsafe_allow_html=True)

# ==============================
# Model Loading
# ==============================

@st.cache_resource
def load_models():
    models = {
        'base_tfidf': None,
        'base_lr': None,
        'nb_vec': None,
        'nb_model': None,
        'has_nb': False,
        'llm_available': bool(os.getenv("OPENAI_API_KEY"))
    }
    
    if os.path.exists("models/tfidf_vec.pkl") and os.path.exists("models/tfidf_lr.pkl"):
        models['base_tfidf'] = joblib.load("models/tfidf_vec.pkl")
        models['base_lr'] = joblib.load("models/tfidf_lr.pkl")
    
    if os.path.exists("models/tfidf_vec_for_nb.pkl") and os.path.exists("models/nb_proxy.pkl"):
        models['nb_vec'] = joblib.load("models/tfidf_vec_for_nb.pkl")
        models['nb_model'] = joblib.load("models/nb_proxy.pkl")
        models['has_nb'] = True
    
    return models

models = load_models()
BASE_TFIDF, BASE_LR = models['base_tfidf'], models['base_lr']
NB_VEC, NB_MODEL, HAS_NB = models['nb_vec'], models['nb_model'], models['has_nb']
LLM_AVAILABLE = models['llm_available']
OPENAI_MODEL = "gpt-4o-mini"

# ==============================
# Session State
# ==============================

if "history" not in st.session_state:
    st.session_state.history = []
if "results" not in st.session_state:
    st.session_state.results = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "page" not in st.session_state:
    st.session_state.page = "analysis"
if "pending_review" not in st.session_state:
    st.session_state.pending_review = None
if "last_sample" not in st.session_state:
    st.session_state.last_sample = ""
if "last_batch_results" not in st.session_state:
    st.session_state.last_batch_results = None
if "url_reviews" not in st.session_state:
    st.session_state.url_reviews = []
if "url_source" not in st.session_state:
    st.session_state.url_source = ""

# ==============================
# Helper Functions
# ==============================

def _extract_text_from_response(resp) -> str:
    try:
        out = resp.output[0].content[0].text
        if hasattr(out, "value"):
            return out.value
        return str(out)
    except Exception:
        try:
            return str(resp.output[0].content[0])
        except Exception:
            return str(resp)

def call_llm_label(text: str, method: str = "zero_shot"):
    if not LLM_AVAILABLE:
        return None, "LLM disabled (no OPENAI_API_KEY)"

    try:
        from openai import OpenAI
        client = OpenAI()

        prompts = {
            "zero_shot": f"""Classify the sentiment of this movie review as POSITIVE or NEGATIVE.
IMPORTANT: Reply with exactly one word ONLY: POSITIVE or NEGATIVE.

Review:
\"\"\"{text}\"\"\"

Answer:
""",
            "few_shot": (
                "You classify movie review sentiment as POSITIVE or NEGATIVE.\n\n"
                "Example 1:\n"
                "Review: \"Amazing acting, great direction and strong performances.\"\n"
                "Label: POSITIVE\n\n"
                "Example 2:\n"
                "Review: \"Terrible pacing, very boring and a complete waste of time.\"\n"
                "Label: NEGATIVE\n\n"
                f"Now classify this review as POSITIVE or NEGATIVE:\n\"{text}\"\n\n"
                "Reply with exactly one word: POSITIVE or NEGATIVE."
            ),
            "chain_of_thought": f"""You are an expert movie sentiment analyst.

1. Briefly explain (step by step) whether the overall sentiment of this review is POSITIVE or NEGATIVE.
2. On the VERY LAST LINE, output exactly one of:
   FINAL_LABEL: POSITIVE
   FINAL_LABEL: NEGATIVE

Rules:
- Do NOT mention both POSITIVE and NEGATIVE in the FINAL_LABEL line.
- The last line MUST start with FINAL_LABEL:.

Review:
\"\"\"{text}\"\"\"

Now reason step-by-step, then end with the FINAL_LABEL line.
"""
        }

        prompt = prompts.get(method, prompts["zero_shot"])
        t0 = time.time()
        resp = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            max_output_tokens=128 if method == "chain_of_thought" else 32,
            temperature=0.0,
        )
        latency = time.time() - t0
        out = _extract_text_from_response(resp)
        upper = out.upper()

        label_int = None
        if method == "chain_of_thought":
            lines = [ln.strip().upper() for ln in upper.splitlines() if ln.strip()]
            final_line = lines[-1] if lines else ""
            if "FINAL_LABEL" in final_line:
                if "POSITIVE" in final_line and "NEGATIVE" not in final_line:
                    label_int = 1
                elif "NEGATIVE" in final_line and "POSITIVE" not in final_line:
                    label_int = 0
            if label_int is None:
                for ln in reversed(lines):
                    if "POSITIVE" in ln and "NEGATIVE" not in ln:
                        label_int = 1
                        break
                    if "NEGATIVE" in ln and "POSITIVE" not in ln:
                        label_int = 0
                        break
        else:
            if "POSITIVE" in upper and "NEGATIVE" not in upper:
                label_int = 1
            elif "NEGATIVE" in upper and "POSITIVE" not in upper:
                label_int = 0

        if label_int == 1:
            return 1, f"POSITIVE ({latency:.2f}s)"
        if label_int == 0:
            return 0, f"NEGATIVE ({latency:.2f}s)"
        return None, f"Ambiguous: {upper[:80]} ({latency:.2f}s)"
    except Exception as e:
        return None, f"LLM error: {e}"

def call_llm_summary(text: str, sentiment_hint: str = None) -> str:
    if not LLM_AVAILABLE:
        return "LLM disabled (no OPENAI_API_KEY)."
    try:
        from openai import OpenAI
        client = OpenAI()
        sentiment_line = f"The current sentiment prediction is: {sentiment_hint}.\n" if sentiment_hint else ""
        prompt = f"""You are an AI assistant that explains movie review sentiment clearly.

{sentiment_line}Summarize the overall sentiment of the following movie review in 2–3 sentences.
Mention key phrases that make it positive or negative, but do NOT repeat the full text.

Review:
\"\"\"{text}\"\"\""""
        resp = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            max_output_tokens=128,
            temperature=0.3,
        )
        return _extract_text_from_response(resp)
    except Exception as e:
        return f"LLM summary error: {e}"

def call_llm_chat(user_message: str, history: list) -> str:
    if not LLM_AVAILABLE:
        return "LLM disabled (no OPENAI_API_KEY)."
    try:
        from openai import OpenAI
        client = OpenAI()
        convo_lines = []
        for turn in history:
            convo_lines.append(f"User: {turn['user']}")
            convo_lines.append(f"Assistant: {turn['bot']}")
        convo_text = "\n".join(convo_lines[-10:])
        prompt = f"""You are a helpful AI assistant specialized in movies and sentiment analysis.
You explain things clearly and briefly.

Conversation so far:
{convo_text}

User now says:
{user_message}

Reply in 2–4 sentences.
"""
        resp = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            max_output_tokens=128,
            temperature=0.5,
        )
        return _extract_text_from_response(resp)
    except Exception as e:
        return f"LLM chat error: {e}"


def get_review_stats(review: str) -> dict:
    """Return simple, transparent text statistics for a review."""
    words = re.findall(r"\b[\w']+\b", review.lower())
    sentences = [x for x in re.split(r"[.!?]+", review) if x.strip()]
    return {
        "words": len(words),
        "characters": len(review),
        "sentences": len(sentences),
        "average_word_length": round(
            sum(len(w) for w in words) / len(words), 1
        ) if words else 0,
        "exclamations": review.count("!"),
        "questions": review.count("?"),
    }


def explain_logistic_prediction(review: str, limit: int = 8):
    """Show TF-IDF terms with the strongest signed LR contributions."""
    if BASE_TFIDF is None or BASE_LR is None or not hasattr(BASE_LR, "coef_"):
        return None
    try:
        vector = BASE_TFIDF.transform([review])
        feature_names = BASE_TFIDF.get_feature_names_out()
        coefficients = BASE_LR.coef_[0]
        contributions = vector.multiply(coefficients).toarray().ravel()
        active = np.flatnonzero(vector.toarray().ravel())
        ranked = sorted(active, key=lambda i: abs(contributions[i]), reverse=True)[:limit]
        rows = []
        for idx in ranked:
            rows.append({
                "Term": feature_names[idx],
                "Contribution": float(contributions[idx]),
                "Direction": "Positive" if contributions[idx] >= 0 else "Negative"
            })
        return pd.DataFrame(rows)
    except Exception:
        return None


def safe_probability(model, vector):
    """Return positive-class probability when the model exposes it."""
    if not hasattr(model, "predict_proba"):
        return None
    probabilities = model.predict_proba(vector)[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else len(probabilities) - 1
    return float(probabilities[positive_index])


def extract_product_reviews_from_url(url: str, max_reviews: int = 100):
    """Fetch a public product page and extract review text from HTML/JSON-LD.

    Many shopping sites render reviews with JavaScript or block automated requests.
    In those cases, the page may load but its review text may not be available here.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Enter a complete URL beginning with http:// or https://")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml"
    }
    response = requests.get(url.strip(), headers=headers, timeout=20)
    response.raise_for_status()
    if "text/html" not in response.headers.get("Content-Type", "").lower():
        raise ValueError("The URL did not return an HTML product page.")

    soup = BeautifulSoup(response.text, "html.parser")
    found = []

    def add_review(value):
        if isinstance(value, str):
            value = re.sub(r"\s+", " ", value).strip()
            if len(value) >= 25 and value not in found:
                found.append(value)

    # First look for structured review data (Schema.org JSON-LD).
    def walk_json(value):
        if isinstance(value, dict):
            if value.get("reviewBody"):
                add_review(value.get("reviewBody"))
            for child in value.values():
                walk_json(child)
        elif isinstance(value, list):
            for child in value:
                walk_json(child)

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            walk_json(json.loads(script.string or script.get_text()))
        except (json.JSONDecodeError, TypeError):
            continue

    # Then inspect common review containers used by retail/product websites.
    selectors = [
        '[itemprop="reviewBody"]', '[data-hook="review-body"]',
        '.review-text', '.review-content', '.review-body',
        '.customer-review', '.user-review', '[class*="reviewText"]',
        '[class*="review-text"]', '[id*="review"] p',
        '[class*="review"] p'
    ]
    for selector in selectors:
        for element in soup.select(selector):
            add_review(element.get_text(" ", strip=True))
            if len(found) >= max_reviews:
                break
        if len(found) >= max_reviews:
            break

    return found[:max_reviews], response.url


# Sample reviews for quick testing
SAMPLE_REVIEWS = {
    "Positive 1": "This movie was absolutely fantastic! The acting was superb, the plot was engaging, and the cinematography was breathtaking. I couldn't take my eyes off the screen. Highly recommended!",
    "Positive 2": "One of the best films I've seen this year. Brilliant performances, wonderful storytelling, and a perfect ending. A must-watch for everyone.",
    "Negative 1": "Terrible waste of time. The plot made no sense, the acting was wooden, and the pacing was painfully slow. I wanted my two hours back.",
    "Negative 2": "Absolutely awful. Poor direction, bad script, and forgettable performances. Save your money and skip this one.",
    "Mixed": "The movie had some good moments but also significant flaws. The lead actor was great, but the story dragged in the middle. Overall, it was okay but not memorable."
}

# ==============================
# Sidebar Navigation
# ==============================

with st.sidebar:
    st.markdown("## 🎬 Movie Sentiment Pro")
    
    page = st.radio(
        "Navigate to:",
        ["🏠 Dashboard", "📊 Analysis", "📈 Model Comparison", "📁 Batch Analysis", "🔎 Sentiment Insights", "ℹ️ About"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    if LLM_AVAILABLE:
        st.success("✅ OpenAI API Active", icon="✅")
    else:
        st.warning("⚠️ No API Key", icon="⚠️")
    
    st.divider()
    st.markdown("### 📊 Quick Stats")
    st.metric("Total Analyses", len(st.session_state.results))
    st.metric("Chat Messages", len(st.session_state.chat_history))

# ==============================
# Main Content
# ==============================

if page == "🏠 Dashboard":
    st.markdown('<h1 class="main-header">🎬 Movie Review Intelligence</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">A live workspace for sentiment prediction, model comparison and review insights</p>', unsafe_allow_html=True)

    history_df = pd.DataFrame(st.session_state.results)
    total = len(history_df)
    if total:
        positive_count = sum(
            1 for col in ["baseline_label", "nb_label", "llm_label"]
            if col in history_df.columns
            for value in history_df[col].dropna()
            if value == "POSITIVE"
        )
        negative_count = sum(
            1 for col in ["baseline_label", "nb_label", "llm_label"]
            if col in history_df.columns
            for value in history_df[col].dropna()
            if value == "NEGATIVE"
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Reviews analyzed", total)
        c2.metric("Positive model outputs", positive_count)
        c3.metric("Negative model outputs", negative_count)
        c4.metric("Average review words", round(history_df["word_count"].mean(), 1))
        st.subheader("Recent analysis activity")
        display_cols = [c for c in ["timestamp", "review", "baseline_label", "nb_label", "llm_label"] if c in history_df]
        st.dataframe(history_df[display_cols].tail(10), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Export complete analysis history",
            history_df.to_csv(index=False),
            "movie_sentiment_history.csv",
            "text/csv"
        )
    else:
        st.info("No reviews analyzed in this session yet. Open **Analysis** to run your first prediction.")
        st.markdown("### What you can do")
        st.columns(3)[0].info("🔍 Analyze one review with multiple models.")
        st.columns(3)[1].info("📁 Upload a CSV and score many reviews.")
        st.columns(3)[2].info("📈 Compare model evaluation metrics.")

    st.subheader("Model availability")
    status_cols = st.columns(3)
    status_cols[0].metric("Logistic Regression", "Ready" if BASE_LR is not None else "Not found")
    status_cols[1].metric("Naive Bayes", "Ready" if HAS_NB else "Not found")
    status_cols[2].metric("GPT LLM", "Ready" if LLM_AVAILABLE else "API key needed")

elif page == "📊 Analysis":
    st.markdown('<h1 class="main-header">🎬 Sentiment Analysis Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explore movie-review sentiment with classical ML and LLMs</p>', unsafe_allow_html=True)


    # Product-page URL review extraction
    st.markdown("### 🌐 Analyze Reviews from a Product URL")
    st.caption(
        "Paste a public product-page URL. The app will look for customer reviews in "
        "the page's HTML or structured data, then let you score the extracted reviews."
    )
    with st.form("product_url_form"):
        product_url = st.text_input(
            "Product page URL",
            placeholder="https://www.example.com/product-page",
            key="product_url_input"
        )
        fetch_url_reviews = st.form_submit_button("🔎 Fetch Product Reviews", type="primary")

    if fetch_url_reviews:
        if not product_url.strip():
            st.warning("Please paste a product URL first.")
        else:
            try:
                with st.spinner("Fetching the product page and searching for customer reviews..."):
                    extracted, final_url = extract_product_reviews_from_url(product_url)
                st.session_state.url_reviews = extracted
                st.session_state.url_source = final_url
                if extracted:
                    st.success(f"Found {len(extracted)} review(s) on the page.")
                else:
                    st.warning(
                        "The page loaded, but no review text was found in its HTML. "
                        "Some sites load reviews with JavaScript, require sign-in, or block automated access. "
                        "Try the page's dedicated reviews URL or upload a CSV in Batch Analysis."
                    )
            except requests.exceptions.RequestException as exc:
                st.error(f"Could not fetch this page: {exc}")
            except Exception as exc:
                st.error(f"Could not extract reviews: {exc}")

    if st.session_state.url_reviews:
        st.caption(f"Source: {st.session_state.url_source}")
        st.dataframe(
            pd.DataFrame({"Review #": range(1, len(st.session_state.url_reviews) + 1),
                          "Customer Review": st.session_state.url_reviews}),
            use_container_width=True,
            hide_index=True
        )
        if st.button("🚀 Analyze Extracted Reviews", type="primary", key="analyze_url_reviews"):
            if BASE_TFIDF is None or BASE_LR is None:
                st.error("The Logistic Regression model is not loaded. Check your models folder.")
            else:
                url_rows = []
                progress = st.progress(0, text="Analyzing extracted reviews...")
                for idx, review in enumerate(st.session_state.url_reviews, start=1):
                    x_lr = BASE_TFIDF.transform([review])
                    p_lr = safe_probability(BASE_LR, x_lr)
                    lr_label = "POSITIVE" if p_lr is not None and p_lr >= 0.5 else "NEGATIVE"
                    nb_label, p_nb = "N/A", None
                    if HAS_NB and NB_VEC is not None and NB_MODEL is not None:
                        x_nb = NB_VEC.transform([review])
                        p_nb = safe_probability(NB_MODEL, x_nb)
                        nb_label = "POSITIVE" if NB_MODEL.predict(x_nb)[0] == 1 else "NEGATIVE"
                    url_rows.append({
                        "review_number": idx,
                        "review": review,
                        "word_count": len(review.split()),
                        "logistic_regression": lr_label,
                        "lr_positive_probability": p_lr,
                        "naive_bayes": nb_label,
                        "nb_positive_probability": p_nb,
                        "models_agree": lr_label == nb_label if nb_label != "N/A" else None,
                        "source_url": st.session_state.url_source
                    })
                    progress.progress(idx / len(st.session_state.url_reviews),
                                      text=f"Analyzed {idx} of {len(st.session_state.url_reviews)}")
                progress.empty()
                url_df = pd.DataFrame(url_rows)
                st.session_state.last_batch_results = url_df
                positive_count = (url_df["logistic_regression"] == "POSITIVE").sum()
                negative_count = (url_df["logistic_regression"] == "NEGATIVE").sum()
                k1, k2, k3 = st.columns(3)
                k1.metric("Reviews analyzed", len(url_df))
                k2.metric("Positive reviews", int(positive_count))
                k3.metric("Negative reviews", int(negative_count))
                st.plotly_chart(
                    px.pie(url_df["logistic_regression"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews"),
                           names="Sentiment", values="Reviews", hole=0.45,
                           title="Sentiment distribution of product reviews"),
                    use_container_width=True
                )
                st.dataframe(url_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Download Product Review Analysis",
                    url_df.to_csv(index=False),
                    "product_url_review_analysis.csv",
                    mime="text/csv",
                    key="download_url_review_analysis"
                )

    st.divider()
    
    # Handle pending review from history or sample
    if st.session_state.pending_review:
        st.session_state.input_text = st.session_state.pending_review
        st.session_state.pending_review = None
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        text = st.text_area(
            "📝 Enter Movie Review",
            height=150,
            placeholder="Paste your IMDb-style movie review here...",
            key="input_text",
            value=st.session_state.get("input_text", "")
        )
    
    with col2:
        st.markdown("### ⚡ Quick Load")
        selected_sample = st.selectbox(
            "Sample Reviews", 
            [""] + list(SAMPLE_REVIEWS.keys()),
            key="sample_selector"
        )
        if selected_sample and selected_sample != st.session_state.last_sample:
            st.session_state.last_sample = selected_sample
            st.session_state.pending_review = SAMPLE_REVIEWS[selected_sample]
            st.rerun()
    
    st.divider()
    
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        method = st.selectbox(
            "🎯 LLM Method",
            ["zero_shot", "few_shot", "chain_of_thought"],
            help="Choose how the LLM analyzes sentiment"
        )
    with col_b:
        selected_models = st.multiselect(
            "📊 Models to Run",
            ["Baseline", "Naive Bayes", "LLM"],
            default=["Baseline", "Naive Bayes"]
        )
    with col_c:
        want_summary = st.checkbox("📝 LLM Explanation", value=False)
    
    analyze_btn = st.button("🚀 Analyze Sentiment", type="primary", use_container_width=True)
    
    if analyze_btn:
        if not text.strip():
            st.error("❌ Please enter a review text!")
        else:
            with st.spinner("🔍 Analyzing sentiment... Please wait..."):
                progress_bar = st.progress(0, text="Starting analysis...")
                
                base_pred = base_prob = None
                nb_pred = nb_prob = None
                llm_int = None
                llm_pred_label = "N/A"
                llm_info = "Not run"
                
                # Baseline Model
                if "Baseline" in selected_models:
                    progress_bar.progress(25, text="Running Baseline Model...")
                    if BASE_TFIDF is not None and BASE_LR is not None:
                        X = BASE_TFIDF.transform([text])
                        base_prob = safe_probability(BASE_LR, X)
                        base_pred = "POSITIVE" if base_prob >= 0.5 else "NEGATIVE"
                    else:
                        st.warning("⚠️ Baseline model not found. Run training first.")
                
                # Naive Bayes
                if "Naive Bayes" in selected_models:
                    progress_bar.progress(50, text="Running Naive Bayes...")
                    if HAS_NB and NB_VEC is not None and NB_MODEL is not None:
                        X_nb = NB_VEC.transform([text])
                        nb_prob = safe_probability(NB_MODEL, X_nb)
                        raw = NB_MODEL.predict(X_nb)[0]
                        nb_pred = "POSITIVE" if raw == 1 else "NEGATIVE"
                    else:
                        st.warning("⚠️ NB proxy not trained. Run training first.")
                
                # LLM Model
                if "LLM" in selected_models:
                    progress_bar.progress(75, text="Running LLM Analysis...")
                    llm_int, llm_info = call_llm_label(text, method=method)
                    llm_pred_label = {1: "POSITIVE", 0: "NEGATIVE"}.get(llm_int, "N/A")
                
                progress_bar.progress(100, text="Analysis Complete!")
                time.sleep(0.5)
                progress_bar.empty()
                
                # Display Results in Cards
                st.markdown("### 🎯 Prediction Results")
                cols = st.columns(3)
                
                with cols[0]:
                    if base_pred:
                        css_class = "prediction-positive" if base_pred == "POSITIVE" else "prediction-negative"
                        st.markdown(f'<div class="metric-card"><h3>Baseline</h3><div class="{css_class}">{base_pred}</div><p>Confidence: {base_prob:.2%}</p></div>', unsafe_allow_html=True)
                        if 0.45 <= base_prob <= 0.55:
                            st.warning("⚠️ Low confidence")
                    elif "Baseline" in selected_models:
                        st.info("❌ Model unavailable")
                
                with cols[1]:
                    if "Naive Bayes" in selected_models and nb_pred:
                        css_class = "prediction-positive" if nb_pred == "POSITIVE" else "prediction-negative"
                        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);"><h3>Naive Bayes</h3><div class="{css_class}">{nb_pred}</div><p>Confidence: {nb_prob:.2%}</p></div>', unsafe_allow_html=True)
                        if 0.45 <= nb_prob <= 0.55:
                            st.warning("⚠️ Low confidence")
                    elif "Naive Bayes" in selected_models:
                        st.info("❌ Model unavailable")
                
                with cols[2]:
                    if "LLM" in selected_models:
                        css_class = "prediction-positive" if llm_pred_label == "POSITIVE" else "prediction-negative" if llm_pred_label == "NEGATIVE" else ""
                        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);"><h3>LLM (GPT)</h3><div class="{css_class}">{llm_pred_label}</div><p>{llm_info}</p></div>', unsafe_allow_html=True)
                    else:
                        st.info("❌ Not selected")
                
                # LLM Explanation
                if want_summary and "LLM" in selected_models and llm_pred_label != "N/A":
                    st.markdown("### 💡 AI Explanation")
                    with st.spinner("Generating explanation..."):
                        summary_text = call_llm_summary(text, sentiment_hint=llm_pred_label)
                        st.info(summary_text)
                
                # Save to History
                row = {
                    "review": text,
                    "baseline_label": base_pred,
                    "baseline_p_pos": base_prob,
                    "nb_label": nb_pred,
                    "nb_p_pos": nb_prob,
                    "llm_label": llm_pred_label,
                    "llm_info": llm_info,
                    "llm_method": method,
                    "word_count": len(text.split()),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                st.session_state.results.append(row)
                st.session_state.history = (st.session_state.history + [row])[-5:]
                
                st.success("✅ Analysis saved to history!")
    
    # History Section
    if st.session_state.history:
        st.divider()
        st.markdown("### 🕒 Recent Analyses")
        
        for i, result in enumerate(reversed(st.session_state.history)):
            with st.expander(f"📝 Analysis {len(st.session_state.history)-i} - {result['timestamp']}", expanded=(i==0)):
                col_h1, col_h2 = st.columns([2, 1])
                with col_h1:
                    st.text_area("Review", result['review'], height=100, disabled=True, key=f"hist_{i}")
                with col_h2:
                    st.metric("Baseline", f"{result['baseline_label']} ({result['baseline_p_pos']:.2%})" if result.get('baseline_p_pos') is not None else "N/A")
                    st.metric("Naive Bayes", f"{result['nb_label']} ({result['nb_p_pos']:.2%})" if result.get('nb_p_pos') is not None else "N/A")
                    st.metric("LLM", result['llm_label'])
                
                if st.button("🔄 Load This Review", key=f"load_{i}"):
                    st.session_state.pending_review = result['review']
                    st.rerun()
    
    # Download Results
    if st.session_state.results:
        st.divider()
        col_d1, col_d2 = st.columns([3, 1])
        with col_d1:
            st.markdown(f"### 📊 Total Analyses: {len(st.session_state.results)}")
        with col_d2:
            df_all = pd.DataFrame(st.session_state.results)
            st.download_button(
                "⬇️ Download CSV",
                df_all.to_csv(index=False),
                f"sentiment_results_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

    # ==============================
    # AI Chatbot (embedded under Analysis)
    # ==============================
    st.divider()
    st.markdown("## 💬 Ask the AI Sentiment Assistant")
    st.caption(
        "Ask questions about the review you just analyzed, sentiment predictions, "
        "movie reviews, or how the models work."
    )

    if not LLM_AVAILABLE:
        st.warning("The chatbot needs an OpenAI API key. Add OPENAI_API_KEY to your .env file or Streamlit secrets.")
    else:
        # Show the conversation directly below the analysis results.
        with st.container():
            if st.session_state.chat_history:
                for i, turn in enumerate(st.session_state.chat_history):
                    st.markdown(f"""
                    <div style="margin: 0.8rem 0;">
                        <div class="chat-label user-label">👤 You</div>
                        <div class="user-message">{turn['user']}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown(f"""
                    <div style="margin: 0.8rem 0;">
                        <div class="chat-label bot-label">🤖 AI Assistant</div>
                        <div class="bot-message">{turn['bot']}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("Your AI conversation will appear here. Try asking: "
                        "'Why did the model classify this review as positive?'")

        with st.form("analysis_chat_form", clear_on_submit=True):
            user_msg = st.text_input(
                "Message the AI assistant",
                placeholder="Ask about sentiment analysis, model predictions, or movie reviews..."
            )
            send_btn = st.form_submit_button("Send message", type="primary", use_container_width=True)

        if send_btn and user_msg.strip():
            with st.spinner("🤖 AI assistant is thinking..."):
                reply = call_llm_chat(user_msg.strip(), st.session_state.chat_history)
                st.session_state.chat_history.append({
                    "user": user_msg.strip(),
                    "bot": reply
                })
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear conversation", key="clear_analysis_chat"):
                st.session_state.chat_history = []
                st.rerun()


elif page == "📈 Model Comparison":
    st.markdown('<h1 class="main-header">📈 Model Performance</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Compare accuracy, precision, recall, and F1-score</p>', unsafe_allow_html=True)
    st.caption("Use metrics generated from the same test split for a fair comparison. Naive Bayes is a classical ML model, not a deep-learning model.")
    
    metrics = {}
    
    def load_metric_csv(path, model_name):
        if os.path.exists(path):
            df = pd.read_csv(path)
            metrics[model_name] = df
        else:
            metrics[model_name] = None
    
    load_metric_csv("results/baseline_eval.csv", "Baseline (TF-IDF + LR)")
    load_metric_csv("results/deep_eval.csv", "Naive Bayes (TF-IDF)")
    load_metric_csv("results/llm_eval_summary.csv", "LLM (GPT)")
    
    rows = []
    for model_name, df_m in metrics.items():
        if df_m is not None:
            row = {"Model": model_name}
            for _, r in df_m.iterrows():
                m = r["metric"]
                v = r["value"]
                if m in ["accuracy", "precision", "recall", "f1"]:
                    row[m] = v
            rows.append(row)
    
    if rows:
        df_table = pd.DataFrame(rows).set_index("Model")
        
        # Metrics Table
        st.markdown("### 📊 Performance Metrics")
        st.dataframe(df_table.style.background_gradient(cmap="Blues"), use_container_width=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🎯 Accuracy Comparison")
            if "accuracy" in df_table.columns:
                fig_acc = px.bar(df_table, x=df_table.index, y="accuracy", 
                               color="accuracy", color_continuous_scale="Viridis",
                               title="Model Accuracy")
                fig_acc.update_layout(xaxis_title="Model", yaxis_title="Accuracy", height=400)
                st.plotly_chart(fig_acc, use_container_width=True)
        
        with col2:
            st.markdown("#### 📐 F1-Score Comparison")
            if "f1" in df_table.columns:
                fig_f1 = px.bar(df_table, x=df_table.index, y="f1",
                              color="f1", color_continuous_scale="Plasma",
                              title="F1-Score")
                fig_f1.update_layout(xaxis_title="Model", yaxis_title="F1-Score", height=400)
                st.plotly_chart(fig_f1, use_container_width=True)
        
        # Radar Chart
        if all(c in df_table.columns for c in ["accuracy", "precision", "recall", "f1"]):
            st.markdown("#### 🎯 Complete Model Comparison")
            fig_radar = go.Figure()
            
            for model in df_table.index:
                fig_radar.add_trace(go.Scatterpolar(
                    r=[df_table.loc[model, 'accuracy'], 
                       df_table.loc[model, 'precision'],
                       df_table.loc[model, 'recall'],
                       df_table.loc[model, 'f1']],
                    theta=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                    fill='toself',
                    name=model
                ))
            
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                height=500,
                title="Multi-Metric Radar Comparison"
            )
            st.plotly_chart(fig_radar, use_container_width=True)
    else:
        st.warning("⚠️ No evaluation metrics found. Run: `python src/evaluate.py`")

    # Confidence charts for the most recently analyzed review.
    # These are kept on this page so Analysis stays focused on predictions.
    if st.session_state.results:
        latest = st.session_state.results[-1]
        base_prob = latest.get("baseline_p_pos")
        nb_prob = latest.get("nb_p_pos")
        base_pred = latest.get("baseline_label")
        nb_pred = latest.get("nb_label")
        llm_label = latest.get("llm_label")

        st.divider()
        st.markdown("### 📊 Latest Review — Confidence Visualization")
        st.caption("These charts show the probabilities from your most recently analyzed review.")

        if base_prob is not None or nb_prob is not None:
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                # Show the baseline probability as a gauge when available;
                # otherwise show the Naive Bayes probability.
                gauge_prob = base_prob if base_prob is not None else nb_prob
                gauge_name = "Baseline" if base_prob is not None else "Naive Bayes"
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=gauge_prob,
                    title={"text": f"{gauge_name} Positive Probability"},
                    number={"valueformat": ".1%"},
                    gauge={
                        "axis": {"range": [0, 1]},
                        "bar": {"color": "#4CAF50" if gauge_prob >= 0.5 else "#F44336"},
                        "steps": [
                            {"range": [0, 0.5], "color": "#ffebee"},
                            {"range": [0.5, 1], "color": "#e8f5e9"}
                        ]
                    }
                ))
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)

            with chart_col2:
                confidence_rows = []
                if base_prob is not None:
                    confidence_rows.append({"Model": "Baseline", "Positive probability": base_prob, "Sentiment": base_pred})
                if nb_prob is not None:
                    confidence_rows.append({"Model": "Naive Bayes", "Positive probability": nb_prob, "Sentiment": nb_pred})
                if confidence_rows:
                    confidence_df = pd.DataFrame(confidence_rows)
                    fig_conf = px.bar(
                        confidence_df,
                        x="Model",
                        y="Positive probability",
                        color="Sentiment",
                        color_discrete_map={"POSITIVE": "#4CAF50", "NEGATIVE": "#F44336"},
                        title="Positive Probability by Model",
                        range_y=[0, 1]
                    )
                    fig_conf.update_layout(height=300, yaxis_tickformat=".0%")
                    st.plotly_chart(fig_conf, use_container_width=True)
        else:
            st.info("No probability scores are available for the latest review. Run Baseline or Naive Bayes in Analysis to generate confidence charts.")

        # Keep the prediction radar here as requested. The GPT value is a
        # label encoding (positive=1, negative=0), not an LLM confidence score.
        if base_prob is not None and nb_prob is not None:
            st.markdown("### 🎯 Latest Review — Model Prediction Radar")
            radar_values = [base_prob, nb_prob]
            radar_labels = ["Baseline", "Naive Bayes"]
            if llm_label in ("POSITIVE", "NEGATIVE"):
                radar_values.append(1.0 if llm_label == "POSITIVE" else 0.0)
                radar_labels.append("GPT label (encoded)")

            fig_prediction_radar = go.Figure()
            fig_prediction_radar.add_trace(go.Scatterpolar(
                r=radar_values,
                theta=radar_labels,
                fill="toself",
                name="Positive probability / encoded label"
            ))
            fig_prediction_radar.update_layout(
                polar={"radialaxis": {"visible": True, "range": [0, 1]}},
                showlegend=True,
                height=400
            )
            st.plotly_chart(fig_prediction_radar, use_container_width=True)

elif page == "📁 Batch Analysis":
    st.markdown('<h1 class="main-header">📁 Batch Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Analyze multiple reviews at once</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV with reviews", type=["csv"])

    if uploaded_file:
        try:
            df_batch = pd.read_csv(uploaded_file)
            if df_batch.empty:
                st.warning("The uploaded CSV is empty.")
            else:
                st.write(f"📊 Found **{len(df_batch):,} rows** and {len(df_batch.columns)} columns.")
                st.dataframe(df_batch.head(), use_container_width=True)
                review_col = st.selectbox("Select the column containing reviews", df_batch.columns.tolist())
                if st.button("🚀 Run Batch Analysis", type="primary"):
                    valid = df_batch[review_col].dropna().astype(str)
                    if valid.empty:
                        st.error("The selected column has no review text.")
                    elif BASE_TFIDF is None or BASE_LR is None:
                        st.error("Logistic Regression model files are missing. Train/load the baseline model first.")
                    else:
                        batch_rows = []
                        progress = st.progress(0, text="Analyzing reviews...")
                        for i, (original_index, review) in enumerate(valid.items(), start=1):
                            x_lr = BASE_TFIDF.transform([review])
                            p_lr = safe_probability(BASE_LR, x_lr)
                            lr_label = "POSITIVE" if p_lr is not None and p_lr >= 0.5 else "NEGATIVE"
                            p_nb, nb_label = None, "N/A"
                            if HAS_NB and NB_VEC is not None and NB_MODEL is not None:
                                x_nb = NB_VEC.transform([review])
                                p_nb = safe_probability(NB_MODEL, x_nb)
                                raw_nb = NB_MODEL.predict(x_nb)[0]
                                nb_label = "POSITIVE" if raw_nb == 1 else "NEGATIVE"
                            batch_rows.append({
                                "row_number": original_index + 1,
                                "review": review,
                                "word_count": len(review.split()),
                                "logistic_regression": lr_label,
                                "lr_positive_probability": p_lr,
                                "naive_bayes": nb_label,
                                "nb_positive_probability": p_nb,
                                "models_agree": (lr_label == nb_label) if nb_label != "N/A" else None
                            })
                            progress.progress(i / len(valid), text=f"Analyzed {i:,} of {len(valid):,}")
                        progress.empty()
                        df_results = pd.DataFrame(batch_rows)
                        st.session_state["last_batch_results"] = df_results
                        positive_pct = (df_results["logistic_regression"] == "POSITIVE").mean() * 100
                        k1, k2, k3 = st.columns(3)
                        k1.metric("Processed reviews", f"{len(df_results):,}")
                        k2.metric("Positive (Logistic Regression)", f"{positive_pct:.1f}%")
                        if "models_agree" in df_results and df_results["models_agree"].notna().any():
                            k3.metric("LR / NB agreement", f"{df_results['models_agree'].mean():.1%}")
                        st.subheader("Batch sentiment distribution")
                        counts = df_results["logistic_regression"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
                        fig = px.pie(counts, names="Sentiment", values="Reviews", hole=0.45)
                        st.plotly_chart(fig, use_container_width=True)
                        st.subheader("Prediction results")
                        st.dataframe(df_results, use_container_width=True, hide_index=True)
                        st.download_button(
                            "⬇️ Download full batch results",
                            df_results.to_csv(index=False),
                            "movie_review_batch_results.csv",
                            mime="text/csv"
                        )
        except Exception as exc:
            st.error(f"Could not read or analyze this CSV: {exc}")

elif page == "🔎 Sentiment Insights":
    st.markdown('<h1 class="main-header">🔎 Sentiment Insights</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explore patterns in the reviews analyzed during this session</p>', unsafe_allow_html=True)
    if not st.session_state.results:
        st.info("Analyze some reviews first. Your session results will appear here.")
    else:
        insight_df = pd.DataFrame(st.session_state.results)
        label_column = st.selectbox(
            "Choose the model whose predictions you want to explore",
            [c for c in ["baseline_label", "nb_label", "llm_label"] if c in insight_df.columns],
            format_func=lambda c: {"baseline_label": "Logistic Regression", "nb_label": "Naive Bayes", "llm_label": "GPT LLM"}.get(c, c)
        )
        valid_labels = insight_df[label_column].dropna()
        valid_labels = valid_labels[valid_labels.isin(["POSITIVE", "NEGATIVE"])]
        if not valid_labels.empty:
            distribution = valid_labels.value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(px.pie(distribution, names="Sentiment", values="Reviews", hole=0.5, title="Sentiment split"), use_container_width=True)
            with col2:
                st.plotly_chart(px.bar(distribution, x="Sentiment", y="Reviews", color="Sentiment", title="Review count"), use_container_width=True)
        # Compare predictions where at least two model labels exist
        compare_cols = [c for c in ["baseline_label", "nb_label", "llm_label"] if c in insight_df.columns]
        if len(compare_cols) >= 2:
            st.subheader("Where models disagree")
            def agreement_count(row):
                labels = [row[c] for c in compare_cols if row[c] in ("POSITIVE", "NEGATIVE")]
                return len(set(labels)) > 1
            disagreement = insight_df[insight_df.apply(agreement_count, axis=1)]
            if disagreement.empty:
                st.success("No disagreements found among the available model predictions in this session.")
            else:
                st.warning(f"{len(disagreement)} review(s) received different predictions.")
                st.dataframe(disagreement[["review"] + compare_cols], use_container_width=True, hide_index=True)
        st.subheader("Most frequent words")
        all_text = " ".join(insight_df["review"].dropna().astype(str)).lower()
        tokens = re.findall(r"\b[a-z]{3,}\b", all_text)
        stop_words = {"the", "and", "was", "for", "that", "this", "with", "but", "you", "not", "are", "its", "have", "had", "from", "they", "movie", "film", "one", "all", "very", "too", "just", "were", "their", "what", "when", "would", "could"}
        frequencies = pd.Series([t for t in tokens if t not in stop_words]).value_counts().head(15)
        if not frequencies.empty:
            freq_df = frequencies.rename_axis("Word").reset_index(name="Frequency")
            st.plotly_chart(px.bar(freq_df, x="Frequency", y="Word", orientation="h", title="Common words in analyzed reviews"), use_container_width=True)
        else:
            st.info("Not enough text to calculate word frequencies.")

elif page == "ℹ️ About":
    st.markdown('<h1 class="main-header">ℹ️ About This Project</h1>', unsafe_allow_html=True)
    st.markdown("### AI-Powered Movie Review Sentiment Analysis")
    st.write("This application explores how different approaches classify movie reviews as positive or negative. It is designed as an educational model-comparison tool.")
    st.markdown("#### Models currently supported")
    st.markdown("""
    - **Logistic Regression + TF-IDF:** classical supervised machine learning.
    - **Multinomial Naive Bayes + TF-IDF:** probabilistic classical machine learning (not a deep-learning model).
    - **GPT LLM:** prompt-based classification using the configured OpenAI model and API key.
    """)
    st.warning("Important: Naive Bayes is a classical machine-learning algorithm. Do not describe it as LSTM, CNN, or deep learning in your report.")
    st.markdown("#### Evaluation notes")
    st.write("Use the Model Comparison page to view saved evaluation metrics. Compare models on the same held-out test set before drawing conclusions. Prediction confidence values from different model families are not necessarily calibrated or directly comparable.")
    st.markdown("#### Project limitations")
    st.write("The current task is binary sentiment classification. Sarcasm, mixed opinions, domain shifts, and ambiguous reviews can cause errors. Batch and dashboard summaries describe the reviews analyzed in this session or uploaded by the user; they are not population-level estimates.")
