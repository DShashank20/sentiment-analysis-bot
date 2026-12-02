import os
import time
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
        'lstm_model': None,
        'llm_available': bool(os.getenv("OPENAI_API_KEY"))
    }
    
    if os.path.exists("models/tfidf_vec.pkl") and os.path.exists("models/tfidf_lr.pkl"):
        models['base_tfidf'] = joblib.load("models/tfidf_vec.pkl")
        models['base_lr'] = joblib.load("models/tfidf_lr.pkl")
    
    if os.path.exists("models/tfidf_vec_for_nb.pkl") and os.path.exists("models/nb_proxy.pkl"):
        models['nb_vec'] = joblib.load("models/tfidf_vec_for_nb.pkl")
        models['nb_model'] = joblib.load("models/nb_proxy.pkl")
        models['has_nb'] = True
    
    # Rebuild LSTM from the trained weights and vocabulary.
    lstm_weights_path = "models/lstm_sentiment.weights.h5"
    lstm_vocab_path = "models/lstm_vocabulary.csv"

    if os.path.exists(lstm_weights_path) and os.path.exists(lstm_vocab_path):
        try:
            import tensorflow as tf

            vocabulary = pd.read_csv(
                lstm_vocab_path,
                header=None,
                keep_default_na=False
            ).iloc[:, 0].astype(str).tolist()

            # TextVectorization reserves the empty padding token and [UNK]
            # automatically. Do not pass these reserved tokens to set_vocabulary.
            vocabulary = [
                word for word in vocabulary
                if word not in ("", "[UNK]")
            ]

            # Keep the vocabulary unique while preserving its original order.
            vocabulary = list(dict.fromkeys(vocabulary))

            vectorizer = tf.keras.layers.TextVectorization(
                max_tokens=20000,
                output_mode="int",
                output_sequence_length=250
            )
            vectorizer.set_vocabulary(vocabulary)

            lstm_model = tf.keras.Sequential([
                tf.keras.Input(shape=(), dtype=tf.string),
                vectorizer,
                tf.keras.layers.Embedding(
                    input_dim=20000, output_dim=128, mask_zero=True
                ),
                tf.keras.layers.LSTM(64, dropout=0.3),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dropout(0.4),
                tf.keras.layers.Dense(1, activation="sigmoid")
            ])

            # Build layer variables before loading trained weights.
            lstm_model(tf.constant(["initialize model weights"]), training=False)
            lstm_model.load_weights(lstm_weights_path)
            models["lstm_model"] = lstm_model

        except Exception as exc:
            st.warning(f"LSTM weights/vocabulary could not be loaded: {exc}")
    else:
        st.info(
            "LSTM artifacts not found. Expected "
            "models/lstm_sentiment.weights.h5 and models/lstm_vocabulary.csv."
        )

    return models

models = load_models()
BASE_TFIDF, BASE_LR = models['base_tfidf'], models['base_lr']
NB_VEC, NB_MODEL, HAS_NB = models['nb_vec'], models['nb_model'], models['has_nb']
LSTM_MODEL = models['lstm_model']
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

def predict_lstm_sentiment(review: str):
    """Predict sentiment using the reconstructed trained LSTM."""
    if LSTM_MODEL is None:
        return None, None

    import tensorflow as tf

    started = time.time()
    prediction = LSTM_MODEL(
        tf.constant([str(review)], dtype=tf.string), training=False
    )
    probability = float(np.asarray(prediction).reshape(-1)[0])
    latency = time.time() - started

    label = "POSITIVE" if probability >= 0.5 else "NEGATIVE"
    confidence = probability if label == "POSITIVE" else 1.0 - probability
    return label, (probability, confidence, latency)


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
        ["📊 Analysis", "💬 Chatbot", "📈 Model Comparison", "📁 Batch Analysis"],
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

if page == "📊 Analysis":
    st.markdown('<h1 class="main-header">🎬 Sentiment Analysis Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Compare traditional ML, a trained LSTM neural network, and an LLM</p>', unsafe_allow_html=True)
    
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
            ["Baseline", "Naive Bayes", "LSTM", "LLM"],
            default=["Baseline", "Naive Bayes", "LSTM"]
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
                lstm_pred = None
                lstm_prob = None
                lstm_confidence = None
                lstm_latency = None
                llm_int = None
                llm_pred_label = "N/A"
                llm_info = "Not run"
                
                # Baseline Model
                if "Baseline" in selected_models:
                    progress_bar.progress(25, text="Running Baseline Model...")
                    if BASE_TFIDF is not None and BASE_LR is not None:
                        X = BASE_TFIDF.transform([text])
                        base_prob = float(BASE_LR.predict_proba(X)[0, 1])
                        base_pred = "POSITIVE" if base_prob >= 0.5 else "NEGATIVE"
                    else:
                        st.warning("⚠️ Baseline model not found. Run training first.")
                
                # Naive Bayes Model
                if "Naive Bayes" in selected_models:
                    progress_bar.progress(50, text="Running Naive Bayes...")
                    if HAS_NB and NB_VEC is not None and NB_MODEL is not None:
                        X_nb = NB_VEC.transform([text])
                        if hasattr(NB_MODEL, "predict_proba"):
                            nb_prob = float(NB_MODEL.predict_proba(X_nb)[0, 1])
                            nb_pred = "POSITIVE" if nb_prob >= 0.5 else "NEGATIVE"
                        else:
                            raw = NB_MODEL.predict(X_nb)[0]
                            nb_pred = "POSITIVE" if raw == 1 else "NEGATIVE"
                    else:
                        st.warning("⚠️ NB proxy not trained. Run training first.")
                
                # Trained LSTM neural network
                if "LSTM" in selected_models:
                    progress_bar.progress(65, text="Running trained LSTM model...")
                    if LSTM_MODEL is not None:
                        lstm_pred, lstm_details = predict_lstm_sentiment(text)
                        if lstm_details is not None:
                            lstm_prob, lstm_confidence, lstm_latency = lstm_details
                    else:
                        st.warning("LSTM model artifacts not found. Run: python app/train_lstm.py")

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
                cols = st.columns(4)
                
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
                    if lstm_pred:
                        css_class = "prediction-positive" if lstm_pred == "POSITIVE" else "prediction-negative"
                        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);"><h3>LSTM (Deep Learning)</h3><div class="{css_class}">{lstm_pred}</div><p>Confidence: {lstm_confidence:.2%}</p><p>Latency: {lstm_latency:.3f}s</p></div>', unsafe_allow_html=True)
                    elif "LSTM" in selected_models:
                        st.info("LSTM model unavailable — train it first")

                with cols[3]:
                    if "LLM" in selected_models:
                        css_class = "prediction-positive" if llm_pred_label == "POSITIVE" else "prediction-negative" if llm_pred_label == "NEGATIVE" else ""
                        st.markdown(f'<div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);"><h3>LLM (GPT)</h3><div class="{css_class}">{llm_pred_label}</div><p>{llm_info}</p></div>', unsafe_allow_html=True)
                    else:
                        st.info("❌ Not selected")
                
                # Interactive Charts
                st.markdown("### 📊 Confidence Visualization")
                
                if base_prob is not None or nb_prob is not None or lstm_prob is not None:
                    col_chart1, col_chart2 = st.columns(2)
                    
                    with col_chart1:
                        # Gauge Chart
                        fig_gauge = go.Figure()
                        if base_prob is not None:
                            fig_gauge.add_trace(go.Indicator(
                                mode="gauge+number",
                                value=base_prob,
                                domain={'x': [0, 1], 'y': [0, 1]},
                                title={'text': "Baseline Confidence", 'font': {'size': 16}},
                                gauge={'axis': {'range': [0, 1]},
                                       'bar': {'color': "#4CAF50" if base_prob >= 0.5 else "#F44336"},
                                       'steps': [
                                           {'range': [0, 0.5], 'color': "#ffebee"},
                                           {'range': [0.5, 1], 'color': "#e8f5e9"}
                                       ]}
                            ))
                        fig_gauge.update_layout(height=300)
                        st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    with col_chart2:
                        # Bar Chart Comparison
                        conf_data = []
                        if base_prob is not None:
                            conf_data.append({'Model': 'Baseline', 'Confidence': base_prob, 'Sentiment': base_pred})
                        if nb_prob is not None:
                            conf_data.append({'Model': 'Naive Bayes', 'Confidence': nb_prob, 'Sentiment': nb_pred})
                        if lstm_prob is not None:
                            conf_data.append({'Model': 'LSTM', 'Confidence': lstm_prob, 'Sentiment': lstm_pred})
                        
                        if conf_data:
                            df_conf = pd.DataFrame(conf_data)
                            fig_bar = px.bar(df_conf, x='Model', y='Confidence', color='Sentiment',
                                           color_discrete_map={'POSITIVE': '#4CAF50', 'NEGATIVE': '#F44336'},
                                           title="Model Confidence Comparison")
                            fig_bar.update_layout(height=300)
                            st.plotly_chart(fig_bar, use_container_width=True)
                
                # Radar Chart for all three models
                if base_prob is not None and nb_prob is not None:
                    st.markdown("### 🎯 Model Comparison Radar")
                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[base_prob, nb_prob, llm_int if llm_int is not None else 0.5],
                        theta=['Baseline', 'Naive Bayes', 'LLM'],
                        fill='toself',
                        name='Positive Probability',
                        line=dict(color='#4CAF50', width=3)
                    ))
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                        showlegend=True,
                        height=400
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)
                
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
                    "deep_label": nb_pred,
                    "deep_p_pos": nb_prob,
                    "lstm_label": lstm_pred,
                    "lstm_p_positive": lstm_prob,
                    "lstm_confidence": lstm_confidence,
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
                    st.metric("Baseline", f"{result['baseline_label']} ({result['baseline_p_pos']:.2%})" if result['baseline_p_pos'] else "N/A")
                    st.metric("Naive Bayes", f"{result['deep_label']} ({result['deep_p_pos']:.2%})" if result['deep_p_pos'] else "N/A")
                    st.metric("LSTM", result.get("lstm_label") or "N/A")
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

elif page == "💬 Chatbot":
    st.markdown('<h1 class="main-header">💬 AI Sentiment Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Chat with AI about movies and sentiment analysis</p>', unsafe_allow_html=True)
    
    if not LLM_AVAILABLE:
        st.error("❌ LLM is disabled. Add OPENAI_API_KEY to enable chatbot.")
    else:
        # Chat display with better visibility
        chat_container = st.container()
        with chat_container:
            if st.session_state.chat_history:
                for i, turn in enumerate(st.session_state.chat_history):
                    # User message - Purple gradient
                    st.markdown(f"""
                    <div style="margin: 1rem 0;">
                        <div class="chat-label user-label">👤 You</div>
                        <div class="user-message">{turn['user']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Bot message - Teal gradient
                    st.markdown(f"""
                    <div style="margin: 1rem 0;">
                        <div class="chat-label bot-label">🤖 Assistant</div>
                        <div class="bot-message">{turn['bot']}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("💬 Start a conversation about movies or sentiment analysis!")
        
        st.divider()
        
        # Chat input
        col_chat1, col_chat2 = st.columns([5, 1])
        with col_chat1:
            user_msg = st.text_input(
                "Type your message...", 
                placeholder="Ask about movie sentiment, recommendations, or analysis...", 
                key="chat_input",
                label_visibility="collapsed"
            )
        with col_chat2:
            send_btn = st.button("Send", type="primary", use_container_width=True)
        
        if send_btn and user_msg.strip():
            with st.spinner("🤔 Assistant is thinking..."):
                reply = call_llm_chat(user_msg.strip(), st.session_state.chat_history)
                st.session_state.chat_history.append({"user": user_msg.strip(), "bot": reply})
                st.rerun()
        
        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

elif page == "📈 Model Comparison":
    st.markdown('<h1 class="main-header">📈 Model Performance</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Compare accuracy, precision, recall, and F1-score</p>', unsafe_allow_html=True)
    
    metrics = {}
    
    def load_metric_csv(path, model_name):
        if os.path.exists(path):
            metrics[model_name] = pd.read_csv(path)
        else:
            metrics[model_name] = None

    load_metric_csv("results/baseline_eval.csv", "Baseline (TF-IDF + LR)")
    load_metric_csv("results/deep_eval.csv", "Naive Bayes")
    load_metric_csv("results/lstm_eval.csv", "LSTM (trained)")
    load_metric_csv("results/llm_eval_summary.csv", "LLM (GPT)")

    rows = []
    for model_name, df_m in metrics.items():
        if df_m is None or df_m.empty:
            continue

        row = {"Model": model_name}

        # Accept both long (metric,value) and wide evaluation CSV formats.
        if {"metric", "value"}.issubset(df_m.columns):
            for _, metric_row in df_m.iterrows():
                metric_name = str(metric_row["metric"]).strip().lower()
                if metric_name == "f1_score":
                    metric_name = "f1"
                if metric_name in ["accuracy", "precision", "recall", "f1"]:
                    row[metric_name] = pd.to_numeric(
                        metric_row["value"], errors="coerce"
                    )
        else:
            source_row = df_m.iloc[0]
            for metric_name in ["accuracy", "precision", "recall"]:
                if metric_name in df_m.columns:
                    row[metric_name] = pd.to_numeric(
                        source_row[metric_name], errors="coerce"
                    )
            f1_column = "f1" if "f1" in df_m.columns else "f1_score"
            if f1_column in df_m.columns:
                row["f1"] = pd.to_numeric(
                    source_row[f1_column], errors="coerce"
                )

        if len(row) > 1:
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

elif page == "📁 Batch Analysis":
    st.markdown('<h1 class="main-header">📁 Batch Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Analyze multiple reviews at once</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload CSV with reviews", type=['csv'])
    
    if uploaded_file:
        df_batch = pd.read_csv(uploaded_file)
        st.write(f"📊 Found {len(df_batch)} reviews")
        st.dataframe(df_batch.head())
        
        review_col = st.selectbox("Select review column", df_batch.columns.tolist())
        
        if st.button("🚀 Run Batch Analysis", type="primary"):
            progress_bar = st.progress(0)
            results_batch = []
            
            for i, review in enumerate(df_batch[review_col]):
                if pd.notna(review):
                    # Quick analysis
                    if BASE_TFIDF is not None and BASE_LR is not None:
                        X = BASE_TFIDF.transform([str(review)])
                        prob = float(BASE_LR.predict_proba(X)[0, 1])
                        pred = "POSITIVE" if prob >= 0.5 else "NEGATIVE"
                    else:
                        pred, prob = "N/A", None
                    
                    results_batch.append({
                        'review': review[:100],
                        'prediction': pred,
                        'confidence': prob
                    })
                
                progress_bar.progress((i + 1) / len(df_batch))
            
            if results_batch:
                df_results = pd.DataFrame(results_batch)
                st.success("✅ Batch analysis complete!")
                st.dataframe(df_results)
                
                st.download_button(
                    "⬇️ Download Results",
                    df_results.to_csv(index=False),
                    "batch_analysis_results.csv",
                    mime="text/csv"
                )