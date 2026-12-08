import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import streamlit as st

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CineSense | Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
)

# =====================================================
# 2. PROJECT PATH AND MODEL
# =====================================================

APP_FILE = Path(__file__).resolve()
BASE_DIR = APP_FILE.parents[1] if len(APP_FILE.parents) > 1 else APP_FILE.parent

for candidate_dir in (BASE_DIR, BASE_DIR / "src", APP_FILE.parent):
    if candidate_dir.exists() and str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

try:
    from preprocessing import clean_text
except ImportError as exc:
    st.error(
        f"Could not import `clean_text` from `preprocessing.py`: {exc}. "
        f"Checked paths: {BASE_DIR}, {BASE_DIR / 'src'}, {APP_FILE.parent}"
    )
    st.stop()


def normalize_label(raw_label) -> str:
    val = str(raw_label).strip().lower()
    if val in {"1", "pos", "positive", "true"}:
        return "positive"
    if val in {"0", "neg", "negative", "false"}:
        return "negative"
    return val


def clamp_progress(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


@st.cache_resource
def load_model():
    candidate_paths = [
        BASE_DIR / "models" / "sentiment_model.pkl",
        APP_FILE.parent / "models" / "sentiment_model.pkl",
        BASE_DIR / "sentiment_model.pkl",
    ]
    for model_path in candidate_paths:
        if model_path.exists():
            return joblib.load(model_path)
    raise FileNotFoundError(
        "Could not find `sentiment_model.pkl`. Checked: "
        + ", ".join(str(p) for p in candidate_paths)
    )


try:
    model = load_model()
except Exception as exc:
    st.error(f"Model loading error: {exc}")
    st.stop()

# =====================================================
# 3. SESSION STATE
# =====================================================

st.session_state.setdefault("review_input", "")
st.session_state.setdefault("prediction_result", None)
st.session_state.setdefault("history", [])


def clear_review():
    st.session_state.review_input = ""
    st.session_state.prediction_result = None


def reset_result():
    st.session_state.prediction_result = None


def clear_history():
    st.session_state.history = []


# =====================================================
# 4. CUSTOM CSS AND ANIMATIONS
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #F8FAFC;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

header {
    visibility: hidden;
}

h1, h2, h3, p, label {
    color: #F8FAFC;
}

/* HERO SECTION */
.hero {
    background: linear-gradient(120deg, #172554, #312E81, #581C87);
    padding: 38px;
    border-radius: 20px;
    margin-bottom: 28px;
    border: 1px solid #4338CA;
    animation: fadeIn 0.8s ease;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: white;
    margin-bottom: 10px;
}

.hero-subtitle {
    font-size: 16px;
    color: #DDD6FE;
    line-height: 1.8;
}

/* SECTION HEADINGS */
.section-title {
    font-size: 24px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
    color: #F8FAFC;
}

/* INFORMATION CARDS */
.info-card {
    background: #172033;
    border: 1px solid #29364D;
    border-radius: 15px;
    padding: 22px;
    min-height: 115px;
}

.card-label {
    color: #A5B4FC;
    font-size: 13px;
    margin-bottom: 12px;
}

.card-value {
    color: #FFFFFF;
    font-size: 23px;
    font-weight: 700;
}

/* TEXT AREA */
.stTextArea textarea {
    background-color: #172033 !important;
    color: #FFFFFF !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}

.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}

/* BUTTONS */
.stButton button {
    background: linear-gradient(90deg, #6366F1, #9333EA);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
    transition: all 0.3s ease;
}

.stButton button:hover {
    background: linear-gradient(90deg, #4F46E5, #7E22CE);
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 5px 20px #6366F155;
}

/* ANALYZING PANEL */
.analyze-panel {
    background: linear-gradient(120deg, #172554, #312E81, #581C87);
    border: 1px solid #818CF8;
    border-radius: 18px;
    padding: 30px;
    margin-top: 25px;
    text-align: center;
    overflow: hidden;
    animation: fadeIn 0.4s ease;
}

.ai-icon {
    font-size: 42px;
    animation: pulseGlow 1.2s infinite;
}

.analyze-title {
    font-size: 23px;
    font-weight: 800;
    color: white;
    margin-top: 12px;
}

.analyze-message {
    color: #DDD6FE;
    font-size: 14px;
    margin-top: 8px;
}

/* SCANNING BAR */
.scan-track {
    width: 100%;
    height: 7px;
    background: #312E81;
    border-radius: 20px;
    margin-top: 24px;
    overflow: hidden;
}

.scan-line {
    width: 35%;
    height: 100%;
    border-radius: 20px;
    background: linear-gradient(90deg, #818CF8, #F0ABFC, #FFFFFF);
    animation: scanning 1.2s ease-in-out infinite;
}

/* LOADING DOTS */
.loading-dots span {
    display: inline-block;
    font-size: 25px;
    color: #E9D5FF;
    animation: dotBounce 1s infinite;
}

.loading-dots span:nth-child(2) {
    animation-delay: 0.2s;
}

.loading-dots span:nth-child(3) {
    animation-delay: 0.4s;
}

/* RESULT CARDS */
.result-card {
    padding: 25px;
    border-radius: 16px;
    margin-top: 15px;
    margin-bottom: 18px;
    animation: fadeInUp 0.8s ease;
}

.positive-card {
    background: #102D26;
    border: 1px solid #16A34A;
}

.negative-card {
    background: #351B27;
    border: 1px solid #E11D48;
}

.result-heading {
    color: white;
    font-size: 27px;
    font-weight: 800;
}

.result-description {
    color: #CBD5E1;
    font-size: 15px;
    margin-top: 10px;
}

/* CONFIDENCE CARD */
.confidence-card {
    background: #172033;
    border: 1px solid #29364D;
    border-radius: 15px;
    padding: 25px;
    animation: fadeInUp 0.9s ease;
}

.confidence-number {
    color: #FFFFFF;
    font-size: 35px;
    font-weight: 800;
}

/* PROGRESS BARS */
div[data-testid="stProgressBar"] > div {
    background-color: #334155;
    border-radius: 20px;
}

div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #6366F1, #A855F7, #EC4899);
    border-radius: 20px;
}

/* HISTORY CARD */
.history-card {
    background: #172033;
    border: 1px solid #29364D;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
    animation: fadeInUp 0.5s ease;
}

.history-positive {
    color: #4ADE80;
    font-weight: 700;
}

.history-negative {
    color: #FB7185;
    font-weight: 700;
}

.history-review {
    color: #CBD5E1;
    font-size: 14px;
}

/* ANIMATIONS */
@keyframes scanning {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(310%); }
}

@keyframes pulseGlow {
    0%, 100% { transform: scale(0.95); opacity: 0.65; }
    50% { transform: scale(1.12); opacity: 1; }
}

@keyframes dotBounce {
    0%, 60%, 100% { transform: translateY(0); }
    30% { transform: translateY(-10px); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(22px); }
    to { opacity: 1; transform: translateY(0); }
}

/* FOOTER */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding: 30px;
    border-top: 1px solid #29364D;
    margin-top: 45px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 5. HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">🎬 CineSense</div>
    <div class="hero-subtitle">
        AI-Powered Movie Review Sentiment Analysis<br>
        Discover the emotion behind every movie review.<br>
        Analyze movie opinions with Machine Learning.
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# 6. MODEL INFORMATION
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="card-label">🤖 MACHINE LEARNING</div>
        <div class="card-value">Logistic Regression</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="card-label">🧠 FEATURE EXTRACTION</div>
        <div class="card-value">TF-IDF</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="card-label">📊 PREDICTION TYPES</div>
        <div class="card-value">Positive / Negative</div>
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# 7. REVIEW INPUT
# =====================================================

st.markdown('<div class="section-title">✍️ Analyze Your Movie Review</div>', unsafe_allow_html=True)

review = st.text_area(
    "Enter your movie review",
    height=170,
    placeholder="Example: This movie was fantastic. The acting and story were excellent!",
    key="review_input",
    on_change=reset_result,
)

word_count = len(review.split())
character_count = len(review)

stat1, stat2 = st.columns(2)

with stat1:
    st.caption(f"📝 Total Words: {word_count}")

with stat2:
    st.caption(f"🔠 Total Characters: {character_count}")

# =====================================================
# 8. ACTION BUTTONS
# =====================================================

btn1, btn2 = st.columns([2, 1])

with btn1:
    analyze = st.button("🔍 Analyze Sentiment", use_container_width=True)

with btn2:
    st.button("🗑️ Clear Review", use_container_width=True, on_click=clear_review)

# =====================================================
# 9. AI ANALYZING ANIMATION AND PREDICTION
# =====================================================

if analyze:
    if not review.strip():
        st.warning("Please enter a movie review first.")
    else:
        try:
            cleaned_review = str(clean_text(review) or "")
        except Exception as exc:
            st.error(f"Text cleaning failed: {exc}")
            cleaned_review = ""

        if not cleaned_review.strip():
            st.warning("Please enter a meaningful movie review.")
        else:
            animation_placeholder = st.empty()
            animation_placeholder.markdown("""
            <div class="analyze-panel">
                <div class="ai-icon">🧠</div>
                <div class="analyze-title">CineSense AI is Analyzing...</div>
                <div class="analyze-message">Processing your review and extracting text features.</div>
                <div class="loading-dots"><span>●</span><span>●</span><span>●</span></div>
                <div class="scan-track"><div class="scan-line"></div></div>
            </div>
            """, unsafe_allow_html=True)

            time.sleep(1.5)

            try:
                raw_prediction = model.predict([cleaned_review])[0]
                prediction = normalize_label(raw_prediction)

                class_probabilities = {}
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([cleaned_review])[0]
                    for label, prob in zip(model.classes_, probabilities):
                        norm_label = normalize_label(label)
                        class_probabilities[norm_label] = (
                            class_probabilities.get(norm_label, 0.0) + float(prob)
                        )
                    confidence = float(max(probabilities)) * 100.0
                else:
                    confidence = 100.0
                    class_probabilities[prediction] = 1.0

                st.session_state.prediction_result = {
                    "prediction": prediction,
                    "confidence": confidence,
                    "probabilities": class_probabilities,
                }

                st.session_state.history.insert(0, {
                    "review": review,
                    "prediction": prediction,
                    "confidence": confidence,
                    "time": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
                })

                st.toast("Analysis completed successfully! 🎉")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
            finally:
                animation_placeholder.empty()

# =====================================================
# 10. DISPLAY PREDICTION RESULT
# =====================================================

result = st.session_state.prediction_result

if result:
    st.markdown("---")
    st.markdown('<div class="section-title">📊 Sentiment Analysis Result</div>', unsafe_allow_html=True)

    prediction = result["prediction"]
    confidence = result["confidence"]

    if prediction == "positive":
        st.markdown("""
        <div class="result-card positive-card">
            <div class="result-heading">😊 Positive Movie Review</div>
            <div class="result-description">
                The model predicts that this review expresses a positive sentiment.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-card negative-card">
            <div class="result-heading">😞 Negative Movie Review</div>
            <div class="result-description">
                The model predicts that this review expresses a negative sentiment.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="confidence-card">
        <div class="card-label">🎯 PREDICTION CONFIDENCE</div>
        <div class="confidence-number">{confidence:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

    st.progress(clamp_progress(confidence / 100.0))

    st.markdown("### 📈 Sentiment Probability Breakdown")

    positive_probability = float(result["probabilities"].get("positive", 0.0))
    negative_probability = float(result["probabilities"].get("negative", 0.0))

    p1, p2 = st.columns(2)

    with p1:
        st.write("😊 Positive")
        st.progress(clamp_progress(positive_probability))
        st.write(f"{positive_probability * 100:.2f}%")

    with p2:
        st.write("😞 Negative")
        st.progress(clamp_progress(negative_probability))
        st.write(f"{negative_probability * 100:.2f}%")

    st.caption(
        "Note: Confidence represents the model's estimated "
        "probability, not a guarantee of prediction correctness."
    )

# =====================================================
# 11. PREDICTION HISTORY
# =====================================================

st.markdown("---")
st.markdown('<div class="section-title">📚 Prediction History</div>', unsafe_allow_html=True)

if st.session_state.history:
    st.write(f"Total reviews analyzed: {len(st.session_state.history)}")

    for index, item in enumerate(st.session_state.history):
        if item["prediction"] == "positive":
            sentiment_class = "history-positive"
            sentiment_text = "😊 Positive"
        else:
            sentiment_class = "history-negative"
            sentiment_text = "😞 Negative"

        safe_review = (
            item["review"]
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#x27;")
        )

        st.markdown(f"""
        <div class="history-card">
            <div>
                <b>Review {index + 1}</b>
                &nbsp; | &nbsp;
                <span class="{sentiment_class}">{sentiment_text}</span>
            </div>
            <br>
            <div class="history-review">{safe_review}</div>
            <br>
            <div class="card-label">
                Confidence: {item["confidence"]:.2f}%
                &nbsp; | &nbsp;
                Analyzed: {item["time"]}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.button("🗑️ Clear History", on_click=clear_history)
else:
    st.info("No prediction history yet. Analyze your first movie review!")

# =====================================================
# 12. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <strong>🎬 CineSense</strong>
    <p>Movie Review Sentiment Analysis</p>
    <p>Built with Python • Pandas • Scikit-learn • TF-IDF • Streamlit</p>
    <p>Machine Learning Project</p>
</div>
""", unsafe_allow_html=True)