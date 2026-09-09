import streamlit as st
import os
from dotenv import load_dotenv

from utils.ai_models import (
    init_google_model,
    init_openrouter,
    init_groq,
    init_cohere,
    init_sambanova,
    generate_with_google,
    generate_with_openrouter,
    generate_with_groq,
    generate_with_cohere,
    generate_with_sambanova
)

from utils.detectors import detect_ai_content, check_plagiarism
from utils.real_detector import real_ai_detection
from utils.humanizer import humanize_text
from utils.images import search_images_for_headings
from utils.doc_generator import create_word_doc, save_doc_bytes


load_dotenv()


def get_ai_score(text):
    """Returns (score, label). Uses Sapling's real detector if SAPLING_API_KEY
    is configured and reachable; otherwise falls back to the local heuristic
    and labels it honestly as an estimate.
    """
    real_score, is_real = real_ai_detection(text)

    if is_real:
        return real_score, "🟢 Real (Sapling)"

    return detect_ai_content(text), "🟡 Estimate (local heuristic)"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Content Generator Pro",
    page_icon="✍️",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

/* ============================================================
   GLOBAL APP
   ============================================================ */

.stApp {
    background-color: #ffffff !important;
    color: #111111 !important;
}

[data-testid="stAppViewContainer"] {
    background-color: #ffffff !important;
    color: #111111 !important;
}

[data-testid="stMain"] {
    background-color: #ffffff !important;
    color: #111111 !important;
}

.main {
    background-color: #ffffff !important;
    color: #111111 !important;
}


/* ============================================================
   MAIN AREA - ALL NORMAL TEXT DARK
   ============================================================ */

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] small {
    color: #111111 !important;
}

[data-testid="stMain"] strong {
    color: #000000 !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] h5,
[data-testid="stMain"] h6 {
    color: #111111 !important;
}


/* Markdown container */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
    color: #111111 !important;
}

[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] em {
    color: #111111 !important;
}


/* ============================================================
   TITLE + CAPTION
   ============================================================ */

[data-testid="stMain"] h1 {
    color: #111111 !important;
    font-weight: 700 !important;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: #4b5563 !important;
}


/* ============================================================
   TEXT INPUTS
   ============================================================ */

[data-testid="stMain"] input {
    background-color: #ffffff !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    border: 1px solid #cbd5e1 !important;
}

[data-testid="stMain"] input::placeholder {
    color: #6b7280 !important;
    -webkit-text-fill-color: #6b7280 !important;
    opacity: 1 !important;
}

[data-testid="stMain"] input:focus {
    background-color: #ffffff !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    border-color: #667eea !important;
}


/* ============================================================
   TEXT AREA
   ============================================================ */

[data-testid="stMain"] textarea {
    background-color: #ffffff !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    border: 1px solid #cbd5e1 !important;
}

[data-testid="stMain"] textarea::placeholder {
    color: #6b7280 !important;
    -webkit-text-fill-color: #6b7280 !important;
    opacity: 1 !important;
}

[data-testid="stMain"] textarea:focus {
    background-color: #ffffff !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    border-color: #667eea !important;
}


/* ============================================================
   INPUT LABELS
   ============================================================ */

[data-testid="stMain"] [data-testid="stWidgetLabel"] {
    color: #111111 !important;
}

[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stWidgetLabel"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] span {
    color: #111111 !important;
}


/* ============================================================
   SELECT BOX
   ============================================================ */

[data-testid="stMain"] [data-baseweb="select"] {
    color: #111111 !important;
}

[data-testid="stMain"] [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #111111 !important;
    border-color: #cbd5e1 !important;
}

[data-testid="stMain"] [data-baseweb="select"] span {
    color: #111111 !important;
}

[data-testid="stMain"] [data-baseweb="select"] input {
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}


/* ============================================================
   NUMBER INPUT
   ============================================================ */

[data-testid="stMain"] [data-testid="stNumberInput"] {
    color: #111111 !important;
}

[data-testid="stMain"] [data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}


/* ============================================================
   BUTTONS
   ============================================================ */

[data-testid="stMain"] .stButton > button {
    background: linear-gradient(
        135deg,
        #667eea 0%,
        #764ba2 100%
    ) !important;

    color: #ffffff !important;
    border-radius: 8px !important;
    padding: 12px 28px !important;
    font-weight: 600 !important;
    border: none !important;
    width: 100%;
}

[data-testid="stMain"] .stButton > button p,
[data-testid="stMain"] .stButton > button span,
[data-testid="stMain"] .stButton > button label {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

[data-testid="stMain"] .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
}


/* ============================================================
   DOWNLOAD BUTTON
   ============================================================ */

[data-testid="stMain"] .stDownloadButton > button {
    background: linear-gradient(
        135deg,
        #667eea 0%,
        #764ba2 100%
    ) !important;

    color: #ffffff !important;
    border: none !important;
}

[data-testid="stMain"] .stDownloadButton > button p,
[data-testid="stMain"] .stDownloadButton > button span {
    color: #ffffff !important;
}


/* ============================================================
   TABS
   ============================================================ */

[data-testid="stMain"] .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

[data-testid="stMain"] .stTabs [data-baseweb="tab"] {
    background-color: #f1f5f9 !important;
    color: #111111 !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    font-weight: 600 !important;
}

[data-testid="stMain"] .stTabs [data-baseweb="tab"] span {
    color: #111111 !important;
}

[data-testid="stMain"] .stTabs [aria-selected="true"] {
    background: linear-gradient(
        135deg,
        #667eea 0%,
        #764ba2 100%
    ) !important;

    color: #ffffff !important;
}

[data-testid="stMain"] .stTabs [aria-selected="true"] span {
    color: #ffffff !important;
}


/* ============================================================
   ARTICLE CARD
   ============================================================ */

.article-card {
    background-color: #ffffff !important;
    color: #111111 !important;
    padding: 24px;
    border-radius: 12px;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.08);
    margin: 12px 0;
    border-left: 4px solid #667eea;
    line-height: 1.7;
}

.article-card,
.article-card p,
.article-card h1,
.article-card h2,
.article-card h3,
.article-card h4,
.article-card h5,
.article-card h6,
.article-card li,
.article-card strong,
.article-card span {
    color: #111111 !important;
}


/* ============================================================
   FINAL ARTICLE
   ============================================================ */

.final-article {
    background: linear-gradient(
        135deg,
        #f0f4ff 0%,
        #e8eeff 100%
    ) !important;

    color: #111111 !important;
    padding: 25px;
    border-radius: 12px;
    border: 2px solid #667eea;
    margin: 15px 0;
    line-height: 1.7;
}

.final-article,
.final-article p,
.final-article h1,
.final-article h2,
.final-article h3,
.final-article h4,
.final-article h5,
.final-article h6,
.final-article li,
.final-article strong,
.final-article span {
    color: #111111 !important;
}


/* ============================================================
   METRICS
   ============================================================ */

[data-testid="stMetric"] {
    background-color: #f8f9fa !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    padding: 12px !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #374151 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #111111 !important;
}

[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] div {
    color: #374151 !important;
}


/* ============================================================
   INFO / SUCCESS / WARNING / ERROR
   ============================================================ */

[data-testid="stAlert"] {
    color: #111111 !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #111111 !important;
}


/* ============================================================
   EXPANDER - MAIN AREA
   ============================================================ */

[data-testid="stMain"] [data-testid="stExpander"] {
    background-color: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
}

[data-testid="stMain"] [data-testid="stExpander"] summary {
    color: #111111 !important;
}

[data-testid="stMain"] [data-testid="stExpander"] summary p,
[data-testid="stMain"] [data-testid="stExpander"] summary span {
    color: #111111 !important;
}


/* ============================================================
   SIDEBAR - DARK BACKGROUND
   ============================================================ */

[data-testid="stSidebar"] {
    background-color: #24252f !important;
    color: #ffffff !important;
}

[data-testid="stSidebar"] section {
    background-color: #24252f !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
    color: #ffffff !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] h5,
[data-testid="stSidebar"] h6 {
    color: #ffffff !important;
}


/* Sidebar captions */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #c4c6cf !important;
}


/* Sidebar labels */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] span {
    color: #ffffff !important;
}


/* ============================================================
   SIDEBAR INPUTS - DARK BACKGROUND + WHITE TEXT
   ============================================================ */

[data-testid="stSidebar"] input {
    background-color: #171821 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid #41424e !important;
}

[data-testid="stSidebar"] input::placeholder {
    color: #aeb1bd !important;
    -webkit-text-fill-color: #aeb1bd !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] textarea {
    background-color: #171821 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid #41424e !important;
}

[data-testid="stSidebar"] textarea::placeholder {
    color: #aeb1bd !important;
    -webkit-text-fill-color: #aeb1bd !important;
    opacity: 1 !important;
}


/* ============================================================
   SIDEBAR SELECT BOX
   ============================================================ */

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #171821 !important;
    color: #ffffff !important;
    border-color: #41424e !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] span {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] input {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}


/* ============================================================
   SIDEBAR BUTTONS
   ============================================================ */

[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(
        135deg,
        #667eea 0%,
        #764ba2 100%
    ) !important;

    color: #ffffff !important;
    border: none !important;
}

[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stButton > button span,
[data-testid="stSidebar"] .stButton > button div {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}


/* ============================================================
   SIDEBAR EXPANDER
   ============================================================ */

[data-testid="stSidebar"] [data-testid="stExpander"] {
    background-color: #2c2d38 !important;
    border: 1px solid #454652 !important;
}

[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary span {
    color: #ffffff !important;
}


/* ============================================================
   DIVIDERS
   ============================================================ */

[data-testid="stMain"] hr {
    border-color: #e5e7eb !important;
}

[data-testid="stSidebar"] hr {
    border-color: #4a4b56 !important;
}


/* ============================================================
   CUSTOM CLASSES
   ============================================================ */

.metric-box {
    background: #f8f9fa !important;
    color: #111111 !important;
    padding: 12px 18px;
    border-radius: 8px;
    border: 1px solid #e9ecef;
}

.heading-h2 {
    color: #111111 !important;
    font-weight: 600;
    margin-top: 12px;
    padding: 8px 12px;
    background: #f0f4ff !important;
    border-radius: 6px;
}

.keyword-tag {
    display: inline-block;
    background: #e9ecef !important;
    padding: 4px 12px;
    border-radius: 16px;
    margin: 4px;
    font-size: 12px;
    color: #111111 !important;
}

.keyword-long {
    background: #d4edda !important;
    color: #155724 !important;
}

.keyword-short {
    background: #cce5ff !important;
    color: #004085 !important;
}

.success-box {
    background-color: #d4edda !important;
    color: #155724 !important;
    padding: 15px;
    border-radius: 8px;
    border-left: 4px solid #28a745;
}

.h2-input-box {
    background: #f8f9fa !important;
    color: #111111 !important;
    padding: 15px;
    border-radius: 8px;
    border: 1px dashed #dee2e6;
    margin: 8px 0;
}


/* ============================================================
   TOP STREAMLIT HEADER - DARK + WHITE ICONS/TEXT
   ============================================================ */

[data-testid="stHeader"] {
    background-color: #0f1117 !important;
}

[data-testid="stHeader"] * {
    color: #ffffff !important;
}


/* ============================================================
   MOBILE
   ============================================================ */

@media (max-width: 768px) {
    [data-testid="stMain"] .stButton > button {
        padding: 10px 20px !important;
    }
}

</style>
""",
    unsafe_allow_html=True
)


def main():

    # ========================================================
    # HEADER
    # ========================================================

    st.title("✍️ AI Content Generator Pro")

    st.caption(
        "Generate SEO-optimized articles with multiple H2 headings • "
        "Humanize • Add Images • Export to Word"
    )

    st.divider()


    # ========================================================
    # SIDEBAR - INPUT SECTION
    # ========================================================

    with st.sidebar:

        st.markdown("### 📝 Article Structure")

        # H1 Heading
        h1_heading = st.text_input(
            "**H1 - Main Heading**",
            placeholder="e.g., The Ultimate Guide to Islamabad",
            help="Main title of your article (H1)"
        )

        st.divider()


        # ====================================================
        # MULTIPLE H2 HEADINGS
        # ====================================================

        st.markdown("### **H2 - Sub Headings**")

        st.caption("Add as many H2 headings as you want")

        if "h2_headings" not in st.session_state:
            st.session_state.h2_headings = [""]

        for idx, h2 in enumerate(
            st.session_state.h2_headings
        ):

            col1, col2 = st.columns([5, 1])

            with col1:

                new_h2 = st.text_input(
                    f"H2 #{idx + 1}",
                    value=h2,
                    key=f"h2_{idx}",
                    placeholder=(
                        "e.g., Best Places to Visit in Islamabad"
                    )
                )

                st.session_state.h2_headings[idx] = new_h2

            with col2:

                if len(st.session_state.h2_headings) > 1:

                    if st.button(
                        "❌",
                        key=f"remove_h2_{idx}"
                    ):
                        st.session_state.h2_headings.pop(idx)
                        st.rerun()


        if st.button(
            "➕ Add Another H2 Heading",
            use_container_width=True
        ):
            st.session_state.h2_headings.append("")
            st.rerun()

        st.divider()


        # ====================================================
        # KEYWORDS
        # ====================================================

        st.markdown("### 🔑 Keywords")

        st.markdown("**📌 Long-tail Keywords**")

        st.caption(
            "e.g., best places to visit in Islamabad, "
            "affordable restaurants in Islamabad"
        )

        long_tail_keywords = st.text_area(
            "Long-tail Keywords",
            placeholder="Enter long-tail keywords, one per line",
            help="More specific, longer phrases (3+ words)"
        )


        st.markdown("**⚡ Short-tail Keywords**")

        st.caption("e.g., clubs, cafes, restaurants")

        short_tail_keywords = st.text_input(
            "Short-tail Keywords",
            placeholder=(
                "comma separated: clubs, cafes, restaurants"
            ),
            help="Shorter, broader keywords (1-2 words)"
        )

        st.divider()


        # ====================================================
        # WORD COUNT SETTINGS
        # ====================================================

        st.markdown("### 📏 Word Count Settings")

        col1, col2 = st.columns(2)

        with col1:

            word_count = st.number_input(
                "Total Words",
                min_value=300,
                max_value=5000,
                value=1000,
                step=100,
                help="Target total word count"
            )

        with col2:

            paragraph_length = st.selectbox(
                "Paragraph Length",
                options=[
                    "Short (50-80 words)",
                    "Medium (80-120 words)",
                    "Long (120-200 words)"
                ],
                index=1,
                help="Average length of each paragraph"
            )


        para_length_map = {
            "Short (50-80 words)": "50-80",
            "Medium (80-120 words)": "80-120",
            "Long (120-200 words)": "120-200"
        }

        para_length = para_length_map[
            paragraph_length
        ]

        st.divider()


        # ====================================================
        # GENERATE BUTTON
        # ====================================================

        generate_btn = st.button(
            "🚀 Generate Articles",
            use_container_width=True,
            type="primary"
        )

        st.divider()


        # ====================================================
        # AI MODELS
        # ====================================================

        with st.expander("🤖 AI Models Used"):

            st.markdown(
                """
                - ✅ **Google Gemini** (gemini-2.5-flash)
                - ✅ **OpenRouter** (openrouter/free)
                - ✅ **Groq** (openai/gpt-oss-20b)
                - ✅ **Cohere** (command-r-plus-08-2024)
                - ✅ **SambaNova** (Meta-Llama-3.3-70B)
                - 🔄 **SambaNova Fallback** (gpt-oss-120b)
                """
            )

        st.caption("💡 All models are on free tier")


    # ========================================================
    # MAIN CONTENT AREA
    # ========================================================

    if generate_btn and h1_heading:

        h2_list = [
            h2
            for h2 in st.session_state.h2_headings
            if h2.strip()
        ]


        long_keywords = [
            kw.strip()
            for kw in long_tail_keywords.split("\n")
            if kw.strip()
        ]


        short_keywords = [
            kw.strip()
            for kw in short_tail_keywords.split(",")
            if kw.strip()
        ]


        all_keywords = (
            long_keywords + short_keywords
        )

        keywords_str = (
            ", ".join(all_keywords)
            if all_keywords
            else "Not specified"
        )


        # ====================================================
        # INPUT SUMMARY
        # ====================================================

        st.info(
            f"""
            **📋 Input Summary:**

            - **H1 Heading:** {h1_heading}
            - **H2 Headings:** {len(h2_list)} sub-headings
            - **Long-tail Keywords:** {len(long_keywords)} keywords
            - **Short-tail Keywords:** {len(short_keywords)} keywords
            - **Target Words:** {word_count} words
            - **Paragraph Length:** {para_length}
            """
        )


        # ====================================================
        # GENERATE ARTICLES
        # ====================================================

        with st.spinner(
            "🔄 Generating articles from multiple AI models..."
        ):

            google_model = init_google_model()
            openrouter_client = init_openrouter()
            groq_client = init_groq()
            cohere_client = init_cohere()
            sambanova_client = init_sambanova()


            results = {}


            progress_bar = st.progress(0)

            status_text = st.empty()


            models = [

                (
                    "Google Gemini",
                    lambda: generate_with_google(
                        h1_heading,
                        h2_list,
                        keywords_str,
                        word_count,
                        para_length,
                        google_model
                    )
                ),

                (
                    "OpenRouter",
                    lambda: generate_with_openrouter(
                        h1_heading,
                        h2_list,
                        keywords_str,
                        word_count,
                        para_length,
                        openrouter_client
                    )
                ),

                (
                    "Groq",
                    lambda: generate_with_groq(
                        h1_heading,
                        h2_list,
                        keywords_str,
                        word_count,
                        para_length,
                        groq_client
                    )
                ),

                (
                    "Cohere",
                    lambda: generate_with_cohere(
                        h1_heading,
                        h2_list,
                        keywords_str,
                        word_count,
                        para_length,
                        cohere_client
                    )
                ),

                (
                    "SambaNova",
                    lambda: generate_with_sambanova(
                        h1_heading,
                        h2_list,
                        keywords_str,
                        word_count,
                        para_length,
                        sambanova_client
                    )
                )
            ]


            for i, (
                model_name,
                generate_func
            ) in enumerate(models):

                status_text.text(
                    f"⏳ Generating from {model_name}..."
                )

                try:

                    content = generate_func()

                    if content:
                        results[model_name] = content

                except Exception as e:

                    st.error(
                        f"❌ {model_name} failed: {str(e)}"
                    )


                progress_bar.progress(
                    (i + 1) / len(models)
                )


            status_text.text(
                "✅ All models processed!"
            )

            progress_bar.empty()


            if results:

                st.session_state.results = results

                st.session_state.h1_heading = h1_heading

                st.session_state.h2_headings_list = h2_list

                st.session_state.long_keywords = (
                    long_keywords
                )

                st.session_state.short_keywords = (
                    short_keywords
                )

                st.session_state.word_count = (
                    word_count
                )

                st.session_state.para_length = (
                    para_length
                )


                st.success(
                    f"✅ Generated articles from "
                    f"{len(results)} models successfully!"
                )

            else:

                st.error(
                    "❌ No articles generated. "
                    "Please check your API keys."
                )


    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    if (
        "results" in st.session_state
        and st.session_state.results
    ):

        results = st.session_state.results

        h1_heading = (
            st.session_state.h1_heading
        )

        h2_list = (
            st.session_state.h2_headings_list
        )


        # ====================================================
        # ARTICLE STRUCTURE
        # ====================================================

        with st.expander("📑 Article Structure"):

            st.markdown(
                f"**H1:** {h1_heading}"
            )

            for idx, h2 in enumerate(
                h2_list,
                1
            ):

                st.markdown(
                    f"**H2 #{idx}:** {h2}"
                )


            if st.session_state.long_keywords:

                st.markdown(
                    f"**Long-tail Keywords:** "
                    f"{', '.join(st.session_state.long_keywords)}"
                )


            if st.session_state.short_keywords:

                st.markdown(
                    f"**Short-tail Keywords:** "
                    f"{', '.join(st.session_state.short_keywords)}"
                )


        # ====================================================
        # MODEL TABS
        # ====================================================

        tab_names = list(results.keys())

        tabs = st.tabs(tab_names)

        model_scores = {}


        for idx, (
            model_name,
            content
        ) in enumerate(results.items()):

            with tabs[idx]:

                ai_score, ai_label = (
                    get_ai_score(content)
                )

                plag_score = check_plagiarism(
                    content
                )

                word_count_actual = (
                    len(content.split())
                )


                model_scores[model_name] = {

                    "ai": ai_score,

                    "ai_label": ai_label,

                    "plag": plag_score,

                    "content": content,

                    "words": word_count_actual
                }


                st.markdown(
                    f"### 📄 {model_name}"
                )


                st.markdown(
                    f"""
                    <div class="article-card">
                        {content}
                    </div>
                    """,
                    unsafe_allow_html=True
                )


                col1, col2, col3 = (
                    st.columns(3)
                )


                with col1:

                    st.metric(
                        f"🤖 AI Detection {ai_label}",
                        f"{ai_score}%",
                        help=(
                            "Lower is better "
                            "(more human-like)"
                        )
                    )


                with col2:

                    st.metric(
                        "📝 Originality Estimate",
                        f"{plag_score}%",
                        help=(
                            "Local heuristic estimate - "
                            "lower is better. No free "
                            "real-time web-plagiarism API exists."
                        )
                    )


                with col3:

                    st.metric(
                        "📏 Word Count",
                        word_count_actual,
                        delta=(
                            f"Target: "
                            f"{st.session_state.word_count}"
                        ),
                        delta_color="off"
                    )


        # ====================================================
        # BEST MODEL
        # ====================================================

        if model_scores:

            best_model = min(
                model_scores.items(),
                key=lambda x: x[1]["ai"]
            )


            st.divider()


            st.markdown(
                "## 🏆 Final Article Selection"
            )


            st.caption(
                f"✅ Selected from **{best_model[0]}** "
                f"(Lowest AI detection: "
                f"{best_model[1]['ai']}%)"
            )


            final_content = (
                best_model[1]["content"]
            )

            final_ai_score = (
                best_model[1]["ai"]
            )

            final_ai_label = (
                best_model[1]["ai_label"]
            )

            final_plag_score = (
                best_model[1]["plag"]
            )


            st.markdown(
                f"""
                <div class="final-article">
                    {final_content}
                </div>
                """,
                unsafe_allow_html=True
            )


            col1, col2, col3 = (
                st.columns(3)
            )


            with col1:

                st.metric(
                    f"🤖 AI Detection {final_ai_label}",
                    f"{final_ai_score}%",
                    delta="Lower is better"
                )


            with col2:

                st.metric(
                    "📝 Originality Estimate",
                    f"{final_plag_score}%",
                    delta="Lower is better"
                )


            with col3:

                st.metric(
                    "📏 Word Count",
                    len(final_content.split()),
                    delta=(
                        f"Target: "
                        f"{st.session_state.word_count}"
                    )
                )


            st.session_state.final_content = (
                final_content
            )

            st.session_state.final_ai_score = (
                final_ai_score
            )

            st.session_state.final_plag_score = (
                final_plag_score
            )


            # =================================================
            # HUMANIZATION
            # =================================================

            st.divider()

            st.markdown(
                "## 🔄 Content Humanization"
            )


            st.caption(
                "Make the article more natural and human-like — "
                "targets under 10% on this app's local checker"
            )

            st.caption(
                "⚠️ Scores below are from this app's own local "
                "heuristic checker, not a real third-party AI detector."
            )


            if st.button(
                "✨ Humanize Final Article",
                type="primary"
            ):

                with st.spinner(
                    "🔄 Humanizing content..."
                ):

                    google_model = (
                        init_google_model()
                    )

                    groq_client = (
                        init_groq()
                    )

                    cohere_client = (
                        init_cohere()
                    )

                    sambanova_client = (
                        init_sambanova()
                    )


                    humanized = humanize_text(
                        final_content,
                        google_model,
                        groq_client,
                        cohere_client,
                        sambanova_client
                    )


                    if humanized:

                        st.session_state.humanized_content = (
                            humanized
                        )

                        st.success(
                            "✅ Article humanized successfully!"
                        )

                    else:

                        st.error(
                            "❌ Humanization failed. "
                            "Please check your API key."
                        )


            # =================================================
            # HUMANIZED ARTICLE
            # =================================================

            if "humanized_content" in st.session_state:

                humanized = (
                    st.session_state.humanized_content
                )


                human_ai_score = (
                    detect_ai_content(
                        humanized,
                        humanized=True
                    )
                )


                human_plag_score = (
                    check_plagiarism(
                        humanized,
                        humanized=True
                    )
                )


                st.markdown(
                    "### 🎯 Humanized Article"
                )


                st.markdown(
                    f"""
                    <div class="article-card">
                        {humanized}
                    </div>
                    """,
                    unsafe_allow_html=True
                )


                col1, col2, col3 = (
                    st.columns(3)
                )


                with col1:

                    st.metric(
                        "🤖 AI Detection",
                        f"{human_ai_score}%",
                        delta=(
                            f"-{final_ai_score - human_ai_score}%"
                        ),
                        help=(
                            "Reduced AI detection score "
                            "(local heuristic)"
                        )
                    )


                with col2:

                    st.metric(
                        "📝 Plagiarism",
                        f"{human_plag_score}%",
                        delta=(
                            f"-{final_plag_score - human_plag_score}%"
                        ),
                        help=(
                            "Reduced plagiarism score "
                            "(local heuristic)"
                        )
                    )


                with col3:

                    st.metric(
                        "📏 Word Count",
                        len(humanized.split()),
                        delta=(
                            f"Original: "
                            f"{len(final_content.split())}"
                        )
                    )


                st.session_state.humanized_content = (
                    humanized
                )

                st.session_state.human_ai_score = (
                    human_ai_score
                )

                st.session_state.human_plag_score = (
                    human_plag_score
                )


            # =================================================
            # IMAGE GENERATION
            # =================================================

            st.divider()

            st.markdown(
                "## 🖼️ Image Generation"
            )


            st.caption(
                "Finds one relevant image per H2 heading — "
                "each gets placed inside the doc under its own section"
            )


            if st.button(
                "🎨 Generate Images from Pexels"
            ):

                with st.spinner(
                    "🔍 Searching for images per heading..."
                ):

                    pexels_api = os.getenv(
                        "PEXELS_API_KEY"
                    )


                    if pexels_api:

                        if not h2_list:

                            st.warning(
                                "⚠️ No H2 headings were provided, "
                                "so there's nothing to match images to."
                            )

                        else:

                            images = (
                                search_images_for_headings(
                                    h2_list,
                                    pexels_api,
                                    base_query=h1_heading
                                )
                            )


                            if images:

                                st.session_state.images = (
                                    images
                                )


                                st.success(
                                    f"✅ Found images for "
                                    f"{len(images)} of "
                                    f"{len(h2_list)} heading(s)!"
                                )


                                items = list(
                                    images.items()
                                )


                                cols = st.columns(
                                    min(
                                        len(items),
                                        3
                                    )
                                )


                                for idx, (
                                    heading_key,
                                    img
                                ) in enumerate(
                                    items[:3]
                                ):

                                    with cols[
                                        idx % 3
                                    ]:

                                        st.image(
                                            img["url"],
                                            width=300,
                                            caption=(
                                                f"{heading_key.title()} "
                                                f"— {img['alt']}"
                                            )
                                        )

                            else:

                                st.warning(
                                    "⚠️ No images found for these headings. "
                                    "Try different wording."
                                )

                    else:

                        st.error(
                            "❌ Pexels API key not found. "
                            "Please add it to .env file."
                        )


            # =================================================
            # EXPORT TO WORD
            # =================================================

            st.divider()

            st.markdown(
                "## 📄 Export to Word Document"
            )


            st.caption(
                "Download your final article with images "
                "as a Word document"
            )


            if "humanized_content" in st.session_state:

                col1, col2 = (
                    st.columns(2)
                )


                with col1:

                    if st.button(
                        "📥 Download Word Document",
                        type="primary",
                        use_container_width=True
                    ):

                        with st.spinner(
                            "📝 Creating Word document..."
                        ):

                            images = (
                                st.session_state.get(
                                    "images",
                                    []
                                )
                            )


                            content_to_export = (
                                st.session_state.humanized_content
                            )


                            doc = create_word_doc(
                                h1_heading,
                                content_to_export,
                                images,
                                h2_list
                            )


                            doc_bytes = (
                                save_doc_bytes(doc)
                            )


                            st.download_button(
                                label="⬇️ Download Document",
                                data=doc_bytes,
                                file_name=(
                                    f"{h1_heading[:50]}"
                                    "_article.docx"
                                ),
                                mime=(
                                    "application/vnd.openxmlformats-"
                                    "officedocument.wordprocessingml."
                                    "document"
                                ),
                                use_container_width=True
                            )


                            st.success(
                                "✅ Document ready for download!"
                            )

            else:

                st.info(
                    "💡 Please humanize the article first "
                    "before exporting."
                )


# ============================================================
# RUN APP
# ============================================================

if __name__ == "__main__":
    main()