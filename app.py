"""
Streamlit Application – Group 16: NLP Model Benchmarking
Deploy on Streamlit Community Cloud
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import json
import joblib
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="NLP Model Benchmarking | Group 16",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Paths & helpers
# ----------------------------------------------------------------------
BASE = Path(__file__).parent

STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can't cannot could couldn't did didn't do does
doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's
whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s!?\'\"]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(text: str) -> str:
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


@st.cache_resource
def load_artefacts():
    tfidf = joblib.load(BASE / "tfidf_vectorizer.joblib")
    lr = joblib.load(BASE / "model_lr.joblib")
    svm = joblib.load(BASE / "model_svm.joblib")
    with open(BASE / "metrics.json") as f:
        metrics = json.load(f)
    return tfidf, lr, svm, metrics


@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "sentiment_data.csv")
    df["cleaned"] = df["sentence"].apply(clean_text)
    df["processed"] = df["cleaned"].apply(preprocess)
    df = df[df["processed"].str.len() > 0].reset_index(drop=True)
    return df


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
st.sidebar.title("Group 16")
st.sidebar.markdown("**NLP Model Benchmarking**")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    [
        "Overview & EDA",
        "Models & Evaluation",
        "Live Prediction",
        "Interpretation",
        "About the Project",
    ],
)

# ----------------------------------------------------------------------
# Load resources
# ----------------------------------------------------------------------
try:
    tfidf, lr, svm, metrics = load_artefacts()
    df = load_data()
except Exception as e:
    st.error(
        "Model artefacts not found. Please run `nlp_benchmark_analysis.py` first "
        "to generate tfidf_vectorizer.joblib, model_lr.joblib, model_svm.joblib and metrics.json."
    )
    st.stop()

# ----------------------------------------------------------------------
# PAGE 1 – Overview & EDA
# ----------------------------------------------------------------------
if page == "Overview & EDA":
    st.title("📊 NLP Model Benchmarking – Overview & Exploratory Analytics")
    st.markdown(
        """
        **Dataset**: UCI Sentiment Labelled Sentences  
        (Amazon product reviews + IMDb movie reviews + Yelp restaurant reviews)  
        **Task**: Binary sentiment classification (0 = Negative, 1 = Positive)  
        **Representation**: TF-IDF  
        **Models**: Logistic Regression vs Linear SVM
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Documents", len(df))
    col2.metric("Positive", int((df["label"] == 1).sum()))
    col3.metric("Negative", int((df["label"] == 0).sum()))
    col4.metric("Vocabulary (TF-IDF)", metrics["vocab_size"])

    st.subheader("Class Balance by Source")
    source_counts = df.groupby("source")["label"].value_counts().unstack(fill_value=0)
    source_counts.columns = ["Negative", "Positive"]
    st.bar_chart(source_counts)

    st.subheader("Sentence Length Distribution")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    df["char_len"] = df["cleaned"].str.len()
    df["word_len"] = df["processed"].str.split().str.len()
    sns.histplot(df["char_len"], bins=40, ax=ax[0], color="steelblue")
    ax[0].set_title("Character length (cleaned)")
    sns.histplot(df["word_len"], bins=30, ax=ax[1], color="darkorange")
    ax[1].set_title("Word count (after preprocessing)")
    st.pyplot(fig)

    st.subheader("Most Frequent Words")
    c1, c2 = st.columns(2)
    with c1:
        pos_words = " ".join(df.loc[df["label"] == 1, "processed"]).split()
        top_pos = pd.DataFrame(Counter(pos_words).most_common(15), columns=["Word", "Count"])
        st.markdown("**Positive class**")
        st.dataframe(top_pos, use_container_width=True, hide_index=True)
    with c2:
        neg_words = " ".join(df.loc[df["label"] == 0, "processed"]).split()
        top_neg = pd.DataFrame(Counter(neg_words).most_common(15), columns=["Word", "Count"])
        st.markdown("**Negative class**")
        st.dataframe(top_neg, use_container_width=True, hide_index=True)

    st.subheader("Sample Records")
    st.dataframe(
        df[["sentence", "label", "source"]].sample(8, random_state=42),
        use_container_width=True,
        hide_index=True,
    )

# ----------------------------------------------------------------------
# PAGE 2 – Models & Evaluation
# ----------------------------------------------------------------------
elif page == "Models & Evaluation":
    st.title("🤖 Models & Evaluation")

    st.markdown(
        f"""
        **Train size**: {metrics['n_train']} documents  
        **Test size**: {metrics['n_test']} documents  
        **TF-IDF**: max_features=5000, n-gram range=(1,2), min_df=2
        """
    )

    # Metrics table
    st.subheader("Performance Comparison")
    rows = [
        {
            "Model": "Logistic Regression (Model 1)",
            "Accuracy": metrics["lr"]["accuracy"],
            "Precision": metrics["lr"]["precision"],
            "Recall": metrics["lr"]["recall"],
            "F1-Score": metrics["lr"]["f1"],
            "ROC-AUC": metrics["lr"]["roc_auc"],
        },
        {
            "Model": "Linear SVM (Model 2)",
            "Accuracy": metrics["svm"]["accuracy"],
            "Precision": metrics["svm"]["precision"],
            "Recall": metrics["svm"]["recall"],
            "F1-Score": metrics["svm"]["f1"],
            "ROC-AUC": metrics["svm"]["roc_auc"],
        },
    ]
    metrics_df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(
        metrics_df.style.highlight_max(axis=0, color="#90EE90"),
        use_container_width=True,
    )

    best = metrics["best_model"]
    st.success(f"**Best Model (by F1-Score): {best}**")

    # Confusion matrices
    st.subheader("Confusion Matrices")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in zip(
        axes,
        ["lr", "svm"],
        ["Logistic Regression", "Linear SVM"],
    ):
        cm = np.array(metrics[key]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Neg", "Pos"],
            yticklabels=["Neg", "Pos"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    st.pyplot(fig)

    # Metric bars
    st.subheader("Metric Comparison Chart")
    plot_df = metrics_df.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", ax=ax2)
    ax2.set_ylim(0.7, 1.0)
    ax2.set_title("Model Performance Metrics")
    st.pyplot(fig2)

# ----------------------------------------------------------------------
# PAGE 3 – Live Prediction
# ----------------------------------------------------------------------
elif page == "Live Prediction":
    st.title("🔮 Live Sentiment Prediction")
    st.markdown("Enter any review or sentence and both models will predict its sentiment.")

    user_text = st.text_area(
        "Your text",
        height=120,
        placeholder="e.g. The food was delicious and the service was excellent!",
    )

    if st.button("Predict", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text.")
        else:
            cleaned = clean_text(user_text)
            processed = preprocess(cleaned)
            vec = tfidf.transform([processed])

            pred_lr = lr.predict(vec)[0]
            prob_lr = lr.predict_proba(vec)[0]
            pred_svm = svm.predict(vec)[0]
            score_svm = svm.decision_function(vec)[0]

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Logistic Regression")
                label = "Positive 😊" if pred_lr == 1 else "Negative 😞"
                st.markdown(f"**Prediction:** {label}")
                st.progress(float(prob_lr[1]))
                st.caption(f"P(Positive) = {prob_lr[1]:.3f}  |  P(Negative) = {prob_lr[0]:.3f}")

            with c2:
                st.subheader("Linear SVM")
                label = "Positive 😊" if pred_svm == 1 else "Negative 😞"
                st.markdown(f"**Prediction:** {label}")
                # approximate probability via sigmoid of decision score
                approx_prob = 1 / (1 + np.exp(-score_svm))
                st.progress(float(approx_prob))
                st.caption(f"Decision score = {score_svm:.3f}  (approx. P+ ≈ {approx_prob:.3f})")

            st.markdown("---")
            st.markdown(f"**Cleaned text:** `{cleaned}`")
            st.markdown(f"**After preprocessing:** `{processed if processed else '(empty after stop-word removal)'}`")

# ----------------------------------------------------------------------
# PAGE 4 – Interpretation
# ----------------------------------------------------------------------
elif page == "Interpretation":
    st.title("🔍 Interpretation & Feature Importance")

    st.markdown(
        """
        Both models are linear classifiers trained on TF-IDF features.  
        The magnitude and sign of the learned coefficients indicate how strongly 
        each word (or bigram) pushes the prediction toward Positive or Negative.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Logistic Regression")
        st.markdown("**Top Positive indicators**")
        st.write(metrics["top_pos_lr"])
        st.markdown("**Top Negative indicators**")
        st.write(metrics["top_neg_lr"])

    with c2:
        st.subheader("Linear SVM")
        st.markdown("**Top Positive indicators**")
        st.write(metrics["top_pos_svm"])
        st.markdown("**Top Negative indicators**")
        st.write(metrics["top_neg_svm"])

    st.subheader("Key Observations")
    st.markdown(
        f"""
        - **Best model**: {metrics['best_model']} (F1 = {metrics['lr']['f1'] if 'Logistic' in metrics['best_model'] else metrics['svm']['f1']}).
        - Words such as *great, love, excellent, amazing, delicious* are strong positive signals.
        - Words such as *bad, worst, terrible, awful, disappointing* are strong negative signals.
        - Both models agree on the most discriminative vocabulary, which increases confidence in the results.
        - TF-IDF with unigrams + bigrams captures useful local context while remaining interpretable.
        - Performance (~81 % accuracy / F1) is solid for a classical pipeline on short, noisy review sentences.
        """
    )

    st.subheader("Limitations & Possible Extensions")
    st.markdown(
        """
        - TF-IDF ignores word order beyond bigrams and has no semantic understanding.
        - Performance could be improved with pre-trained embeddings (GloVe, FastText) or transformer models (BERT).
        - Domain shift (Amazon vs IMDb vs Yelp) may affect generalisation; source-wise evaluation is a useful next step.
        - Hyper-parameter tuning (C, n-gram range, max_features) and cross-validation would further strengthen the benchmark.
        """
    )

# ----------------------------------------------------------------------
# PAGE 5 – About
# ----------------------------------------------------------------------
else:
    st.title("ℹ️ About the Project")
    st.markdown(
        """
        ### MSC Business Analytics – Text Analytics Group Project  
        **Group 16: NLP Model Benchmarking**

        #### Assigned Requirements
        | Item | Specification |
        |------|---------------|
        | Dataset | UCI Sentiment Labelled Sentences |
        | Representation | TF-IDF |
        | Algorithms | Logistic Regression + SVM |
        | Metrics | Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC |
        | Deployment | Streamlit Community Cloud |

        #### Pipeline Structure
        1. Data cleaning (Regular Expression)  
        2. Text preprocessing  
        3. Exploratory text analytics  
        4. Text representation – TF-IDF  
        5. Building models (Model 1 & Model 2)  
        6. Model evaluation  
        7. Model comparison  
        8. Best model selection  
        9. Interpretation  
        10. Interactive Streamlit application  

        #### How to reproduce
        ```bash
        # 1. Place sentiment_data.csv in the same folder
        # 2. Run the analysis script to train & save artefacts
        python nlp_benchmark_analysis.py

        # 3. Launch the app
        streamlit run app.py
        ```

        #### Deployment
        Push the folder (containing `app.py`, `nlp_benchmark_analysis.py`, 
        `sentiment_data.csv`, the `.joblib` files and `metrics.json`) 
        to a public GitHub repository and deploy via 
        [Streamlit Community Cloud](https://streamlit.io/cloud).
        """
    )

st.sidebar.markdown("---")
st.sidebar.caption("Group 16 · MSC Business Analytics · Text Analytics")
