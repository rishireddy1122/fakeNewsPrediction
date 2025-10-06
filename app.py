import streamlit as st
import joblib
import pandas as pd
import os

st.set_page_config(page_title="Fake News Detector", page_icon="🚨", layout="centered")

# -------------------------
# Helper functions
# -------------------------
def interpret_label(lbl):
    if str(lbl).strip() in ("1","True","true"):
        return "Fake"
    return "Real"

# -------------------------
# Load pipeline
# -------------------------
@st.cache_resource
def load_pipeline(path="fake_news_pipeline.pkl"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pipeline file not found: {path}")
    return joblib.load(path)

try:
    pipeline = load_pipeline()
except Exception as e:
    st.error(f"Failed to load pipeline: {e}")
    st.stop()

# -------------------------
# UI
# -------------------------
st.title("🚨 Fake News Detector")
st.markdown("Paste a news article or upload a CSV with a 'text' column to classify as Real or Fake.")

tab_single, tab_batch = st.tabs(["Single Article", "Batch CSV"])

# --------- Single Article ---------
with tab_single:
    user_input = st.text_area("Paste your news article here", height=300)
    if st.button("Predict single article"):
        if user_input.strip() == "":
            st.warning("Please enter some text before predicting.")
        else:
            X_in = pd.DataFrame([{
                "combined": user_input,
                "source": "unknown",
                "text_length": len(user_input.split()),
                "title_length": 0
            }])
            pred_raw = pipeline.predict(X_in)[0]
            prob_percent = None
            try:
                if hasattr(pipeline.named_steps['clf'], "predict_proba"):
                    prob = pipeline.predict_proba(X_in)[0][pred_raw]
                    prob_percent = round(prob*100,2)
            except Exception:
                pass
            pred_friendly = interpret_label(pred_raw)
            if pred_friendly == "Fake":
                st.error(f"🚨 Fake News Detected {'' if prob_percent is None else f'(Confidence: {prob_percent}%)'}")
            else:
                st.success(f"📰 Real News Detected {'' if prob_percent is None else f'(Confidence: {prob_percent}%)'}")

# --------- Batch CSV ---------
with tab_batch:
    st.markdown("Upload a CSV with a 'text' column (each row is one article).")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            df = None

        if df is not None:
            if "text" not in df.columns:
                st.error("CSV must contain a column named 'text' (case-sensitive).")
            else:
                st.dataframe(df.head(5))
                if st.button("Predict CSV"):
                    X_batch = pd.DataFrame({
                        "combined": df["text"].astype(str),
                        "source": ["unknown"]*len(df),
                        "text_length": df["text"].astype(str).apply(lambda x: len(x.split())),
                        "title_length": [0]*len(df)
                    })
                    preds_raw = pipeline.predict(X_batch)
                    df["prediction_raw"] = preds_raw
                    df["prediction"] = [interpret_label(x) for x in preds_raw]
                    confidences = []
                    try:
                        if hasattr(pipeline.named_steps['clf'], "predict_proba"):
                            proba_batch = pipeline.predict_proba(X_batch)
                            for p_raw, p_vec in zip(preds_raw, proba_batch):
                                confidences.append(round(p_vec[p_raw]*100,2))
                        else:
                            confidences = [None]*len(preds_raw)
                    except Exception:
                        confidences = [None]*len(preds_raw)
                    df["confidence_percent"] = confidences

                    st.success("Prediction complete — preview:")
                    st.dataframe(df.head(50))
                    csv_bytes = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download predictions as CSV",
                        data=csv_bytes,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )




