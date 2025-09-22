import streamlit as st
from sentence_transformers import CrossEncoder
import numpy as np
import torch
import pandas as pd
import os

# Assuming the fine-tuned model is saved in 'cross-encoder-finetuned'
model_path = './cross-encoder-finetuned'

try:
    if os.path.isdir(model_path):
        model = CrossEncoder(model_path)
    else:
        st.error(f"Error: Model directory not found at {model_path}")
        st.stop()
except Exception as e:
    st.error(f"Error loading the fine-tuned model: {e}")
    st.stop()

def rank_cvs(jd_text, cv_texts):
    if not cv_texts:
        return []
    pairs = [[cv_text, jd_text] for cv_text in cv_texts]
    scores = model.predict(pairs)
    cv_scores = list(zip(cv_texts, scores))
    ranked_cvs = sorted(cv_scores, key=lambda item: item[1], reverse=True)
    return ranked_cvs

st.title("CV Ranking Application")
st.write("Upload CVs and enter a Job Description to get the CVs ranked by relevance.")

jd_text = st.text_area("Enter Job Description:", height=200)
uploaded_files = st.file_uploader("Upload CV files (text format):", type=["txt"], accept_multiple_files=True)

if st.button("Rank CVs"):
    if not jd_text:
        st.error("Please enter a Job Description.")
    elif not uploaded_files:
        st.error("Please upload at least one CV file.")
    else:
        cv_texts = []
        for uploaded_file in uploaded_files:
            try:
                cv_text = uploaded_file.getvalue().decode("utf-8")
                cv_texts.append(cv_text)
            except Exception as e:
                st.warning(f"Could not read file {uploaded_file.name}: {e}")
                continue
        if cv_texts:
            ranked_cvs = rank_cvs(jd_text, cv_texts)
            st.subheader("Ranked CVs:")
            for cv, score in ranked_cvs:
                st.write(f"**Score:** {score:.4f}")
                st.write(f"**CV Content:**")
                st.write(cv)
                st.markdown("---")
        else:
            st.error("No valid CV files were uploaded.")
