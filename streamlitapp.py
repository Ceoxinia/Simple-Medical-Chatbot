import pickle
import pandas as pd
import numpy as np
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
embeddings = load_npz("embeddings_sparse.npz")   # <-- FIXED
df = pd.read_pickle("medical_df.pkl")


# --------------------------------------------------
# STREAMLIT UI DESIGN
# --------------------------------------------------
st.set_page_config(page_title="Medical QA Chatbot", page_icon="💬", layout="wide")


st.markdown(
"""
<div style="text-align:center; padding:20px;">
<h1 style="color:#2E86C1;">💬 Medical Assistant Chatbot</h1>
<p style="font-size:18px; color:#555;">Ask any health-related question and get the closest answer from real medical cases.</p>
</div>
""",
unsafe_allow_html=True
)


# Main input box
user_input = st.text_area("Enter your question here:", height=120)


# Button
if st.button("Get Answer", use_container_width=True):
    
    if user_input.strip() == "":
        st.warning("Please enter a question.")
    else:

        # Convert user text to vector
        user_vec = vectorizer.transform([user_input]).toarray()

        # Compute cosine similarity
        sims = cosine_similarity(user_vec, embeddings)[0]

        # Index of the best match
        idx = np.argmax(sims)

        # Retrieve answer
        best_answer = df.loc[idx, "Doctor"]
        best_case = df.loc[idx, "combined_text"]

        st.markdown("### 🧠 Most Similar Case")
        st.info(best_case)

        st.markdown("### 🩺 Doctor's Answer")
        st.success(best_answer)

        st.markdown(
        """
        <div style="text-align:center; padding:30px; color:#999;">
        Made with ❤️ by Maroua KHEMISSI using Streamlit
        </div>
        """,
        unsafe_allow_html=True
        )