import streamlit as st
from PIL import Image
import numpy as np
import requests
import os
import json


from sentence_transformers import SentenceTransformer
import faiss

# ---------------------------------
# LOAD ENV VARIABLES
# ---------------------------------


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {GROQ_API_KEY}",
    "Content-Type": "application/json"
}

# ---------------------------------
# LOAD EMBEDDING MODEL
# ---------------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------------
# LOAD SUSTAINABILITY POLICIES
# ---------------------------------
def load_policies():
    with open("policies/sustainability_guidelines.txt", "r", encoding="utf-8") as f:
        docs = f.readlines()
    return [d.strip() for d in docs if d.strip()]

documents = load_policies()
doc_embeddings = embed_model.encode(documents)

# ---------------------------------
# FAISS VECTOR INDEX
# ---------------------------------
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# ---------------------------------
# RETRIEVE RELEVANT DOCUMENTS
# ---------------------------------
def retrieve_documents(query, k=2):
    query_embedding = embed_model.encode([query])
    _, indices = index.search(np.array(query_embedding), k)
    return [documents[i] for i in indices[0]]

# ---------------------------------
# RAG GENERATION USING GROQ
# ---------------------------------
def generate_answer(query, retrieved_docs):
    context = "\n".join(retrieved_docs)

    prompt = f"""
You are a sustainability expert.

Using the sustainability guidelines below, analyze the situation and respond clearly.

Tasks:
1. Decide whether the packaging is sustainable or not.
2. Explain the environmental impact.
3. Suggest eco-friendly alternatives or improvements.

Sustainability Guidelines:
{context}

User Question:
{query}

Provide a clear, well-reasoned answer in 5–6 sentences.
"""

    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 350
    }

    response = requests.post(
        GROQ_URL,
        headers=HEADERS,
        json=payload
    )

    data = response.json()

    if "choices" not in data:
        error_msg = data.get("error", {}).get("message", "Unknown Groq API error")
        return f"⚠️ Groq API Error: {error_msg}"

    return data["choices"][0]["message"]["content"]

# ---------------------------------
# STREAMLIT UI
# ---------------------------------
st.set_page_config(
    page_title="Multimodal Sustainability Assistant",
    layout="wide"
)

st.title("🌱 Multimodal Sustainability Assistant (RAG-based)")
st.write(
    "Upload an image and ask a sustainability-related question. "
    "This system uses Retrieval-Augmented Generation (RAG) with sustainability "
    "policy documents to generate grounded AI recommendations aligned with SDG 12."
)

uploaded_image = st.file_uploader(
    "Upload an image (product, packaging, waste item)",
    type=["jpg", "png", "jpeg"]
)

user_query = st.text_input(
    "Ask your sustainability question",
    placeholder="e.g., Is the plastic packaging used for this food item sustainable?"
)

if uploaded_image:
    image = Image.open(uploaded_image)
    st.image(image, caption="Uploaded Image", width=700)

if st.button("Get Sustainable Advice"):
    if not user_query:
        st.warning("Please enter a sustainability-related question.")
    else:
        retrieved_docs = retrieve_documents(user_query)

        st.subheader("📄 Retrieved Policy Context")
        for doc in retrieved_docs:
            st.write("•", doc)

        answer = generate_answer(user_query, retrieved_docs)

        st.subheader("🤖 AI Recommendation (RAG Output)")
        st.write(answer)