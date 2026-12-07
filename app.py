import requests
import streamlit as st

BACKEND_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="CampusHelp AI", layout="centered")
st.title("CampusHelp AI")
st.caption(
    "Ask questions about the NITK Academic & Hostel Rulebook. "
    "Compare vanilla LLM responses (No RAG) against retrieved handbook context."
)

mode_labels = {
    "No RAG (Vanilla LLM)": "none",
    "Keyword Search": "keyword",
    "Semantic Search": "semantic",
    "Hybrid Search": "hybrid",
}

selected_label = st.radio(
    "Search Mode",
    options=list(mode_labels.keys()),
    index=3,
    horizontal=True,
)
search_mode = mode_labels[selected_label]

query = st.text_input(
    "Enter your question",
    placeholder="e.g., What is the hostel entry time?",
)

if st.button("Ask"):
    if not query.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Querying backend..."):
            try:
                resp = requests.post(
                    BACKEND_URL,
                    json={"query": query.strip(), "search_mode": search_mode},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()

                st.subheader("Answer")
                st.write(data.get("answer", ""))

                with st.expander("View Retrieved Sources"):
                    sources = data.get("sources", [])
                    if not sources:
                        st.write("No sources retrieved (No RAG mode).")
                    else:
                        for src in sources:
                            st.markdown(f"**{src['id']}**")
                            st.text(src["text"])
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
