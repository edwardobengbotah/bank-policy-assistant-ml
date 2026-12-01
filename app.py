import streamlit as st
from rag_utils import ask_ollama, build_prompt
from rag_utils import load_embedding_model, load_index, retrieve

st.set_page_config(page_title="Banking Policy Assistant", layout="wide")
st.title("Banking Policy / Knowledge Assistant")
st.caption("Learning prototype. Verify every answer against the source policy.")

@st.cache_resource
def get_resources():
    model = load_embedding_model()
    embeddings, chunks = load_index()
    return model, embeddings, chunks

try:
    model, embeddings, chunks = get_resources()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    top_k = st.slider("Retrieved extracts", 2, 5, 3)
    threshold = st.slider("Minimum similarity", 0.0, 1.0, 0.30, 0.05)
    st.info("Use only public, synthetic or authorised documents.")

question = st.text_area(
    "Ask a policy question",
    placeholder="How quickly must a complaint be acknowledged?",
)

if st.button("Find answer", type="primary"):
    if not question.strip():
        st.warning("Enter a question first.")
        st.stop()

    results = retrieve(question, model, embeddings, chunks, top_k)
    print("\nQUESTION:", question)
    print("\nRETRIEVED RESULTS:")
    for result in results:
        print(result)

    highest = results[0]["similarity"] if results else 0.0

    if highest < threshold:
        answer = "I cannot answer this from the supplied policy documents."
    else:
        with st.spinner("Intel CPU is generating an answer. This may take time..."):
            try:
                answer = ask_ollama(build_prompt(question, results))
            except Exception as error:
                st.error("Check that Ollama is open and llama3.2:1b is installed.")
                st.exception(error)
                st.stop()

    st.subheader("Answer")
    st.write(answer)
    st.caption(f"Highest retrieval similarity: {highest:.3f}. This is not answer confidence.")

    st.subheader("Retrieved evidence")
    for number, item in enumerate(results, start=1):
        label = f"Source {number}: {item['source']} | page {item['page']} | {item['similarity']:.3f}"
        with st.expander(label, expanded=(number == 1)):
            st.write(item["text"])