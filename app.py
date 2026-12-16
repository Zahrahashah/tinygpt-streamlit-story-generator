import streamlit as st
from model import generate_story, load_model_and_tokenizer

st.set_page_config(page_title="TinyGPT Story Generator", page_icon="📖", layout="centered")


@st.cache_resource
def get_model():
    return load_model_and_tokenizer()


st.title("TinyGPT Story Generator")
st.caption("Trained from scratch on TinyStories (29.3M-byte checkpoint, BPE vocab 8,000).")

model, tokenizer, device = get_model()

idea = st.text_input(
    "Enter a story idea",
    placeholder="e.g., a brave little mouse finds a shiny key",
)

if st.button("Generate Story", type="primary"):
    if not idea.strip():
        st.warning("Please enter a story idea first.")
    else:
        with st.spinner("Writing story..."):
            story, prompt = generate_story(model, tokenizer, device, idea)
        st.caption(f"Prompt used: *{prompt}*")
        st.write(story)
