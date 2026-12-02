
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# -----------------------------
# Application Configuration
# -----------------------------

st.set_page_config(
    page_title="GPT-2 Domain AI Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 GPT-2 Domain-Specific AI Assistant")
st.write("Ask a question and get an AI-generated response.")

# Replace with your Hugging Face username and model repository
MODEL_REPO = "qurrat99/domain-customer-support-assistant"

# -----------------------------
# Load Model
# -----------------------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)

    base_model = AutoModelForCausalLM.from_pretrained(
        "gpt2"
    )

    model = PeftModel.from_pretrained(
        base_model,
        MODEL_REPO
    )

    model.eval()

    return tokenizer, model


# -----------------------------
# User Input
# -----------------------------

question = st.text_area(
    "Enter your question:",
    placeholder="Type your question here..."
)

if st.button("Generate Answer"):

    if question.strip():

        try:
            with st.spinner("Generating response..."):

                tokenizer, model = load_model()

                prompt = (
                    f"### User:\n{question}\n\n"
                    "### Assistant:\n"
                )

                inputs = tokenizer(
                    prompt,
                    return_tensors="pt"
                )

                with torch.no_grad():

                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=100,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        pad_token_id=tokenizer.eos_token_id
                    )

                generated_text = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )

                st.subheader("AI Response")
                st.write(generated_text.strip())

        except Exception as e:
            st.error(f"Error loading or generating response: {e}")

    else:
        st.warning("Please enter a question.")

