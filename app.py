
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# --------------------------------
# Streamlit Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Customer Support AI Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Customer Support AI Assistant")
st.write("Powered by GPT-2 and LoRA fine-tuning")

# Your Hugging Face repository
MODEL_REPO = "qurrat99/domain-customer-support-assistant"

# --------------------------------
# Load GPT-2 and Fine-tuned Adapter
# --------------------------------

@st.cache_resource
def load_model():

    # Load original GPT-2 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2",
        use_fast=True
    )

    tokenizer.pad_token = tokenizer.eos_token

    # Load GPT-2 base model
    base_model = AutoModelForCausalLM.from_pretrained(
        "gpt2"
    )

    # Load your trained LoRA adapter
    model = PeftModel.from_pretrained(
        base_model,
        MODEL_REPO
    )

    model.eval()

    return tokenizer, model


# --------------------------------
# User Interface
# --------------------------------

question = st.text_area(
    "Enter your customer support question:",
    placeholder="How can I track my order?"
)

if st.button("Generate Answer"):

    if question.strip():

        try:
            with st.spinner("AI is generating your answer..."):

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
                        repetition_penalty=1.15,
                        pad_token_id=tokenizer.eos_token_id
                    )

                # Decode only newly generated tokens
                answer = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )

                st.subheader("AI Generated Answer")
                st.write(answer.strip())

        except Exception as e:

            st.error("Unable to generate a response.")
            st.exception(e)

    else:
        st.warning("Please enter a question.")
