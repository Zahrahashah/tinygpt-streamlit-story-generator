# TinyGPT Story Generator

A lightweight Streamlit app powered by a custom `TinyGPT` language model trained from scratch on the TinyStories dataset.

## Model & Training Summary
- **Architecture:** 4-layer causal Transformer (`EMBED_DIM=256`, `NUM_HEADS=4`, `BLOCK_SIZE=256`, `VOCAB_SIZE=8000`)
- **Tokenizer:** Byte-level BPE (`tinystories_tokenizer.json`)
- **Checkpoint:** `checkpoints/best_model.pth`
- **Reported Training Results:** Training loss `2.5385`, Validation loss `2.5052`, Perplexity `12.25`

## Generation Method
User ideas are automatically formatted into a TinyStories-style opening (`"Once upon a time, there was <idea>."`) and decoded with `temperature=0.7`, `top_k=50`, `top_p=0.9`, and `repetition_penalty=1.15`, stopping at `[EOS]`.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub (`.gitignore` excludes large `.bin` / `.npy` / `latest_checkpoint.pth` files; `checkpoints/best_model.pth` is 29.3 MB and included).
2. In Streamlit Community Cloud, select your repo and set the main file path to `app.py`.
