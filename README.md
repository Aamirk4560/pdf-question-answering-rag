# 📄 PDF Question Answering

A Streamlit app that answers questions about any PDF, with retrieval-augmented generation (RAG) built directly on FAISS.

## Features

- Works with any PDF that contains text
- Answers name the pages they are based on
- Shows the exact text used for each answer

## How it works

1. The PDF is split into overlapping sections that remember their page.
2. Each section is embedded with `all-MiniLM-L6-v2` and added to a FAISS index.
3. The 5 sections closest to the question are sent to a language model on Groq, which answers only from them.

This project uses FAISS without a framework, to show each step of RAG.

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aamirk4560/pdf-question-answering-rag.git
cd pdf-question-answering-rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # then add your API key to .env
streamlit run app.py
```

The app opens at http://localhost:8501.

## API key

The key is read from an environment variable and is never stored in the code.

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Create one at https://console.groq.com/keys |
| `GROQ_MODEL` | No | Another [Groq model](https://console.groq.com/docs/models). The default is `openai/gpt-oss-20b` |

- **On your computer:** put the key in `.env`. Git ignores this file, so it is not uploaded.
- **On Hugging Face Spaces:** open the Space's **Settings**, then **Variables and secrets**, and add a **secret** named `GROQ_API_KEY`.
- **On Streamlit Community Cloud:** open the app's **Settings**, then **Secrets**, and add `GROQ_API_KEY = "your-key"`.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `rag.py` | PDF reading, search and answering |
| `llm.py` | Groq API wrapper |
| `test_rag.py`, `test_llm.py` | Tests |
| `.env.example` | Template for the API key |

## Tests

```bash
pip install pytest
python -m pytest
```

The tests need no API key and make no paid requests.

## Limitations

- Scanned PDFs without selectable text are not supported.

## Author

Aamir Ali ([@Aamirk4560](https://github.com/Aamirk4560))
