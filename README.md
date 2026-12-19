# Basic RAG Chatbot

A Streamlit app that lets you ask questions about a PDF. It extracts the PDF text, splits it into chunks, finds relevant chunks with FAISS and sentence-transformer embeddings, then streams an answer from the Ollama `llama3.2` model.

## Requirements

- Python 3.12
- [Ollama](https://ollama.com/) with the `llama3.2` model for local use

## Run locally

From the project directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull llama3.2
streamlit run app.py
```

Upload a text-based PDF in the app, enter a question, and select **Get Answer**. Scanned PDFs without selectable text are not OCR-processed.

If Ollama runs somewhere other than `http://localhost:11434`, set `OLLAMA_BASE_URL` before starting Streamlit. For example:

```powershell
$env:OLLAMA_BASE_URL = "http://localhost:11434"
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from that repository and set the app file to `app.py`.
3. Configure the app secret `OLLAMA_BASE_URL` to point to an Ollama server reachable from the deployed app:

   ```toml
   OLLAMA_BASE_URL = "https://your-secure-ollama-host"
   ```

4. Ensure that server has the `llama3.2` model installed and that its API is securely reachable.

Streamlit Community Cloud does not run the local Ollama service for this app. The default `localhost` URL only works when Streamlit and Ollama run on the same machine. Do not expose an unauthenticated Ollama server directly to the public internet.

## Notes

- The first run downloads/loads the embedding model; indexing a large PDF can take time.
- Uploaded PDFs are processed in memory and are not written into the project directory.
- `sample.pdf` is excluded from Git; include it only if you have permission to publish it.
- Do not commit credentials, `.env` files, or `.streamlit/secrets.toml`.
