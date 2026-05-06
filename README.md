"""Basic RAG is a minimal Retrieval-Augmented Generation (RAG) pipeline built in Python. 
Upload any PDF, and the app will extract its text, split it into overlapping chunks, embed each chunk using OpenAI's text-embedding-3-small model, and store them in memory. 
When you ask a question, it embeds the question, ranks chunks by cosine similarity, and passes the top matches to GPT-4o-mini to generate a grounded answer. 
Per-query cost tracking is included in both USD and INR.

Ingestion (one-time per PDF)
•	PDF text is extracted page by page using pdfplumber

•	Text is split into chunks of 500 characters with a 50-character overlap to preserve context across boundaries

•	Each chunk is embedded via OpenAI's text-embedding-3-small model (1536-dimensional vectors)

•	Chunks and their embeddings are stored as a plain Python list of dicts in memory — no external database



Querying
•	The user's question is embedded using the same model

•	Cosine similarity is computed between the question embedding and every stored chunk

•	The top 5 most similar chunks are retrieved and passed as context to GPT-4o-mini

•	The model is instructed to answer strictly from the provided context

•	The response is returned along with latency, token count, and estimated cost


Pipeline:
Ingestion
PDF  →  pdfplumber  →  chunk (500 chars, 50 overlap)  →  OpenAI embed  →  in-memory list

Query
Question  →  OpenAI embed  →  cosine similarity  →  top 5 chunks  →  GPT-4o-mini  →  answer + metrics


Setup & Installation

Prerequisites
•	Python 3.9 or higher
•	An OpenAI API key with access to gpt-4o-mini and text-embedding-3-small

1. Clone the repository
git clone https://github.com/nirali-brahmbhatt/Basic-RAG.git
cd Basic-RAG
2. Install dependencies
pip install openai pdfplumber numpy streamlit
3. Set your API key
export OPENAI_API_KEY=your-openai-api-key-here
Alternatively, you can enter it directly in the Streamlit UI when the app starts.
4. Run the app
streamlit run st_rag.py

"""
