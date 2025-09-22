# RAG Chatbot with PDF Q\&A and Memory

## Project Overview

This project implements a Retrieval-Augmented Generation (RAG) chatbot capable of answering questions based on PDF documents. The system uses semantic embeddings for document chunks and a language model to generate context-aware answers. Additionally, it maintains chat history using Streamlit's session state to enable memory across queries.

## Features

* PDF Upload: Users can upload PDF files for question answering.
* Text Chunking: Splits document text into manageable chunks (default 500 characters with 50 overlap) for efficient retrieval.
* Vector Store: Uses FAISS to store and retrieve embeddings for fast similarity search.
* Embeddings: SentenceTransformer (all-MiniLM-L6-v2) generates semantic embeddings for document chunks.
* Language Model: Uses HuggingFace transformers to generate answers based on retrieved chunks.
* Memory: Maintains chat history in Streamlit session state.
* Streamlit Interface: User-friendly interface for uploading PDFs, asking questions, and viewing answers.

## Tech Stack

* Language Model: HuggingFace Transformers (AutoModelForCausalLM, AutoTokenizer)
* Embeddings: SentenceTransformers
* Vector Store: FAISS
* PDF Parsing: PyPDF2
* Web Interface: Streamlit
* Python

## Project Structure

```
data/                # Folder to store uploaded PDFs
utils.py             # Utility functions for PDF loading, chunking, embeddings, retrieval, and LLM
app.py               # Main Streamlit application
requirements.txt     # Python dependencies
README.md            # Project documentation
```

## How to Run

1. Clone the repository:

```
git clone <your_repo_url>
cd <repo_folder>
```

2. Create and activate a virtual environment:

```
python -m venv myenv
source myenv/bin/activate    # Linux/Mac
myenv\Scripts\activate     # Windows
```

3. Install dependencies:

```
pip install -r requirements.txt
```

4. Run the Streamlit app:

```
streamlit run app.py
```

5. Upload a PDF and start asking questions.

## Performance Metrics

* Processes PDFs into semantic chunks for fast retrieval.
* Average retrieval and response time: < 3 seconds.
* Maintains chat history for context-aware Q\&A.

## Applications

* Research Assistance: Query large PDFs for specific information.
* Document Analysis: Summarize or extract information from reports.
* Enterprise Knowledge Management: Enable staff to ask questions from internal documents.

## Acknowledgements

* [Streamlit](https://streamlit.io/)
* [HuggingFace Transformers](https://huggingface.co/)
* [SentenceTransformers](https://www.sbert.net/)
* [FAISS](https://github.com/facebookresearch/faiss)
* [PyPDF2](https://pypi.org/project/PyPDF2/)
