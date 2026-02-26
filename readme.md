# Insurance Documents RAG Search Engine

This project implements a RAG (Retrieval-Augmented Generation) enabled Search Engine for insurance documents. It uses **FastAPI** as the backend, **LlamaIndex** for document indexing, **Qdrant Cloud** as the vector database, **Ollama** for the LLM (Large Language Model), and **Hugging Face** for embeddings.

---

## Features

- **Document Ingestion**: Supports PDFs, JSON, images, and tables. Extracts, transforms, and stores text in the Qdrant Cloud vector database.
- **Query Answering**: Retrieves answers using hybrid search (vector + keyword) and provides a confidence score along with source documents.
- **FastAPI Backend**: RESTful API endpoints for document ingestion and query answering.
- **Performance**: Retrieves context in less than 300ms.

---

## Pre-requisites

Before running the project, ensure the following are installed:

1. **Python 3.10+**: [Download Python](https://www.python.org/downloads/)
2. **Ollama**: [Install Ollama](https://ollama.com/)
3. **Qdrant Cloud**: Sign up for a free account at [Qdrant Cloud](https://cloud.qdrant.io/).

---

## Installation

1. **Clone the repository**:
    ```bash
   git clone https://github.com/your-username/insurance-documents-rag.git
   cd insurance-documents-rag

2. **Set up a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate

3. **Install dependencies:
    ```bash
    pip install -r requirements.txt

4. **Install additional dependencies**:
    ```bash
    pip install pypdf python-multipart sentence-transformers

5. **Set up Ollama**:
    
    Start the Ollama server:
    ```bash
    ollama serve

    Pull the required model (e.g., llama2):
    ```bash
    ollama pull llama2

6. **Set up Qdrant Cloud**


## Running the Application

1. **Start the FastAPI server:**
    ```bash
    uvicorn main:app --reload