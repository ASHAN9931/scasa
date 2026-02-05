# n8n AI Agent for Document-Grounded Chatbot

This project provides an orchestration and validation layer for a document-based chatbot using n8n and a custom retrieval service. It ensures that responses are strictly grounded in indexed documents and provides exact text matching for definitions.

## Components

1.  **Retrieval Service (Python/FastAPI)**:
    -   Loads existing FAISS index files (`pdf_index_enhanced1.pkl`, `pdf_index_enhanced2.pkl`, `pdf_index_enhanced3.pkl`).
    -   Provides semantic search using `all-mpnet-base-v2` and `bge-base-en-v1.5` models.
    -   Provides keyword search using BM25 to ensure exact term matching.
    -   Exposes a `/search` endpoint.

2.  **n8n Workflow**:
    -   Webhook-triggered.
    -   Classifies queries into `DEFINITION`, `EXACT_ANSWER`, or `GENERAL`.
    -   Retrieves relevant chunks from the retrieval service.
    -   Extracts exact text for definition-type queries.
    -   Generates grounded responses for general queries.
    -   Validates grounding to prevent hallucinations.
    -   Provides a fallback message if information is missing.

## Setup Instructions

### 1. Retrieval Service

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Ensure the FAISS index files are in the same directory.
3.  Run the service:
    ```bash
    python retrieval_service.py
    ```
    The service will start on `http://localhost:8000`.

### 2. n8n Workflow

1.  Open your n8n instance.
2.  Create a new workflow.
3.  Click on the menu and select "Import from File".
4.  Choose `n8n_agent_workflow.json`.
5.  Configure the **LLM Nodes** with your OpenAI (or other provider) credentials.
6.  If the retrieval service is running on a different host, update the URL in the **HTTP Request - Retrieval** node.
7.  Activate the workflow.

### 3. Chat UI / Streamlit Integration

Point your Chat UI or Streamlit application to the n8n Webhook URL (visible in the Webhook node).

## Files in this Repository

-   `retrieval_service.py`: The FastAPI application for document retrieval.
-   `n8n_agent_workflow.json`: The n8n workflow export.
-   `pdf_index_enhanced*.pkl`: FAISS index files.
-   `requirements.txt`: Python dependencies.
-   `README.md`: This file.
