from fastapi import APIRouter, UploadFile, HTTPException
from llama_index.core import VectorStoreIndex, Document
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client
from typing import List
import os
import tempfile
from qdrant_client import QdrantClient

router = APIRouter()

# Initialize Qdrant client and vector store
client = qdrant_client.QdrantClient(url="http://localhost:6333")  # Update with your Qdrant server URL
vector_store = QdrantVectorStore(client=client, collection_name="documents")


# QDRANT_CLOUD_URL = "https://0fa2cc39-6cc9-4f98-a6d4-3e79535cc5af.eu-west-2-0.aws.cloud.qdrant.io:6333"
# QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.eDXSY-21gweYbGIV0iTzm00KIHQsctujtpTp-Oq5Raw"
# COLLECTION_NAME = "insurance_rag"

# qdrant_client = QdrantClient(QDRANT_CLOUD_URL, api_key=QDRANT_API_KEY)

# print(qdrant_client.get_collections())



async def extract_text_from_file(file: UploadFile) -> str:
    """
    Extract text from the uploaded file.
    Supports PDFs, JSON, images, and tables.
    """
    content = await file.read()
    file_extension = os.path.splitext(file.filename)[1].lower()

    if file_extension == ".pdf":
        from PyPDF2 import PdfReader
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_file.write(content)
            temp_file_path = temp_file.name
        reader = PdfReader(temp_file_path)
        text = "".join(page.extract_text() for page in reader.pages)
        os.unlink(temp_file_path)
        return text

    elif file_extension == ".json":
        import json
        data = json.loads(content)
        return json.dumps(data)

    elif file_extension in [".jpg", ".jpeg", ".png"]:
        from PIL import Image
        import pytesseract
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_file.write(content)
            temp_file_path = temp_file.name
        image = Image.open(temp_file_path)
        text = pytesseract.image_to_string(image)
        os.unlink(temp_file_path)
        return text

    elif file_extension in [".csv", ".xlsx"]:
        import pandas as pd
        if file_extension == ".csv":
            df = pd.read_csv(file.file)
        else:
            df = pd.read_excel(file.file)
        return df.to_string()

    else:
        raise HTTPException(status_code=400, detail="Unsupported file format")

@router.post("/ingest")
async def ingest_document(file: UploadFile):
    """
    Handle: PDFs, JSON, images, tables
    Must extract, transform and save text to Qdrant vector database.
    """
    try:
        # Extract text from the uploaded file
        text = await extract_text_from_file(file)

        # Create a Document object
        document = Document(text=text)

        # Create a VectorStoreIndex and add the document
        index = VectorStoreIndex.from_documents([document], vector_store=vector_store)

        return {"message": "Document ingested successfully", "document_id": document.doc_id}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))