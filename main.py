from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core import StorageContext
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
import qdrant_client
import os
import uuid
from config import qdrant_client, COLLECTION_NAME  # Import from config.py

from qdrant_client.models import Distance, VectorParams


app = FastAPI()
router = APIRouter()

# Initialize embedding model
# embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


os.environ["OMP_NUM_THREADS"] = "1" # Limits CPU thread usage
os.environ["ORT_LOAD_MODEL_ON_DEMAND"] = "1"    # Loads model only when needed


# Initialize Ollama LLM
llm = Ollama(model="llama2", request_timeout=30.0)

# Configure global settings
Settings.embed_model = embed_model
Settings.llm = llm

@router.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    try:
        # Create temp directory
        os.makedirs("temp", exist_ok=True)
        file_location = f"temp/{uuid.uuid4()}_{file.filename}"
        
        # Save file
        with open(file_location, "wb+") as f:
            f.write(await file.read())
        
        # Load document
        documents = SimpleDirectoryReader(input_files=[file_location]).load_data()
        
        # Create vector store
        vector_store = QdrantVectorStore(
            client=qdrant_client,  # Use the Qdrant client from config.py
            collection_name=COLLECTION_NAME,  # Use the collection name from config.py
            enable_hybrid=True
        )
        
        # Create storage context
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Build index
        VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True
        )
        
        # Cleanup
        os.remove(file_location)
        
        return {"message": f"Document {file.filename} ingested successfully"}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/answer")
async def answer_query(query: str):
    try:

        # # Configure vector storage
        # qdrant_client.recreate_collection(
        #     collection_name=COLLECTION_NAME,
        #     vectors_config={
        #         "text-dense": VectorParams(size=384, distance=Distance.COSINE),  # Adjust for your embedding model
        #         "text-sparse": VectorParams(size=65530, distance=Distance.DOT),  # Adjust size based on your sparse model
        #         "text-sparse-new": VectorParams(size=65530, distance=Distance.DOT),  # Add new sparse vector
        #     }
        # )

        # print(f"✅ Collection '{COLLECTION_NAME}' recreated with text-dense, text-sparse, and text-sparse-new vectors!")        


        # Create vector store connection
        vector_store = QdrantVectorStore(
            client=qdrant_client,  # Use the Qdrant client from config.py
            collection_name=COLLECTION_NAME,  # Use the collection name from config.py
            enable_hybrid=True
        )
        
        # Load index
        index = VectorStoreIndex.from_vector_store(vector_store)
        
        # Configure query engine
        query_engine = index.as_query_engine(
            similarity_top_k=3,
            vector_store_query_mode="hybrid",
            response_mode="compact",
            vector_name=["text-dense", "text-sparse", "text-sparse-new"]
        )
        
        # Execute query
        response = query_engine.query(query)
        
        return {
            "response": response.response,
            "sources": [node.node.metadata for node in response.source_nodes],
            "confidence": response.metadata.get("confidence", 0.8)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
