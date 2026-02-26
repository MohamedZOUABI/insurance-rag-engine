from qdrant_client import QdrantClient

QDRANT_CLOUD_URL = "https://0fa2cc39-6cc9-4f98-a6d4-3e79535cc5af.eu-west-2-0.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.eDXSY-21gweYbGIV0iTzm00KIHQsctujtpTp-Oq5Raw"
COLLECTION_NAME = "insurance_rag"

qdrant_client = QdrantClient(QDRANT_CLOUD_URL, api_key=QDRANT_API_KEY)

print(qdrant_client.get_collections())

