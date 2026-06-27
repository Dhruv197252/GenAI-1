from langchain_huggingface import HuggingFaceEmbeddings


embeddings = HuggingFaceEmbeddings(
    model = "sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    "This is a test sentence.",
    "I love using embeddings for semantic search.",
    "You can use embeddings to find similar sentences in a large corpus of text.",
]

vector = embeddings.embed_documents(texts)
print(vector)