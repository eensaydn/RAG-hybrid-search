# Pinecone Hybrid Search with LangChain

A powerful hybrid search implementation combining dense vector embeddings and sparse BM25 encoding using Pinecone vector database and LangChain framework.

## 🚀 Features

- **Hybrid Search**: Combines semantic search (dense vectors) with keyword search (sparse vectors)
- **Pinecone Integration**: Utilizes Pinecone's serverless vector database
- **BM25 Encoding**: Implements BM25 algorithm for sparse vector representations
- **HuggingFace Embeddings**: Uses `all-MiniLM-L6-v2` model for dense vector embeddings
- **LangChain Integration**: Seamless integration with LangChain's retriever interface

## 📋 Prerequisites

- Python 3.7+
- Pinecone API key
- HuggingFace API token (optional, for rate limiting)

## 🛠️ Installation

1. Install required packages:
```bash
pip install --upgrade pinecone langchain-community langchain-huggingface pinecone-text python-dotenv
```

2. Set up environment variables:
Create a `.env` file in the project root:
```env
PINECONE_API_KEY=your_pinecone_api_key_here
HF_TOKEN=your_huggingface_token_here
```

## 🔧 Usage

### Basic Setup

```python
import os
from dotenv import load_dotenv
from langchain_community.retrievers import PineconeHybridSearchRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone_text.sparse import BM25Encoder
from pinecone import Pinecone, ServerlessSpec

# Load environment variables
load_dotenv()

# Initialize Pinecone client
api_key = os.getenv('PINECONE_API_KEY')
pc = Pinecone(api_key=api_key)

# Create or connect to index
index_name = "hybrid-search-langchain-pinecone"
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,
        metric='dotproduct',
        spec=ServerlessSpec(cloud='aws', region='us-east-1'),
    )

index = pc.Index(index_name)
```

### Initialize Embeddings and Sparse Encoder

```python
# Dense embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Sparse encoder (BM25)
bm25_encoder = BM25Encoder().default()

# Train on your documents
sentences = [
    "In 2023, I visited Australia",
    "In 2024, I visited Japan",
    "In 2021, I visited Singapore",
]

bm25_encoder.fit(sentences)
bm25_encoder.dump("bm25_values.json")  # Save for later use
```

### Create Hybrid Retriever

```python
# Initialize hybrid retriever
retriever = PineconeHybridSearchRetriever(
    embeddings=embeddings,
    sparse_encoder=bm25_encoder,
    index=index
)

# Add documents to the index
retriever.add_texts([
    "In 2023, I visited Australia",
    "In 2024, I visited Japan", 
    "In 2021, I visited Singapore",
])
```

### Search Documents

```python
# Perform hybrid search
query = "Japan travel 2024"
results = retriever.get_relevant_documents(query)

for doc in results:
    print(f"Document: {doc.page_content}")
    print(f"Score: {doc.metadata.get('score', 'N/A')}")
    print("---")
```

## 📁 Project Structure

```
├── main.py                 # Main application file
├── bm25_values.json       # Saved BM25 encoder parameters
├── .env                   # Environment variables
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🔍 How It Works

1. **Dense Vectors**: Documents are converted to 384-dimensional vectors using HuggingFace's `all-MiniLM-L6-v2` model
2. **Sparse Vectors**: BM25 algorithm creates sparse representations focusing on keyword matching
3. **Hybrid Search**: Pinecone combines both vector types for optimal search results
4. **Retrieval**: LangChain's retriever interface provides easy integration with other LangChain components

## 🧪 Technical Details

- **Vector Dimension**: 384 (matching all-MiniLM-L6-v2 model)
- **Similarity Metric**: Dot product (required for sparse vector support)
- **Cloud Provider**: AWS (us-east-1 region)
- **Index Type**: Serverless for cost-effective scaling

## 📝 Dependencies

```txt
pinecone-client>=3.0.0
langchain-community
langchain-huggingface
pinecone-text
python-dotenv
transformers
torch
```

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🚨 Security Note

Remember to:
- Keep your API keys secure
- Use environment variables for sensitive data
- Add `.env` to your `.gitignore` file
- Never commit API keys to version control

## 📚 Resources

- [Pinecone Documentation](https://docs.pinecone.io/)
- [LangChain Documentation](https://docs.langchain.com/)
- [BM25 Algorithm](https://en.wikipedia.org/wiki/Okapi_BM25)
- [HuggingFace Transformers](https://huggingface.co/transformers/)

## 💡 Use Cases

- **Document Search**: Semantic + keyword search in document collections
- **RAG Systems**: Retrieval-Augmented Generation applications
- **Knowledge Bases**: Hybrid search in enterprise knowledge systems
- **Content Discovery**: Enhanced search in content management systems
