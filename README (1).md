# Simple RAG (Retrieval-Augmented Generation) System

A lightweight implementation of RAG for document retrieval and question answering.

## 📋 Overview

This project provides two implementations:

1. **simple_rag.py** - Basic RAG using TF-IDF vectorization (no dependencies)
2. **enhanced_rag.py** - Advanced RAG using sentence embeddings (optional: sentence-transformers)

## 🚀 Quick Start

### Run Basic RAG (no installation needed)

```bash
python3 simple_rag.py
```

### Run Enhanced RAG

```bash
# Optional: Install sentence-transformers for better embeddings
pip install sentence-transformers --break-system-packages

# Run the enhanced version
python3 enhanced_rag.py
```

## 📖 How It Works

### Basic RAG Flow

1. **Document Ingestion**: Add documents to the knowledge base
2. **Vectorization**: Convert documents to numerical vectors (TF-IDF or embeddings)
3. **Retrieval**: Find most relevant documents using cosine similarity
4. **Generation**: Use retrieved context to answer queries

### Architecture

```
Query → Embedding → Similarity Search → Top-K Documents → Context → Answer
                            ↑
                    Document Store
```

## 💡 Usage Examples

### Simple RAG

```python
from simple_rag import SimpleRAG

# Create instance
rag = SimpleRAG()

# Add documents
documents = [
    "Python is a programming language.",
    "Machine learning uses algorithms to learn from data.",
    "Neural networks are inspired by the human brain."
]
rag.add_documents(documents)

# Query
result = rag.answer("What is machine learning?", top_k=2)
print(result["answer"])
```

### Enhanced RAG

```python
from enhanced_rag import EnhancedRAG

# Create instance
rag = EnhancedRAG()

# Add documents
rag.add_documents(documents)

# Search
results = rag.search("neural networks", top_k=3)
for idx, doc, score in results:
    print(f"Score: {score:.3f} - {doc}")

# Save and load
rag.save("my_rag.json")
rag.load("my_rag.json")
```

## 🔧 Features

### Simple RAG
- ✅ No dependencies (only NumPy)
- ✅ TF-IDF vectorization
- ✅ Cosine similarity search
- ✅ Fast and lightweight

### Enhanced RAG
- ✅ Semantic embeddings (sentence-transformers)
- ✅ Better retrieval quality
- ✅ Save/load functionality
- ✅ Fallback to simple embeddings if dependencies unavailable

## 📊 Use Cases

- **Question Answering**: Answer questions based on your documents
- **Document Search**: Find relevant information quickly
- **Knowledge Base**: Build a searchable knowledge repository
- **Chatbots**: Provide context-aware responses
- **Research**: Quickly find relevant papers or articles

## 🔄 Integration with LLMs

The RAG system generates prompts with retrieved context. You can integrate with any LLM:

```python
# Get context
result = rag.answer("your question", top_k=3)
prompt = result["prompt"]

# Send to your LLM
# response = your_llm.generate(prompt)
```

## 🛠️ Customization

### Adjust retrieval parameters

```python
# Get more documents
result = rag.answer(query, top_k=5)

# Access raw search results
results = rag.search(query, top_k=10)
```

### Use custom documents

```python
# Load from file
with open('documents.txt', 'r') as f:
    docs = f.readlines()
rag.add_documents(docs)
```

## 📈 Performance Tips

1. **Document Size**: Chunk large documents into smaller pieces (200-500 words)
2. **Top-K**: Use 3-5 documents for best context without overwhelming the LLM
3. **Preprocessing**: Clean and normalize your documents before adding
4. **Embeddings**: Use sentence-transformers for better semantic understanding

## 🔍 How Retrieval Works

1. **TF-IDF** (simple_rag.py):
   - Term Frequency: How often a word appears in a document
   - Inverse Document Frequency: How rare/important a word is
   - Best for: Keyword matching, exact terms

2. **Embeddings** (enhanced_rag.py):
   - Dense vector representations
   - Captures semantic meaning
   - Best for: Conceptual similarity, paraphrasing

## 🎯 Next Steps

To build a production RAG system, consider:

- **Vector Databases**: Pinecone, Weaviate, Milvus, ChromaDB
- **Better Embeddings**: OpenAI embeddings, Cohere embeddings
- **LLM Integration**: OpenAI GPT, Claude, Llama
- **Chunking Strategies**: Recursive splitting, semantic chunking
- **Hybrid Search**: Combine keyword and semantic search
- **Evaluation**: Measure retrieval quality and answer accuracy

## 📝 License

MIT License - Feel free to use and modify!

## 🤝 Contributing

Contributions welcome! This is a learning project to understand RAG fundamentals.
