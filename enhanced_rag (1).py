#!/usr/bin/env python3
"""
Enhanced RAG System with Sentence Embeddings
Uses sentence-transformers for better semantic search
"""

import numpy as np
from typing import List, Dict, Tuple
import json


class EnhancedRAG:
    """
    RAG system using sentence embeddings (requires sentence-transformers)
    Falls back to simple embeddings if library not available
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.documents: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.model = None
        self.use_transformers = False
        
        # Try to load sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.use_transformers = True
            print(f"✓ Using sentence-transformers model: {model_name}")
        except ImportError:
            print("⚠ sentence-transformers not available, using simple embeddings")
            print("Install with: pip install sentence-transformers")
    
    def simple_embed(self, text: str) -> np.ndarray:
        """Simple character-level embedding as fallback"""
        # Create a simple hash-based embedding
        embedding = np.zeros(384)  # Match sentence-transformers dimension
        for i, char in enumerate(text.lower()):
            embedding[ord(char) % 384] += 1.0 / (i + 1)
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def embed(self, text: str) -> np.ndarray:
        """Embed text using available method"""
        if self.use_transformers and self.model:
            return self.model.encode(text, convert_to_numpy=True)
        else:
            return self.simple_embed(text)
    
    def add_documents(self, documents: List[str]):
        """Add documents and compute embeddings"""
        print(f"\n📚 Adding {len(documents)} documents...")
        
        for doc in documents:
            self.documents.append(doc)
            embedding = self.embed(doc)
            self.embeddings.append(embedding)
        
        print(f"✓ Total documents in system: {len(self.documents)}")
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity"""
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[int, str, float]]:
        """Search for relevant documents"""
        if not self.documents:
            return []
        
        query_embedding = self.embed(query)
        
        # Calculate similarities
        similarities = []
        for idx, doc_embedding in enumerate(self.embeddings):
            sim = self.cosine_similarity(query_embedding, doc_embedding)
            similarities.append((idx, self.documents[idx], sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[2], reverse=True)
        
        return similarities[:top_k]
    
    def generate_prompt(self, query: str, top_k: int = 3) -> str:
        """Generate a prompt with retrieved context for an LLM"""
        results = self.search(query, top_k)
        
        if not results:
            return f"Question: {query}\n\nNo relevant context found."
        
        prompt = "Context information:\n\n"
        for idx, (doc_idx, doc, score) in enumerate(results, 1):
            prompt += f"[{idx}] {doc}\n\n"
        
        prompt += f"Question: {query}\n\n"
        prompt += "Answer based on the context above:"
        
        return prompt
    
    def answer(self, query: str, top_k: int = 3) -> Dict:
        """Answer a query with retrieved context"""
        results = self.search(query, top_k)
        
        if not results:
            return {
                "query": query,
                "answer": "No relevant information found.",
                "sources": []
            }
        
        # Format sources
        sources = []
        for doc_idx, doc, score in results:
            sources.append({
                "id": doc_idx,
                "text": doc,
                "relevance_score": float(score)
            })
        
        # Generate answer (in a real system, you'd call an LLM here)
        answer = f"Based on the most relevant document (score: {results[0][2]:.3f}):\n\n"
        answer += results[0][1]
        
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "prompt": self.generate_prompt(query, top_k)
        }
    
    def save(self, filepath: str):
        """Save the RAG system to disk"""
        data = {
            "documents": self.documents,
            "embeddings": [emb.tolist() for emb in self.embeddings]
        }
        with open(filepath, 'w') as f:
            json.dump(data, f)
        print(f"✓ Saved RAG system to {filepath}")
    
    def load(self, filepath: str):
        """Load the RAG system from disk"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.documents = data["documents"]
        self.embeddings = [np.array(emb) for emb in data["embeddings"]]
        print(f"✓ Loaded {len(self.documents)} documents from {filepath}")


def demo():
    """Demonstrate the enhanced RAG system"""
    print("\n" + "=" * 70)
    print(" Enhanced RAG System with Semantic Search ".center(70, "="))
    print("=" * 70)
    
    # Initialize RAG
    rag = EnhancedRAG()
    
    # Sample knowledge base about AI and ML
    documents = [
        "Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed to think and learn like humans.",
        "Machine Learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed.",
        "Deep Learning is a subset of machine learning based on artificial neural networks with multiple layers.",
        "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and manipulate human language.",
        "Computer Vision is a field of AI that trains computers to interpret and understand the visual world from digital images or videos.",
        "Reinforcement Learning is a type of machine learning where an agent learns to make decisions by taking actions in an environment.",
        "Supervised Learning uses labeled training data to learn the relationship between input features and output labels.",
        "Unsupervised Learning finds hidden patterns or intrinsic structures in unlabeled data.",
        "Transfer Learning is a technique where a model trained on one task is repurposed for a second related task.",
        "Neural Networks are computing systems inspired by biological neural networks that constitute animal brains.",
        "Transformers are a type of neural network architecture that has revolutionized NLP tasks through attention mechanisms.",
        "Large Language Models (LLMs) are AI models trained on vast amounts of text data to understand and generate human language.",
        "RAG (Retrieval-Augmented Generation) combines information retrieval with text generation to provide more accurate and contextual responses.",
        "Fine-tuning is the process of taking a pre-trained model and training it further on a specific task or domain.",
        "Embeddings are dense vector representations of data that capture semantic meaning in a continuous space."
    ]
    
    # Add documents
    rag.add_documents(documents)
    
    # Test queries
    print("\n" + "=" * 70)
    print(" Query Testing ".center(70, "="))
    print("=" * 70)
    
    queries = [
        "What is machine learning?",
        "How do neural networks work?",
        "Explain retrieval augmented generation"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n🔍 Query {i}: {query}")
        print("-" * 70)
        
        result = rag.answer(query, top_k=3)
        
        print(f"\n💡 Answer:")
        print(result["answer"])
        
        print(f"\n📚 Top {len(result['sources'])} Retrieved Sources:")
        for j, source in enumerate(result["sources"], 1):
            print(f"\n  {j}. [Relevance: {source['relevance_score']:.4f}]")
            print(f"     {source['text']}")
        
        print("\n" + "=" * 70)
    
    # Save example
    print("\n💾 Saving RAG system...")
    rag.save("/home/claude/rag_system.json")
    print("\n✅ Demo complete!")


if __name__ == "__main__":
    demo()
