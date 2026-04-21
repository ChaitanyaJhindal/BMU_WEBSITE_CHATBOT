import os
import re
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer

# ==============================
# 🔐 Load ENV
# ==============================
load_dotenv()

CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE")

# ==============================
# 🔌 Connect to Chroma
# ==============================
client = chromadb.CloudClient(
    api_key=CHROMA_API_KEY,
    tenant=CHROMA_TENANT,
    database=CHROMA_DATABASE,
)

collection = client.get_or_create_collection(name="bmu_summaries")

# ==============================
# 🧠 Load Model
# ==============================
model = SentenceTransformer("all-MiniLM-L6-v2")

# ==============================
# 🔍 Query
# ==============================
query = input("Enter your query: ").lower()

query_embedding = model.encode([query]).tolist()

# ==============================
# 🔎 Get more candidates first
# ==============================
results = collection.query(
    query_embeddings=query_embedding,
    n_results=10   # 🔥 get more, then rerank
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]
distances = results["distances"][0]

# ==============================
# 🧠 Hybrid scoring
# ==============================
def keyword_score(query, text):
    query_words = set(re.findall(r'\w+', query))
    text_words = set(re.findall(r'\w+', text.lower()))
    
    if not query_words:
        return 0
    
    overlap = query_words.intersection(text_words)
    return len(overlap) / len(query_words)


final_results = []

for doc, meta, dist in zip(documents, metadatas, distances):
    semantic_sim = 1 - dist
    
    kw_score = keyword_score(query, doc)
    
    # 🔥 Hybrid score (tunable)
    final_score = (0.7 * semantic_sim) + (0.3 * kw_score)
    
    final_results.append({
        "summary": doc,
        "url": meta["url"],
        "score": final_score,
        "semantic": semantic_sim,
        "keyword": kw_score
    })

# ==============================
# 🔥 Sort by hybrid score
# ==============================
final_results = sorted(final_results, key=lambda x: x["score"], reverse=True)[:3]

# ==============================
# 📊 Display
# ==============================
print("\n🔍 Top 3 Hybrid Results:\n")

for i, res in enumerate(final_results):
    print(f"Result {i+1}:")
    print(f"Final Score: {res['score']:.4f}")
    print(f"Semantic: {res['semantic']:.4f} | Keyword: {res['keyword']:.4f}")
    print(f"Summary: {res['summary']}")
    print(f"URL: {res['url']}")
    print("-" * 50)