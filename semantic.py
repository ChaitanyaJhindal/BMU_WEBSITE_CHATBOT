import os
import re
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
import trafilatura
from groq import Groq

# ==============================
# 🔐 Load ENV
# ==============================
load_dotenv()

CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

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
# 🧠 Load Embedding Model
# ==============================
model = SentenceTransformer("all-MiniLM-L6-v2")

# ==============================
# 🤖 Load Groq Client
# ==============================
groq_client = Groq(api_key=GROQ_API_KEY)

# ==============================
# 🔍 Query Input
# ==============================
query = input("Enter your query: ").lower()

query_embedding = model.encode([query]).tolist()

# ==============================
# 🔎 Retrieve candidates
# ==============================
results = collection.query(
    query_embeddings=query_embedding,
    n_results=10
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]
distances = results["distances"][0]

# ==============================
# 🧠 Keyword scoring
# ==============================
def keyword_score(query, text):
    query_words = set(re.findall(r'\w+', query))
    text_words = set(re.findall(r'\w+', text.lower()))
    
    if not query_words:
        return 0
    
    overlap = query_words.intersection(text_words)
    return len(overlap) / len(query_words)

# ==============================
# 🔥 Hybrid ranking
# ==============================
final_results = []

for doc, meta, dist in zip(documents, metadatas, distances):
    semantic_sim = 1 - dist
    kw_score = keyword_score(query, doc)
    
    final_score = (0.65 * semantic_sim) + (0.35 * kw_score)
    
    final_results.append({
        "summary": doc,
        "url": meta["url"],
        "score": final_score
    })

final_results = sorted(final_results, key=lambda x: x["score"], reverse=True)[:3]

# ==============================
# 📊 Show top results
# ==============================
print("\n🔍 Top Results:\n")

for i, res in enumerate(final_results):
    print(f"{i+1}. {res['url']} (Score: {res['score']:.4f})")

# ==============================
# 🌐 Fetch top URL content
# ==============================
top_url = final_results[0]["url"]

print("\n🌐 Fetching content from:", top_url)

downloaded = trafilatura.fetch_url(top_url)

if downloaded is None:
    print("❌ Failed to fetch page")
    exit()

clean_text = trafilatura.extract(downloaded)

if not clean_text:
    print("❌ No content extracted")
    exit()

# 🔥 Limit context size (VERY IMPORTANT)
context = clean_text[:4000]  # truncate for token safety

# ==============================
# 🤖 LLM (Groq) Answer Generation
# ==============================
prompt = f"""
You are an intelligent assistant.

Answer the user's question strictly using the provided context.
If the answer is not present, say "Not found in context".
Also try keep to the answer concise and to the point.
do not give any extra stars or marks just simple text answer.
Context:
{context}

Question:
{query}
"""

response = groq_client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {"role": "system", "content": "You answer questions based only on provided context."},
        {"role": "user", "content": prompt}
    ],
    temperature=0.2
)

answer = response.choices[0].message.content

# ==============================
# 📢 Final Output
# ==============================
print("\n🤖 Answer:\n")
print(answer)