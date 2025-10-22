from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
import os
import cohere

os.environ["OPENAI_API_KEY"] = ""

chroma_db = Chroma(persist_directory="C:\\Narayana\\3.0\\Python\\Adv_Rag\\ingestion\\DB",
                   embedding_function=OpenAIEmbeddings())

# print(chroma_db.as_retriever().invoke(input="Performance summary for iteration-02"))

r_docs = chroma_db.similarity_search_with_score(
    query="Iteration‑01 Performance Summary",
    k=20
)

# Initialize the Cohere client with your API key
co = cohere.Client("c1qwtcaMMgeqSjvNk8PFKhj1oAjgTJ2wRXbE0Bzc")

# Example query
query = "Iteration‑01 Performance Summary"

# Candidate documents (from your search system)
# documents = [
#     "This laptop has a long battery life and is great for travel.",
#     "A powerful laptop with 32GB RAM, perfect for software development.",
#     "Lightweight laptop ideal for students taking notes in class.",
#     "Gaming laptop with high refresh rate display and RGB keyboard."
# ]
docs = [docs[0].page_content for docs in r_docs]
# Call the rerank endpoint
response = co.rerank(
    model="rerank-english-v3.0",  # or rerank-multilingual-v3.0
    query=query,
    documents=docs,
    top_n=3  # how many top results you want back
)
print(response)
print(type(response))
for idx, result in enumerate(response.results):
    print(f"Rank: {idx + 1}")
    print(f"Relevance Score: {result.relevance_score}")
    print("Index --> ",result.index)
    print(docs[result.index])
    print("--------")

# Iterate and map back to original docs
# for rank, item in enumerate(response, start=1):
#     print(rank)
#     print(item)
#     print("###")
#     # doc_text = docs[item["index"]]   # use index to fetch original doc
#     # score = item["relevance_score"]
#     # print(f"{rank}. {doc_text} (Score: {score:.4f})")


# # Print reranked results
# for idx, result in enumerate(response, start=1):
#     print(f"{idx}. {result.document['text']} (Score: {result.relevance_score:.4f})")

#
# print("@@@@@@@@@@@",r_docs)
# # r_docs = chroma_db.similarity_search_with_score(
# #     query="What is the average time for 'Cash Book Report 1' from iteration-02", k=5)
#
# for i in r_docs:
#     print("Text ---> ", i[0])
#     print("Score ->  ", i[1])
#     print("**************************************************************************")

# Iteration
# chroma = Chroma(
#     persist_directory="C:\\Narayana\\3.0\\Python\\Adv_Rag\\ingestion\\DB",
#     embedding_function=OpenAIEmbeddings()
# )
# print(chroma.add_documents(documents=docs))
