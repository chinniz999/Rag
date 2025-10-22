import pandas as pd
# from llama_index.core import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
import os
from langchain_core.documents import Document

os.environ["OPENAI_API_KEY"] = ""
df = pd.read_excel("C:\\Narayana\\3.0\\Python\\Adv_Rag\\ingestion\\Data\\Data_Llama.xlsx",header=1)
# print(df.head(2))

docs = []

for i, row in df.iterrows():
    content = " | ".join([f"{col}: {row[col]}" for col in df.columns])
    # print(content)
    metadata = {
        "Date": "02/21/2024",
        "Iteration": row["Iteration"],
        "Report Name": row["Label"],
        "row_index": i
    }

    docs.append(Document(page_content=content,metadata=metadata))
content = """
## Iteration‑01 Performance Summary

### Overall
- **Total Samples:** 850  
- **Overall Average Response Time:** ~473 s  
- **Median:** ~204 s  
- **95% Line:** ~959 s  
- **Error Rate:** ~58% (very high)  
- **Throughput:** ~0.028 requests/sec  

This indicates **serious performance instability**: high response times, wide variability, and more than half of requests failing.

---

### Best & Worst Performers
- **Fastest Average Response:**  
  - *Ambeded Balance Report* (83 s avg)  
  - *Cash Book Report OPS* (143 s avg)  
  - *Cash Book Report 1* (173 s avg)  
  These are relatively quick but still show **non‑trivial error rates** (32–86%).  

- **Slowest Average Response:**  
  - *Deleted Items Report* (885 s avg)  
  - *Summary Report Inc Tie Out* (799 s avg)  
  - *Cash Book Report* (779 s avg)  
  These reports are **very slow** and also have high error percentages (36–82%).  

---

### Error Rate Highlights
- **Extremely High Error % (>70%):**  
  - *Deleted Items Report* (75.5%)  
  - *Cash Book Report 1* (75.1%)  
  - *Summary Report Inc Tie Out* (82.0%)  
  - *Summary Report 1* (72.9%)  
  - *Summary Report 2* (76.9%)  
  - *Aged Cah Report 1* (86.7%)  
  - *Swap OTC Daily Summary Report* (77.2%)  

- **Moderate Error % (30–55%):**  
  - *UTL Screen Normal Export* (56.6%)  
  - *Cash Book Report 2* (55.9%)  
  - *Cash Book Report* (36.6%)  
  - *Ambeded Balance Report* (32.3%)  
  - *Pos UTL Report* (46.8%)  

- **Lower Error % (<15%):**  
  - *EC2 Button Click Cash Rexcpress* (14.2%)  
  - *Cash Control Recon Report* (8.7%)  
  - *Aged Rec Cash Report* (10.3%)  
  - *Cash All Report* (27.1%)  

---

### Key Risks
- **High error rates dominate**: More than half of the reports have >70% errors.  
- **Throughput is critically low**: ~0.028/sec means the system cannot handle load.  
- **Latency is inconsistent**: Some reports return in ~80–200s, others take ~800–900s.  

---

###Recommendations
1. **Prioritize failing reports** (*Summary Reports, Deleted Items, Aged Cah Report 1*) — these are the biggest blockers.  
2. **Investigate backend bottlenecks** (DB queries, joins, heavy exports) for reports with >700s latency.  
3. **Isolate load vs. logic issues** by testing smaller sample sizes.  
4. **Optimize or batch heavy exports** like *UTL Screen Normal Export* and *Cash Book Reports*.  

---
"""
metadata = {
        "Report Date": "02/21/2024",
        "Summary": "Summary of Iteration-01",
        "Report Location": "f:drive//Test1"
    }
docs.append(Document(page_content=content,metadata=metadata))


print(docs)

chroma = Chroma.from_documents(documents=docs,embedding=OpenAIEmbeddings(),persist_directory="C:\\Narayana\\3.0\\Python\\Adv_Rag\\ingestion\\DB")
r_docs = chroma.similarity_search_with_score(query="What is the average time for 'Cash Book Report 1' from iteration-01",k=5)
print(r_docs)
for i in r_docs:
    print("Text ---> ", i[0])
    print("Score ->  ", i[1])
    print("**************************************************************************")

# retriever = chroma.as_retriever()

# chroma = Chroma(
#     persist_directory="C:\\Narayana\\3.0\\Python\\Adv_Rag\\ingestion\\DB3",
#     embedding_function=OpenAIEmbeddings()
# )
# print(chroma.add_documents(documents=docs))
# r_docs = chroma.similarity_search_with_score(query="What is the average time for 'Cash Book Report 1' from iteration-02",k=5)
# print(r_docs)