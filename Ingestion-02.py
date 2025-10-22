import pandas as pd
# from llama_index.core import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
import os
from langchain_core.documents import Document

os.environ["OPENAI_API_KEY"] = ""
df = pd.read_excel("C:\\Narayana\\3.0\\Python\\Adv_Rag\\ingestion\\Data\\Data_Llama_02.xlsx",header=1)
# print(df.head(2))

docs = []

for i, row in df.iterrows():
    content = " | ".join([f"{col}: {row[col]}" for col in df.columns])
    # print(content)
    metadata = {
        "Date": "03/24/2024",
        "Iteration": row["Iteration"],
        "Report Name": row["Label"],
        "row_index": i
    }

    docs.append(Document(page_content=content,metadata=metadata))
content = """
Iteration-02 Performance Summary
Date: The report was generated on 03/24/1988.
Iteration‑02 Performance Summary
Overall
- Total Samples: 850
- Overall Average Response Time: ~475s
- Median: ~205s
- 95% Line: ~957s
- Error Rate: ~56% (high failure rate)
- Throughput: ~0.026 requests/sec
This indicates significant performance instability, with high variability in response times and a large proportion of errors.

Key Observations by Report
- Fastest Average Response:
- Ambeded Balance Report (84.6s avg) and Cash Book Report OPS (144.4s avg).
- However, both still show non‑trivial error rates (33.7% and 5.6% respectively).
- Slowest Average Response:
- Deleted Items Report (883.2s avg) and Summary Report Inc Tie Out (800.9s avg).
- Both also have very high error rates (74–81%).
- High Error % (>70%):
- Deleted Items Report (74.1%)
- Cash Book Report 1 (73.6%)
- Summary Report Inc Tie Out (80.6%)
- Summary Report 1 (71.5%)
- Summary Report 2 (75.5%)
- Aged Cah Report 1 (85.2%)
- Moderate Error % (30–55%):
- EC2 Button Click Cash Rexcpress (15.8%)
- UTL Screen Normal Export (55.2%)
- Cash Control Recon Report (9.9%)
- Cash Book Report (35.2%)
- Aged Rec Cash Report (11.8%)
- Cash Book Report 2 (54.4%)
- Cash All Report (28.6%)
- Pos UTL Report (45.4%)
- Swap OTC Daily Summary Report (75.8%)

Performance Risks
- High variability: Some reports respond in under 200s, while others exceed 800s.
- Error rates are critical: More than half of the reports have error rates above 50%, making them unreliable.
- Throughput is very low: At ~0.026/sec, the system cannot handle concurrent load effectively.

Recommended Next Steps
- Investigate high‑error reports (Summary Reports, Deleted Items, Aged Cah Report 1) — these are the biggest bottlenecks.
- Profile database queries / backend services for reports with extreme latency (>700s).
- Optimize or batch exports for heavy reports like UTL Screen Normal Export and Cash Book Reports.
- Run with smaller loads to isolate whether failures are due to scaling or inherent inefficiencies

"""
metadata = {
        "Report Date": "03/24/2024",
        "Summary": "Summary of Iteration-02",
        "Report Location": "f:drive//Test2"
    }
docs.append(Document(page_content=content,metadata=metadata))


print(docs)

chroma = Chroma.from_documents(documents=docs,embedding=OpenAIEmbeddings(),persist_directory="C:\\Narayana\\3.0\\Python\\Adv_Rag\\ingestion\\DB")
r_docs = chroma.similarity_search_with_score(query="What is the average time for 'Cash Book Report 1' from iteration-02",k=5)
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