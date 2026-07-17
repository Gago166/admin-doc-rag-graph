# 文本加载 修正导入
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
# 文本切分器 修正导入
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Embedding向量化模型（OpenAI 导入没变）
from llama_index.embeddings.dashscope import DashScopeEmbedding
# 方式1：加载本地txt文件
loader = TextLoader("员工考勤与报销制度.txt", encoding="utf-8")
docs = loader.load()

# 初始化分割器
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=30,  # 每个文本块最大字符数
    chunk_overlap=5,  # 块之间重叠字符（防止语义断裂）
    length_function=len,  # 统计长度方式
    separators=["\n", "，"]  # 分割优先级
)

# 执行切分，得到多个小块文档
split_docs = text_splitter.split_documents(docs)

# 初始化 Embedding 模型
embedding = DashScopeEmbeddings(model="text-embedding-v4", dashscope_api_key="sk-ws-H.RYRPHRI.yAxH.MEQCIEdRfp5a6cCQqaVL6v2AXdGoEbJBt5pynvM5SqhMvPp4AiAGXJEaJJOnkc5iXz0YktjISJVK2b73HILqRmwMgHIJJw")

# ========== 方案B：本地磁盘持久化（推荐，永久保存向量库） ==========
# persist_directory：向量库存储文件夹，自动创建
persist_dir = "./chroma_attendance_db"
db = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding,
    persist_directory=persist_dir
)

# 持久化落地磁盘（新版本langchain-chroma内部自动持久，可省略，但写上兼容旧版）
db.persist()
print(f"向量库已存入文件夹：{persist_dir}")

# ========== 3、常用向量库操作示例 ==========
# 3.1 相似度检索（核心：输入问题，返回最相似文本块）
query = "报销流程是什么"
# k=2 返回匹配度最高2条
similar_docs = db.similarity_search(query, k=2)
print("\n===== 相似度检索结果 =====")
for res in similar_docs:
    print(res.page_content)

# 3.2 带分数的相似度检索（返回距离分数，分数越小越相似）
similar_docs_with_score = db.similarity_search_with_score(query, k=2)
print("\n===== 带相似度分数结果 =====")
for doc, score in similar_docs_with_score:
    print(f"相似度分数：{score}，文本：{doc.page_content}")

# ========== 4、程序重启后加载已有向量库（不用重复切分、向量化） ==========
# def load_exist_chroma():
#     persist_dir = "./chroma_attendance_db"
#     embedding = OpenAIEmbeddings()
#     db = Chroma(
#         persist_directory=persist_dir,
#         embedding_function=embedding
#     )
#     return db
# db = load_exist_chroma()
