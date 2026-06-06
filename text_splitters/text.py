# from langchain_community.document_loaders import TextLoader
# from langchain_text_splitters import CharacterTextSplitter

# splitter = CharacterTextSplitter(chunk_size=10,
#                                  separator="",
#                                  chunk_overlap=1)

# data= TextLoader("text_splitters/notes.txt")

# docs = data.load()

# chunks = splitter.split_documents(docs)

# print(chunks)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter , TokenTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
                                         chunk_overlap=200) 
