from langchain_community.document_loaders import PyPDFLoader    

data= PyPDFLoader("document_loaders/AI_crop.pdf")

docs = data.load()

print(docs[6].page_content)