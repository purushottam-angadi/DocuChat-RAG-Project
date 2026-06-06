from langchain_community.document_loaders import TextLoader

# Create a loader instance
loader = TextLoader("document_loaders/notes.txt")

# Load the document into LangChain format
docs = loader.load()

print(docs[0].page_content)
