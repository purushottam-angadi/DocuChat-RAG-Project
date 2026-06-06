from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()

embedding_model = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embedding_model)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, 
                   "fetch_k": 10,
                   "lambda_mult": 0.5
 }
)

mistral = ChatMistralAI(model="mistral-small-2603")

# Define the prompt template
prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that answers questions based on the provided context. If you could not find the answer in the context, say you don't know."),
        ("human", """Context: {context} Question: {question} History: {history}""")
    ]
)


print("Rag system is ready! Ask your question:")
print("press 0 to exit")
chat_history = []
while True:
    query= input("Question: ")
    if query == "0":
        print("Exiting the RAG system. Goodbye!")
        break

    docs=retriever.invoke(query)
    context= "\n".join([doc.page_content for doc in docs])

    final_prompt = prompt_template.invoke({"context": context, "question": query, "history": "\n".join(chat_history)})

    response = mistral.invoke(final_prompt)

    print("Answer:", response.content)
    chat_history.append(f"User: {query}")
    chat_history.append(f"Assistant: {response.content}")