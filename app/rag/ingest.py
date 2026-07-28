import chromadb
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def build_vector_db():
    print('Loading nuclear disaster protocols...')
    loader = TextLoader('data/raw/nuclear_protocols.txt', encoding='utf-8')
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model='nomic-embed-text')
    client = chromadb.PersistentClient(path='chroma_db')
    
    try:
        client.delete_collection(name='nuclear_protocols')
    except Exception:
        pass
        
    collection = client.create_collection(name='nuclear_protocols')
    
    for i, chunk in enumerate(chunks):
        vector = embeddings.embed_query(chunk.page_content)
        collection.add(
            documents=[chunk.page_content],
            embeddings=[vector],
            ids=[f'doc_{i}']
        )
    
    print('Nuclear Protocol Vector DB successfully built!')

if __name__ == '__main__':
    build_vector_db()
