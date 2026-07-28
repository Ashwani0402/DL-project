import chromadb
from langchain_community.embeddings import OllamaEmbeddings

def query_vector_db():
    print('Connecting to ChromaDB...')
    client = chromadb.PersistentClient(path='chroma_db')
    collection = client.get_collection(name='disaster_protocols')

    embeddings = OllamaEmbeddings(model='nomic-embed-text')
    query_text = 'Where are the emergency shelters located?'
    query_vector = embeddings.embed_query(query_text)

    print(f'Query: {query_text}\n')
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=1
    )

    print('Matched Document from RAG:')
    print(results['documents'][0][0])

if __name__ == '__main__':
    query_vector_db()

