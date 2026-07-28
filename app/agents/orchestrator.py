import sys
import os
sys.path.append(os.path.abspath('.'))

import chromadb
from langchain_ollama import OllamaEmbeddings, ChatOllama
from models.classifier import get_model, predict_disaster_image

def run_disaster_copilot(image_path):
    print('--- Step 1: Running Deep Learning Vision Model ---')
    model = get_model()
    dl_result = predict_disaster_image(image_path, model)
    print(f'Vision Model Output: {dl_result}')

    if 'error' in dl_result:
        return f"Image analysis failed: {dl_result['error']}"

    status = dl_result['status']
    confidence = dl_result['confidence']

    print('\n--- Step 2: Querying RAG Database for Protocols ---')
    client = chromadb.PersistentClient(path='chroma_db')
    collection = client.get_collection(name='disaster_protocols')
    embeddings = OllamaEmbeddings(model='nomic-embed-text')

    query = f'Action plan for {status} emergency scenario'
    query_vector = embeddings.embed_query(query)
    rag_matches = collection.query(query_embeddings=[query_vector], n_results=1)

    retrieved_protocol = rag_matches['documents'][0][0] if rag_matches['documents'] else 'No specific protocol found.'
    print(f'Retrieved Protocol Context:\n{retrieved_protocol}\n')

    print('--- Step 3: Local LLM (Mistral) Synthesizing Command Strategy ---')
    llm = ChatOllama(model='mistral')

    prompt = f"""You are an Emergency Command AI.
Vision Analysis Result: Area Status is {status} (Confidence: {confidence}%).
Official Retrieved Protocol: {retrieved_protocol}

Based strictly on this information, generate a 3-bullet point tactical directive for ground teams."""

    response = llm.invoke(prompt)
    return response.content

if __name__ == '__main__':
    test_image = 'data/raw/test_satellite.jpg'
    if os.path.exists(test_image):
        report = run_disaster_copilot(test_image)
        print('\n=== FINAL COMMAND REPORT ===\n')
        print(report)
    else:
        print('Test image missing!')
