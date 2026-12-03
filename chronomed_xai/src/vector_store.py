import chromadb


def create_vector_store(summaries, storage_path="outputs/vector_db"):
    client = chromadb.PersistentClient(path=storage_path)

    try:
        client.delete_collection("patient_cases")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name="patient_cases"
    )

    documents = []
    ids = []
    metadatas = []

    for patient_id, summary in summaries.items():
        documents.append(summary)
        ids.append(patient_id)
        metadatas.append({"patient_id": patient_id})

    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )

    return collection


def retrieve_case_documents(collection, query_text, top_k=5):
    return collection.query(
        query_texts=[query_text],
        n_results=top_k
    )