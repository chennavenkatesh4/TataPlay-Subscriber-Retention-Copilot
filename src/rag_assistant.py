import sys
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
import pandas as pd
import mock_llm

from sklearn.feature_extraction.text import TfidfVectorizer
from llm_client import call_llm


POLICY_DIR = PROJECT_ROOT / "data" / "policies"
EVAL_FILE = PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FALLBACK = "I don't have enough information to answer that."

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3


# --------------------------------------------------
# 1. TEXT CHUNKING
# --------------------------------------------------

def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character-based chunks."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap.")

    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        if start + size >= len(text):
            break

        start += size - overlap

    return chunks


def load_policy_documents(size=400, overlap=60):
    """Load and chunk all policy documents."""

    documents = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):

        text = file_path.read_text(encoding="utf-8")

        chunks = chunk_text(text, size, overlap)

        for chunk_number, chunk in enumerate(chunks):

            documents.append({
                "id": f"{file_path.name}_{chunk_number}",
                "source": file_path.name,
                "chunk": chunk_number,
                "text": chunk
            })

    return documents


# --------------------------------------------------
# 2. TF-IDF EMBEDDING MODEL
# --------------------------------------------------

class TfidfEmbeddingModel:
    """Generate dense TF-IDF vectors for ChromaDB."""

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

    def fit(self, documents):
        self.vectorizer.fit(documents)

    def encode(self, texts):

        vectors = self.vectorizer.transform(texts)

        return vectors.toarray().astype("float32").tolist()


# --------------------------------------------------
# 3. CHROMA VECTOR DATABASE
# --------------------------------------------------

class PolicyRetriever:
    """Build a ChromaDB collection and retrieve policy chunks."""

    def __init__(self, documents):

        self.documents = documents

        self.embedding_model = TfidfEmbeddingModel()

        texts = [
            item["text"]
            for item in documents
        ]

        self.embedding_model.fit(texts)

        self.client = chromadb.Client()

        # Separate collection names for different chunk configurations.
        collection_name = f"tata_policy_{len(documents)}_chunks"

        # Delete an existing collection before rebuilding it.
        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        embeddings = self.embedding_model.encode(texts)

        self.collection.add(
            ids=[item["id"] for item in documents],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": item["source"],
                    "chunk": item["chunk"]
                }
                for item in documents
            ]
        )

    def retrieve(self, query, k=3):
        """Retrieve the most relevant policy chunks."""

        query_embedding = self.embedding_model.encode([query])

        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(k, len(self.documents)),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved = []

        for index in range(len(result["documents"][0])):

            distance = result["distances"][0][index]

            retrieved.append({
                "source": result["metadatas"][0][index]["source"],
                "chunk": result["metadatas"][0][index]["chunk"],
                "text": result["documents"][0][index],
                "similarity": 1.0 - distance
            })

        return retrieved


# --------------------------------------------------
# 4. KEYWORD SEARCH BASELINE
# --------------------------------------------------

def keyword_search(question, documents):
    """Rank policy files using shared non-stopword terms."""

    stop_words = set(getattr(mock_llm, "STOP", []))

    question_words = set(
        re.findall(r"[a-z]+", question.lower())
    ) - stop_words

    scores = {}

    for document in documents:

        source = document["source"]

        document_words = set(
            re.findall(r"[a-z]+", document["text"].lower())
        )

        shared_words = question_words.intersection(document_words)

        scores[source] = scores.get(source, 0) + len(shared_words)

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )


# --------------------------------------------------
# 5. POLICY ANSWER GENERATION
# --------------------------------------------------

def build_context(results):

    return "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in results
    )


def generate_grounded_answer(question, results):
    """Generate an answer using only retrieved policy context."""

    context = build_context(results)

    system_prompt = """
POLICY ASSISTANT

You are a customer support policy assistant.

Answer questions using only the supplied policy context.

Do not invent policy information.
Do not use outside knowledge.

If the context does not contain the answer, say exactly:
I don't have enough information to answer that.

Give a clear and concise answer.
"""

    user_prompt = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    return call_llm(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        max_tokens=300
    )


def generate_ungrounded_answer(question):
    """Generate an answer without supplying policy context."""

    return call_llm(
        [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0.0,
        max_tokens=300
    )


# --------------------------------------------------
# 6. SIMILARITY THRESHOLD
# --------------------------------------------------

def calculate_threshold(evaluation, retriever):

    answerable_scores = []
    unanswerable_scores = []

    for row in evaluation.itertuples(index=False):

        retrieved = retriever.retrieve(row.question, k=1)

        similarity = retrieved[0]["similarity"]

        if pd.notna(row.expected_file):
            answerable_scores.append(similarity)
        else:
            unanswerable_scores.append(similarity)

    lowest_answerable = min(answerable_scores)
    highest_unanswerable = max(unanswerable_scores)

    threshold = (
        lowest_answerable + highest_unanswerable
    ) / 2

    print("\nSIMILARITY THRESHOLD")
    print("-" * 45)
    print("Lowest answerable:", round(lowest_answerable, 4))
    print("Highest unanswerable:", round(highest_unanswerable, 4))
    print("Selected threshold:", round(threshold, 4))

    if lowest_answerable <= highest_unanswerable:
        print(
            "WARNING: Answerable and unanswerable similarity scores overlap."
        )
        print(
            "A single threshold cannot perfectly separate both groups."
        )

    return threshold


def answer(question, retriever, threshold):

    results = retriever.retrieve(question, k=TOP_K)

    if results[0]["similarity"] < threshold:
        return FALLBACK

    return generate_grounded_answer(question, results)


# --------------------------------------------------
# 7. RAG EVALUATION
# --------------------------------------------------

def evaluate_rag(retriever, evaluation, threshold):

    results = []

    mock_llm.reset()

    print("\nRUNNING RAG EVALUATION")
    print("-" * 45)

    for index, row in enumerate(
        evaluation.itertuples(index=False),
        start=1
    ):

        question = row.question
        expected_file = row.expected_file

        retrieved = retriever.retrieve(question, k=TOP_K)

        top1_source = retrieved[0]["source"]
        top1_similarity = retrieved[0]["similarity"]

        hit_at_3 = (
            any(
                item["source"] == expected_file
                for item in retrieved
            )
            if pd.notna(expected_file)
            else False
        )

        grounded_answer = answer(
            question,
            retriever,
            threshold
        )

        ungrounded_answer = generate_ungrounded_answer(question)

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 4),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

        print(f"Processed {index}/{len(evaluation)} questions")

    output = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output.to_csv(
        OUTPUT_DIR / "rag_eval.csv",
        index=False
    )

    return output


# --------------------------------------------------
# 8. SMALLER CHUNK EXPERIMENT
# --------------------------------------------------

def compare_chunk_sizes(evaluation):

    print("\nCHUNK SIZE EXPERIMENT")
    print("-" * 45)

    experiment_results = []

    answerable = evaluation[
        evaluation["expected_file"].notna()
    ]

    for size, overlap in [
        (400, 60),
        (200, 30)
    ]:

        documents = load_policy_documents(size, overlap)

        retriever = PolicyRetriever(documents)

        top1_correct = 0
        top3_correct = 0

        for row in answerable.itertuples(index=False):

            retrieved = retriever.retrieve(row.question, k=3)

            if retrieved[0]["source"] == row.expected_file:
                top1_correct += 1

            if any(
                item["source"] == row.expected_file
                for item in retrieved
            ):
                top3_correct += 1

        experiment_results.append({
            "chunk_size": size,
            "overlap": overlap,
            "total_chunks": len(documents),
            "top1_correct": top1_correct,
            "top3_correct": top3_correct,
            "answerable_questions": len(answerable)
        })

        print(
            f"Size {size}, overlap {overlap}: "
            f"{len(documents)} chunks, "
            f"Top-1 {top1_correct}/{len(answerable)}, "
            f"Top-3 {top3_correct}/{len(answerable)}"
        )

    return pd.DataFrame(experiment_results)


# --------------------------------------------------
# 9. MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TATA PLAY RAG POLICY ASSISTANT")
    print("=" * 55)

    evaluation = pd.read_csv(EVAL_FILE)

    answerable = evaluation[
        evaluation["expected_file"].notna()
    ]

    unanswerable = evaluation[
        evaluation["expected_file"].isna()
    ]

    print("\nEvaluation questions:", len(evaluation))
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    # Load policies
    documents = load_policy_documents(
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    print("\nPOLICY DOCUMENTS")
    print("-" * 45)

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        print(file_path.name)

    print("\nTotal policy chunks:", len(documents))

    # Build retriever
    retriever = PolicyRetriever(documents)

    print("ChromaDB collection created successfully.")

    # Retrieval evaluation
    top1_correct = 0
    top3_correct = 0
    keyword_correct = 0
    answerable_scores = []

    print("\nRETRIEVAL EVALUATION")
    print("-" * 45)

    for row in answerable.itertuples(index=False):

        retrieved = retriever.retrieve(row.question, k=TOP_K)

        if retrieved[0]["source"] == row.expected_file:
            top1_correct += 1

        if any(
            item["source"] == row.expected_file
            for item in retrieved
        ):
            top3_correct += 1

        answerable_scores.append(
            retrieved[0]["similarity"]
        )

        keyword_results = keyword_search(row.question, documents)

        if keyword_results[0][0] == row.expected_file:
            keyword_correct += 1

    print("Top-1 correct:", top1_correct, "/", len(answerable))
    print("Top-3 correct:", top3_correct, "/", len(answerable))
    print("Keyword baseline:", keyword_correct, "/", len(answerable))

    print(
        "Answerable top-1 similarity range:",
        round(min(answerable_scores), 4),
        "to",
        round(max(answerable_scores), 4)
    )

    print(
        "Answerable mean similarity:",
        round(sum(answerable_scores) / len(answerable_scores), 4)
    )

    # Unanswerable questions
    print("\nUNANSWERABLE QUESTIONS")
    print("-" * 45)

    for row in unanswerable.itertuples(index=False):

        retrieved = retriever.retrieve(row.question, k=1)

        print(
            row.question,
            "->",
            round(retrieved[0]["similarity"], 4)
        )

    # Threshold
    threshold = calculate_threshold(evaluation, retriever)

    # Grounded and ungrounded evaluation
    rag_results = evaluate_rag(
        retriever,
        evaluation,
        threshold
    )

    # Answer evaluation
    grounded_correct = 0
    fallback_correct = 0

    for row in rag_results.itertuples(index=False):

        matching_fact = evaluation.loc[
            evaluation["question"] == row.question,
            "expected_fact"
        ].iloc[0]

        if pd.notna(row.expected_file):

            if str(matching_fact).lower() in str(
                row.grounded_answer
            ).lower():
                grounded_correct += 1

        else:

            if row.grounded_answer.strip() == FALLBACK:
                fallback_correct += 1

    print("\nGROUNDED ANSWER RESULTS")
    print("-" * 45)
    print("Correct grounded facts:", grounded_correct, "/", len(answerable))
    print("Correct unanswerable fallbacks:", fallback_correct, "/", len(unanswerable))

    # Chunk experiment
    chunk_results = compare_chunk_sizes(evaluation)

    chunk_results.to_csv(
        OUTPUT_DIR / "rag_chunk_experiment.csv",
        index=False
    )

    print("\nOUTPUT FILES")
    print("-" * 45)
    print("outputs/rag_eval.csv")
    print("outputs/rag_chunk_experiment.csv")

    print("\nRAG POLICY ASSISTANT EXECUTION COMPLETE.")


if __name__ == "__main__":
    main()