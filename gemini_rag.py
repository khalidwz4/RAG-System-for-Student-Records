#!/usr/bin/env python3
"""
RAG System for Student Records using Google Gemini and LangChain
Uses your sectionA.txt file with student information
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check if API key is set
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    print("ERROR: GOOGLE_API_KEY not found in .env file")
    print("Get your key from: https://makersuite.google.com/app/apikey")
    sys.exit(1)

# Check if data file exists
DATA_FILE = "sectionA.txt"
if not Path(DATA_FILE).exists():
    print(f"ERROR: {DATA_FILE} not found in current directory")
    print(f"Please create {DATA_FILE} with your student data")
    sys.exit(1)

# ===========================================
# IMPORT GEMINI & LANGCHAIN MODULES
# ===========================================
try:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from langchain.document_loaders import TextLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.vectorstores import Chroma
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate

    print("✓ All packages imported successfully")
except ImportError as e:
    print(f"ERROR: Missing package. Install with: pip install -r requirements.txt")
    print(f"Error details: {e}")
    sys.exit(1)


# ===========================================
# 1. LOAD STUDENT DOCUMENT
# ===========================================
def load_student_data():
    """Load your sectionA.txt file"""
    print(f"\n📂 Loading {DATA_FILE}...")
    try:
        loader = TextLoader(DATA_FILE, encoding='utf-8')
        documents = loader.load()
        print(f"   ✓ Loaded {len(documents)} document(s)")
        print(f"   ✓ Document size: {len(documents[0].page_content)} characters")

        # Show sample of data
        print(f"\n📝 Sample from {DATA_FILE}:")
        print("-" * 40)
        sample = documents[0].page_content[:300]
        print(sample)
        if len(documents[0].page_content) > 300:
            print("...")
        print("-" * 40)

        return documents
    except Exception as e:
        print(f"   ✗ Error loading {DATA_FILE}: {e}")
        sys.exit(1)


# ===========================================
# 2. SPLIT INTO CHUNKS
# ===========================================
def split_documents(documents):
    """Split document into manageable chunks"""
    print(f"\n✂️  Splitting document into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,  # Size of each chunk
        chunk_overlap=100,  # Overlap between chunks
        length_function=len,
        separators=["\n\n", "\nStudent Name:", "\n", " "]  # Split by student records
    )

    chunks = text_splitter.split_documents(documents)
    print(f"   ✓ Created {len(chunks)} chunks")

    # Show chunk sizes
    print(f"   ✓ Chunk sizes: {[len(chunk.page_content) for chunk in chunks[:3]]}...")

    return chunks


# ===========================================
# 3. CREATE EMBEDDINGS WITH GEMINI
# ===========================================
def create_embeddings():
    """Initialize Gemini embedding model"""
    print(f"\n🔤 Creating embeddings using Gemini...")

    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=GOOGLE_API_KEY
        )
        print("   ✓ Gemini embedding model loaded")
        return embeddings
    except Exception as e:
        print(f"   ✗ Error creating embeddings: {e}")
        print("   Check your GOOGLE_API_KEY in .env file")
        sys.exit(1)


# ===========================================
# 4. CREATE VECTOR DATABASE
# ===========================================
def create_vector_store(chunks, embeddings):
    """Store embeddings in Chroma vector database"""
    print(f"\n🗃️  Creating vector database...")

    try:
        # Delete existing database if you want fresh start
        db_path = "./chroma_db_students"
        if Path(db_path).exists():
            print(f"   ⚠️  Found existing database, reusing...")

        # Create vector store
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=db_path,
            collection_name="student_records"
        )

        vector_store.persist()
        print(f"   ✓ Vector database created at '{db_path}'")
        print(f"   ✓ Stored {len(chunks)} chunks")

        return vector_store
    except Exception as e:
        print(f"   ✗ Error creating vector store: {e}")
        sys.exit(1)


# ===========================================
# 5. SET UP GEMINI LLM
# ===========================================
def setup_gemini_llm():
    """Initialize Gemini chat model"""
    print(f"\n🤖 Setting up Gemini LLM...")

    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            temperature=0.1,  # Low temperature for factual answers
            google_api_key=GOOGLE_API_KEY,
            max_output_tokens=500,
            top_p=0.95,
            top_k=40,
            timeout=30  # Timeout in seconds
        )
        print("   ✓ Gemini-pro model loaded")
        return llm
    except Exception as e:
        print(f"   ✗ Error setting up Gemini: {e}")
        sys.exit(1)


# ===========================================
# 6. CREATE RAG CHAIN
# ===========================================
def create_rag_chain(vector_store, llm):
    """Create the complete RAG pipeline"""
    print(f"\n🔗 Creating RAG pipeline...")

    # Create retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 4,  # Retrieve top 4 chunks
            "score_threshold": 0.5  # Minimum similarity score
        }
    )

    # Custom prompt template for student records
    prompt_template = """You are a helpful assistant that answers questions about student records.
Use ONLY the information provided in the context below. Do not use any outside knowledge.
If the information is not in the context, say "I cannot find that information in the student records."

CONTEXT:
{context}

QUESTION: {question}

ANSWER BASED ON STUDENT RECORDS:"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # Create RAG chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True,
        verbose=False  # Set to True to see detailed processing
    )

    print("   ✓ RAG pipeline created")
    return qa_chain


# ===========================================
# 7. TEST FUNCTIONS
# ===========================================
def test_without_rag(query, llm):
    """Test Gemini without RAG (direct question)"""
    print(f"\n❓ DIRECT TO GEMINI (No RAG):")
    print(f"   Question: {query}")

    try:
        response = llm.invoke(query)
        print(f"   Answer: {response.content}")
    except Exception as e:
        print(f"   Error: {e}")

    return response.content if 'response' in locals() else None


def test_with_rag(query, qa_chain):
    """Test with RAG"""
    print(f"\n🔍 WITH RAG SYSTEM:")
    print(f"   Question: {query}")

    try:
        result = qa_chain({"query": query})
        print(f"   Answer: {result['result']}")

        # Show confidence
        if result['source_documents']:
            print(f"   📚 Sources used: {len(result['source_documents'])} chunks")

        return result
    except Exception as e:
        print(f"   Error: {e}")
        return None


# ===========================================
# 8. DEMONSTRATION
# ===========================================
def run_demonstration(qa_chain, llm):
    """Run a demonstration comparing with/without RAG"""
    print("\n" + "=" * 70)
    print("DEMONSTRATION: Comparing With vs Without RAG")
    print("=" * 70)

    test_queries = [
        "What is John Smith's student ID?",
        "Which students are taking Computer Science 101?",
        "What courses is Sarah Johnson enrolled in?",
        "Find all Computer Science majors and their emails",
        "Who has the highest GPA?",
        "What is Robert Wilson's email address?"
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'=' * 70}")
        print(f"TEST {i}: {query}")
        print(f"{'=' * 70}")

        # Test without RAG
        test_without_rag(query, llm)

        # Test with RAG
        result = test_with_rag(query, qa_chain)

        # Wait for user to continue
        if i < len(test_queries):
            input(f"\nPress Enter for next test...")


# ===========================================
# 9. INTERACTIVE MODE
# ===========================================
def interactive_mode(qa_chain, llm):
    """Let user ask their own questions"""
    print("\n" + "=" * 70)
    print("INTERACTIVE MODE")
    print("Ask any question about the student records")
    print("Commands: 'compare' (with/without RAG), 'exit', 'sources'")
    print("=" * 70)

    while True:
        print("\n" + "-" * 40)
        query = input("\nYour question: ").strip()

        if not query:
            continue

        if query.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break

        elif query.lower() == 'compare':
            # Compare with and without RAG
            test_query = input("Enter question to compare: ").strip()
            if test_query:
                test_without_rag(test_query, llm)
                test_with_rag(test_query, qa_chain)

        elif query.lower() == 'sources':
            # Show available student names
            print("\n📋 Available students in records:")
            print("John Smith, Sarah Johnson, Michael Chen, Emily Davis, Robert Wilson")

        else:
            # Normal RAG query
            try:
                result = qa_chain({"query": query})
                print(f"\n✅ Answer: {result['result']}")

                # Ask if user wants to see sources
                show_sources = input("\nShow source documents? (y/n): ").lower()
                if show_sources == 'y':
                    print(f"\n📑 Source documents used:")
                    for i, doc in enumerate(result['source_documents'], 1):
                        print(f"\n--- Source {i} ---")
                        print(doc.page_content)
                        print(f"Similarity score: {doc.metadata.get('score', 'N/A')}")
            except Exception as e:
                print(f"Error: {e}")


# ===========================================
# MAIN EXECUTION
# ===========================================
def main():
    """Main function to run the RAG system"""
    print("\n" + "⭐" * 70)
    print("STUDENT RECORDS RAG SYSTEM USING GOOGLE GEMINI")
    print("⭐" * 70)

    # Step 1: Load data
    documents = load_student_data()

    # Step 2: Split into chunks
    chunks = split_documents(documents)

    # Step 3: Create embeddings
    embeddings = create_embeddings()

    # Step 4: Create vector store
    vector_store = create_vector_store(chunks, embeddings)

    # Step 5: Setup Gemini LLM
    llm = setup_gemini_llm()

    # Step 6: Create RAG chain
    qa_chain = create_rag_chain(vector_store, llm)

    print("\n" + "✅" * 70)
    print("RAG SYSTEM READY!")
    print("✅" * 70)

    # Run demonstration
    run_demonstration(qa_chain, llm)

    # Enter interactive mode
    interactive_mode(qa_chain, llm)


if __name__ == "__main__":
    main()