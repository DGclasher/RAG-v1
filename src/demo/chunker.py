from langchain_text_splitters import RecursiveCharacterTextSplitter

class Chunker:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
        )

    def chunk_documents(self, documents):
        print(f"Chunking {len(documents)} documents...")
        return self.text_splitter.split_documents(documents)

chunker = Chunker(chunk_size=1000, chunk_overlap=200)