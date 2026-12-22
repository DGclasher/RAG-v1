from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from pathlib import Path
class DocumentLoader:
    def __init__(self, file_path):
        self.file_path = file_path

    def load_documents(self):
        print(f"Loading documents from: {self.file_path}")
        loader = DirectoryLoader(self.file_path, glob="**/*.pdf", loader_cls=PyMuPDFLoader)
        return loader.load()

base_dir = Path(__file__).resolve().parent
# print(f"Base directory: {base_dir}")
loader = DocumentLoader(base_dir/"knowledgebase")