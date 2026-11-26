"""Load .txt, .md and .pdf files from a folder."""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Document:
    text: str
    source: str
    page: Optional[int] = None


def load_file(path: Path) -> List[Document]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return [Document(text=text, source=path.name)]
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(text=text, source=path.name, page=i))
        return docs
    return []


def load_directory(directory: Path) -> List[Document]:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Data directory not found: {directory}")
    docs: List[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            docs.extend(load_file(path))
    return docs
