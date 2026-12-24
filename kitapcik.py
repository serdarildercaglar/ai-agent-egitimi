"""Notebook 1'deki kitapçık kodu: PDF oku, taranmış sayfaya OCR yap, aranabilir hale getir."""

from langchain.chat_models import init_chat_model

model = init_chat_model("google_genai:gemini-3.5-flash-lite")

from pypdf import PdfReader

sayfalar = PdfReader("kitapcik.pdf").pages

import base64


def ocr(sayfa) -> str:
    """Taranmış sayfanın görüntüsünü modele okutur."""
    goruntu = base64.b64encode(sayfa.images[0].data).decode()
    cevap = model.invoke([{
        "role": "user",
        "content": [
            {"type": "text", "text": (
                "Bu sayfadaki tüm metni Markdown olarak yaz. Tabloları tablo olarak koru, "
                "el yazısı notları da ekle. Okuyamadığın yere [okunamadı] yaz, tahmin etme."
            )},
            {"type": "image", "base64": goruntu, "mime_type": "image/jpeg"},
        ],
    }])
    return cevap.text


metinler = [sayfa.extract_text() or ocr(sayfa) for sayfa in sayfalar]

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

belgeler = [Document(metin, metadata={"sayfa": no}) for no, metin in enumerate(metinler, 1)]
parcalar = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100).split_documents(belgeler)

depo = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"))
depo.add_documents(parcalar)

from langchain.tools import tool


@tool
def kitapcik_ara(soru: str) -> str:
    """Poyraz Gezi Kulübü üye kitapçığında arar: uçuş desteği, başvuru, bagaj, gönüllüler, iptal."""
    sonuclar = depo.similarity_search(soru, k=3)
    return "\n\n".join(f"[Sayfa {s.metadata['sayfa']}]\n{s.page_content}" for s in sonuclar)
