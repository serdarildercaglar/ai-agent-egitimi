"""Notebook kodunu sahte modelle, uçuş aramasını gerçek MCP sunucusuyla çalıştırır."""

import ast
import asyncio
import inspect
import json
import os
import shutil
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

KOK = Path(__file__).parent
DERSLER = ["01_langchain_ile_seyahat_ajani", "02_langgraph_ile_seyahat_ajani"]
UCUS_GUNU = f"{date.today() + timedelta(days=14):%d/%m/%Y}"
OCR_METNI = "| İzmir | 850 TL |\nNot: Ocak ve şubatta İzmir desteği 1.300 TL"


class SahteModel(BaseChatModel):
    """Görüntü gelirse OCR metni, araçlar bağlıysa sırayla araç çağrısı, yoksa düz metin döndürür."""

    araclar: list = []

    @property
    def _llm_type(self):
        return "sahte"

    def bind_tools(self, tools, **_):
        return SahteModel(araclar=[t.name for t in tools])

    def with_structured_output(self, sema, **_):
        def doldur(istek):
            butce = 100 if "100 TL" in istek else 7000
            return sema(nereden="Istanbul", adaylar=["Rome", "Izmir"], butce=butce)

        return RunnableLambda(doldur)

    def _generate(self, messages, *_, **__):
        icerik = messages[-1].content
        if isinstance(icerik, list) and any(p.get("type") == "image" for p in icerik):
            mesaj = AIMessage(OCR_METNI)
        elif self.araclar and "Merhaba" not in str(messages[1].content):
            adimlar = [
                ("skill_yukle", {"ad": "hafta-sonu-plani"}),
                ("search-flight", {"flyFrom": "Istanbul", "flyTo": "Izmir", "departureDate": UCUS_GUNU}),
                ("kitapcik_ara", {"soru": "İzmir uçuş desteği"}),
            ]
            yapilan = sum(m.type == "tool" for m in messages)
            if yapilan < len(adimlar):
                ad, args = adimlar[yapilan]
                assert ad in self.araclar
                mesaj = AIMessage("", tool_calls=[{"name": ad, "args": args, "id": str(yapilan)}])
            else:
                mesaj = AIMessage("Öneri: İzmir")
        else:
            mesaj = AIMessage("sahte cevap")
        return ChatResult(generations=[ChatGeneration(message=mesaj)])


async def notebook_calistir(ad: str) -> dict:
    ortam = {"__name__": "__main__"}
    for hucre in json.loads((KOK / f"{ad}.ipynb").read_text(encoding="utf-8"))["cells"]:
        kod = "".join(hucre["source"])
        if hucre["cell_type"] != "code" or kod.startswith("!") or "draw_mermaid_png" in kod:
            continue
        if kod.startswith("%%writefile"):
            ilk, govde = kod.split("\n", 1)
            Path(ilk.split()[1]).write_text(govde, encoding="utf-8")
            continue
        sonuc = eval(compile(kod, ad, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), ortam)
        if inspect.isawaitable(sonuc):
            await sonuc
    return ortam


class SahteUcus:
    """Fiyatları sabitler; None 'uçuş yok' demektir."""

    def __init__(self, fiyatlar):
        self.fiyatlar = fiyatlar

    async def ainvoke(self, istek):
        fiyat = self.fiyatlar[istek["flyTo"]]
        ucuslar = [] if fiyat is None else [{"price": fiyat, "bookingUrl": "https://ornek"}]
        return [{"type": "text", "text": json.dumps({"itineraries": ucuslar})}]


async def graf_kurallari(ortam: dict):
    from langgraph.types import Command

    async def basla(fiyatlar):
        ortam["ucus_araci"] = SahteUcus(fiyatlar)
        config = {"configurable": {"thread_id": str(fiyatlar)}}
        girdi = {"istek": "Roma ya da İzmir, 7000 TL", "gidis": ortam["gidis"], "donus": ortam["donus"]}
        return config, await ortam["app"].ainvoke(girdi, config)

    # Bütçeye eşit fiyat geçer, bir lira fazlası elenir ve sıradaki şehre bakılır.
    config, sonuc = await basla({"Rome": 7001, "Izmir": 7000})
    assert "Izmir" in sonuc["__interrupt__"][0].value and "plan" not in sonuc
    assert (await ortam["app"].ainvoke(Command(resume="evet"), config))["plan"] == "sahte cevap"

    # "hayır" sıradaki şehre döner; şehir bitince vazgeçer.
    config, sonuc = await basla({"Rome": 1000, "Izmir": 2000})
    assert "Rome" in sonuc["__interrupt__"][0].value
    sonuc = await ortam["app"].ainvoke(Command(resume="hayır"), config)
    assert "Izmir" in sonuc["__interrupt__"][0].value
    sonuc = await ortam["app"].ainvoke(Command(resume="hayır"), config)
    assert sonuc["denenenler"] == ["Rome: 1000 TL", "Izmir: 2000 TL"] and "Uygun" in sonuc["plan"]

    # Uçuş yoksa onaya gidilmez.
    _, sonuc = await basla({"Rome": None, "Izmir": None})
    assert "__interrupt__" not in sonuc and "uçuş yok" in sonuc["plan"]


def notlar_guncel_mi():
    """Ders notundaki her Python bloğu notebook'ta aynen bulunmalı."""
    for ad in DERSLER:
        hucreler = ["".join(h["source"]) for h in json.loads((KOK / f"{ad}.ipynb").read_text(encoding="utf-8"))["cells"]]
        for blok in (KOK / f"{ad}.md").read_text(encoding="utf-8").split("```python\n")[1:]:
            assert blok.split("\n```")[0] in hucreler, f"{ad}.md notebook'tan farklı:\n{blok[:200]}"


async def main():
    import langchain.chat_models
    import langchain_google_genai

    langchain.chat_models.init_chat_model = lambda *_, **__: SahteModel()
    langchain_google_genai.GoogleGenerativeAIEmbeddings = lambda **_: DeterministicFakeEmbedding(size=64)
    os.environ["GOOGLE_API_KEY"] = "sahte"

    notlar_guncel_mi()
    with tempfile.TemporaryDirectory() as klasor:
        for dosya in ("kitapcik.pdf", "kitapcik.py"):
            shutil.copy(KOK / dosya, klasor)
        os.chdir(klasor)
        sys.path.insert(0, klasor)
        try:
            ders1 = await notebook_calistir(DERSLER[0])
            assert ders1["metinler"][2] == OCR_METNI and "Pusula" in ders1["metinler"][0]
            await graf_kurallari(await notebook_calistir(DERSLER[1]))
        finally:
            os.chdir(KOK)
    print("\nTAMAM: iki ders de çalışıyor.")


if __name__ == "__main__":
    asyncio.run(main())
