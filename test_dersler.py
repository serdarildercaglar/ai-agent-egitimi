"""Notebook kodunu sahte modellerle, uçuş aramasını gerçek MCP sunucusuyla çalıştırır."""

import ast
import asyncio
import contextlib
import inspect
import io
import json
import os
import shutil
import tempfile
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

KOK = Path(__file__).parent
DERSLER = ["01_langchain_ile_seyahat_ajani", "02_langgraph_ile_seyahat_ajani"]
KARAR_DERSI = "03_system_one_ile_karar"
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
            if "tutar" in sema.model_fields:
                assert "1.300 TL" in OCR_METNI and "[Sayfa " in istek
                return sema(tutar=1300, en_az_gece=2, sayfa=3)
            if "ekip" in sema.model_fields:
                ham = AIMessage("", usage_metadata={"input_tokens": 1, "output_tokens": 9, "total_tokens": 10})
                return {"raw": ham, "parsed": sema(ekip="ekipman", eminlik=0.9)}
            butce = 100 if "100 TL" in istek else 7000
            return sema(nereden="Istanbul", adaylar=["Rome", "Izmir"], butce=butce)

        return RunnableLambda(doldur)

    def _generate(self, messages, *_, **__):
        icerik = messages[-1].content
        if isinstance(icerik, list) and any(p.get("type") == "image" for p in icerik):
            mesaj = AIMessage(OCR_METNI)
        elif self.araclar and "Merhaba" not in str(messages[-1].content):
            hesap = {"bilet": 5000, "destek": 1300, "alis": "2027-01-01", "ucus": "2027-01-04"}
            adimlar = [("cebinden_cikan", hesap)] if self.araclar == ["cebinden_cikan"] else [
                ("skill_yukle", {"ad": "hafta-sonu-plani"}),
                ("search-flight", {"flyFrom": "Istanbul", "flyTo": "Izmir", "departureDate": UCUS_GUNU}),
                ("kitapcik_ara", {"soru": "İzmir uçuş desteği"}),
                ("cebinden_cikan", hesap),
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


class SahteKararlar:
    """Decisions API'nin istek kurallarını denetler; kısa, belirsiz mesajda düşük eminlik döndürür."""

    def __init__(self, **_):
        self.decisions = self

    def create(self, *, model, input, questions):
        assert model == "gemini-decision-1" and input and questions
        cevaplar = {}
        for ad, soru in questions.items():
            assert ad.isascii() and soru["instructions"]
            olcut = soru.get("criteria")
            if soru["type"] == "noul":
                cevap = {"noul": 0.9, "confidence": 0.9}
            elif soru["type"] == "choice":
                assert len(olcut) >= 2 and all(k.isascii() for k in olcut)
                ilk = 0.4 if "bir şey soracaktım" in input else 0.94
                olasilik = {k: (1 - ilk) / (len(olcut) - 1) for k in olcut}
                secim = "ekipman" if "ekipman" in olcut else next(iter(olcut))
                olasilik[secim] = ilk
                cevap = {"choice": secim, "probabilities": olasilik, "confidence": ilk}
            else:
                assert soru["type"] == "score" and len(olcut) >= 2 and all(olcut)
                olasilik = {str(i): 1 / len(olcut) for i in range(len(olcut))}
                cevap = {"score": (len(olcut) - 1) / 2, "probabilities": olasilik, "confidence": 1 / len(olcut)}
            cevaplar[ad] = SimpleNamespace(**cevap)
        return SimpleNamespace(answers=cevaplar, usage=SimpleNamespace(total_input_tokens=100, total_output_tokens=0))


def karar_kurallari(ortam: dict):
    # Eminse LLM yazar, değilse veya konu dışıysa insana gider; sınır değeri otomatik tarafta kalır.
    yol = ortam["yolu_sec"]
    assert yol({"ekip": "ekipman", "eminlik": 0.7}) == "taslak_yaz"
    assert yol({"ekip": "ekipman", "eminlik": 0.69}) == "insana_ver"
    assert yol({"ekip": "diger", "eminlik": 0.99}) == "insana_ver"
    assert ortam["app"].invoke({"metin": "Merhaba, bir şey soracaktım."})["cevap"] == "(bir çalışan okuyacak)"
    assert ortam["app"].invoke({"metin": "Valiz istiyorum"})["cevap"] == "sahte cevap"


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
        segment = {"fromCountry": "Turkey", "toCountry": "Turkey" if istek["flyTo"] == "Izmir" else "Italy"}
        ucus = {"price": fiyat, "bookingUrl": "https://ornek", "outbound": {"segments": [segment]}}
        ucuslar = [] if fiyat is None else [ucus]
        return [{"type": "text", "text": json.dumps({"itineraries": ucuslar, "error": None})}]


class BozukUcus(SahteUcus):
    """İlk iki çağrıda MCP'nin yaptığı gibi hatayı metin olarak döndürür."""

    cagri = 0

    async def ainvoke(self, istek):
        self.cagri += 1
        if self.cagri < 3:
            return [{"type": "text", "text": "Error calling tool 'search-flight': geçici hata"}]
        return await super().ainvoke(istek)


async def graf_kurallari(ortam: dict):
    from langgraph.types import Command

    async def basla(fiyatlar, arac=SahteUcus):
        ortam["ucus_araci"] = arac(fiyatlar)
        config = {"configurable": {"thread_id": f"{arac.__name__}{fiyatlar}"}}
        girdi = {"istek": "Roma ya da İzmir, 7000 TL", "gidis": ortam["gidis"], "donus": ortam["donus"]}
        return config, await ortam["app"].ainvoke(girdi, config)

    # Bütçeye eşit fiyat geçer, bir lira fazlası elenir ve sıradaki şehre bakılır.
    config, sonuc = await basla({"Rome": 7001, "Izmir": 7000})
    assert "Izmir" in sonuc["__interrupt__"][0].value and "plan" not in sonuc
    assert (await ortam["app"].ainvoke(Command(resume=" Evet. "), config))["plan"] == "sahte cevap"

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

    # Geçici hata iki kez gelirse üçüncü denemede devam eder.
    _, sonuc = await basla({"Rome": 1000, "Izmir": None}, BozukUcus)
    assert ortam["ucus_araci"].cagri == 3 and "Rome" in sonuc["__interrupt__"][0].value

    # Kitapçık kuralı: 6 gün kala tam destek, 5 gün kala yarısı.
    for gun, tutar in ((6, 3700), (5, 4350)):
        girdi = {"bilet": 5000, "destek": 1300, "alis": date(2027, 1, 1), "ucus": date(2027, 1, 1 + gun)}
        assert f"Cebinizden çıkan {tutar} TL" in ortam["cebinden_cikan"].invoke(girdi)

    # En az konaklama kuralı: 2 gece yeter, 1 gece desteği sıfırlar.
    for gece, tutar in ((2, 1300), (1, 0)):
        durum = {"ucus": {"sehir": "Rome", "fiyat": 5000}, "gidis": ortam["gidis"]}
        hesap = ortam["destek_bul"]({**durum, "donus": ortam["gidis"] + timedelta(days=gece)})["hesap"]
        assert f": {tutar} TL" in hesap and ("en az 2 gece" in hesap) == (gece == 1) and "sayfa 3" in hesap

    # Tarif ülkeye göre seçilir.
    for yurt_ici, ad in ((True, "yurt-ici-plan"), (False, "yurt-disi-plan")):
        cikti = io.StringIO()
        with contextlib.redirect_stdout(cikti):
            ortam["plan_yaz"]({**sonuc, "ucus": {**sonuc["ucus"], "yurt_ici": yurt_ici}})
        assert ad in cikti.getvalue()


async def yedek_arac(ortam: dict):
    """Kiwi.com çalışmazsa verilen kod, uçuş adımıyla uyumlu olmalı."""
    hucreler = json.loads((KOK / f"{DERSLER[1]}.ipynb").read_text(encoding="utf-8"))["cells"]
    metin = next("".join(h["source"]) for h in hucreler if "Kiwi.com \"Something went wrong" in "".join(h["source"]))
    exec(metin.split("```python\n")[1].split("```")[0], ortam)
    durum = {"nereden": "Istanbul", "adaylar": ["Rome"], "gidis": ortam["gidis"], "donus": ortam["donus"]}
    assert (await ortam["ucus_ara"](durum))["ucus"]["yurt_ici"] is False


def notlar_guncel_mi():
    """Ders notundaki her Python bloğu notebook'ta aynen bulunmalı."""
    for ad in DERSLER:
        hucreler = ["".join(h["source"]) for h in json.loads((KOK / f"{ad}.ipynb").read_text(encoding="utf-8"))["cells"]]
        for blok in (KOK / f"{ad}.md").read_text(encoding="utf-8").split("```python\n")[1:]:
            assert any(blok.split("\n```")[0] in h for h in hucreler), f"{ad}.md notebook'tan farklı:\n{blok[:200]}"


async def main():
    import google.genai
    import langchain.chat_models
    import langchain_google_genai

    langchain.chat_models.init_chat_model = lambda *_, **__: SahteModel()
    langchain_google_genai.GoogleGenerativeAIEmbeddings = lambda **_: DeterministicFakeEmbedding(size=64)
    google.genai.Client = SahteKararlar
    os.environ["GOOGLE_API_KEY"] = "sahte"

    notlar_guncel_mi()
    with tempfile.TemporaryDirectory() as klasor:
        for dosya in ("kitapcik.pdf", "kitapcik_sayfa3.md"):
            shutil.copy(KOK / dosya, klasor)
        os.chdir(klasor)
        try:
            ders1 = await notebook_calistir(DERSLER[0])
            assert ders1["metinler"][2] == OCR_METNI and "Pusula" in ders1["metinler"][0]
            ders2 = await notebook_calistir(DERSLER[1])
            await graf_kurallari(ders2)
            await yedek_arac(ders2)
            karar_kurallari(await notebook_calistir(KARAR_DERSI))
        finally:
            os.chdir(KOK)
    print("\nTAMAM: üç ders de çalışıyor.")


if __name__ == "__main__":
    asyncio.run(main())
