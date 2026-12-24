# 1. LangChain ile seyahat ajanı

> **Süre:** yaklaşık 45 dakika · **Ön koşul:** temel Python · **Uygulama:** [notebook](01_langchain_ile_seyahat_ajani.ipynb)

Hayalî Poyraz Gezi Kulübü'nün üyesiyiz. Hafta sonu için Roma ile İzmir arasında kaldık. Kulüp uçuşa destek veriyor ama kuralları bir PDF'in içinde. Bu derste bizim yerimize kitapçığı okuyan, uçuş arayan ve şehir öneren bir ajan kuracağız.

## 1. Ajan nedir?

Bir dil modeli (LLM) tek başına yalnızca metin üretir. Bugünkü uçuş fiyatını göremez, kulübün kitapçığını okumamıştır.

**Ajan**, araç kullanabilen bir modeldir. Bir döngüde çalışır:

```mermaid
graph LR
    S[Soru] --> M{Model karar verir}
    M -->|araç gerekli| A[Aracı çalıştır]
    A -->|sonuç| M
    M -->|bilgi yeterli| C[Cevap]
```

Seyahat acentesindeki bir çalışan gibi düşünün: sorunuzu dinler, sisteme bakar, eksik varsa tekrar bakar, sonra önerisini söyler.

## 2. Tool, MCP, skill: hangisi ne?

| | Ne sağlar? | Acente benzetmesi | Bu derste |
|---|---|---|---|
| **Tool** | Bir işi yapan fonksiyon | Çalışanın kullandığı bir program | Kitapçıkta arama |
| **MCP** | Başkasının araçlarına standart bağlantı | Dış firmanın sistemine açılan priz | Kiwi.com uçuş araması |
| **Skill** | İşin nasıl yapılacağını anlatan talimat | Çalışanın el kitabı | Hafta sonu planlama kuralları |

Kısa kural:

- Ajan bir şeyi **yapamıyorsa** ona tool verin.
- O tool'u **başkası zaten sunuyorsa** MCP ile bağlanın.
- Ajan yapabiliyor ama **sizin istediğiniz gibi yapmıyorsa** skill yazın.

## 3. Kendi belgemizde arama: RAG

Kitapçıktaki kuralları model bilmez; sorarsanız uydurabilir. Çözüm, soruyla ilgili bölümü bulup modele vermektir. Buna **RAG** (Retrieval Augmented Generation) denir:

```mermaid
graph LR
    P[PDF] --> T[Metin] --> B[Küçük parçalar] --> V[(Vektör deposu)]
    S[Soru] --> V
    V -->|en yakın 3 parça| M[Model] --> C[Kaynaklı cevap]
```

### 3.1 PDF'i okumak

```python
from pypdf import PdfReader

sayfalar = PdfReader("kitapcik.pdf").pages
for no, sayfa in enumerate(sayfalar, 1):
    print(f"Sayfa {no}: {len(sayfa.extract_text())} karakter")
```

İlk iki sayfadan metin gelir, üçüncüsünden **0 karakter**. O sayfa taranmıştır; bilgisayar için metin değil, bir fotoğraftır. Uçuş desteği tablosu da tam orada.

### 3.2 LLM ile OCR

**OCR**, görüntüdeki yazıyı metne çevirmektir. Görüntü okuyabilen modeller bunu ek bir program olmadan yapar; üstelik tabloyu tablo olarak korur, el yazısı notu da okuyabilir.

```python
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
```

- Mesajın içinde iki parça var: ne istediğimizi söyleyen **metin** ve sayfanın **görüntüsü**.
- `extract_text() or ocr(sayfa)`: metin varsa onu kullanır, yoksa modele sorar. Her sayfayı modele göndermek daha yavaş ve pahalı olurdu.
- "Tahmin etme" talimatı riski azaltır ama sıfırlamaz.

> **Dikkat:** Klasik OCR okuyamadığı yerde çoğunlukla anlamsız karakter üretir. LLM ise yanlış ama **inandırıcı** bir sayı yazabilir. Tutar, tarih ve kimlik gibi alanları mutlaka kontrol edin. Gizli belgeleri dış bir modele göndermeden önce kurum kurallarına bakın.

Kitapçıktaki mavi nota da dikkat edin: tabloda İzmir desteği 850 TL, ama ocak ve şubatta 1.300 TL. Notu kaçıran bir okuma, yanlış cevap demektir.

### 3.3 Aranabilir hale getirmek

```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

belgeler = [Document(metin, metadata={"sayfa": no}) for no, metin in enumerate(metinler, 1)]
parcalar = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100).split_documents(belgeler)

depo = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"))
depo.add_documents(parcalar)
```

**Embedding**, metni anlamını temsil eden sayılara çevirir. Böylece "geç dönersem ne olur?" sorusu, aynı kelimeler geçmese de "geç getirilen valiz" bölümünü bulabilir. Her parçanın sayfa numarasını saklıyoruz ki cevap kaynağını gösterebilsin.

### 3.4 Tool'a çevirmek

```python
from langchain.tools import tool


@tool
def kitapcik_ara(soru: str) -> str:
    """Poyraz Gezi Kulübü üye kitapçığında arar: uçuş desteği, başvuru, bagaj, gönüllüler, iptal."""
    sonuclar = depo.similarity_search(soru, k=3)
    return "\n\n".join(f"[Sayfa {s.metadata['sayfa']}]\n{s.page_content}" for s in sonuclar)
```

`@tool` bir Python fonksiyonunu ajanın kullanabileceği araca dönüştürür. Tırnak içindeki açıklama süs değildir: model aracı **ne zaman** kullanacağına bu cümleye bakarak karar verir.

## 4. Hazır araca bağlanmak: MCP

Uçuş aramasını sıfırdan yazmak haftalar alır. Kiwi.com bunu herkese açık bir **MCP** (Model Context Protocol) sunucusu olarak sunuyor. Bize bağlanmak kalıyor:

```python
from langchain.mcp import MCPAdapter

async with MCPAdapter("https://mcp.kiwi.com") as adapter:
    mcp_araclari = await adapter.list_tools()

for arac in mcp_araclari:
    print("-", arac.name)

ucus_araci = next(a for a in mcp_araclari if a.name == "search-flight")
```

- `list_tools()` sunucudaki araçları getirir. Bunlar kendi yazdığımız tool'larla aynı şekilde kullanılır.
- Sunucudaki her aracı ajana vermiyoruz, yalnızca `search-flight` aracını seçiyoruz. **Gerekmeyen yetkiyi vermeyin.**
- Bu araç uçuş arar, bilet almaz.

> **Dikkat:** MCP araçlarının açıklamaları ve sonuçları da modele gider. Yalnızca güvendiğiniz sunuculara bağlanın ve onlara kişisel bilgi göndermeyin.

## 5. İşin tarifini vermek: skill

Ajanın araçları var ama *bizim* nasıl bir plan istediğimizi bilmiyor. Bunu bir `SKILL.md` dosyasına yazıyoruz:

```python
%%writefile skills/hafta-sonu-plani/SKILL.md
---
name: hafta-sonu-plani
description: Kulüp üyesi için hafta sonu kaçamağı planlar, şehirleri destek sonrası fiyata göre karşılaştırır.
---

# Hafta sonu planı

1. Her aday şehir için `search-flight` aracını çağır. Fiyatları TRY olarak iste.
2. Her aday şehrin uçuş desteğini ve koşullarını `kitapcik_ara` ile bul. Tarihe bağlı notlara dikkat et.
3. Şehirleri bir tabloda karşılaştır: şehir, en ucuz gidiş-dönüş, kulüp desteği, cebinden çıkan.
4. Tek bir şehir öner ve nedenini bir cümleyle yaz.
5. Uçuş linkini ve desteği almak için yapılması gerekenleri ekle. Kitapçıktan gelen bilgiye sayfa numarası yaz.
6. Araçlardan gelmeyen bir fiyatı veya kuralı asla yazma.
```

Python bilmeyen biri de bu dosyayı düzenleyebilir. Seyahat kurallarını bilen kişi kuralı yazar, geliştirici koda dokunmaz.

Neden hepsini system prompt'a yazmıyoruz? Bir skill için fark etmez. Elli skill olduğunda ise her soruda elli talimat göndermek pahalıdır ve modelin dikkatini dağıtır. Bunun yerine ajana yalnızca **ad ve açıklama** verilir, metnin tamamını gerektiğinde kendisi yükler:

```python
from pathlib import Path

skills = {p.parent.name: p.read_text(encoding="utf-8") for p in Path("skills").glob("*/SKILL.md")}


@tool
def skill_yukle(ad: str) -> str:
    """Adı verilen skill'in talimatlarını getirir."""
    return skills.get(ad, f"Skill bulunamadı. Mevcut olanlar: {list(skills)}")


def aciklama(skill: str) -> str:
    return next(s for s in skill.splitlines() if s.startswith("description:"))


skill_listesi = "\n".join(f"- {ad} ({aciklama(metin)})" for ad, metin in skills.items())
print(skill_listesi)
```

Bu yönteme *progressive disclosure* (kademeli açma) denir. LangChain'in Deep Agents paketinde skill desteği hazır gelir; burada mantığı görmek için kendimiz yazdık.

## 6. Ajanı kurmak

```python
from langchain.agents import create_agent

agent = create_agent(
    model,
    tools=[kitapcik_ara, ucus_araci, skill_yukle],
    system_prompt=f"""Sen Poyraz Gezi Kulübü üyelerine yardım eden, Türkçe konuşan bir seyahat asistanısın. Bugün {bugun}.
Görev aşağıdaki skill'lerden birine uyuyorsa önce skill_yukle ile talimatını oku, sonra uygula.

Skill'ler:
{skill_listesi}""",
)
```

`create_agent` birinci bölümdeki döngüyü bizim yerimize kurar. Model, araçlar ve talimat yeterlidir.

Beklediğimiz akış:

1. `skill_yukle`: planlama talimatını okur.
2. `search-flight`: Roma ve İzmir için ayrı ayrı çalışır.
3. `kitapcik_ara`: destek tutarını ve koşulları bulur.
4. Tabloyu ve önerisini yazar.

Notebook'taki `sor` fonksiyonu bu adımları ekrana yazdırır. Bir ajanı anlamanın en iyi yolu cevabına değil, **attığı adımlara** bakmaktır.

## 7. Bu yaklaşımın sınırı

Skill'e "bütçeyi aşma" yazabiliriz. Model bu kurala çoğu zaman uyar, ama **garanti vermez**; kararı her seferinde yeniden verir.

| Durum | Yeterli mi? |
|---|---|
| Öneri ve bilgi verme, taslak hazırlama | Evet, `create_agent` yeter |
| Kuralın her seferinde uygulanması gerekiyor | Hayır |
| Belirli bir adımda mutlaka insan onayı gerekiyor | Hazır `HumanInTheLoopMiddleware` ile olur; akışın tamamı size özelse LangGraph |

Sıradaki derste aynı seyahati, kuralları kodla yazarak kuracağız: [LangGraph ile seyahat ajanı](02_langgraph_ile_seyahat_ajani.md).

## Kendinizi deneyin

- Kulüp kitapçığı yerine şirketinizin izin yönetmeliği olsaydı hangi parçalar değişirdi?
- Takviminize bakan bir araç tool mu, MCP mi olmalı?
- "Raporları her zaman üç maddeyle özetle" kuralı nereye yazılır?

## Devamı için

- [LangGraph 101](https://github.com/langchain-ai/langgraph-101): LangChain'in resmi giriş notebook'ları
- [LangChain Foundations](https://github.com/langchain-ai/lca-lc-foundations): tool, RAG ve MCP dersleri
- [LangChain'de MCP](https://docs.langchain.com/oss/python/langchain/mcp) ve [skills](https://docs.langchain.com/oss/python/langchain/multi-agent/skills)
