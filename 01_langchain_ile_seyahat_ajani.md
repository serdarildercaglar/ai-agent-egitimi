# 1. LangChain ile seyahat ajanı

> **Ön koşul:** temel Python · **Uygulama:** [notebook](01_langchain_ile_seyahat_ajani.ipynb)

Kurgusal Poyraz Gezi Kulübü'nün üyesiyiz. Hafta sonu için Roma ile İzmir arasında kaldık. Kulüp uçuşa destek veriyor ama kuralları bir PDF'in içinde. Bu derste kitapçığı okuyan, uçuş arayan ve şehir öneren bir ajanı parça parça kuracağız.

> **Kodu ezberlemeniz veya sıfırdan yazmanız beklenmiyor.** Bazı satırlar temel Python'un ötesinde. Her bloktan sonra bakmanız gereken yeri söylüyoruz, gerisini notebook çalıştırır. Kodda geçen `model` ve `bugun` da notebook'un ilk hücrelerinde hazırlanır.

**Ders sonunda:** tool calling, RAG, MCP ve skill'in ne işe yaradığını ayırt edebilecek, dördünü tek bir ajanda birleştirebileceksiniz.

## 1. Giriş: model tek başına ne bilemez?

Bir dil modeli (LLM) tek başına yalnızca metin üretir. İyi yazar, iyi özetler. Ama bu yolculukta dört eksiği var:

| Eksik | Çözüm | Seyahat acentesindeki karşılığı |
|---|---|---|
| İş yapamaz, hesabı şaşırabilir | **Tool Calling** | Çalışanın kullandığı program |
| Kulübün kitapçığını okumamış | **RAG** | Dolaptaki dosyadan doğru sayfayı bulmak |
| Bugünkü uçuş fiyatını göremez | **MCP** ile hazır bir servise bağlanmak | Dış firmanın sistemine açılan priz |
| Bizim nasıl bir plan istediğimizi bilmez | **Skill** | Çalışanın el kitabı |

Bu parçaları kullanarak adım adım çalışan modele **ajan** diyoruz.

## 2. Tool Calling

Tool, modelin isteyebileceği bir Python fonksiyonudur:

```python
from langchain.tools import tool


@tool
def cebinden_cikan(bilet: int, destek: int, alis: date, ucus: date) -> str:
    """Kulüp desteğinden sonra üyenin ödeyeceği tutarı hesaplar.

    bilet: uçuş fiyatı, TL.
    destek: kitapçıkta yazan tam tutar, TL. Geç bilet kesintisini bu araç uygular, siz uygulamayın.
    alis: biletin alındığı tarih. ucus: gidiş uçuşunun tarihi.
    """
    gun = (ucus - alis).days
    durum = "tam destek"
    if gun < 6:  # kitapçık kuralı: geç alınan bilette destek yarıya iner
        destek, durum = destek // 2, "geç bilet, yarım destek"
    return f"Uçuşa {gun} gün var, {durum}: {destek} TL. Cebinizden çıkan {max(bilet - destek, 0)} TL"
```

- `@tool` fonksiyonu modelin tanıyacağı bir araca çevirir.
- Tırnak içindeki açıklama süs değildir. Model aracı **ne zaman** ve **hangi değerlerle** kullanacağına bu metne bakarak karar verir.
- Yarıya inme kuralı kodun içinde. Model bu kuralı unutsa bile, verdiği değerler doğruysa hesap doğru çıkar.

> **Bu dersi hazırlarken karşılaştığımız iki hata:** İlk sürümde araç iki tarih yerine "kalan gün" sayısını alıyordu ve açıklamada `destek` için yalnızca "TL" yazıyordu. Bir denemede model kesintiyi önce kendisi uyguladı, araca 1.300 yerine 650 gönderdi. Bir başkasında kalan günü yanlış saydı. Kod iki seferde de hatasız çalıştı, cevap düzgün görünüyordu ama tutar yanlıştı. Açıklamaya "tam tutar" yazdık, gün hesabını da koda aldık. Araç artık sonucu da gerekçesiyle söylüyor. Üç ders: **açıklamayı net yazın, hesabı modele bırakmayın, aracın sonucunu tek başına anlaşılır yapın.**

Şimdi modele aracı tanıtıp bir soru soralım:

```python
cevap = model.bind_tools([cebinden_cikan]).invoke(
    f"Biletim 5000 TL, kulüp desteği 1300 TL. Bileti bugün, {bugun} tarihinde alıyorum. "
    f"Uçuşum {bugun + timedelta(days=3)}. Ne kadar öderim?"
)

print("Metin:", repr(cevap.text))
print("Çağrı:", cevap.tool_calls)
```

Cevapta metin yerine bir **çağrı** görürüz: aracın adı ve değerleri. Buradaki en önemli nokta şu: **model kodu çalıştırmaz, yalnızca çalıştırılmasını ister.** Çalıştıran bizim programımızdır:

```python
for cagri in cevap.tool_calls:
    print(cebinden_cikan.invoke(cagri["args"]))
```

Kontrolün bizde kalmasını sağlayan şey budur. İsteği reddedebilir, kaydedebilir veya önce bir insana sorabiliriz.

Gerçek bir ajanda sonuç modele geri gider, model de yeterli bilgiye ulaşana kadar yeni araçlar isteyebilir:

```mermaid
graph LR
    S[Soru] --> M{Model karar verir}
    M -->|araç gerekli| A[Program aracı çalıştırır]
    A -->|sonuç| M
    M -->|bilgi yeterli| C[Cevap]
```

Bu döngüyü 6. bölümde `create_agent` bizim yerimize kuracak.

## 3. RAG: kendi belgemizde arama

Az önce destek tutarını soruda biz verdik. Aslında o bilgi kitapçıkta. Çözüm, soruyla ilgili bölümü bulup modele vermektir. Buna **RAG** (Retrieval Augmented Generation) denir. Bizim üç sayfa modele doğrudan da verilebilirdi; RAG yüzlerce sayfada gerekir, yöntemi küçük bir örnekte öğreniyoruz:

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

**OCR**, görüntüdeki yazıyı metne çevirmektir. Görüntü okuyabilen modeller bunu ek bir program olmadan yapar; tabloyu tablo olarak korur, el yazısı notu da okuyabilir.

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

- Mesajın içinde iki parça var: ne istediğimizi söyleyen **metin** ve sayfanın **görüntüsü**. `base64`, resmi mesajla gönderilebilecek yazıya çevirir; şifreleme değildir.
- `extract_text() or ocr(sayfa)`: metin varsa onu kullanır, yoksa modele sorar. Her sayfayı modele göndermek daha yavaş ve pahalı olurdu.

> **Dikkat:** LLM okuyamadığı yerde yanlış ama **inandırıcı** bir sayı yazabilir. "Tahmin etme" talimatı riski azaltır, sıfırlamaz. Tutar, tarih ve kimlik gibi alanları mutlaka kontrol edin.

Kitapçıktaki mavi nota dikkat edin: tabloda İzmir desteği 850 TL, ama ocak ve şubatta 1.300 TL. Notu kaçıran bir okuma, yanlış cevap demektir.

### 3.3 Aranabilir hâle getirmek

```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

belgeler = [Document(metin, metadata={"sayfa": no}) for no, metin in enumerate(metinler, 1)]
parcalar = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100).split_documents(belgeler)

depo = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"))
depo.add_documents(parcalar)
print(len(parcalar), "parça aranmaya hazır")
```

Belgeyi küçük parçalara bölüyor, her parçayı **embedding** ile anlamını temsil eden sayılara çeviriyoruz. Böylece "geç dönersem ne olur?" sorusu, aynı kelimeler geçmese de "geç getirilen valiz" bölümünü bulabilir. Her parçanın sayfa numarasını saklıyoruz ki cevap kaynağını gösterebilsin.

> **Verimiz nereye gidiyor?** Kitapçığın bütün metni embedding için Google'a gider. Sorular, taranan sayfa ve bulunan parçalar Gemini'ye, uçuş aramaları Kiwi.com'a gider. Kurgusal bir kitapçıkta sorun yok. Şirket belgesiyle yalnızca kurumunuzun onayladığı model ve servisleri kullanın.

<details>
<summary>Ayrıntı: parça boyutunu neye göre seçmeli?</summary>

Küçük parça aramayı keskinleştirir ama tablonun altındaki notu tablodan koparabilir. Büyük parça bağlamı korur ama modele gereksiz metin taşır. Buradaki 600 karakter, tablo ile mavi notu birlikte tutmak için seçildi; tuttuğunu notebook'taki arama sonucunda kontrol edin. Kendi belgenizde gerçek sorularla deneyin ve önce **aramanın** doğru parçayı getirip getirmediğine bakın. Yanlış cevapların önemli bir bölümü modelden değil, eksik aramadan gelir.

</details>

### 3.4 Aramayı tool yapmak

```python
@tool
def kitapcik_ara(soru: str) -> str:
    """Poyraz Gezi Kulübü üye kitapçığında arar: uçuş desteği, başvuru, bagaj, gönüllüler, iptal."""
    sonuclar = depo.similarity_search(soru, k=3)
    return "\n\n".join(f"[Sayfa {s.metadata['sayfa']}]\n{s.page_content}" for s in sonuclar)
```

RAG da ajan için bir tool oldu. Kitapçığa ne zaman bakacağına model karar verir; sonuçta da hangi sayfadan geldiği yazar. Yine de cevaptaki sayfa numarasını kontrol edin: model onu yanlış bir cümlenin yanına koyabilir.

## 4. MCP: hazır araca bağlanmak

Uçuş aramasını sıfırdan yazmak uzun bir iştir. Kiwi.com bunu herkese açık bir **MCP** (Model Context Protocol) sunucusu olarak sunuyor. Sunucu burada, Kiwi.com'un internette açık tuttuğu servis demek. Bize bağlanmak kalıyor:

```python
from langchain.mcp import MCPAdapter

async with MCPAdapter("https://mcp.kiwi.com") as adapter:
    mcp_araclari = await adapter.list_tools()

for arac in mcp_araclari:
    print("-", arac.name)

ucus_araci = next(a for a in mcp_araclari if a.name == "search-flight")
```

- `list_tools()` sunucudaki araçları getirir. Bunları kendi yazdığımız tool'lar gibi kullanırız.
- Sunucudaki her aracı ajana vermiyoruz, yalnızca `search-flight` aracını seçiyoruz. **Gerekmeyen yetkiyi vermeyin.**
- Bu araç uçuş arar, bilet almaz.
- `langchain.mcp` henüz beta. Gerçek projede paket sürümünü sabitleyin.

Aracın açıklamasını biz yazmadık ama modele o da gidiyor. Son cümlesine bakalım:

```python
print(ucus_araci.description.strip().splitlines()[-1])
```

Kiwi.com burada modelden, cevabı iyi yolculuklar dileyip şehir hakkında kısa ve eğlenceli bir bilgiyle bitirmesini istiyor. Zararsız bir istek; ama ajanınızın cevabında **sizin yazmadığınız** bir talimatın etkisini görebilirsiniz.

> **Dikkat:** Dış bir sunucu, ajanınızın davranışını böyle değiştirebilir. Yalnızca güvendiğiniz sunuculara bağlanın, araç açıklamalarını okuyun ve kişisel bilgi göndermeyin.

## 5. Skill: işin tarifini vermek

Ajanın araçları var ama *bizim* nasıl bir plan istediğimizi bilmiyor. Bunu bir `SKILL.md` dosyasına yazıyoruz:

```python
%%writefile skills/hafta-sonu-plani/SKILL.md
---
name: hafta-sonu-plani
description: Kulüp üyesi için hafta sonu gezisi planlar, şehirleri destek sonrası fiyata göre karşılaştırır.
---

# Hafta sonu planı

1. Her aday şehir için `search-flight` aracını çağır. Şehirleri İngilizce adıyla yaz (Rome gibi), fiyatları TRY olarak iste. Hata veya boş sonuç gelirse aynı aramayı bir kez daha dene.
2. Her aday şehrin uçuş desteğini ve koşullarını `kitapcik_ara` ile bul. Tarihe bağlı notlara dikkat et.
3. Şehirleri bir tabloda karşılaştır: şehir, en ucuz gidiş-dönüş, kulüp desteği, cebinden çıkan. Son sütunu `cebinden_cikan` ile hesapla.
4. Tek bir şehir öner ve nedenini bir cümleyle yaz.
5. Uçuş linkini ve desteği almak için yapılması gerekenleri ekle. Yalnızca kitapçıktan gelen bilgiye sayfa numarası yaz.
6. Araçlardan gelmeyen bir fiyatı veya kuralı asla yazma.
```

Bu dosyayı Python bilmeyen biri de düzenleyebilir. Seyahat kurallarını bilen kişi tarifi yazar, geliştirici koda dokunmaz.

Neden hepsini baştaki talimata (system prompt) yazmıyoruz? Bir skill için fark etmez. Elli skill olduğunda ise her soruda elli tarif göndermek pahalıdır ve modelin dikkatini dağıtır. Bunun yerine ajana yalnızca **ad ve açıklama** verilir, metnin tamamını gerektiğinde kendisi yükler:

```python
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

`skill_yukle` de sıradan bir tool: bir dosyanın metnini döndürüyor. Kısaca, ajan her şeye tool kapısından ulaşır. RAG, MCP ve skill, kapının arkasında ne olduğunu söyler.

**Hangisini ne zaman?**

- Ajan bir şeyi **yapamıyorsa** ona tool verin.
- O aracı **başkası zaten sunuyorsa** MCP ile bağlanın.
- Bilgi **sizin belgenizdeyse** RAG kurun.
- Ajan yapabiliyor ama **istediğiniz gibi yapmıyorsa** skill yazın.

## 6. Hepsi bir arada

```python
from langchain.agents import create_agent

agent = create_agent(
    model,
    tools=[cebinden_cikan, kitapcik_ara, ucus_araci, skill_yukle],
    system_prompt=f"""Sen Poyraz Gezi Kulübü üyelerine yardım eden, Türkçe konuşan bir seyahat asistanısın. Üyelere her zaman "siz" diye hitap et. Bugün {bugun}.
Görev aşağıdaki skill'lerden birine uyuyorsa önce skill_yukle ile talimatını oku, sonra uygula.

Skill'ler:
{skill_listesi}""",
)
```

`create_agent` 2. bölümdeki döngüyü kurar. Beklediğimiz akış:

1. `skill_yukle`: planlama tarifini okur. *(Skill)*
2. `search-flight`: Roma ve İzmir için ayrı ayrı çalışır. *(MCP)*
3. `kitapcik_ara`: destek tutarını ve koşulları bulur. *(RAG)*
4. `cebinden_cikan`: her şehir için hesabı yapar. *(Tool)*
5. Tabloyu ve önerisini yazar.

Sıra her çalıştırmada biraz değişebilir. Notebook'taki `sor` fonksiyonu adımları ekrana yazdırır. Bir ajanı anlamanın en iyi yolu yalnızca cevabına değil, **attığı adımlara** bakmaktır.

### Bu yaklaşımın sınırı

Skill'e "bütçeyi aşma" yazabiliriz. Model bu kurala çoğu zaman uyar, ama **garanti vermez**; kararı her seferinde yeniden verir.

| Durum | `create_agent` yeterli mi? |
|---|---|
| Öneri ve bilgi verme, taslak hazırlama | Evet |
| Bir araçtan önce insan onayı | Evet, hazır `HumanInTheLoopMiddleware` ile |
| Adımların sırası ve kuralları her seferinde aynı olmalı | Hayır, LangGraph daha uygun |

Sıradaki derste aynı seyahati, kuralları kodla yazarak kuracağız: [LangGraph ile seyahat ajanı](02_langgraph_ile_seyahat_ajani.md).

## 7. Kendinizi deneyin

- Model `cebinden_cikan` aracını istedi ama program çalıştırmadı. Kullanıcı ne görür?
- Kitapçık yerine şirketinizin izin yönetmeliği olsaydı hangi parçalar değişirdi, hangileri aynı kalırdı?
- "Raporları her zaman üç maddeyle özetle" kuralı nereye yazılır?

<details>
<summary>Cevaplar</summary>

- Bir tutar görmez, çünkü hesap yapılmadı. Elimizde yalnızca modelin isteği var.
- Belge, araç açıklamaları, hesap kuralı ve skill değişir; uçuş aracı çıkar. Arama kodu ve `create_agent` aynı kalır.
- Gerçekten her raporda geçerliyse system prompt'a, yalnızca bir rapor türü içinse o işin skill'ine.

</details>

## Devamı için

- [LangGraph 101](https://github.com/langchain-ai/langgraph-101): LangChain'in resmî giriş notebook'ları
- [LangChain Foundations](https://github.com/langchain-ai/lca-lc-foundations): tool, RAG ve MCP dersleri
- [LangChain'de MCP](https://docs.langchain.com/oss/python/langchain/mcp) ve [skills](https://docs.langchain.com/oss/python/langchain/multi-agent/skills)
