# 2. LangGraph ile seyahat ajanı

> **Ön koşul:** [önceki ders](01_langchain_ile_seyahat_ajani.md) · **Uygulama:** [notebook](02_langgraph_ile_seyahat_ajani.ipynb)

Önceki ajan iyi önerilerde bulunuyordu ama sıradaki adıma hep model karar veriyordu. Bu derste aynı dört parçayı kendi çizdiğimiz bir akışa yerleştirip iki kuralı kesinleştiriyoruz:

1. Bütçeyi aşan şehir elenir, sıradaki şehre bakılır.
2. Kullanıcı onay vermeden plan yazılmaz.

| | Önceki ders: LangChain | Bu ders: LangGraph |
|---|---|---|
| **Tool Calling** | Döngü hazır gelir | Döngüyü kendimiz kurarız |
| **RAG** | Kitapçığa bakıp bakmayacağına model karar verir | Her seferinde çalışan sabit bir adım |
| **MCP** | Uçuş aracını model çağırır | Aracı biz çağırır, sonucu kuralla denetleriz |
| **Skill** | Tarifi model seçer | Tarifi akış seçer |

## 1. Giriş: neden graf?

LangGraph'ta önce akışı çizer, sonra çizimi koda dökersiniz. Üç kavram yeter:

| Kavram | Nedir? | Benzetme |
|---|---|---|
| **State** | Adımların paylaştığı bilgi | Dosyanın üstündeki not kâğıdı |
| **Node** | Tek bir iş yapan fonksiyon | Dosyayı işleyen masa |
| **Edge** | Sıradaki adımı belirleyen ok | "Sonraki masa" tabelası |

En küçük örnekte yapay zekâ bile yok:

```python
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class Bilet(TypedDict):
    fiyat: int
    butce: int
    sonuc: str


def uygun(state: Bilet):
    return {"sonuc": "Bütçeye uygun"}


def pahali(state: Bilet):
    return {"sonuc": "Bütçeyi aşıyor"}


def kontrol(state: Bilet) -> Literal["uygun", "pahali"]:
    return "uygun" if state["fiyat"] <= state["butce"] else "pahali"


mini = StateGraph(Bilet)
mini.add_node("uygun", uygun)
mini.add_node("pahali", pahali)
mini.add_conditional_edges(START, kontrol)
mini.add_edge("uygun", END)
mini.add_edge("pahali", END)
mini_app = mini.compile()

print(mini_app.invoke({"fiyat": 5000, "butce": 7000}))
```

- Her node state'i okur ve yalnızca **değiştirdiği alanı** döndürür.
- `kontrol` bir **koşullu edge**'dir: bir sonraki node'un adını döndürür.
- `Literal[...]` gidilebilecek yerleri listeler. LangGraph çizimi buradan çıkarır.

## 2. Tool Calling: perde arkası

Önceki derste model aracı istemiş, biz çalıştırmıştık. Sonucun modele geri gitmesi için bir döngü gerekir. `create_agent` bunu hazır kuruyordu; şimdi kendimiz kuruyoruz:

```python
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

araclar = [cebinden_cikan]


def model_node(state: MessagesState):
    return {"messages": [model.bind_tools(araclar).invoke(state["messages"])]}


dongu = StateGraph(MessagesState)
dongu.add_node("model", model_node)
dongu.add_node("tools", ToolNode(araclar))
dongu.add_edge(START, "model")
dongu.add_conditional_edges("model", tools_condition)  # araç istendi mi? evet: tools, hayır: bitir
dongu.add_edge("tools", "model")
ajan = dongu.compile()
```

| Parça | Görevi |
|---|---|
| `MessagesState` | Mesajları biriktiren hazır state |
| `ToolNode` | Modelin istediği aracı çalıştıran hazır node |
| `tools_condition` | "Model araç istedi mi?" sorusunu soran hazır koşullu edge |

Notebook'ta bu grafla `create_agent`'in çizimini alt alta göreceksiniz: aynı şekil. Hazır ajan da iki node'lu bir graftır.

Bu bölüm döngünün nasıl çalıştığını görmek içindi. **Buradan sonra kendi akışımızı kuruyoruz:**

```mermaid
graph TD
    B([Başla]) --> I[istegi_anla]
    I --> U[ucus_ara<br/>MCP]
    U -->|bütçeye uygun| D[destek_bul<br/>RAG]
    U -->|pahalı, şehir var| U
    U -->|şehir kalmadı| V[vazgec]
    D --> O[onay_al<br/>insan]
    O -->|evet| P[plan_yaz<br/>skill]
    O -->|hayır, şehir var| U
    O -->|hayır, şehir kalmadı| V
    P --> S([Bitir])
    V --> S
```

## 3. RAG: sabit bir adım

Bütün adımların paylaşacağı not kâğıdı şöyle:

```python
from operator import add
from typing import Annotated


class Seyahat(TypedDict):
    istek: str                              # kullanıcının cümlesi
    gidis: date
    donus: date
    nereden: str
    adaylar: list[str]                      # henüz bakılmamış şehirler
    butce: int
    ucus: dict | None                       # son bulunan uçuş
    denenenler: Annotated[list[str], add]   # üzerine yazılmaz, eklenir
    hesap: str                              # destek ve cepten çıkan
    kaynak: str                             # kitapçıkta bulunan bölümler
    onay: bool
    plan: str
```

Normalde yeni değer eskisinin üzerine yazılır. `denenenler` farklıdır: `Annotated[..., add]` sayesinde yeni kayıt listeye **eklenir**. Bir günlük gibi, hangi şehirlere baktığımız silinmez. Bu birleştirme kuralına *reducer* denir.

PDF'i parçalara ayırıp aranabilir yapan kod önceki dersle aynı, notebook'ta duruyor. Yeni olan, aramanın bir node içinde çalışması:

```python
from pydantic import BaseModel, Field


class Destek(BaseModel):
    tutar: int = Field(description="Şehrin uçuş desteği, TL. Şehir listede yoksa 0. Geç bilet kesintisini uygulama")
    en_az_gece: int = Field(description="Şehir için istenen en az konaklama, gece. Şehir listede yoksa 0")
    sayfa: int = Field(description="Tutarın yazdığı sayfanın numarası")


def destek_bul(state: Seyahat):
    ucus = state["ucus"]
    sonuclar = depo.similarity_search(f"{ucus['sehir']} uçuş desteği, bilet alma ve başvuru süresi", k=3)
    kaynak = "\n\n".join(f"[Sayfa {s.metadata['sayfa']}]\n{s.page_content}" for s in sonuclar)

    destek = model.with_structured_output(Destek).invoke(
        f"{ucus['sehir']} için {state['gidis']} tarihli uçuşun kulüp desteğini bul. "
        "Yalnızca aşağıdaki kitapçık bölümlerini kullan, tarihe bağlı notlara dikkat et.\n\n" + kaynak
    )
    yeterli = (state["donus"] - state["gidis"]).days >= destek.en_az_gece
    hesap = cebinden_cikan.invoke({
        "bilet": ucus["fiyat"],
        "destek": destek.tutar if yeterli else 0,
        "alis": bugun,
        "ucus": state["gidis"],
    })
    if not yeterli:
        hesap += f". Destek için en az {destek.en_az_gece} gece kalmak gerekir"
    return {"hesap": f"{hesap} (kitapçık, sayfa {destek.sayfa})", "kaynak": kaynak}
```

Burada üç iş arka arkaya yapılıyor:

1. **Ara:** Kitapçığın ilgili bölümleri bulunur. Modele "bakmak ister misin?" diye sorulmaz.
2. **Oku:** Model bulunan bölümlerden destek tutarını, en az konaklamayı ve sayfa numarasını çıkarır. `with_structured_output` cevabı serbest metin yerine alanları belli bir **form** olarak verir; `tutar` artık gerçek bir sayıdır.
3. **Hesapla:** Konaklama kuralını bir `if` ile kontrol ederiz. Çıkarma işlemini de modele değil, önceki derste yazdığımız `cebinden_cikan` aracına bırakırız.

Kitapçıktaki üyelik süresi ve yıllık seyahat sınırını bilerek dışarıda bıraktık: üye kaydı bizde yok. Gerçek bir akışta onlar da birer kod kuralı olurdu.

| | Ajan içinde RAG | Sabit adım olarak RAG |
|---|---|---|
| Ne zaman aranır? | Model gerekli görürse | Her seferinde |
| Güçlü yanı | Soruyu değiştirip tekrar arayabilir | Atlanamaz, davranışı öngörülebilir |
| Uygun olduğu iş | Açık uçlu sorular | Kurala dayalı süreçler |

## 4. MCP: dış servis ve kesin kural

Uçuş aramadan önce kullanıcının cümlesini forma çeviriyoruz:

```python
class Istek(BaseModel):
    nereden: str = Field(description="Kalkış şehri, İngilizce adıyla")
    adaylar: list[str] = Field(description="Gidilebilecek şehirler, İngilizce adlarıyla, istenen sırayla")
    butce: int = Field(description="Kişi başı uçuş bütçesi, TL. Söylenmediyse 0")


def istegi_anla(state: Seyahat):
    istek = model.with_structured_output(Istek).invoke(state["istek"])
    return istek.model_dump()
```

Sonra önceki dersteki Kiwi.com aracını bu kez **biz** çağırıyoruz:

```python
import json


async def ucus_ara(state: Seyahat):
    sehir, *kalanlar = state["adaylar"]
    sonuc = await ucus_araci.ainvoke({
        "flyFrom": state["nereden"],
        "flyTo": sehir,
        "departureDate": f"{state['gidis']:%d/%m/%Y}",
        "returnDate": f"{state['donus']:%d/%m/%Y}",
        "currency": "TRY",
        "sort": "price",
    })
    cevap = json.loads(sonuc[0]["text"])  # araç hata verdiyse metin JSON değildir, burada durur
    if cevap["error"]:
        raise RuntimeError(cevap["error"])

    if cevap["itineraries"]:
        ilk = cevap["itineraries"][0]
        yol = ilk["outbound"]["segments"]
        ucus = {
            "sehir": sehir,
            "fiyat": round(ilk["price"]),
            "link": ilk["bookingUrl"],
            "yurt_ici": yol[0]["fromCountry"] == yol[-1]["toCountry"],
        }
        not_ = f"{sehir}: {ucus['fiyat']} TL"
    else:
        ucus, not_ = None, f"{sehir}: uçuş yok"

    print("ucus_ara ->", not_)
    return {"ucus": ucus, "adaylar": kalanlar, "denenenler": [not_]}
```

Ne yapıyor? Listeden ilk şehri alır, kalanları geri koyar, uçuşu sorar ve en ucuzunu not kâğıdına yazar. Tarih ve para birimi her zaman doğru biçimde gider. JSON, programların birbirine veri gönderirken kullandığı düzenli metindir.

Bütçe kuralı artık bir prompt cümlesi değil, bir `if` satırı:

```python
def butce_kontrol(state: Seyahat) -> Literal["destek_bul", "ucus_ara", "vazgec"]:
    ucus = state["ucus"]
    if ucus and ucus["fiyat"] <= state["butce"]:
        return "destek_bul"
    return "ucus_ara" if state["adaylar"] else "vazgec"
```

Bu dersin en önemli fikri burada. Model kaç kez çalışırsa çalışsın 7.001 TL'lik uçuş 7.000 TL'lik bütçeden geçemez. Burada bütçeyi **destekten önceki** bilet fiyatıyla karşılaştırıyoruz; bu bir iş kararıdır ve tek satırda değişir. İyi bir iş bölümü:

- **Modele bırakın:** serbest metni anlamak, yazı yazmak, görüntü okumak
- **Koda yazın:** sayı karşılaştırmak, yetki kontrolü, onay, sıralama

### Servis yanıt vermezse

Dış servisler bazen hata verir. Grafı kurarken bu node'a bir `RetryPolicy` ekliyoruz: hata olursa biraz bekleyip yeniden dener, node en fazla üç kez çalışır. Üçüncüde de olmazsa graf hatayla durur; yanlış bilgiyle devam etmesinden iyidir.

> **Dikkat:** MCP aracı hata verdiğinde Python hatası fırlatmayabilir; hatayı sıradan bir **metin** olarak döndürebilir. Kontrol etmezseniz akış yanlış veriyle devam eder. Bizde metin JSON'a çevrilemediği için adım durur ve yeniden denenir.

Arama tekrarlanabilir bir iştir. Ödeme gibi bir adımda tekrar denemek ise çift ödeme demektir; orada işlemin daha önce yapılıp yapılmadığını mutlaka kontrol edin.

## 5. Skill: tarifi akış seçer

İki kısa tarifimiz var. Yurt içi için:

```python
%%writefile skills/yurt-ici-plan/SKILL.md
---
name: yurt-ici-plan
description: Yurt içi hafta sonu gezisi için kısa plan yazar.
---

# Yurt içi plan

1. En fazla 10 kısa satır yaz, sıcak ama profesyonel bir dil kullan, üyeye "siz" diye hitap et.
2. İlk satırda şehir, tarihler ve uçuş linki olsun.
3. Kulüp desteğini ve cebinden çıkan tutarı verilen hesaptan aynen aktar.
4. Desteği almak için gereken adımları kitapçıktan tek tek yaz, her birine sayfa numarası ekle.
5. Son satırda kimlik kartını hatırlat.
```

Yurt dışı tarifi buna pasaport, vize ve sigorta için bir kontrol listesi ekliyor. Hangisinin yükleneceği ise belli:

```python
def plan_yaz(state: Seyahat):
    ad = "yurt-ici-plan" if state["ucus"]["yurt_ici"] else "yurt-disi-plan"
    print("skill ->", ad)
    skill = Path(f"skills/{ad}/SKILL.md").read_text(encoding="utf-8")

    cevap = model.invoke([
        {"role": "system", "content": "Kulüp üyesine Türkçe plan yaz. Yalnızca verilen bilgileri kullan.\n\n" + skill},
        {"role": "user", "content": (
            f"Uçuş: {state['ucus']}\nGidiş: {state['gidis']}, dönüş: {state['donus']}\n"
            f"Hesap: {state['hesap']}\n\nKitapçık:\n{state['kaynak']}"
        )},
    ])
    return {"plan": cevap.text}


def vazgec(state: Seyahat):
    return {"plan": "Uygun bir seçenek kalmadı. Bakılanlar: " + ", ".join(state["denenenler"])}
```

Önceki derste model skill listesine bakıp seçiyordu. Burada uçuşun ülkesi zaten biliniyor, seçimi modele bırakmaya gerek yok. Kazanç aynı: her çalıştırmada yalnızca gereken tarif modele gider ve tarifi yine kod bilmeyen biri düzenleyebilir.

> Seçim net bir bilgiye bağlıysa **koda**, kullanıcının ne demek istediğine bağlıysa **modele** bırakın.

## 6. İnsan onayı ve hafıza

```python
from langgraph.types import interrupt


def onay_al(state: Seyahat):
    ucus = state["ucus"]
    cevap = interrupt(f"{ucus['sehir']}: bilet {ucus['fiyat']} TL. {state['hesap']}. Onaylıyor musunuz? (evet/hayır)")
    return {"onay": cevap.strip(" .!").lower() == "evet"}


def onay_kontrol(state: Seyahat) -> Literal["plan_yaz", "ucus_ara", "vazgec"]:
    if state["onay"]:
        return "plan_yaz"
    return "ucus_ara" if state["adaylar"] else "vazgec"
```

`interrupt` grafı durdurur ve soruyu dışarı verir. Cevap gelince graf devam eder. Buna **human-in-the-loop** (insan onayı) denir.

Beklerken state'in bir yerde saklanması gerekir. Bunu **checkpointer** yapar; `thread_id` ise hangi konuşmanın kaydı olduğunu söyler:

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

deneme = StateGraph(Seyahat)
deneme.add_node("onay_al", onay_al)
deneme.add_edge(START, "onay_al")
deneme.add_edge("onay_al", END)
deneme_app = deneme.compile(checkpointer=InMemorySaver())

deneme_config = {"configurable": {"thread_id": "deneme-1"}}
durdu = deneme_app.invoke({"ucus": {"sehir": "Izmir", "fiyat": 5000}, "hesap": "Örnek hesap"}, deneme_config)
print(durdu["__interrupt__"][0].value)
```

Aynı `thread_id` ile cevabı verince devam eder. Önceki adımlar tekrarlanmaz:

```python
deneme_app.invoke(Command(resume="Evet"), deneme_config)["onay"]
```

Kayıt durduğu sürece onay bir dakika sonra da gelebilir, ertesi gün de. Yeni bir istek içinse yeni bir `thread_id` verin, yoksa eski bilgiler karışır.

"Evet" dışındaki her cevap ret sayılır: şüphede güvenli taraf budur. Gerçek bir ekranda metin yerine iki düğme kullanın.

> **Dikkat:** Önceki adımlar tekrarlanmaz, ama durduğu adım, yani `onay_al` fonksiyonu **baştan** çalışır. Bu yüzden `interrupt` satırından önce e-posta gönderme veya ödeme alma gibi işlemler yapmayın; iki kez gerçekleşir.

`InMemorySaver` yalnızca denemeler içindir; program kapanınca kayıtlar silinir. Gerçek uygulamada veritabanına yazan bir checkpointer (örneğin `PostgresSaver`) kullanın.

<details>
<summary>Ayrıntı: konuşmalar arası hafıza</summary>

Checkpointer tek bir konuşmanın durumunu saklar. "Bu üye pencere kenarını sever" gibi konuşmalar arasında kalması gereken bilgiler için LangGraph'ta ayrı bir yapı vardır: `Store`.

</details>

## 7. Hepsi bir arada

Bütün parçalar hazır. Geriye çizimi koda dökmek kalıyor:

```python
from langgraph.types import RetryPolicy

graf = StateGraph(Seyahat)

graf.add_node("istegi_anla", istegi_anla)
graf.add_node("ucus_ara", ucus_ara, retry_policy=RetryPolicy(max_attempts=3, initial_interval=2, retry_on=Exception))
graf.add_node("destek_bul", destek_bul)
graf.add_node("onay_al", onay_al)
graf.add_node("plan_yaz", plan_yaz)
graf.add_node("vazgec", vazgec)

graf.add_edge(START, "istegi_anla")
graf.add_edge("istegi_anla", "ucus_ara")
graf.add_conditional_edges("ucus_ara", butce_kontrol)
graf.add_edge("destek_bul", "onay_al")
graf.add_conditional_edges("onay_al", onay_kontrol)
graf.add_edge("plan_yaz", END)
graf.add_edge("vazgec", END)

app = graf.compile(checkpointer=InMemorySaver())
```

Okuması kolay: önce node'lar, sonra sabit oklar (`add_edge`) ve koşullu oklar (`add_conditional_edges`), en sonda `compile`. Aşağıdaki `baslat` grafı çalıştırır, `goster` sonucu yazdırır; ikisi de notebook'ta tanımlı.

```python
config = await baslat(
    "İstanbul'dan hafta sonu için Roma ya da İzmir'e gitmek istiyorum. Bütçem 7000 TL."
)
```

Graf Roma'ya bakar, bütçeyi aştığı için eler, İzmir'e geçer, desteği bulur ve onay sorusunda durur. Onay verince plan yazılır:

```python
goster(await app.ainvoke(Command(resume="evet"), config))
```

### Hangisini ne zaman seçmeli?

| | `create_agent` | LangGraph |
|---|---|---|
| Sıradaki adıma kim karar verir? | Model | Sizin çizdiğiniz graf |
| Kod miktarı | Az | Daha fazla |
| Uygun olduğu iş | Açık uçlu sorular, asistanlar | Kuralı, onayı ve sırası belli süreçler |
| Kural ihlali | Mümkün | Koda yazılan kural aşılamaz* |

*Kural, kendisine gelen veri kadar doğrudur. Model bütçeyi yanlış okursa kural da yanlış sayıyla çalışır. Canlı fiyat değiştiğinde izlenen yol da değişir.

İkisi rakip değildir. `create_agent` zaten LangGraph üzerinde çalışır ve bir ajanı grafın içine node olarak koyabilirsiniz. **Basit olanla başlayın, kesin kural gerektiğinde grafa geçin.**

### Gerçek hayata çıkmadan önce

- [ ] Kesin olması gereken kurallar prompt'ta değil, kodda.
- [ ] Para harcayan veya geri alınamayan her adımdan önce insan onayı var.
- [ ] Bu adımlar tekrar çalışırsa aynı işlemi ikinci kez yapmıyor.
- [ ] Kayıtlar kalıcı bir veritabanında ve kullanıcının yetkisi ayrıca kontrol ediliyor.
- [ ] Döngülerin bir sonu var. Bizimki şehir listesi bitince durur.
- [ ] Modelin okuduğu kritik sayılar (OCR, bütçe, destek) kontrol ediliyor.
- [ ] Cevabı bilinen örneklerden küçük bir test seti var. Her değişiklikten sonra kaçının doğru çıktığına bakılıyor.

## 8. Kendi işinize uyarlayın

Son adımda kod yok. IT ve iş birimlerinden karma 3-4 kişilik gruplarda gerçek bir süreç seçip notebook'un sonundaki tabloyu dolduruyoruz: hangi belge, hangi sistem, hangi tarif, hangi kesin kural ve kimin onayı? Son ikisi teknik değil, yetki ve sorumluluk kararıdır; varsa gruptaki yönetici veya teknik lider yanıtlasın.

Son soru: Bu iş için `create_agent` yeter mi, graf mı gerekir?

## Devamı için

- [LangGraph Essentials](https://github.com/langchain-ai/lca-langgraph-essentials): state, edge, hafıza ve interrupt için kısa resmî dersler
- [LangGraph 101](https://github.com/langchain-ai/langgraph-101): aynı ajanı önce `create_agent`, sonra grafla kurar
- [LangGraph dokümantasyonu](https://docs.langchain.com/oss/python/langgraph/overview)
