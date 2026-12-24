# 2. LangGraph ile seyahat ajanı

> **Süre:** yaklaşık 45 dakika · **Ön koşul:** [önceki ders](01_langchain_ile_seyahat_ajani.md) · **Uygulama:** [notebook](02_langgraph_ile_seyahat_ajani.ipynb)

Önceki ajan iyi önerilerde bulunuyordu ama bütçe kuralına uyup uymayacağına model karar veriyordu. Bu derste iki kuralı kesinleştiriyoruz:

1. Bütçeyi aşan şehir elenir, sıradaki şehre bakılır.
2. Kullanıcı onay vermeden plan yazılmaz.

## 1. Akışı önce kâğıda çizelim

```mermaid
graph TD
    B([Başla]) --> I[istegi_anla]
    I --> U[ucus_ara]
    U -->|bütçeye uygun| O[onay_al]
    U -->|pahalı, şehir var| U
    U -->|şehir kalmadı| V[vazgec]
    O -->|evet| P[plan_yaz]
    O -->|hayır, şehir var| U
    O -->|hayır, şehir kalmadı| V
    P --> S([Bitir])
    V --> S
```

LangGraph'ta kod bu çizimin karşılığıdır. İki yerde `ucus_ara` adımına **geri dönüyoruz**. Bu döngü modelin isteğine bağlı değil; çizimde olduğu için var.

Üç kavram yeter:

| Kavram | Nedir? | Benzetme |
|---|---|---|
| **State** | Adımların paylaştığı bilgi | Dosyanın üstündeki not kâğıdı |
| **Node** | Tek bir iş yapan fonksiyon | Dosyayı işleyen masa |
| **Edge** | Sıradaki adımı belirleyen ok | "Sonraki masa" tabelası |

## 2. State: ortak not kâğıdı

```python
from operator import add
from typing import Annotated, TypedDict


class Seyahat(TypedDict):
    istek: str                              # kullanıcının cümlesi
    gidis: date
    donus: date
    nereden: str
    adaylar: list[str]                      # henüz bakılmamış şehirler
    butce: int
    ucus: dict | None                       # son bulunan uçuş
    denenenler: Annotated[list[str], add]   # üzerine yazılmaz, eklenir
    onay: bool
    plan: str
```

Her node bu notu okur ve yalnızca **değiştirdiği alanları** geri döndürür.

Normalde yeni değer eskisinin üzerine yazılır. `denenenler` farklıdır: `Annotated[..., add]` sayesinde yeni kayıt listeye **eklenir**. Bu birleştirme kuralına *reducer* denir. Reducer kullanılan alanda yalnızca yeni kaydı döndürün; eski listeyi de döndürürseniz kayıtlar iki kez görünür.

## 3. Node'lar: işi yapan adımlar

### İsteği anlamak

```python
from pydantic import BaseModel, Field


class Istek(BaseModel):
    nereden: str = Field(description="Kalkış şehri, İngilizce adıyla")
    adaylar: list[str] = Field(description="Gidilebilecek şehirler, İngilizce adlarıyla, istenen sırayla")
    butce: int = Field(description="Kişi başı uçuş bütçesi, TL")


def istegi_anla(state: Seyahat):
    istek = model.with_structured_output(Istek).invoke(state["istek"])
    return istek.model_dump()
```

Burada modeli bir formu doldurması için kullanıyoruz. `with_structured_output`, serbest cümleyi alanları belli bir nesneye çevirir. Sonraki adımlar artık metinle değil, `butce` gibi gerçek bir sayıyla çalışır.

### Uçuş aramak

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
    ucuslar = json.loads(sonuc[0]["text"])["itineraries"]

    if ucuslar:
        ucus = {"sehir": sehir, "fiyat": ucuslar[0]["price"], "link": ucuslar[0]["bookingUrl"]}
        not_ = f"{sehir}: {ucus['fiyat']:.0f} TL"
    else:
        ucus, not_ = None, f"{sehir}: uçuş yok"

    print("ucus_ara ->", not_)
    return {"ucus": ucus, "adaylar": kalanlar, "denenenler": [not_]}
```

Önceki derste aracı ne zaman çağıracağına model karar veriyordu. Burada **biz** çağırıyoruz: şehir, tarih ve para birimi her zaman doğru biçimde gider. Onlarca uçuşluk cevaptan da yalnızca gereken üç bilgiyi saklıyoruz.

### Onay istemek

```python
from langgraph.types import interrupt


def onay_al(state: Seyahat):
    ucus = state["ucus"]
    cevap = interrupt(f"{ucus['sehir']} için {ucus['fiyat']:.0f} TL. Onaylıyor musunuz? (evet/hayır)")
    return {"onay": cevap == "evet"}
```

`interrupt` grafı durdurur ve soruyu dışarı verir. Cevap gelince graf devam eder. Buna **human-in-the-loop** (insan onayı) denir.

> **Dikkat:** Graf devam ederken `onay_al` fonksiyonu **baştan** çalışır. Bu yüzden `interrupt` satırından önce e-posta gönderme veya ödeme alma gibi işlemler yapmayın; iki kez gerçekleşir.

### Planı yazmak

```python
def plan_yaz(state: Seyahat):
    ucus = state["ucus"]
    kurallar = kitapcik_ara.invoke(
        {"soru": f"{ucus['sehir']} uçuş desteği tutarı, bilet alma ve başvuru süresi"}
    )
    cevap = model.invoke(
        "Kulüp üyesine Türkçe, en fazla 8 satırlık bir özet yaz: uçuş, kulüp desteği, "
        "cebinden çıkan tutar ve desteği almak için yapması gerekenler. "
        "Yalnızca aşağıdaki bilgileri kullan.\n\n"
        f"Uçuş: {ucus}\nGidiş: {state['gidis']}, dönüş: {state['donus']}\n\nKitapçık:\n{kurallar}"
    )
    return {"plan": cevap.text}


def vazgec(state: Seyahat):
    return {"plan": "Uygun bir seçenek kalmadı. Bakılanlar: " + ", ".join(state["denenenler"])}
```

`plan_yaz` kulüp kurallarını önceki derste yazdığımız `kitapcik_ara` ile bulur. PDF okuma, OCR ve arama kodu aynıdır; `kitapcik.py` dosyasından çağırıyoruz.

## 4. Yönlendirme: kuralların yeri

```python
from typing import Literal


def butce_kontrol(state: Seyahat) -> Literal["onay_al", "ucus_ara", "vazgec"]:
    ucus = state["ucus"]
    if ucus and ucus["fiyat"] <= state["butce"]:
        return "onay_al"
    return "ucus_ara" if state["adaylar"] else "vazgec"


def onay_kontrol(state: Seyahat) -> Literal["plan_yaz", "ucus_ara", "vazgec"]:
    if state["onay"]:
        return "plan_yaz"
    return "ucus_ara" if state["adaylar"] else "vazgec"
```

Bu dersin en önemli bölümü burası. Bütçe kuralı artık bir prompt cümlesi değil, bir `if` satırı. Model kaç kez çalışırsa çalışsın 7.001 TL'lik uçuş 7.000 TL'lik bütçeden geçemez.

İyi bir iş bölümü:

- **Modele bırakın:** serbest metni anlamak, yazı yazmak, görüntü okumak
- **Koda yazın:** sayı karşılaştırmak, yetki kontrolü, onay, sıralama

## 5. Grafı kurmak

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

graf = StateGraph(Seyahat)

graf.add_node("istegi_anla", istegi_anla)
graf.add_node("ucus_ara", ucus_ara, retry_policy=RetryPolicy(max_attempts=3))
graf.add_node("onay_al", onay_al)
graf.add_node("plan_yaz", plan_yaz)
graf.add_node("vazgec", vazgec)

graf.add_edge(START, "istegi_anla")
graf.add_edge("istegi_anla", "ucus_ara")
graf.add_conditional_edges("ucus_ara", butce_kontrol)
graf.add_conditional_edges("onay_al", onay_kontrol)
graf.add_edge("plan_yaz", END)
graf.add_edge("vazgec", END)

app = graf.compile(checkpointer=InMemorySaver())
```

Yedi adımda özet:

1. State'i tanımla.
2. Node fonksiyonlarını yaz.
3. `StateGraph` oluştur.
4. Node'ları ekle.
5. Sabit okları `add_edge` ile bağla.
6. Koşullu okları `add_conditional_edges` ile bağla.
7. `compile` et ve çalıştır.

Uçuş araması dış bir servise gittiği için `RetryPolicy` ekledik: geçici bir hatada en fazla üç kez denenir. Arama tekrarlanabilir bir iştir. Ödeme gibi bir adımda tekrar denemek ise çift ödeme demektir; orada işlemin daha önce yapılıp yapılmadığını mutlaka kontrol edin.

## 6. Hafıza ve kaldığı yerden devam

`checkpointer`, her adımdan sonra state'i kaydeder. `thread_id` ise hangi konuşmanın kaydı olduğunu söyler:

```python
from uuid import uuid4


async def baslat(istek: str):
    config = {"configurable": {"thread_id": str(uuid4())}}
    sonuc = await app.ainvoke({"istek": istek, "gidis": gidis, "donus": donus}, config)
    goster(sonuc)
    return config


def goster(sonuc: dict):
    if "__interrupt__" in sonuc:
        print("\nONAY BEKLİYOR:", sonuc["__interrupt__"][0].value)
    else:
        print("\n" + sonuc["plan"])
```

Onay geldiğinde aynı `config` ile devam ederiz:

```python
from langgraph.types import Command

goster(await app.ainvoke(Command(resume="evet"), config))
```

Onay bir dakika sonra da gelebilir, ertesi gün de. İki tür hafızayı karıştırmayın:

| | Ne hatırlar? | LangGraph'ta |
|---|---|---|
| **Kısa süreli** | Tek bir konuşmanın durumunu | Checkpointer + `thread_id` |
| **Uzun süreli** | Konuşmalar arasında kalanı ("pencere kenarını sever") | `Store` |

`InMemorySaver` yalnızca denemeler içindir; program kapanınca kayıtlar silinir. Gerçek uygulamada veritabanına yazan bir checkpointer (örneğin `PostgresSaver`) kullanın.

## 7. Hangisini seçmeliyim?

| | `create_agent` | LangGraph |
|---|---|---|
| Sıradaki adıma kim karar verir? | Model | Sizin çizdiğiniz graf |
| Kod miktarı | Az | Daha fazla |
| Uygun olduğu iş | Açık uçlu sorular, asistanlar | Kuralı, onayı ve sırası belli süreçler |
| Aynı girdide aynı yol | Garanti değil | Yönlendirmeler kodda olduğu için evet* |

*Model bir adımda farklı bir değer üretirse yol da değişebilir. Örneğin bütçeyi yanlış anlarsa.

İkisi rakip değildir. `create_agent` zaten LangGraph üzerinde çalışır ve bir ajanı grafın içine node olarak koyabilirsiniz. **Basit olanla başlayın, kesin kural gerektiğinde grafa geçin.**

## 8. Gerçek hayata çıkmadan önce

- [ ] Kesin olması gereken kurallar prompt'ta değil, kodda.
- [ ] Para harcayan veya geri alınamayan her adımdan önce insan onayı var.
- [ ] Bu adımlar tekrar çalışırsa aynı işlemi ikinci kez yapmıyor.
- [ ] Kayıtlar kalıcı bir veritabanında; `thread_id` tahmin edilemiyor ve kullanıcının yetkisi ayrıca kontrol ediliyor.
- [ ] Döngülerin bir sonu var. Bizimki şehir listesi bitince durur.
- [ ] OCR'dan gelen kritik sayılar kontrol ediliyor.

## Kendinizi deneyin

- Kullanıcı onaya "hayır" derse ve listede şehir kalmadıysa graf nereye gider?
- "Toplam seyahat bütçesi" kuralını eklemek isteseniz hangi node ve hangi yönlendirici değişir?
- İşyerinizdeki bir onay sürecini çizin. Hangi oklar koşullu?

## Devamı için

- [LangGraph Essentials](https://github.com/langchain-ai/lca-langgraph-essentials): state, edge, hafıza ve interrupt için kısa resmi dersler
- [LangGraph 101](https://github.com/langchain-ai/langgraph-101): aynı ajanı önce `create_agent`, sonra grafla kurar
- [LangGraph dokümantasyonu](https://docs.langchain.com/oss/python/langgraph/overview)
