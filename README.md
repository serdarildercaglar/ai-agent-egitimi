# AI Agent Eğitimi: LangChain ve LangGraph

LangChain ve LangGraph'ı tek bir günlük hayat örneğiyle öğreten Türkçe uygulamalı eğitim: hafta sonu kaçamağı planlayan bir ajan. Üçüncü ders, aynı senaryoda metin yazmadan karar veren System One modellerini tanıtır.

Kodu okumak için temel Python yeter; ileri satırları ezberlemeniz veya yazmanız beklenmez.

**0. Terimler:** Koda geçmeden önce [`sunum.html`](sunum.html) dosyasını indirip tarayıcıda açın. Terimleri aynı seyahat üzerinden adım adım canlandırır; internet gerektirmez. Sağ ok ilerletir, `F` tam ekran yapar, `T` teknik "Yakından bak" slaytlarını atlar. Yazdırınca (Ctrl+P) her slayt, notlarıyla birlikte bir A4 sayfa olur. 1-21. slaytlar ilk derse, 22-33. slaytlar ikinci derse hazırlıktır. Üçüncü dersin sunumu ayrıdır: [`sunum_system_one.html`](sunum_system_one.html).

| Ders | Konular | Not | Uygulama |
|---|---|---|---|
| 1. LangChain | Tool calling, RAG, LLM ile OCR, MCP, skill | [oku](01_langchain_ile_seyahat_ajani.md) | [Colab'da aç](https://colab.research.google.com/github/serdarildercaglar/ai-agent-egitimi/blob/main/01_langchain_ile_seyahat_ajani.ipynb) |
| 2. LangGraph | Aynı dört konu kendi çizdiğiniz akışta; kesin kural, insan onayı, hafıza | [oku](02_langgraph_ile_seyahat_ajani.md) | [Colab'da aç](https://colab.research.google.com/github/serdarildercaglar/ai-agent-egitimi/blob/main/02_langgraph_ile_seyahat_ajani.ipynb) |
| 3. System One modeli | Gemini Decision ile karar, LLM'den farkı, eşik seçimi, LangGraph'ta yönlendirme | [sunum](sunum_system_one.html) | [Colab'da aç](https://colab.research.google.com/github/serdarildercaglar/ai-agent-egitimi/blob/main/03_system_one_ile_karar.ipynb) |

Önce notu okuyun (3. derste sunuma bakın), sonra notebook'u çalıştırın. Notebook'lar örnek çıktılarıyla birlikte gelir; uçuş fiyatları ve model cevapları sizde farklı olacaktır.

## Gerekenler

- Bir [Gemini API anahtarı](https://aistudio.google.com/apikey). Notebook sorar, dosyaya yazılmaz.
- Dersler `gemini-3.5-flash-lite` kullanır. İlk iki dersi birer kez çalıştırmak yaklaşık 17 istek harcar. Ücretsiz anahtarın günlük sınırı dolarsa (429 hatası) `gemini-3.8-flash` modeline geçebilirsiniz; onun ücretsiz sınırı günde 20 istekti (24 Aralık 2026).
- Üçüncü ders ayrıca `gemini-decision-1` kullanır ve yaklaşık 31 karar isteği harcar; ücretsiz sınır günde 10.000 istekti (Aralık 2026). Ücretsiz kullanımda Google, gönderilen metni ürünlerini geliştirmek için kullanabilir: gerçek müşteri verisi yapıştırmayın.
- Uçuş araması Kiwi.com'un herkese açık MCP sunucusunu kullanır; anahtar istemez. Yalnızca arama yapar, bilet almaz.

`kitapcik.pdf` içindeki Poyraz Gezi Kulübü ve kuralları kurgusaldır. Son sayfası, OCR alıştırması için bilerek taranmış görüntü olarak hazırlanmıştır.

## Kontrol

```bash
pip install "langchain[google-genai,mcp]==1.7.1" "langgraph==1.3.6" "langchain-google-genai==4.6.1" "fastmcp==4.2.11" langchain-text-splitters numpy pypdf pillow ipython
python test_dersler.py
```

Test, notebook'lardaki kodu sahte modellerle çalıştırır; Gemini anahtarı gerekmez. Uçuş araması gerçektir, bu yüzden internet ister. Dersten önce çalıştırmak, MCP sunucusunun ayakta olduğunu da gösterir.
