# AI Agent Eğitimi: LangChain ve LangGraph

LangChain ve LangGraph'ı tek bir günlük hayat örneğiyle öğreten Türkçe uygulamalı eğitim: hafta sonu kaçamağı planlayan bir ajan.

Kodu okumak için temel Python yeter; ileri satırları ezberlemeniz veya yazmanız beklenmez.

**0. Terimler:** Koda geçmeden önce [`sunum.html`](sunum.html) dosyasını indirip tarayıcıda açın. Terimleri aynı seyahat üzerinden adım adım canlandırır; internet gerektirmez. Sağ ok ilerletir, `F` tam ekran yapar, `T` teknik "Yakından bak" slaytlarını atlar. Yazdırınca (Ctrl+P) her slayt, notlarıyla birlikte bir A4 sayfa olur. 1-21. slaytlar ilk derse, 22-33. slaytlar ikinci derse hazırlıktır.

| Ders | Konular | Not | Uygulama |
|---|---|---|---|
| 1. LangChain | Tool calling, RAG, LLM ile OCR, MCP, skill | [oku](01_langchain_ile_seyahat_ajani.md) | [Colab'da aç](https://colab.research.google.com/github/serdarildercaglar/ai-agent-egitimi/blob/main/01_langchain_ile_seyahat_ajani.ipynb) |
| 2. LangGraph | Aynı dört konu kendi çizdiğiniz akışta; kesin kural, insan onayı, hafıza | [oku](02_langgraph_ile_seyahat_ajani.md) | [Colab'da aç](https://colab.research.google.com/github/serdarildercaglar/ai-agent-egitimi/blob/main/02_langgraph_ile_seyahat_ajani.ipynb) |

Her derste önce notu okuyun, sonra notebook'u çalıştırın. Notebook'lar örnek çıktılarıyla birlikte gelir; uçuş fiyatları ve model cevapları sizde farklı olacaktır.

## Gerekenler

- Bir [Gemini API anahtarı](https://aistudio.google.com/apikey). Notebook sorar, dosyaya yazılmaz.
- Dersler `gemini-3.5-flash-lite` kullanır. İki dersi birer kez çalıştırmak yaklaşık 17 istek harcar. Ücretsiz anahtarın günlük sınırı dolarsa (429 hatası) `gemini-3.8-flash` modeline geçebilirsiniz; onun ücretsiz sınırı günde 20 istekti (24 Aralık 2026).
- Uçuş araması Kiwi.com'un herkese açık MCP sunucusunu kullanır; anahtar istemez. Yalnızca arama yapar, bilet almaz.

`kitapcik.pdf` içindeki Poyraz Gezi Kulübü ve kuralları kurgusaldır. Son sayfası, OCR alıştırması için bilerek taranmış görüntü olarak hazırlanmıştır.

## Kontrol

```bash
pip install "langchain[google-genai,mcp]==1.7.1" "langgraph==1.3.6" "langchain-google-genai==4.6.1" "fastmcp==4.2.11" langchain-text-splitters numpy pypdf pillow ipython
python test_dersler.py
```

Test, notebook'lardaki kodu sahte bir modelle çalıştırır; Gemini anahtarı gerekmez. Uçuş araması gerçektir, bu yüzden internet ister. Dersten önce çalıştırmak, MCP sunucusunun ayakta olduğunu da gösterir.
