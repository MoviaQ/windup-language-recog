# 03 - Architektura, trening i kompresja małego modelu LID

> Synteza raportów `raw/03-architektura-i-trening.md`, `raw/w2-02-tablica-embeddingow.md`
> i `raw/w3-02-pq-dossier.md`.

## 1. Krótka odpowiedź

1. **8-10 MB wystarcza do LID na 100 języków.** OpenLID po kwantyzacji ma 7 MB
   i macro-F1 0,921 wobec 0,927 dla wersji 1,2 GB (spadek 0,6 pp). fastText
   `lid.176.ftz` ma 917 kB i obsługuje 176 języków.
2. **Nasza tabela to 99,75% parametrów.** 131 072 × 64 = 8 388 608; warstwa
   ukryta 8 320; wyjście 12 900; razem ≈ 8,41 mln. Zmiany poza tabelą dotyczą
   <0,3% budżetu - dlatego „lepszy MLP" nie jest dźwignią.
3. **W klasycznym hashing trick kolizje zależą od liczby kubełków B, nie od
   wymiaru d.** Kolizyjne cechy dostają ten sam wektor, więc d ich nie rozdziela.
   Wariancja oszacowania iloczynu skalarnego to O(1/B); do zachowania normy
   z błędem ε potrzeba m ≥ 72·log(1/δ)/ε² (Weinberger 2009).
4. **Wielokrotny hashing zmienia ten wniosek.** Hash embeddings z k niezależnymi
   hashami: przy 100 mln tokenów, B=1 mln i k=2 prawdopodobieństwo kolizji
   tokenu z innym spada z ≈1 do ≈0,0001 (Svenstrup 2017).
5. **Nie ma kanonu stosunku B/d.** fastText `lid.176` ma d=16; GlotLID B=10^6,
   d=256; fastText do klasyfikacji d=10 i B=10-100 mln. Nasze 131 072/64 = 2048
   kubełków na wymiar to o 1-3 rzędy wielkości mniej „kubełkowo" niż w fastText.
6. **Mean pooling jest mocnym defaultem, ale dowody nie pochodzą z LID.**
   SBERT na STS-B: MEAN 87,44, CLS 86,62, MAX 69,92. CLD3, fastText i GlotLID
   uśredniają. Nie ma opublikowanej ablacji poolingu dla LID.
7. **int8 z QAT jest prawie darmowe, int4 nie.** Q8BERT: 4× kompresji, <1%
   błędu relatywnego (RTE 1,32%); dynamiczna kwantyzacja po treningu: 1,4-9,5%.
   SLMQuant: W8A8 poniżej 0,5% spadku, W4A8 ostro gorzej. Nasz pomiar: int8
   row-wise kosztuje ≤0,03 pp - praktycznie darmowe.
8. **PQ to najlepiej udokumentowana droga do „więcej kubełków za te same MB".**
   fastText.zip: PQ + norma + pruning + hashing daje ~10× kompresji; przy
   skrajnym cięciu 64/32/16 KiB średni spadek 0,8/1,7/3,5%.
9. **Krótkie teksty to problem długości i danych, nie pojemności.** Trening na
   długości zgodnej z testem dał EER 9,08 zamiast 10,45 na 2-sekundowych
   fragmentach mowy (Dey 2025).
10. **Long tail w LID mierzy się F1 i FPR, nie accuracy.** GlotLID próbkuje
    języki proporcjonalnie do p^0,3; 167 z 1832 języków nie osiąga F1 > 0,01
    albo FPR < 0,0005.

## 2. Anatomia naszego modelu

```
tekst → czyszczenie (ticket_text) → n-gramy znakowe 1-5 + całe słowa (BLAKE2b)
      → 131 072 kubełki → mean pooling 64D (int8 row-wise)
      → ReLU 128 → 100 logitów → argmax / polityka akceptacji
```

- 8,41 mln parametrów, z czego 8,39 mln w tabeli.
- Inferencja numpy: `np.add.reduceat` po zebranych wierszach; tabela zostaje
  int8 w pamięci, dekwantyzowane są tylko użyte wiersze (identyczne z
  dekwantyzacją całej tabeli).
- Trening PyTorch: Adam, lr 0,003, batch 512, dropout 0,05, maks. 6 epok,
  patience 2, wybór epoki po macro-F1 na FLORES dev.

Konsekwencja: przy takiej koncentracji parametrów każdy eksperyment
architektoniczny poza tabelą ma z góry mały sufit. Realne dźwignie to:
rozkład danych treningowych, liczba kubełków, szerokość embeddingu, kompresja.

## 3. Haszing, kolizje i pojemność

**Teoria.**
- Hashing trick (Weinberger 2009): podpisany hash, jądro nieobciążone,
  wariancja O(1/m) dla wektorów jednostkowych.
- Count-min sketch (Cormode 2005): szerokość ⌈e/ε⌉, głębokość ⌈ln(1/δ)⌉;
  przeszacowanie ≤ εN z prawdopodobieństwem 1-δ. Wniosek: przy ograniczonym
  budżecie komórki kolizje są nieuniknione, a liczba niezależnych hashy daje
  wykładniczy spadek prawdopodobieństwa błędu.
- Hash embeddings (Svenstrup 2017): token = ważona suma k wektorów z k hashy
  + wagi ważności. Przy k=2 kolizja spada o rzędy wielkości.

**Praktyka w innych modelach.**

| Model | B | d | Uwaga |
|---|---:|---:|---|
| fastText lid.176 | n/d | 16 | 176 etykiet, 126 MB / 917 kB |
| GlotLID v4 | 2 000 000 | 96-256 | 2060 etykiet, n-gramy 2-5 |
| OpenLID-v2 | 1 000 000 | 256 | 200 odmian, n-gramy 2-5 |
| CLD3 | mały zakres | n/d | 107 języków, hashowane 1-3 |
| Whichlang | 4096 | n/d | 16 języków, logreg na 2-4 gramach |
| Wind-Up v23 | 131 072 | 64 | 100 etykiet, int8 |

**Nasze liczby.** Exp C (1 seed, 4 epoki) na `prepared_v2`: 65k×64 → 131k×64 dało
+0,59 pp na ≤20 znakach; 131k×32 → 262k×32 dało +0,23 pp na ≤20, ale -0,11 pp
powyżej 100 znaków. Oznacza to, że podwojenie B pomaga krótkim, a połowa d jest
kosztowna. To wciąż jeden seed - wymaga powtórzenia.

**Co rozstrzyga pytanie:** nie spis kolizji (przy dziesiątkach milionów cech oba
warianty są przepełnione), tylko trening z 2 seedami i pomiarem per długość.
Najmniejszy sensowny sweep przy stałym budżecie 8,4 MB:
65 536 × 128 / 131 072 × 64 (baseline) / 262 144 × 32 / 524 288 × 16.
Kryterium porażki: brak poprawy >0,3 pp na dwóch seedach.

## 4. Kompresja: int8, QAT, PQ

**int8.** Już wdrożone (int8 row-wise + skala na wiersz). Koszt ≤0,03 pp.
QAT (fake quantization + straight-through) ma sens dopiero poniżej 8 bitów,
bo przy 8 bitach PTQ jest już wystarczające.

**int4.** Nie robić bez QAT: SLMQuant pokazuje ostrą degradację W4A8, a „skalowanie
precyzji" (Kumar 2025) mówi, że małe, dobrze wytrenowane modele tracą po PTQ
więcej niż duże. Wyniki GPTQ/AWQ na 175B nie przenoszą się na 8 mln parametrów.

**PQ - dossier wdrożeniowe.** To najciekawsza opcja, bo daje więcej kubełków
w tym samym budżecie:
- format: M=16 podprzestrzeni po 4D, b=8 bitów (256 centroidów), osobny
  uint8 na normę wiersza; 17 B/wiersz zamiast 68 B (3,9× mniej);
- przy B=131 072: 2,29 MB zamiast 8,91 MB; w 8,39 MB mieści się 493 tys.
  wierszy zamiast 131 tys.;
- zniekształcenie rekonstrukcji (nasz pomiar na `model.npz`, k-means na 32k
  próbce): cosinus 0,9968 (M=32), 0,9593 (M=16), 0,8576 (M=8);
- OPQ nie pomaga: udział wariancji między podprzestrzeniami to 1,05 (po
  normalizacji), a OPQ obniżyło relMSE o 0,05%;
- rozrzut norm u nas to 14,1× (fastText ma motywację 1000×) - norma i tak
  musi być kodowana osobno;
- int8 trzeba **zastąpić**, nie nakładać: PQ z normą koduje już magnitudę,
  a stara skala liczyłaby ją podwójnie;
- po kompresji konieczny retraining głowy (2-4 epoki) i refit kalibracji.

**Eksperyment rozstrzygający PQ:** M=16, b=8, dwa seedy k-means i dwa seedy
retrainingu głowy; metryki FLORES full/≤20 + CommonLID raw/macro; baseline
99,33 / 93,30 / 95,65 / 85,01.
- Gate 0 (bez retrainingu): strata ≤0,5 pp full i ≤1,0 pp ≤20.
- Sukces: strata ≤0,3 pp full, ≤0,5 pp ≤20 i CommonLID, na obu seedach.
- Porażka: >0,5 pp full albo >1,0 pp ≤20/CommonLID na którymkolwiek seedzie.
Czas: 4-6 h (k-means minuty, dwie ewaluacje FLORES kilkadziesiąt minut,
CommonLID kilkanaście minut, retraining 2-3 h).

Uwaga na „10× bez straty" z fastText: to cały pipeline (PQ + norma + pruning
słownika + hashing), nie sama PQ. Przy naszym M=16 realny mnożnik to 3,9×.

## 5. Uśrednianie wag i stabilność

- **SWA (Izmailov 2018):** uśrednianie punktów z trajektorii daje szersze minima;
  ImageNet ResNet-50 76,15 → 76,97.
- **Model soups (Wortsman 2022):** uśrednianie modeli dostrojonych z jednego
  checkpointu; ViT-G 90,78 → 90,94 bez kosztu inferencji.
- **Zastrzeżenie:** działa, gdy modele leżą w jednym basenie błędu (wspólna
  inicjalizacja). Uśrednianie niezależnych seedów od zera nie ma tej gwarancji -
  u nas trzeba to zmierzyć, nie założyć.

## 6. Funkcje straty, długi ogon, optymalizacja

- **Label smoothing (Müller 2019):** CIFAR-100 72,1 → 72,7, CIFAR-10 86,8 → 86,7,
  ImageNet 80,9 → 80,9. Zysk jest w kalibracji, nie w accuracy - i pogarsza
  destylację.
- **ArcFace / sub-center / CircleLoss:** marginesy pomagają głównie parom
  mylonym (bs/hr, ms/id, nb/nn), nie całemu problemowi. Sub-center ArcFace z K=3
  jest ciekawy jako sposób na zaszumione etykiety.
- **Class-balanced loss (Cui 2019) / logit adjustment (Menon 2021):** przy
  100 klasach o nierównych korpusach tańsze niż ręczne balansowanie. W LID
  sprawdzony jest wariant próbkowania p^0,3 (GlotLID), nie logit adjustment.
- **AdamW / SGDR / one-cycle:** standard; fastText używa liniowo malejącego LR,
  GlotLID 2 epoki przy lr 0,8. Dla nas zmiana optymalizatora to niski priorytet
  wobec danych.

## 7. Co robić, w kolejności

1. **Augmentacja długości i normalizacji** (dokument 02, komórki C1-C5) - największy
   zmierzony zysk, najniższy koszt.
2. **Balansowanie klas / logit adjustment** - +0,5-2 pp macro-F1 na ogonie,
   ryzyko spadku top-1 o 0-0,5 pp. Metryka: minimalne F1 per język.
3. **Uśrednianie checkpointów (SWA / soup)** - +0,2-0,8 pp, minimalne ryzyko,
   ale wymaga 2-3 treningów.
4. **Sweep B/d przy 8,4 MB, 2 seedy** - rozstrzyga E2.1; bez tego nie wiadomo,
   czy PQ ma sens.
5. **PQ M=16** - dopiero po 4, z pełnym retrainingiem i refitem kalibracji.
6. **Hash embeddings k=2** - średni koszt implementacji, niepewny zysk; po 4.

**Czego nie ruszać bez nowych dowodów:** MLP (0,25% parametrów; liniowy fastText
jest konkurencyjny), DenseNet (parametry w klasyfikatorze nic nie zmienią),
int4 bez QAT, binarne embeddingi bez rescoringu, destylacja i SupCon (już
odrzucone w naszych eksperymentach).

## 8. Sprzeczności

- **Label smoothing:** „darmowy zysk" nie potwierdza się w accuracy
  (ImageNet 80,9 → 80,9), potwierdza się w kalibracji.
- **Pooling:** SBERT mówi MEAN najlepszy, DefSent po dostrojeniu znalazł CLS
  lepszy dla BERT. Brak ablacji dla LID - „mean jest optymalny" to założenie.
- **Destylacja:** literatura ma mocne wyniki dodatnie (DistilBERT, TinyBERT,
  MobileBERT), nasze pomiary ujemne (E1.2). Możliwe przyczyny: mały dystans
  pojemności nauczyciel-uczeń, brak dopasowania warstw pośrednich, label
  smoothing u nauczyciela. Nie powtarzać bez zmiany metody.
- **int4:** „prawie bez straty" z LLM nie przenosi się na małe modele.
- **Rozmiar:** GlotLID ~1 GB ma F1 0,977, ale OpenLID 7 MB ma 0,921 - część
  przewagi dużych modeli to etykiety i dane, nie pojemność.
- **OPQ:** literatura widzi zysk na SIFT/GIST, u nas 0,05% - bo nasze dane po
  normalizacji nie mają struktury, którą OPQ mogłoby wykorzystać.

## 9. Źródła (wybrane, sprawdzone)

1. Joulin i in. *Bag of Tricks for Efficient Text Classification.* 2016. https://arxiv.org/abs/1607.01759
2. Joulin i in. *FastText.zip: Compressing text classification models.* 2016. https://arxiv.org/abs/1612.03651
3. Weinberger i in. *Feature Hashing for Large Scale Multitask Learning.* ICML 2009. https://arxiv.org/abs/0902.2206
4. Cormode, Muthukrishnan. *Count-Min Sketch.* J. Algorithms 2005.
5. Svenstrup i in. *Hash Embeddings for Efficient Word Representations.* NeurIPS 2017. https://arxiv.org/abs/1709.03933
6. Kang i in. *Deep Hash Embedding (DHE).* KDD 2021. https://arxiv.org/abs/2010.10784
7. Zafrir i in. *Q8BERT.* 2019. https://arxiv.org/abs/1910.06188
8. Kumar i in. *Scaling Laws for Precision.* ICLR 2025.
9. Jégou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* TPAMI 2011. https://doi.org/10.1109/TPAMI.2010.57
10. Ge i in. *Optimized Product Quantization.* TPAMI 2014. https://doi.org/10.1109/TPAMI.2013.240
11. Izmailov i in. *SWA.* UAI 2018. https://arxiv.org/abs/1803.05407
12. Wortsman i in. *Model soups.* ICML 2022. https://arxiv.org/abs/2203.05482
13. Müller i in. *When Does Label Smoothing Help?* NeurIPS 2019. https://arxiv.org/abs/1906.02629
14. Menon i in. *Long-tail learning via logit adjustment.* ICLR 2021. https://arxiv.org/abs/2007.07314
15. Kargaran i in. *GlotLID.* EMNLP Findings 2023. https://arxiv.org/abs/2310.16248
16. Burchell i in. *OpenLID.* ACL 2023. https://arxiv.org/abs/2305.13820
17. Reimers, Gurevych. *Sentence-BERT.* EMNLP 2019. https://aclanthology.org/D19-1410
18. Dey i in. *Teacher-Free Knowledge Distillation for Short-Utterance Spoken LID.* Interspeech 2025.
