# 03 — Architektura i trening małego modelu NLP na CPU

Data: 2026-12-09. Zakres: teoria i praktyka kompresji, hashowania, poolingu i uczenia małych modeli tekstowych pod kątem LID (language identification), z odniesieniem do naszego modelu: 131 072 kubełków × 64 wymiary (int8), ReLU 128, 100 klas.

## 1. Najważniejsze wnioski

1. **8–10 MB wystarcza do LID na 100 języków; dowód to działające modele kompaktowe.** OpenLID (fastText, 201 języków) po kwantyzacji ma 7 MB i macro-F1 0.921 wobec 0.927 dla wersji 1.2 GB (spadek 0.6 pp) [OpenLID]. fastText lid.176 ma 917 kB i obsługuje 176 języków [fastText LID]. GlotLID-M na FLORES-200 osiąga F1 0.957 przy progu 0 i 0.924 przy progu 0.5 [GlotLID].
2. **Nasza tabela embeddingów to 99.75% parametrów.** 131 072 × 64 = 8 388 608; warstwa ukryta 64 × 128 + 128 = 8 320; wyjście 128 × 100 + 100 = 12 900; razem ≈ 8.41 mln (obliczenie). Zmiany poza tabelą dotyczą <0.3% budżetu.
3. **W klasycznym hashing trick kolizje zależą od liczby kubełków B, nie od wymiaru d.** Kolizyjne cechy dostają ten sam wektor, więc d ich nie rozdziela. Wariancja oszacowania iloczynu skalarnego to O(1/B), a do zachowania normy z błędem ε potrzeba m ≥ 72·log(1/δ)/ε² [Weinberger 2009]. Count-min sketch: szerokość ⌈e/ε⌉, głębokość ⌈ln(1/δ)⌉, przeszacowanie ≤ εN [Cormode 2005].
4. **Wielokrotny hashing zmienia ten wniosek.** Hash embeddings: k niezależnych hashy; przy |T| = 100 mln tokenów, B = 1 mln i k = 2 prawdopodobieństwo kolizji tokenu z innym spada z ≈1 do ≈0.0001 [Svenstrup 2017].
5. **Nie ma kanonu stosunku B/d.** fastText lid.176 ma d = 16 [fasttext-pure-rs], GlotLID B = 10^6 i d = 256 [GlotLID], fastText do klasyfikacji tekstu d = 10 i B = 10–100 mln [Joulin 2016]. Nasze 131 072/64 = 2048 kubełków na wymiar to o 1–3 rzędy wielkości mniej „kubełkowo” niż opublikowane modele fastText.
6. **Mean pooling jest mocnym defaultem, ale dowody nie pochodzą z LID.** SBERT na STS-B: MEAN 87.44, MAX 69.92, CLS 86.62; na NLI: MEAN 80.78, MAX 79.07, CLS 79.80 [Reimers 2019]. CLD3, fastText i GlotLID uśredniają [CLD3; GlotLID]. Nie znalazłem opublikowanej ablacji poolingu dla LID.
7. **int8 z QAT jest prawie darmowe; int4 nie.** Q8BERT: 4× kompresji, <1% błędu relatywnego (RTE 1.32%), przy dynamicznej kwantyzacji 1.4–9.5% [Q8BERT]. SLMQuant: W8A8 poniżej 0.5% spadku, W4A8 ostro gorzej [SLMQuant]. Degradacja po PTQ rośnie z liczbą tokenów treningowych [Kumar 2025].
8. **Product quantization to najlepsza droga do „więcej kubełków za te same MB”.** PQ z k = d/2 daje ~10× kompresji bez zauważalnego spadku; model 64 KiB traci 0.8%, 32 KiB 1.7%, 16 KiB 3.5% [fastText.zip].
9. **Krótkie teksty to problem długości i danych, nie pojemności.** Dokładność rośnie stromo wraz z długością; trening na długości zgodnej z testem dał EER 9.08 zamiast 10.45 na 2-s segmentach mowy [Dey 2025]. Prunięte 5-gramy: 93.6% vs 92.8% pełnych [Siivola 2011].
10. **Long tail w LID mierzy się F1 i FPR, nie accuracy.** GlotLID próbkuje języki proporcjonalnie do p^(1/T), 1/T = 0.3 [GlotLID]. OpenLID podpróbkowuje duże i nadpróbkowuje małe klasy; najmniejsza klasa ma 532 linie, największa 7.5 mln [OpenLID]. 167 z 1832 języków GlotLID nie osiąga F1 > .01 albo FPR < .0005 [GlotLID].

## 2. Szczegóły

### 2.1 Hashing trick, kolizje, count-min i embeddingi hashowe

Weinberger i in. [Weinberger 2009] wprowadzają podpisany hash (sign hash ξ: N → {±1}) zamiast zwykłego sumowania. Hash kernel jest nieobciążony, a jego wariancja dla wektorów jednostkowych wynosi O(1/m), gdzie m to liczba kubełków. Twierdzenie 3: jeśli m ≥ 72·log(1/δ)/ε² i ‖x‖∞ jest odpowiednio małe, to z prawdopodobieństwem 1−2δ norma po hashowaniu różni się od oryginału o mniej niż ε. Autorzy pokazują też „multiple hashing”: zamiast jednego wystąpienia cechy można ją zhaszować c razy i przeskalować przez 1/√c; zmniejsza to maksymalną amplitudę (‖x'‖∞ = ‖x‖∞/√c), ale zwiększa wariancję. To jest teoretyczna podstawa wielokrotnego hashowania.

Count-min sketch [Cormode 2005] to komplementarne narzędzie: dwuwymiarowa tablica w × d z osobnym hashem na wiersz. Dla w = ⌈e/ε⌉ i d = ⌈ln(1/δ)⌉ oszacowanie częstotliwości spełnia â ≤ a + εN z prawdopodobieństwem 1−δ (N to rozmiar strumienia). Wniosek dla nas: przy ograniczonym budżecie komórki kolizje są nieuniknione i mają addytywny błąd, który maleje liniowo z szerokością, a liczba wierszy (niezależnych hashy) daje wykładniczy spadek prawdopodobieństwa błędu.

Hash embeddings [Svenstrup 2017] łączą oba pomysły: token dostaje k wektorów d-wymiarowych wybieranych k niezależnymi hashami oraz k wag (importance). Reprezentacja to ważona suma. Przy |T| = 100 mln, B = 1 mln i k = 1 szansa kolizji tokenu z co najmniej jednym innym to ≈1; dla k = 2 spada do ≈0.0001. Autorzy używają typowo k ∈ {1,2,3} i d ∈ [10, 300]; w ich zadaniach B = 500–10 000 wystarczało do wyników niemal na poziomie najlepszych. Ważna uwaga: w klasycznym hashing trick d nie pomaga na kolizje, ale w hash embeddings kolizyjne tokeny różnią się wagami i k·d-wymiarową podprzestrzenią, więc d i k zaczynają odgrywać rolę.

Deep Hash Embedding (DHE) [Kang 2021] idzie dalej: zamiast tabeli mapuje identyfikator przez k funkcji haszujących do gęstego wektora i przepuszcza przez sieć. Dla 2 mln ID i 32-wymiarowych embeddingów DHE zajmuje 1/4 rozmiaru pełnej tabeli przy porównywalnym AUC. To argument, że sama tabela nie jest świętością, ale też przypomnienie: DHE jest wolniejsze niż O(1) lookup.

CLD3 [CLD3] to produkcyjny przykład kompromisu: n-gramy znakowe (1–3) są hashowane do „small range”, każdy id ma gęsty embedding, embeddingi są uśredniane per typ n-gramu i konkatenowane, a potem przechodzą przez warstwę ReLU i softmax. Dokładnie nasz schemat, tylko z mniejszą liczbą typów cech.

### 2.2 fastText / EmbeddingBag

`nn.EmbeddingBag(mode='mean')` to operacja „weź wektory dla indeksów i uśrednij” — dokładnie warstwa ukryta fastText. Model [Joulin 2016] to A (lookup) → średnia → B (liniowy softmax), z opcjonalnym hierarchical softmax. Na 8 zbiorach sentymentu fastText z h = 10 i bigramami wygrywa z char-CNN na wszystkich 8 (np. AG 92.5 vs 87.2, Yahoo 72.3 vs 71.2, Amazon Full 60.2 vs 59.5) i remisuje lub wygrywa z VDCNN na 3 z 8 (Sogou 96.8 = 96.8, Yelp P 95.7 = 95.7, AG 92.5 > 91.3). Trening na >1 mld słów w <10 minut na wielordzeniowym CPU, klasyfikacja 0.5 mln zdań w 312 tys. klas w <1 minutę.

FastText.zip [Joulin 2016b] odpowiada na pytanie o rozmiar: PQ (product quantization) na embeddingach z osobnym kodowaniem normy i kierunku, plus pruning słownika i hashing. Efekt: ~10× kompresji bez zauważalnego spadku; przy ekstremalnym cięciu 64 KiB średni spadek 0.8%, 32 KiB 1.7%, 16 KiB 3.5%. Ważne: przed kwantyzacją normalizacja wektorów i ponowny trening warstw po kwantyzacji są konieczne, bo same k-means na nieznormowanych wektorach (rozrzut norm 1000×) mapują małe wektory do zera.

Modele LID fastText: lid.176 (176 języków, 126 MB bin / 917 kB ftz) [fastText LID], d = 16 według portu fasttext-pure-rs [fasttext-pure-rs]. GlotLID-M i OpenLID trenują z `-bucket 1000000 -dim 256 -minn 2 -maxn 5 -lr 0.8 -epoch 2 -wordNgrams 1` [GlotLID; OpenLID]. GlotLID używa 1832 etykiet i upsamplingu p^0.3; OpenLID 201 języków, F1 0.93, FPR 0.033, a wersja skwantyzowana 7 MB ma F1 0.921.

### 2.3 char-CNN, DenseNet, TDNN

Zhang i in. [Zhang 2015] pokazują, że czysto znakowa CNN (kilka warstw konwolucji + FC) jest konkurencyjna lub SOTA na dużych zbiorach tekstowych bez tokenizacji. W tabeli fastText przegrywa jednak z prostym modelem worka n-gramów na wszystkich 8 zbiorach sentymentu. Wniosek: głęboka architektura nie daje przewagi, gdy feature space n-gramów jest już bogaty.

DenseNet [Huang 2017] łączy każdą warstwę ze wszystkimi poprzednimi (L(L+1)/2 połączeń), co daje ponowne użycie cech i mniej parametrów. Na ImageNet: błąd top-1 25.02% dla DenseNet-121 i 22.58% dla DenseNet-201 (single-crop) [DenseNet]. Dla nas to inspiracja do współdzielenia, nie do kopiowania: w naszym modelu 99.75% parametrów jest w tabeli, więc gęste połączenia w klasyfikatorze nic nie zmienią.

TDNN (time-delay neural network) w wariancie x-vector [Snyder 2018] to warstwy splotowe po czasie z rosnącym kontekstem, potem statistics pooling (średnia i odchylenie standardowe po klatkach), 512-wymiarowy embedding i klasyfikator. To pokazuje, że dla danych sekwencyjnych drugi moment (wariancja) niesie informację, której sama średnia nie ma. Dla LID tekstowego, gdzie n-gramy już kodują lokalny kontekst, TDNN miałby sens tylko jako warstwa przed poolingiem na znakach.

### 2.4 Małe transformery

- DistilBERT [Sanh 2019]: destylacja z BERT-base, 40% mniej parametrów, 60% szybciej, 97% wyników GLUE.
- TinyBERT [Jiao 2020]: destylacja Transformerów w dwóch etapach, 7.5× mniejszy i 9.4× szybszy przy 96.8% wyniku nauczyciela na GLUE (4 warstwy).
- MobileBERT [Sun 2020]: wąska wersja BERT-Large z bottleneckami, 4.3× mniejszy i 5.5× szybszy od BERT-Base, GLUE 77.7 vs 78.3 (0.6 pkt mniej), 62 ms na Pixel 4.
- ALBERT [Lan 2020]: współdzielenie parametrów między warstwami i faktoryzacja embeddingów; ALBERT-large ma 18× mniej parametrów niż BERT-large (18M vs 334M) i trenuje się ~1.7× szybciej.

Wspólny wniosek: nawet najbardziej dopracowane małe transformery to dziesiątki MB, a cały zysk architektoniczny względem większego nauczyciela to kilka procent. Dla modelu 8 MB nie ma tu czego przenosić poza samą zasadą: pojemność odzyskuje się destylacją i współdzieleniem, nie „lepszym MLP”.

### 2.5 Kompresja: kwantyzacja, pruning, współdzielenie, low-rank, binarne

**Kwantyzacja.** Q8BERT [Q8BERT] kwantyzuje wagi i aktywacje FC oraz embeddingów do int8 z QAT (fake quantization + straight-through estimator). Względny błąd <1% poza RTE (1.32%); dynamiczna kwantyzacja po treningu daje 1.4–9.5% straty (SQuAD F1 88.46 → 80.02 zamiast 87.74). SLMQuant [SLMQuant] na małych modelach: W8A8 zwykle <0.5% spadku relatywnego, W4A8 „sharp degradation”. Kumar i in. [Kumar 2025] pokazują skalowanie: degradacja po PTQ rośnie z liczbą tokenów na parametr, więc „im lepiej wytrenowany mały model, tym bardziej boli kwantyzacja”. GPTQ [Frantar 2023] i AWQ [Lin 2024] osiągają 3–4 bity na wielkich LLM, ale to nie przenosi się automatycznie na 8-milionowy model.

**Product quantization / binarne.** FastText.zip [Joulin 2016b] porównuje LSH (binarne kody) z PQ przy tym samym budżecie bajtów: AG 88.7 vs 91.7 przy 8 bajtach i 87.7 vs 91.1 przy 2 bajtach. BNN [Courbariaux 2016] pokazuje, że sieci z wagami ±1 uczą się niemal SOTA na MNIST/CIFAR-10/SVHN, ale to zadania obrazowe i małe. W retrieval embeddingów [Shakir 2024]: int8 to 4× mniej pamięci przy ~99.3% jakości, binarne 32× przy ~96% z rescoringiem i ~92.5% bez; dla e5-base-v2 binarne spada do 74.77%. Czyli binarne kody są świetne, gdy można odtworzyć ranking dokładnym wektorem, a słabe jako jedyna reprezentacja.

**Pruning i współdzielenie.** Deep Compression [Han 2016]: pruning 9–13×, potem 5-bitowe centroidy (weight sharing) i Huffman; AlexNet 240 MB → 6.9 MB (35×), VGG-16 552 MB → 11.3 MB (49×) bez utraty dokładności. Lottery Ticket [Frankle 2019] znajduje podsieci 10–20% rozmiaru, które trenują od losowej inicjalizacji równie dobrze jak pełna sieć. ALBERT [Lan 2020] współdzieli wagi między warstwami.

**Low-rank.** Faktoryzacja embeddingów w ALBERT to V×E → V×H + H×E. W eksperymencie z online embedding compression [Kale 2019] na SST-2: LSTM 86.03% przy 53.25 MB → 85.11% przy 6.94 MB (90% redukcji), lepiej niż 8-bitowa kwantyzacja (85.01% przy 18.21 MB). LoRA [Hu 2022] pokazuje, że aktualizacja niskiego rzędu wystarcza do adaptacji (10 000× mniej trenowalnych parametrów), choć to nie to samo co kompresja bazy.

### 2.6 Uśrednianie wag: SWA i model soup

SWA [Izmailov 2018]: uśrednianie punktów z trajektorii SGD przy cyklicznym lub stałym LR daje szersze minima i lepszą generalizację. ImageNet: ResNet-50 76.15 → 76.97, ResNet-152 78.31 → 78.94, DenseNet-161 77.65 → 78.44 (top-1, 10 epok). Model soups [Wortsman 2022]: uśrednianie wag modeli dostrojonych z tego samego pretrained checkpointu. ViT-G: najlepszy model z przeszukiwania 90.78 → greedy soup 90.94. Brak dodatkowego kosztu inferencji. Zastrzeżenie: to działa, gdy modele leżą w jednym basenie błędu (wspólna inicjalizacja); uśrednianie niezależnych seedów od zera nie ma tej gwarancji.

### 2.7 Funkcje straty

- **Label smoothing** [Müller 2019]: CIFAR-100 72.1 → 72.7, CIFAR-10 86.8 → 86.7, ImageNet Inception-v4 80.9 → 80.9. Poprawia kalibrację, ale pogarsza destylację (nauczyciel z LS daje gorsze soft targets).
- **ArcFace** [Deng 2019]: addytywny margines kątowy; LFW 99.83%.
- **Sub-center ArcFace** [Deng 2020]: K podcentrów na klasę (K = 3), próbka musi być blisko któregokolwiek dodatniego centrum. Po odrzuceniu niedominujących centrów i próbek >75° jakość na IJB-C (TAR@FAR=1e-4) to 95.89% vs 96.00% dla modelu trenowanego na czystych danych.
- **Circle Loss** [Sun 2020]: ujednolicona optymalizacja podobieństwa par z adaptacyjnym ważeniem; na poziomie SOTA w rozpoznawaniu twarzy i re-identyfikacji.
- **SupCon** [Khosla 2020]: nadzorowana kontrastywność; ResNet-200 na ImageNet 81.4%, o 0.8 pkt powyżej najlepszego raportowanego wyniku dla tej architektury.

Dla 100 klas o stosunkowo czystych etykietach marginesy pomagają głównie parom mylonym (bs/hr, ms/id, nb/nn), a nie całemu problemowi. SupCon został już u nas odrzucony; nie wracam do niego bez nowych danych.

### 2.8 Optymalizacja

AdamW [Loshchilov 2019] rozdziela weight decay od kroku optymalizatora: dla Adam z L2 kary nie są równoważne, a decoupled decay poprawia generalizację i uniezależnia optymalne λ od learning rate. SGDR [Loshchilov 2017] wprowadza cosine annealing z ciepłymi restartami (CIFAR-10 3.14% błędu, CIFAR-100 16.21%). One-cycle [Smith 2018] wiąże LR, momentum i weight decay: optymalne wartości są sprzężone, więc strojenie „po jednym” jest mylące. fastText używa liniowo malejącego LR [Joulin 2016], a modele LID trenują zwykle 2 epoki z LR 0.8 [GlotLID].

### 2.9 Długi ogon klas

Class-balanced loss [Cui 2019] waży klasy przez „efektywną liczbę próbek” (1−β^n)/(1−β), a nie przez surowe n. Logit adjustment [Menon 2021] dodaje do logitów τ·log(prior) (w treningu) albo odejmuje je po treningu; daje większy margines dla rzadkich klas i ma uzasadnienie statystyczne. W LID: GlotLID używa upsamplingu p^0.3 i raportuje F1 + FPR, bo accuracy jest zdominowane przez wysokozasobowe języki; OpenLID jawnie próbkuje klasy, żeby zmniejszyć skos. Wniosek: przy 100 klasach i nierównych korpusach sama zmiana funkcji straty jest tańsza niż ręczne balansowanie danych, ale w LID sprawdzony jest wariant próbkowania.

### 2.10 Destylacja z większego nauczyciela

DistilBERT, TinyBERT i MobileBERT [Sanh 2019; Jiao 2020; Sun 2020] pokazują 3–7× kompresji przy 96–97% jakości nauczyciela. To najskuteczniejsza znana droga do małego modelu o wysokiej jakości, ale wszystkie te wyniki dotyczą pretrenowanych transformerów z ogromnym nauczycielem. Nasze wcześniejsze pomiary dały pogorszenie przy destylacji miękkimi celami; możliwe wyjaśnienie to mały dystans pojemności nauczyciel–uczeń i płytka architektura bag-of-ngrams (literatura: Müller 2019 pokazuje, że LS u nauczyciela psuje destylację; TinyBERT używa dopasowania warstw pośrednich, nie tylko logitów).

### 2.11 Krótkie teksty

Vatanen i in. [Vatanen 2010]: próbki 5–21 znaków, 281 języków, modele n-gramowe; dokładność rośnie z długością, najlepsze są 4–5-gramy. Siivola i in. [Siivola 2011]: wiadomości czatu o średniej długości 20 znaków; pruning 5-gramów daje 93.6% vs 92.8% pełnych i 87.0% dla 3-gramów. Kocmi i Bojar [Kocmi 2017]: na 131 językach krótkich tekstów ich sieć ma 0.950 vs 0.567 langid.py i 0.545 CLD2; na wspólnym podzbiorze języków 0.955 vs 0.912 i 0.891. Lingua [Lingua]: niemiecki — pojedyncze słowa 73.9%, pary słów 94.1%, zdania 99.7%. Dey i in. [Dey 2025]: trening na 2-s fragmentach zamiast 3-s obniża EER na 2-s teście z 10.45 do 9.08.

Razem: krótkie teksty są trudne, ale największy dźwignik to dystrybucja długości w treningu i dobór rzędu n-gramów, nie większa sieć.

### 2.12 Granice wydajności małych modeli

Kaplan i in. [Kaplan 2020] pokazują potęgowe skalowanie straty z rozmiarem, danymi i compute; „architectural details such as width or depth have minimal effects within a wide range”. TinyStories [Eldan 2023]: modele poniżej 10 mln parametrów potrafią płynnie opowiadać historie w wąskiej domenie. FastText pokazuje, że liniowy model na n-gramach jest na poziomie głębokich sieci w klasyfikacji tekstu. Wniosek: przy 8–10 MB ograniczeniem nie jest pojemność, tylko jakość danych, szum etykiet, długość wejścia i długi ogon.

## 3. Co z tego wynika dla naszego projektu

Eksperymenty posortowane wg stosunku oczekiwanego zysku do kosztu. Wszystkie metryki liczone na FLORES devtest, wycinku ≤20 znaków i WiLI, z co najmniej 2 seedami.

**E1. Dopasowanie długości treningu (truncation augmentation).** Z każdego zdania treningowego losuj prefiks 8–40 znaków (lub zostaw już krótkie), zwiększ udział krótkich przykładów. Oczekiwany efekt: +1–3 pp na ≤20 znaków, pełne zdania bez zmian (analogia: EER 10.45 → 9.08 po dopasowaniu długości [Dey 2025]). Koszt: niski (tylko loader). Ryzyko: zapomnienie długich zdań przy nadmiernym udziale krótkich. Kryterium porażki: <0.5 pp zysku na krótkich albo >0.2 pp straty na pełnych.

**E2. Balansowanie klas + logit adjustment.** Próbkowanie p^0.3 jak GlotLID [GlotLID] albo kara τ·log(prior) [Menon 2021]. Oczekiwany efekt: +0.5–2 pp macro-F1 na ogonie, top-1 może spaść 0–0.5 pp. Koszt: niski. Ryzyko: pogorszenie wysokozasobowych języków. Metryka: macro-F1, FPR, minimalne F1 per język. Porażka: brak wzrostu minimum bez spadku top-1 >0.5 pp.

**E3. Uśrednianie checkpointów (SWA).** Uśrednij wagi z ostatnich N epok albo użyj cyklicznego LR [Izmailov 2018]. Oczekiwany efekt: +0.2–0.8 pp (literatura wizyjna 0.6–0.9 pp; mniejszy model, więc ostrożnie). Koszt: niski. Ryzyko: minimalne. Porażka: <0.1 pp przy 2 seedach.

**E4. Sweep B/d przy stałych 8.4 MB.** Warianty: 65 536 × 128, 131 072 × 64 (baseline), 262 144 × 32, 524 288 × 16. Oczekiwany efekt: płasko albo +0.5 pp; teoria kolizji sugeruje wzrost B [Weinberger 2009]. Koszt: 4 treningi. Ryzyko: przy większym B rzadsze n-gramy dostają mniej aktualizacji. Metryka: FLORES, ≤20 znaków, per-language. Porażka: brak poprawy >0.3 pp na 2 seedach.

**E5. Hash embedding z k = 2.** Dwa niezależne hashe i wektor ważności zamiast jednego lookup [Svenstrup 2017]. Oczekiwany efekt: +0.3–1 pp na krótkich i rzadkich, bo prawdopodobieństwo całkowitej kolizji spada o rzędy wielkości. Koszt: średni (forward/backward w numpy, 2× lookup). Ryzyko: złożoność i wolniejsza inferencja. Porażka: <0.2 pp.

**E6. QAT dla int8.** Fake quantization + STE na tabeli embeddingów [Q8BERT]. Oczekiwany efekt: odzyskanie 0.1–0.5 pp albo ta sama jakość przy większej tabeli. Koszt: średni. Ryzyko: niestabilność STE. Porażka: >0.2 pp straty względem FP32.

**E7. Margines dla par mylonych.** ArcFace/sub-center tylko dla bs/hr, ms/id, nb/nn (albo globalnie m = 0.1–0.3) [Deng 2019; Deng 2020]. Oczekiwany efekt: +1–3 pp na tych parach. Koszt: niski–średni. Ryzyko: overfit i strojenie scale/margin. Metryka: per-pair accuracy. Porażka: brak poprawy par.

**E8. Rząd n-gramów 6 i bigramy słów.** Oczekiwany efekt: 0–0.5 pp [Vatanen 2010]. Koszt: niski. Porażka: <0.1 pp.

**E9. PQ/OPQ tabeli embeddingów + retrain.** 4× kompresji przy <0.3 pp straty, co pozwala na 4× więcej kubełków [Joulin 2016b]. Koszt: wysoki (implementacja + retrain). Ryzyko: artefakty kwantyzacji (norma osobno!). Porażka: >0.5 pp.

**E10. Pruning kubełków po normie + retrain.** Oczekiwany efekt: 30–50% mniej kubełków bez straty (wzorowane na fastText.zip) [Joulin 2016b]. Koszt: średni. Porażka: >0.3 pp.

**Czego nie ruszać bez nowych dowodów:** zamiany MLP (0.25% parametrów; liniowy fastText jest konkurencyjny [Joulin 2016]), DenseNet (parametry w klasyfikatorze nic nie zmienią [Huang 2017]), int4 bez QAT [SLMQuant; Kumar 2025], binarnych embeddingów bez rescoringu [Shakir 2024], destylacji i SupCon (już odrzucone).

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (label smoothing).** Powszechna rada „LS to darmowy zysk” nie potwierdza się w liczbach: ImageNet 80.9 → 80.9, CIFAR-10 86.8 → 86.7, dopiero CIFAR-100 +0.6 [Müller 2019]. Zysk jest w kalibracji, nie w accuracy.
- **SPRZECZNOŚĆ (pooling).** SBERT: MEAN najlepszy i na NLI, i na STS [Reimers 2019], ale DefSent po dostrojeniu znalazł CLS lepszy dla BERT-base/large [DefSent 2021]. Brak ablacji dla LID; „mean jest optymalny dla LID” jest założeniem, nie zmierzonym faktem.
- **SPRZECZNOŚĆ (int4).** GPTQ/AWQ pokazują „prawie bez straty” na 175B [Frantar 2023; Lin 2024], ale SLMQuant i skalowanie precyzji pokazują, że małe modele tracą więcej [SLMQuant; Kumar 2025]. Nie przenosić wniosków z LLM na 8M parametrów.
- **SPRZECZNOŚĆ (destylacja).** Literatura ma mocne wyniki dodatnie [Sanh 2019; Jiao 2020; Sun 2020], nasze pomiary ujemne. Możliwe przyczyny: zbyt mały dystans pojemności, brak dopasowania warstw pośrednich, LS u nauczyciela [Müller 2019]. To nie zachęta do powtórki bez zmiany metody.
- **SPRZECZNOŚĆ (rozmiar modelu).** GlotLID to ~1 GB i F1 0.977 [GlotLID], a OpenLID skwantyzowany do 7 MB trzyma 0.921 wobec 0.927 [OpenLID]. „Większy model = lepszy LID” nie jest oczywiste; część przewagi dużych modeli to etykiety i dane, nie pojemność.
- **LUKA.** Nie ma opublikowanej ablacji B/d ani poolingu dla LID; nie ma QAT dla embeddingów LID; long-tail w LID jest badany głównie przez F1/FPR na FLORES i UDHR, nie przez analizę per para języków. Nasze pomiary mogą te luki częściowo zapełnić.

## 5. Źródła

1. Joulin, Grave, Bojanowski, Mikolov. *Bag of Tricks for Efficient Text Classification.* 2016. https://arxiv.org/abs/1607.01759
2. Joulin, Grave, Bojanowski, Douze, Jégou, Mikolov. *FastText.zip: Compressing text classification models.* 2016. https://arxiv.org/abs/1612.03651
3. Weinberger, Dasgupta, Langford, Smola, Attenberg. *Feature Hashing for Large Scale Multitask Learning.* ICML 2009. https://arxiv.org/abs/0902.2206
4. Cormode, Muthukrishnan. *An Improved Data Stream Summary: The Count-Min Sketch and its Applications.* J. Algorithms 2005. https://en.wikipedia.org/wiki/Count%E2%80%93min_sketch
5. Svenstrup, Hansen, Winther. *Hash Embeddings for Efficient Word Representations.* NeurIPS 2017. https://arxiv.org/abs/1709.03933
6. Kang, Cheng, Yao, Yi, Chen, Hong, Chi. *Learning to Embed Categorical Features without Embedding Tables for Recommendation (DHE).* KDD 2021. https://arxiv.org/abs/2010.10784
7. Google. *Compact Language Detector v3 (CLD3) README.* https://chromium.googlesource.com/external/github.com/google/cld_3/
8. Zhang, Zhao, LeCun. *Character-level Convolutional Networks for Text Classification.* NeurIPS 2015. https://arxiv.org/abs/1509.01626
9. Huang, Liu, van der Maaten, Weinberger. *Densely Connected Convolutional Networks.* CVPR 2017. https://arxiv.org/abs/1608.06993
10. Snyder, Garcia-Romero, Sell, Povey, Khudanpur. *X-Vectors: Robust DNN Embeddings for Speaker Recognition.* ICASSP 2018. https://danielpovey.com/files/2018_icassp_xvectors.pdf
11. Sanh, Debut, Chaumond, Wolf. *DistilBERT.* 2019. https://arxiv.org/abs/1910.01108
12. Jiao, Yin, Shang, Jiang, Chen, Li, Wang, Liu. *TinyBERT.* Findings of EMNLP 2020. https://arxiv.org/abs/1909.10351
13. Sun, Yu, Song, Liu, Yang, Zhou. *MobileBERT.* ACL 2020. https://arxiv.org/abs/2004.02984
14. Lan, Chen, Goodman, Gimpel, Sharma, Soricut. *ALBERT.* ICLR 2020. https://arxiv.org/abs/1909.11942
15. Zafrir, Boudoukh, Izsak, Wasserblat. *Q8BERT: Quantized 8Bit BERT.* 2019. https://arxiv.org/abs/1910.06188
16. Zhou, Kurz, Zhao. *Revisiting Pruning vs Quantization for Small Language Models.* Findings of EMNLP 2025. https://aclanthology.org/2025.findings-emnlp.645/
17. Kumar, Ankner, Spector, Bordelon, Muennighoff, Paul, Pehlevan, Ré, Raghunathan. *Scaling Laws for Precision.* ICLR 2025. https://proceedings.iclr.cc/paper_files/paper/2025/file/b2cac94f82928a85055987d9fd44753f-Paper-Conference.pdf
18. Frantar, Ashkboos, Hoefler, Alistarh. *GPTQ.* ICLR 2023. https://arxiv.org/abs/2210.17323
19. Lin, Tang, Tang, Yang, Chen, Wang, Xiao, Dang, Gan, Han. *AWQ.* MLSys 2024. https://arxiv.org/abs/2306.00978
20. Han, Mao, Dally. *Deep Compression.* ICLR 2016. https://arxiv.org/abs/1510.00149
21. Frankle, Carbin. *The Lottery Ticket Hypothesis.* ICLR 2019. https://arxiv.org/abs/1803.03635
22. Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen. *LoRA.* ICLR 2022. https://arxiv.org/abs/2106.09685
23. Courbariaux, Hubara, Soudry, El-Yaniv, Bengio. *Binarized Neural Networks.* 2016. https://arxiv.org/abs/1602.02830
24. Shakir, Aarsen, Lee. *Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval.* Hugging Face Blog 2024. https://huggingface.co/blog/embedding-quantization
25. Izmailov, Podoprikhin, Garipov, Vetrov, Wilson. *Averaging Weights Leads to Wider Optima and Better Generalization (SWA).* UAI 2018. https://arxiv.org/abs/1803.05407
26. Wortsman i in. *Model soups.* ICML 2022. https://arxiv.org/abs/2203.05482
27. Müller, Kornblith, Hinton. *When Does Label Smoothing Help?* NeurIPS 2019. https://arxiv.org/abs/1906.02629
28. Deng, Guo, Xue, Zafeiriou. *ArcFace.* CVPR 2019. https://arxiv.org/abs/1801.07698
29. Deng, Guo, Liu, Gong, Zafeiriou. *Sub-center ArcFace.* ECCV 2020. https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123560715.pdf
30. Sun, Cheng, Zhang, Zhang, Zheng, Wang, Wei. *Circle Loss.* CVPR 2020. https://arxiv.org/abs/2002.10857
31. Khosla i in. *Supervised Contrastive Learning.* NeurIPS 2020. https://arxiv.org/abs/2004.11362
32. Loshchilov, Hutter. *Decoupled Weight Decay Regularization (AdamW).* ICLR 2019. https://arxiv.org/abs/1711.05101
33. Loshchilov, Hutter. *SGDR.* ICLR 2017. https://arxiv.org/abs/1608.03983
34. Smith. *A disciplined approach to neural network hyper-parameters.* 2018. https://arxiv.org/abs/1803.09820
35. Cui, Jia, Lin, Song, Belongie. *Class-Balanced Loss Based on Effective Number of Samples.* CVPR 2019. https://arxiv.org/abs/1901.05555
36. Menon, Jayasumana, Rawat, Jain, Veit, Kumar. *Long-tail learning via logit adjustment.* ICLR 2021. https://arxiv.org/abs/2007.07314
37. Kargaran, Imani, Yvon, Schütze. *GlotLID: Language Identification for Low-Resource Languages.* EMNLP 2023. https://arxiv.org/abs/2310.16248
38. Burchell, Birch, Bogoychev, Heafield. *An Open Dataset and Model for Language Identification (OpenLID).* ACL 2023. https://arxiv.org/abs/2305.13820
39. Jauhiainen, Lui, Zampieri, Baldwin, Lindén. *Automatic Language Identification in Texts: A Survey.* JAIR 2019. https://arxiv.org/abs/1804.08186
40. Lui, Baldwin. *langid.py: An Off-the-shelf Language Identification Tool.* ACL 2012. https://aclanthology.org/P12-3005/
41. Lingua language detector. https://docs.rs/lingua/latest/lingua/index.html
42. Vatanen, Väyrynen, Virpioja. *Language Identification of Short Text Segments with N-gram Models.* LREC 2010. http://research.ics.aalto.fi/publications/bibdb2012/public_pdfs/vatanen10lrec.pdf
43. Siivola, Hirsimäki, Virpioja, Kurimo. *Language Identification for Text Chats.* Interspeech 2011. https://www.isca-archive.org/interspeech_2011/siivola11_interspeech.pdf
44. Kocmi, Bojar. *LanideNN: Multilingual Language Identification on Text Stream.* EACL 2017. https://aclanthology.org/E17-1087.pdf
45. Reimers, Gurevych. *Sentence-BERT.* EMNLP 2019. https://aclanthology.org/D19-1410.pdf
46. Kaplan i in. *Scaling Laws for Neural Language Models.* 2020. https://arxiv.org/abs/2001.08361
47. Eldan, Li. *TinyStories.* 2023. https://arxiv.org/abs/2305.07759
48. fastText documentation. *Language identification.* https://fasttext.cc/docs/en/language-identification.html
49. silvermine. *fasttext-pure-rs* (port lid.176). https://github.com/silvermine/fasttext-pure-rs
50. Dey, Mondal, Kurmi. *Teacher-Free Knowledge Distillation for Improving Short-Utterance Spoken Language Identification.* Interspeech 2025. https://www.isca-archive.org/interspeech_2025/dey25_interspeech.pdf
51. Kale, Al-Omari, Khaftagy, Banny, Raman, Bhattacharyya. *Online Embedding Compression for Text Classification using Low Rank Matrix Factorization.* AAAI 2019. https://cdn.aaai.org/ojs/4578/4578-13-7617-1-10-20190707.pdf
