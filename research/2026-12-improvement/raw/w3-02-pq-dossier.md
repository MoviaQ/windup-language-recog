# W3-2: Dossier wdrożeniowe PQ/OPQ tabeli embeddingów

Data: 2026-12-09. Baseline: `model.npz` (v23): 131 072 × 64, int8 row-wise + skala float32 na wiersz, MLP 128, 100 klas. Metryki odniesienia: FLORES devtest full 99,33%, ≤20 znaków 93,30%, CommonLID 95,65% raw / 85,01% macro-F1 [docs/model-card.md, docs/experiments.md Exp J].

## 1. Wnioski

1. **PQ M=16, b=8, norma osobno: 17 B/wiersz zamiast 68 B, czyli 3,9× mniej i 3,8× więcej wierszy w tym samym budżecie.** 131 072 × 16 B kodów + 131 072 B kodów normy + 64 KiB codebooków + 1 KiB codebooku norm = 2,29 MB wobec 8,91 MB dla int8 ze skalą [wyliczenie]. W 8,39 MB mieści się 493 tys. wierszy (vs 131 tys.) [wyliczenie].
2. **Rozrzut norm u nas jest mały, ale normę i tak trzeba kodować osobno.** max/min = 14,1×, max/median = 3,4×, p1–p99 = 12,2–28,5 [nasz pomiar na `model.npz`]. fastText motywuje rozdzielenie normy rozrzutem 1000× [J16b]. Kwantyzator normy z 256 centroidami daje relMSE 1,7e-6 przy 1 B/wiersz [nasz pomiar].
3. **Bez retrainingu M=32 jest bezpieczne, M=16 to zakład, M=8 jest agresywne.** Średni cosinus wiersza: 0,9968 (M=32), 0,9593 (M=16), 0,8576 (M=8); relMSE 6,5e-3 / 7,97e-2 / 0,261 [nasz pomiar: k-means na 32k próbce, 12 iteracji, K=256].
4. **OPQ nie ma u nas czego optymalizować.** Udział wariancji między 16 podprzestrzeniami po normalizacji: max/min = 1,05 [nasz pomiar]. Cztery iteracje OPQ dały relMSE 7,7328e-2 → 7,7292e-2, czyli 0,05% względnie [nasz pomiar na 32k próbce]. Literatura raportuje zyski OPQ na SIFT/GIST, gdzie struktura danych jest silna [G14].
5. **„10×” fastText to cały pipeline, nie samo PQ.** PQ + norma + pruning słownika + hashing. W ich tabeli 5 (d=8, 2M kubełków) PQ z k=4 i normą jest praktycznie bez straty (DBP 98,4 = pełny model), k=2 blisko (Yahoo 71,3 vs 72), a bez retrainingu spadek wynosi 0,1–0,5%. Przy skrajnym cięciu 64/32/16 KiB tracą średnio 0,8/1,7/3,5% [J16b].
6. **b=8 (K=256) jest właściwym defaultem.** Codebook ma 64 KiB niezależnie od M, kody są wyrównane do bajtów. b=4 przy M=16 daje 3,5× większy relMSE (0,283 vs 0,0797) za 2× mniej bajtów [nasz pomiar].
7. **int8 row-wise należy zastąpić, nie dokładać do PQ.** PQ z osobną normą odtwarza już magnitudę wiersza; stara skala max-abs/127 policzyłaby ją drugi raz. int8 zostaje najwyżej dla `hidden`/`classifier` (12,9 tys. parametrów, 0,6% modelu).
8. **Retraining jest częścią metody.** fastText retrenuje warstwy wyjściowe po skwantyzowaniu wejścia [J16b §3.2]; JPQ pokazuje, że centroidy można douczać pod loss zadania przy zamrożonych przypisaniach [JPQ21].
9. **Najmniejszy rozstrzygający eksperyment:** PQ M=16 na v23, dwa przebiegi (seedy 0/1), FLORES full/≤20 + CommonLID; sukces przy stracie ≤0,3 pp full i ≤0,5 pp na pozostałych; 4–6 h.
10. **Prawdziwy zysk jest w B, nie w MB.** Przy 17 B/wiersz 524 288 wierszy to 8,91 MB plus 65 KiB codebooków. Exp C: 65k×64 → 131k×64 dało +0,59 pp na ≤20, a 131k×32 → 262k×32 +0,23 pp (1 seed) [docs/experiments.md]. Najpierw trzeba spłacić stratę PQ.

## 2. Projekt techniczny krok po kroku

### 2.1 Punkt wyjścia i normalizacja

Tabela `E ∈ R^{B×64}`, B = 131 072. Dla każdego wiersza:

```
n_i = ||E_i||_2,  u_i = E_i / n_i   (dla n_i > 0; zero rows → kod 0, norma 0)
```

W v23 nie ma wierszy zerowych (`zero_rows=0` [nasz pomiar]), ale guard zostaje.

Normalizacja jest potrzebna, bo k-means minimalizuje błąd absolutny: wiersze o małej normie dostają centroid „0” i giną. To dokładnie obserwacja fastText [J16b §3.2]. U nas rozrzut jest mniejszy niż u nich (14× vs 1000×), więc efekt będzie słabszy, ale koszt normalizacji to jeden wektor float32 na wiersz podczas treningu, zero w formacie zapisu.

### 2.2 Podział 64D i codebooki

Dzielimy `d = 64` na `M` równych bloków po `s = d/M` (M | 64; M ∈ {8, 16, 32}) [J11]:

```
u_i ≈ [ C_1[c_i1], C_2[c_i2], ..., C_M[c_iM] ],   C_m ∈ R^{K×s},  K = 2^b
Ê_i = n̂_i · û_i
```

Koszt zniekształcenia: `D = (1/B) Σ_i ||E_i − Ê_i||² = (1/B) Σ_i ||n_i u_i − n̂_i û_i||²`, zdominowany przez `n_i² ||u_i − û_i||²`. K-means w podprzestrzeni m minimalizuje `Σ_i ||u_i^(m) − C_m[c_im]||²`; przy ważeniu częstością `w_i` (liczba wystąpień kubełka) minimalizujemy błąd oczekiwany na danych, nie średni po wierszach.

Rozmiar codebooków: `M · K · s · 4 B = K · d · 4 B = 256·64·4 = 65 536 B = 64 KiB` dla b=8, niezależnie od M. Dla b=4: 4 KiB. W fp16 odpowiednio 32 KiB i 2 KiB.

| M | s | b | B/wiersz (kody+norma) | Codebooki | Razem przy B=131 072 | Wiersze w 8,39 MB | Mnożnik vs int8+skala |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 8 | 9 | 65 KiB | 1,25 MB | 932 tys. | 7,2× |
| 16 | 4 | 8 | 17 | 65 KiB | 2,29 MB | 493 tys. | 3,9× |
| 32 | 2 | 8 | 33 | 65 KiB | 4,39 MB | 254 tys. | 2,0× |
| 16 | 4 | 4 | 9 (pakowane) | 5 KiB | 1,18 MB | 932 tys. | 7,5× |

Baseline int8: 64 B + 4 B skali = 68 B/wiersz, 8,91 MB [wyliczenie]. Mnożnik liczę względem 8,91 MB; kolumna „wiersze w 8,39 MB” ignoruje codebooki, jak w raporcie W2-2. Przy M=32 i dsub=2 to dokładnie domyślna konfiguracja fastText (`-dsub 2`, kody 8-bitowe) [fastText args.cc].

### 2.3 Inicjalizacja i trening k-means

- **Per podprzestrzeń, nie na pełnych wierszach.** Dla każdego m bierzemy kolumny `U[:, m·s:(m+1)·s]`; inicjalizacja i klastrowanie dzieją się w tej przestrzeni. Dzielenie pełnego 64D na klastry i dopiero potem cięcie nie ma sensu, bo centroidy nie są iloczynem podprzestrzeni.
- **Inicjalizacja:** k-means++ (Arthur–Vassilvitskii) z `n_init=10`, wybierany najlepszy inertia. fastText używa losowego podzbioru punktów i 25 iteracji [fastText productquantizer.cc]; k-means++ jest co najmniej tak samo dobre i usuwa zależność od szczęścia losowania.
- **Liczba punktów:** u nas B=131 072, więc można użyć wszystkich wierszy. Cap fastText to 65 536 punktów (256 na klaster) [productquantizer.h]; przy B=524k warto próbkować do ~131k.
- **Iteracje:** 20–25. Puste klastry: reseed losowym punktem albo perturbacją jak fastText (`eps_ = 1e-7`).
- **Ważenie częstością (opcja):** `w_i` = liczba wystąpień kubełka w korpusie treningowym. To minimalizuje błąd na rozkładzie danych, a nie po wierszach tabeli. Ryzyko: rzadkie wiersze dostają gorsze kody, więc mierzyć minimalne F1 per język, nie tylko średnią.
- **Seed:** k-means jest niedeterministyczny; dwa seedy to minimum do oceny wariancji.

### 2.4 Norma

Osobny kwantyzator skalarny, jak w fastText: 1-D k-means na `n_i` z 256 centroidami, kod `uint8`, codebook 256 × float32 = 1 KiB [quantmatrix.cc `ProductQuantizer(1,1)`]. Alternatywa prostsza w implementacji: norma w fp16 (2 B/wiersz, +131 KiB przy B=131k). Przy M=16 to 6% budżetu wiersza, więc najpierw uint8. Wariant log-normy (k-means na `log n`) może lepiej traktować ogon, ale nie jest sprawdzony w literaturze; traktować jako opcję do testu, nie default.

### 2.5 Format zapisu i zgodność

Nowa wartość `weight_storage = "pq8"` (albo `"pq8_norm"`), z polami w configu: `pq_subquantizers`, `pq_bits`, `pq_norm_bits`. Tablice per member:

```
member0/embedding.pq.codes          (B, M)      uint8
member0/embedding.pq.norm_codes     (B,)        uint8
member0/embedding.pq.centroids      (M, K, s)   float32 (lub float16)
member0/embedding.pq.norm_centroids (K_norm,)   float32
```

`numpy_runtime.Embedding` dostaje gałąź PQ obok int8/fp16; `_network` waliduje kształty (`codes.shape == (buckets, M)`, `centroids.shape == (M, K, d/M)`). `FORMAT_VERSION` trzeba podnieść, bo stary loader nie rozpozna nowych kluczy. Testy `tests/test_release.py` i `tests/test_numpy_runtime.py` (z zablokowanym `torch`) muszą przechodzić dla nowego formatu; ścieżka fp32/int8 zostaje.

### 2.6 Lookup w numpy

Najprostszy wariant materializuje wiersze tylko dla użytych id:

```python
def rows(self, ids):                       # ids: (n,) int64
    w = self.norm_centroids[self.norm_codes[ids]]        # (n,)
    parts = [self.centroids[m][self.codes[ids, m]] for m in range(M)]
    return np.concatenate(parts, axis=1) * w[:, None]     # (n, 64) float32
```

Dla mean poolingu można uniknąć `(n, 64)` i sumować per podprzestrzeń:

```python
def mean(self, ids, offsets):
    lengths = np.diff(np.append(offsets, ids.size)).astype(np.float32)
    out = np.empty((offsets.size, 64), dtype=np.float32)
    w = self.norm_centroids[self.norm_codes[ids]]         # (n,)
    for m in range(M):
        sub = self.centroids[m][self.codes[ids, m]] * w[:, None]   # (n, s)
        out[:, m*s:(m+1)*s] = np.add.reduceat(sub, offsets, axis=0)
    return out / lengths[:, None]
```

To jest matematycznie to samo co `np.add.reduceat` po `rows(ids)`, bo suma i konkatenacja są liniowe. Kontrakt `ids`/`offsets` (1-D, offsets od 0, niepuste teksty, id w zakresie) zostaje z `Embedding.mean`. Przy ładowaniu trzymamy tylko kody i codebooki; gęsta tabela `(B, 64)` float32 (33,5 MB) powstaje wyłącznie na czas retrainingu.

### 2.7 Co z int8 row-wise

**Zastąpić.** Obecna skala to `max|w|/127` na wiersz, a PQ z normą koduje kierunek i długość osobno. Po dekodowaniu PQ nie wolno mnożyć przez starą skalę: to podwójna kwantyzacja i podwójna magnituda. Poprawna ścieżka: int8 → dequantize do float32 → normalizacja → PQ. Błąd samego int8 (≤0,03 pp [W2-2]) jest wtedy częścią błędu wejściowego PQ, ale jest znikomy wobec błędu PQ.

Codebooki mogą być fp16 (32 KiB) albo int8 (16 KiB + 4 KiB skal), ale to osobna decyzja i osobna skala; nie mieszać jej ze skalą wiersza sprzed PQ. Warstwy `hidden` i `classifier` zostają float32 w pierwszym wariancie (51,6 kB to 0,6% modelu); int8 na nich to kosmetyka.

### 2.8 OPQ (opcjonalnie, ale nie teraz)

OPQ uczy macierz ortogonalną `R ∈ O(64)`:

```
min_{R, C} Σ_i || R u_i − C(c_i) ||²,   R^T R = I
```

Naprzemiennie: (1) przy stałym R k-means w podprzestrzeniach `R U`; (2) przy stałych kodach rozwiązujemy problem Ortogonalnego Procrustesa `min_R ||R X − Y||_F` przez SVD `Y X^T = U S V^T`, `R = U V^T` [G14]. Wariant parametryczny: PCA + „eigenvalue allocation” (balansowanie iloczynu wartości własnych).

Wdrożeniowo `R` można wchłonąć w `hidden.weight`: po poolingu mamy `R x̄`, więc `h = W_h R x̄ + b = (W_h R) x̄ + b`. Nie trzeba rotować przy każdym lookupie. Mimo to: nasz pomiar nie dał zysku (0,05% relMSE), a udział wariancji jest już wyrównany (1,05), więc OPQ zostaje poza pierwszym wdrożeniem. Wrócić tylko po porażce PQ M=16.

### 2.9 Retraining po kompresji

1. **Zamroź kody i codebooki.** Zdekoduj gęstą tabelę `Ê` (B × 64 float32, 33,5 MB) i trenuj `hidden` + `classifier` przez 2–4 epoki z tym samym recipe (early stop na FLORES dev). Gradient do tabeli nie płynie, więc to zwykły MLP na wejściu lookup.
2. **Doucz centroidy (opcjonalnie, JPQ-style).** Przypisania stałe, więc gradient względem `C_m[k]` jest dokładny: `∂L/∂C_m[k] = Σ_{i: c_im=k} n̂_i · δ_i[m-block]`, gdzie `δ_i = ∂L/∂Ê_i` (zawiera już `1/L_text` z mean poolingu). To nie wymaga STE – różniczkujemy po wartości centroidu, nie po argmin.
3. **Reasignacja (opcjonalnie).** Po douczeniu centroidów jeden krok E: przypisz kody na nowo do `Ê`. Powtórz retraining głowy, jeśli zmiana kodów jest duża.
4. **Kalibracja.** Polityka akceptacji (`temperature`, `min_confidence`, `min_margin_by_length`) była fitowana na logitach int8; po PQ trzeba ją refitować, zanim porówna się coverage/precision. Do kryterium eksperymentu używaj surowej dokładności, nie metryk z akceptacją.

Wspólny trening od zera (PQ jako warstwa z STE) jest możliwy [JPQ21], ale to zmiana architektury i ryzyko zapadania się codebooków; nie zaczynać od tego.

### 2.10 Weryfikacja implementacji

- Test jednostkowy: losowe kody i codebooki → `mean(ids, offsets)` równe wersji gęstej z tolerancją float32 (1e-6).
- Test formatu: zapis/odczyt `pq8` i zgodność starego `.npz`.
- Test release: ładowanie z zablokowanym `torch` (jak `tests/test_release.py`).
- Pomiar: rozmiar, czas `predict` na 2000 tekstów FLORES, peak RSS (mniejszy niż int8; gęsta tabela tylko w treningu).

### 2.11 Co mówią nowsze prace (2020–2026)

- **JPQ21 (retrieval):** wspólne uczenie enkodera zapytań i centroidów PQ pod loss rankingowy; przy zamrożonych przypisaniach douczane są tylko centroidy. 30× kompresji indeksu niemal bez straty jakości retrieveingu.
- **DQRM24 (rekomendery):** INT4 na tabelach embeddingów z QAT bez spadku dokładności (Kaggle 79,07% przy 0,27 GB vs 2,16 GB FP32) – adaptacja ratuje to, czego nie ratuje PTQ.
- **Z24 (przegląd i benchmark):** 14 metod kompresji embeddingów; nie ma jednego zwycięzcy – wybór zależy od budżetu i zastosowania.
- **K26 (tekstowe embeddingi):** dla klasyfikacji kilka modeli zachowuje ≥99% wyniku przy <0,1% pamięci oryginalnych embeddingów; retrieval jest znacznie czulszy. Nasz LID jest klasyfikatorem, więc to najbardziej optymistyczny z tych wyników – ale dotyczy gęstych embeddingów BERT, nie tabeli lookup.

### 2.12 Pułapki z literatury i z naszych pomiarów

- **Normalizacja przed k-means.** Bez niej k-means faworyzuje duże normy; przy naszym zakresie 4,6–65 wiersze z dołu są niedoreprezentowane, a fastText widzi ten efekt przy rozrzucie 1000× [J16b].
- **Norma osobno.** Jeden bajt wystarcza (relMSE 1,7e-6 [nasz pomiar]), ale pominięcie normy to klasyczny artefakt kwantyzacji [J16b].
- **Brak retrainingu.** Kosztuje 0,1–0,5% [J16b]; po kwantyzacji retrenuj warstwy wyjściowe, a centroidy douczaj pod loss zadania [JPQ21].
- **Mieszanie z int8.** Nie mnożyć zdekodowanego PQ przez starą skalę wiersza – magnituda jest już w normie.
- **Metryka.** Tylko FLORES ukrywa ogon; raportuj CommonLID i minimalne F1 per język.
- **k=d/2 to nie kanon.** Dla d=64 to M=32, czyli tylko 2× kompresji; fastText wybrał to dla d=8–256 [J16b], nie dla naszej tabeli.

## 3. Porównanie wariantów i eksperyment

| Wariant | B/wiersz | Kompresja vs int8 | Oczekiwana strata | Koszt implementacji | Ryzyko |
|---|---:|---:|---|---|---|
| int8 row-wise (baseline) | 68 | 1× | ≤0,03 pp [W2-2] | 0 | brak |
| PQ M=32, b=8 | 33 | 2,0× | bardzo mała; cos 0,9968 [nasz pomiar] | niski (1–2 dni) | niskie |
| PQ M=16, b=8 | 17 | 3,9× | mała–średnia; cos 0,9593 [nasz pomiar] | średni (2–3 dni) | średnie |
| PQ M=8, b=8 | 9 | 7,2× | duża; cos 0,8576 [nasz pomiar] | średni | wysokie |
| PQ M=16, b=4 | 9 | 7,5× | większa niż M=16 b=8; relMSE 0,283 [nasz pomiar] | wyższy (pakowanie) | wysokie |
| OPQ + PQ M=16 | 17 | 3,9× | jak PQ; zmierzone +0,05% relMSE [nasz pomiar] | wysoki (+1–2 dni) | niskie, zysk ~0 |
| int8 + pruning 25–50% | 51–34 | 1,3–2× | zależna od pokrycia; fastText norm pruning 41,6 vs max-cover 45,5 [J16b] | niski | wysokie dla ogona |
| Hash embeddings k=2 | bez zmiany | 1× | +0–0,5 pp (ekstrapolacja) [W2-2] | średni | wolniejsza inferencja |

**Najmniejszy eksperyment rozstrzygający.** Baza: v23 (`model.npz`, dequantize int8 → fp32). Jedna zmiana: PQ M=16, b=8, norma 256-centroidowa, k-means++ per podprzestrzeń. Dwa przebiegi (seedy 0 i 1); w każdym k-means z seedem s, potem retraining głowy z seedem s. Metryki: FLORES devtest full i ≤20 (`tools/evaluate_flores.py`), CommonLID raw accuracy + macro-F1 (`tools/evaluate_commonlid.py`); baseline 99,33 / 93,30 / 95,65 / 85,01.

Kryteria:
- **Gate 0 (zero-shot, bez retrainingu):** strata ≤0,5 pp full i ≤1,0 pp ≤20 względem v23. Jeśli >1,5 pp full na obu seedach – stop, M=16 odpada.
- **Sukces (po retrainingu głowy):** strata ≤0,3 pp full, ≤0,5 pp ≤20 i CommonLID, na obu seedach, przy tabeli ≤2,3 MB.
- **Porażka:** >0,5 pp full albo >1,0 pp ≤20/CommonLID na którymkolwiek seedzie.
- **Diagnostyka:** minimalne F1 per język; spadek >5 pp na języku z ogona oznacza, że średnia ukrywa regresję.

Czas: k-means 16 podprzestrzeni na 131k wierszach – minuty (nasz probe: 6 s na 32k, 12 iteracji); dwie ewaluacje FLORES – kilkadziesiąt minut; CommonLID 350k linii – kilkanaście minut na model; retraining głowy 2 epoki × 2 seedy – 2–3 h (punkt odniesienia: 41 min/epoka pełnego treningu na 4 rdzeniach [docs/experiments.md Exp D], bez backwardu przez tabelę). Razem 4–6 h (szacunek).

Dopiero po sukcesie Gate 1: pełny retrain z B=524 288 (4× wierszy) i porównanie z v23 – to osobny, droższy eksperyment (godziny × 2 seedy), który rozstrzyga, czy zysk z B przewyższa stratę PQ.

## 4. Luki i sprzeczności

- **LUKA: brak opublikowanej ablacji PQ dla LID.** `lid.176.ftz` jest modelem PQ [PRS], ale nie ma liczby „PQ vs int8 vs fp32” na tym samym modelu. Nasz eksperyment byłby pierwszą znaną mi ablacją dla tabeli LID.
- **SPRZECZNOŚĆ: „10× bez straty” vs rzeczywistość PQ.** 10× w fastText to PQ + pruning + hashing; sama PQ przy d=8 i k=4 daje 8× na kodach (32 → 4 B), 6,4× z bajtem normy, a przy k=2 jakość już spada [J16b]. Nie przenosić „10×” na nasze M=16.
- **LUKA: MSE/cos to proxy, nie dokładność.** Cos 0,959 przy M=16 nie mówi, ile pp straci klasyfikator: mean pooling uśrednia setki wierszy, więc błędy mogą się częściowo kasować. To rozstrzyga tylko eksperyment z Gate 0.
- **SPRZECZNOŚĆ: rozrzut norm.** fastText widzi 1000× i dlatego normalizacja jest krytyczna [J16b]; u nas 14,1× [nasz pomiar]. Normalizację zostawiamy, ale spodziewany efekt jest mniejszy niż w literaturze – nie cytować ich „1000×” jako naszego uzasadnienia.
- **SPRZECZNOŚĆ: OPQ.** Ge i in. raportują przewagę OPQ nad PQ na SIFT/GIST [G14], u nas 0,05%. To nie jest sprzeczność: ich dane mają strukturę, nasze po normalizacji mają prawie równe udziały wariancji (1,05).
- **ROZBIEŻNOŚĆ: retraining w kodzie fastText.** Paper opisuje bottom-up (kwantyzuj wejście, retrenuj wyjście) [J16b §3.2], a `FastText::quantize()` z `-retrain` trenuje na przyciętej macierzy przed kwantyzacją [fasttext.cc]. Przy implementacji świadomie wybrać wariant i go zmierzyć.
- **LUKA: Exp C to 1 seed i 4 epoki.** Zysk z B (+0,23 / +0,59 pp) to wskazówka, nie dowód; plan wymaga 2 seedów.
- **LUKA: CommonLID jest tylko do ewaluacji.** Licencja Common Crawl ToU zabrania trenowania i re-hostingu [docs/datasets.md]; raportujemy tylko metryki.
- **KONTEKST: K26 mówi o klasyfikacji, ale na modelach BERT.** Zachowanie ≥99% wyniku przy <0,1% pamięci [K26] dotyczy gęstych embeddingów, nie 8-milionowej tabeli lookup; kierunek się zgadza, skala nie.

## 5. Źródła

1. [J11] Jégou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* IEEE TPAMI 33(1):117–128, 2011. https://doi.org/10.1109/TPAMI.2010.57 (preprint: https://inria.hal.science/inria-00514462)
2. [G14] Ge, He, Ke, Sun. *Optimized Product Quantization.* IEEE TPAMI 36(4), 2014. https://doi.org/10.1109/TPAMI.2013.240 (PDF: https://www.microsoft.com/en-us/research/wp-content/uploads/2013/11/pami13opq.pdf)
3. [J16b] Joulin, Grave, Bojanowski, Douze, Jégou, Mikolov. *FastText.zip: Compressing text classification models.* 2016. https://arxiv.org/abs/1612.03651
4. [fastText] Facebook Research. Kod fastText: `src/args.cc`, `src/productquantizer.h/.cc`, `src/quantmatrix.cc`, `src/fasttext.cc`. https://github.com/facebookresearch/fastText
5. [JPQ21] Zhan, Mao, Liu, Guo, Zhang, Ma. *Jointly Optimizing Query Encoder and Product Quantization to Improve Retrieval Performance.* CIKM 2021. https://arxiv.org/abs/2108.00644
6. [DQRM24] Zhou, Dong, Chan, Kalamkar, Marculescu, Keutzer. *DQRM: Deep Quantized Recommendation Models.* 2024. https://arxiv.org/abs/2410.20046
7. [Z24] Zhang, Zhao, Miao, Shao, Liu, Yang, Cui. *Experimental Analysis of Large-scale Learnable Vector Storage Compression.* 2024. https://arxiv.org/abs/2311.15578
8. [K26] Kisako, Tsukagoshi, Sasano. *When Is 0.1% Enough? Analyzing the Combined Effects of Dimensionality Reduction and Quantization on Text Embedding Compression.* 2026. https://arxiv.org/abs/2606.01074
9. [PRS] silvermine. *fasttext-pure-rs* (port `lid.176.ftz`; format `.ftz` = product quantization). https://github.com/silvermine/fasttext-pure-rs
10. [W2-2] Raport wewnętrzny W2-2: *Tablica embeddingów – pojemność i kompresja przy budżecie ~8,4 MB.* `research/2026-12-improvement/raw/w2-02-tablica-embeddingow.md`, 2026-12-09.
11. [docs] Repozytorium: `docs/experiments.md` (Exp B, C, D, J), `docs/model-card.md`, `docs/datasets.md`.
