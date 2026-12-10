# W2-2: Tablica embeddingów — pojemność i kompresja przy budżecie ~8,4 MB

Data: 2026-12-09. Baseline: v23, tabela 131 072 × 64 int8. Sama tabela to 131 072 × 64 = 8 388 608 wartości, czyli 8,39 MB przy 1 bajcie na wartość; plik `model.npz` ma 8,70 MB (skale i klasyfikator doliczone). Tabela to 99,75% z 8,41 M parametrów.

## 1. Wnioski

1. **Nie ma kanonu B/d; jest tylko krzywa nasycenia do zmierzenia.** fastText `lid.176.ftz` ma 16 wymiarów i jest modelem PQ [F16][PRS], GlotLID/OpenLID używają 1-2M kubełków przy d = 96-256 [G23][O23], a fastText do klasyfikacji tekstu d = 10 przy 10-100M bins [J16]. Przy stałych 8,4 MB wybór dotyczy liczby bajtów na kubełek, nie „właściwego” stosunku.
2. **Kolizje zależą od B, nie od d, a nasza tabela jest nasycona.** 14,9M linii treningowych o średniej 76 znaków daje ~390 cech znakowych na linię i ~5,82 mld wystąpień na epokę [nasz pomiar]; przy B = 131 072 to N/B ≈ 44 tys. wystąpień na kubełek na epokę. Na próbce 2 tys. linii zajęte były 90,2% kubełków przy B = 131k, 68,7% przy 262k i 44,1% przy 524k [nasz pomiar].
3. **W naszych pomiarach B daje więcej na krótkim tekście niż d.** 65k×64 → 131k×64: +0,59 pp na ≤20 znaków; 131k×32 → 262k×32: +0,62 pp; ale 131k×64 → 131k×32: −0,39 pp. Podwojenie B przy d = 32 dało +0,62 pp na krótkich i −0,08 pp na >100 znakach (wobec A: −0,11 pp) [Exp C, 1 seed].
4. **PQ to najlepiej udokumentowany sposób na zwiększenie B bez utraty d.** fastText.zip: 10× kompresji bez zauważalnej straty przy k = d/2; przy d = 8 i k = 4 z normalizacją wynik jest niemal pełny (AG 92,1, DBP 98,4, Yahoo 72,0 vs 92,1/98,4/72,1); model 64 KiB traci średnio 0,8% [J16b]. Sam `lid.176.ftz` jest modelem PQ [PRS].
5. **int8 jest już prawie darmowy; QAT na int8 nie ma czego odzyskiwać.** Nasz eksport int8: ≤0,03 pp straty [nasz pomiar]. Q8BERT z QAT: <1% błędu relatywnego (RTE 1,32%) wobec 1,4-9,5% przy dynamicznej kwantyzacji [Z19]; SLMQuant W8A8: zwykle <0,5% [W25].
6. **Poniżej 8 bitów QAT znów ma znaczenie, ale tylko z adaptacją.** Q-BERT pokazuje, że warstwa embeddingów jest czulsza od encodera i 4-bitowa tabela kosztuje 10-20% na części zadań [QG20]. Bondarenko i in.: 2-bitowe token embeddingi z QAT kosztują 0,77 pkt GLUE (83,06 → 82,29) [B21]. DQRM: INT4 tabela rekomendera z QAT bez straty [Z24b]. Bez QAT lub retreningu liczby są znacznie gorsze.
7. **Pruning po normie sam nie wystarcza.** fastText.zip przy cięciu 11,5M → 2M embeddingów: norma 45,4 → 41,6 (pokrycie 88,4% → 73,2%), max-cover 45,5 [J16b]. Norma koreluje z ważnością, ale nie z pokryciem zbioru.
8. **k = 2 hash embeddings: mocna teoria, słaby dowód na zysk.** Prawdopodobieństwo całkowitej kolizji tokenu przy |T| = 100M i B = 1M spada z ≈1 (k = 1) do ≈0,0001 (k = 2) [S17]. W eksperymentach Svenstrupa k = 2 daje jednak równy wynik przy 5× mniejszej liczbie parametrów, nie wyższy [S17]; nie znalazłem ablacji k = 1 vs 2 dla LID.
9. **Prawa skalowania precyzji z LLM nie przenoszą się wprost.** Degradacja po PTQ rośnie z liczbą tokenów na parametr [K25], a nasza tabela jest rzadko aktualizowana i int8 kosztuje u nas ≤0,03 pp. To argument za pomiarem, nie za ekstrapolacją.

## 2. Szczegóły

### 2.1 Hashing: co jest udowodnione, a co zakładane

Weinberger i in. [W09] analizują podpisany hash (ξ: N → {±1}) i pokazują, że jądro hashowe jest nieobciążone, a jego wariancja dla wektorów jednostkowych wynosi O(1/m), gdzie m to liczba kubełków. Twierdzenie 3: jeśli m ≥ 72·log(1/δ)/ε² i ‖x‖∞ jest odpowiednio małe, to norma po hashowaniu różni się od oryginału o mniej niż ε z prawdopodobieństwem 1−2δ. Przy B = 131 072 i δ = 0,05 gwarancja to ε ≈ 4%; przy 524 288 już ε ≈ 2% (wyliczenie z twierdzenia). To gwarancja zachowania normy pojedynczego wektora, nie dokładności klasyfikatora.

Count-min [CM05] daje drugą stronę obrazu: tablica o szerokości w = ⌈e/ε⌉ i głębokości d = ⌈ln(1/δ)⌉ odpowiada na zapytania z przeszacowaniem â ≤ a + ε‖a‖₁ z prawdopodobieństwem 1−δ. Przy w = B = 131 072 ε ≈ 2,1·10⁻⁵, więc gwarantowany błąd to εN ≈ 121 tys. wystąpień na kubełek na epokę (N ≈ 5,82 mld), a oczekiwany N/B ≈ 44 tys. Dla rozkładów Zipf papier pokazuje mocniejszą granicę: O(ε^{−min(1,1/z)}·ln(1/δ)).

Hash embeddings [S17] łączą k niezależnych hashy: token dostaje k wektorów z puli B oraz k wag (importance). Parametry to B·d + K·k zamiast K·d. Prawdopodobieństwo kolizji tokenu z co najmniej jednym innym to 1−(1−1/B)^{|T|−1}. Dla naszych warunków (B = 131 072, k = 2, |T| szacowane na 10-20M na podstawie prawa Heapsa z próbki) daje to |T|/B² ≈ 0,06-0,12% zamiast praktycznie 100% dla k = 1. Uwaga: nasz `encode` nie ma podpisanego hasha, więc kolizje dodają jednostronnie zaniżoną masę; gwarancje [W09] dotyczą wersji z podpisem.

DHE [K21] idzie dalej: zamiast tabeli mapuje ID przez kilka funkcji haszujących do gęstego wektora i przepuszcza go przez sieć. Dla 2M ID i 32-wymiarowych embeddingów zajmuje 1/4 rozmiaru pełnej tabeli przy porównywalnym AUC. To dowód, że tabela nie jest świętością, ale DHE płaci za to obliczeniami przy każdym lookupie.

### 2.2 B/d w praktyce: LID i klasyfikacja tekstu

Najbliższa ablacja dla LID to Malmasi i Dras [MD17]. Na DSLCC 3.0 (12 języków, SVM, cechy znakowe 1-6) hash size 2¹⁶ wystarczył, by CHAR6 osiągnął bazowy 0,89 (redukcja 86%), a CHAR4 bazowy 0,88 (82%). Przy 2¹⁰ wyniki spadają drastycznie: CHAR6 0,58, CHAR4 0,70. Wniosek: krzywa jest bardzo stroma poniżej ~2¹², a nasyca się między 2¹⁶ a 2¹⁸ dla cech rzadkich. To pomiar dla liniowego SVM na pojedynczych typach n-gramów, nie dla wspólnej tabeli 100 języków.

W LID nie ma wspólnego punktu odniesienia: fastText `lid.176.ftz` to d = 16 i PQ [PRS], GlotLID v4 ma 2M kubełków i d poniżej 100 [G23, za raportem fali 1], OpenLID-v2 d = 256 i B = 1M [O23], a fastText do klasyfikacji tekstu używa d = 10 [J16]. Svenstrup pokazuje, że przy k = 2 wystarcza B = 500-10 000, i nazywa to efektem regularyzacji: mniejsza tabela ogranicza wariancję. Van der Goot mierzy natomiast, że 1000 instancji na język i maks. 100 znaków wystarcza do solidnego LID, a mniejsze modele są odporniejsze poza domeną [vdG25] - to argument, że d = 64 nie jest wąskim gardłem, dopóki dane i długość są dobre.

Nasze Exp C jest jedyną znaną mi ablacją B×d przy stałym budżecie bajtów dla LID:

| Run | B × d | Parametry | FLORES full | ≤20 | >100 |
|---|---|---:|---:|---:|---:|
| A | 131 072 × 64 | 8,41M | 99,14 | 89,63 | 99,25 |
| C1 | 65 536 × 64 | 4,22M | 99,05 | 89,05 | 99,16 |
| C2 | 131 072 × 32 | 4,21M | 99,09 | 89,24 | 99,21 |
| C3 | 262 144 × 32 | 8,41M | 99,05 | 89,86 | 99,13 |

Różnice parowane vs A: C3 +0,23 pp na ≤20 (p = 0,006) i −0,11 pp na >100 (p = 2·10⁻⁴); C1 −0,59 pp na ≤20; C2 −0,39 pp na ≤20 [docs/experiments.md, Exp C, 1 seed]. W próbce 2 tys. linii top 1% kubełków skupiał 31,9% wystąpień przy B = 131k i 36,6% przy B = 524k [nasz pomiar] - rozkład jest bardzo nierówny, więc średnia liczba aktualizacji na kubełek zawyża to, co dostają rzadkie cechy. Z tych czterech punktów wynika, że na krótkim tekście podwojenie B jest warte ~0,6 pp, a połowa d kosztuje ~0,4 pp; na długim tekście d = 32 lekko szkodzi. To nie jest „darmowy zysk”: to wymiana długości.

GlotLID autorzy piszą, że wariancja fastText między seedami była pomijalna [GK24], ale nasz model to MLP, nie fastText, więc wymóg 2 seedów w naszym planie eksperymentów zostaje.

### 2.3 Kompresja tabeli: int8, PQ, pruning

**int8 i QAT.** Q8BERT [Z19] kwantyzuje wagi i aktywacje warstw FC oraz embeddingów do int8 z fake quantization i STE, z jedną skalą na tensor: błąd relatywny <1% poza RTE (1,32%), 4× mniejszy model. Dynamiczna kwantyzacja po treningu daje 1,4-9,5% straty (SQuAD F1 88,46 → 80,02). Bondarenko i in. [B21] schodzą niżej: 2-bitowe token embeddingi z QAT kosztują 0,77 pkt GLUE, a 4-bitowe wagi plus 8-bitowe aktywacje 0,42 pkt. Q-BERT [QG20] ostrzega, że embeddingi są czulsze od encodera: 4-bitowa tabela przy 8-bitowych wagach kosztowała 10-20% na SST-2/MNLI i więcej na SQuAD. SLMQuant [W25] na małych transformerach: W8A8 zwykle <0,5% spadku, W4A8 „sharp degradation”, szczególnie na zadaniach wiedzowych. Kumar i in. [K25] (465 modeli, 3-16 bit) pokazują, że degradacja po PTQ rośnie z tokenami na parametr.

Nasz int8 to inny przypadek: per-row skala (wiersz = jeden kubełek) usuwa problem rozrzutu norm, który fastText rozwiązywał osobnym kodowaniem normy i kierunku [J16b]. To wyjaśnia, dlaczego nasz eksport jest praktycznie bezstratny (≤0,03 pp), mimo że literatura na BERT widzi większe straty: tam skala jest wspólna dla całej tabeli, a tabela jest gęsto aktualizowana.

**Product quantization.** fastText.zip [J16b]: podziel wektor na k podwektorów, każdy kwantyzuj do 256 centroidów (b = 8), zapisuj k bajtów na wektor; k ∈ [2, d/2]. Normy wektorów mają rozrzut do 1000×, więc k-means bez normalizacji mapuje małe wektory do zera; rozwiązanie to osobne kodowanie normy i kierunku (dodatkowe b bitów). Po kwantyzacji wejścia retrenuje się warstwy wyjściowe (bottom-up). Wynik: 10× kompresji bez zauważalnej straty; bez retreningu 0,1-0,5% spadku.

W tabeli 5 (d = 8, 2M kubełków, 8 zbiorów) PQ z k = 8 bez normalizacji: AG 91,7 vs 92,1 pełnego; z k = 4: DBP 96,3 vs 98,4; z k = 2: DBP 87,1. Po dodaniu normy: k = 4 → AG 92,1, DBP 98,4, Yahoo 72,0; k = 2 → 91,9/98,1/71,3. Czyli przy 2 bitach na wymiar (k = 2, d = 8) jest blisko, ale nie za darmo, a przy 4 bitach na wymiar praktycznie pełny wynik. Model 64 KiB traci 0,8%, 32 KiB 1,7%, 16 KiB 3,5% [J16b].

PQ działa też poza fastText: w NNLM 10-20× mniej parametrów embeddingów przy pomijalnej stracie PPL/WER [SY18]; w rekomenderach INT4 tabela jest 8× mniejsza bez straty dokładności [Z24b]; przegląd 14 metod pokazuje, że kwantyzacja jest near-lossless przy 2-4×, a PQ wygrywa przy małych budżetach [Z24]. Dla embeddingów tekstowych łączenie redukcji wymiaru i kwantyzacji zachowuje ≥99% wyniku klasyfikacji przy <0,1% pamięci, ale retrieval jest znacznie czulszy [K26].

**Arytmetyka dla nas.** Przy b = 8 i d = 64 kodbook ma 256×64×4 B = 64 KiB niezależnie od k (to mało wobec 8,4 MB):

| Format | Bajtów/wiersz | Wierszy w 8,39 MB | Mnożnik B vs int8 |
|---|---:|---:|---:|
| int8 d = 64 | 64 | 131 072 | 1× |
| PQ k = 32 (4 bity/wym.) | 32 | 262 144 | 2× |
| PQ k = 16 (2 bity/wym.) + norma | 17 | 493 447 | 3,8× |
| PQ k = 16 (2 bity/wym.) | 16 | 524 288 | 4× |
| PQ k = 8 (1 bit/wym.) + norma | 9 | 932 067 | 7,1× |

**Pruning.** fastText.zip porównuje cięcie po normie, entropii i max-cover [J16b]. Przy 2M z 11,5M embeddingów norma daje 41,6 (pokrycie 73,2%), entropia 32,1, max-cover 45,5 (pokrycie 88,4%). Przy 1M: norma 35,8, max-cover 43,9. Wniosek: sama norma jest dobra tylko wtedy, gdy nie wyrzuca cech potrzebnych do pokrycia danych; dla modelu hashowego „pokrycie” trzeba zdefiniować jako masę wystąpień trafiających w zachowane kubełki.

### 2.4 Co jest naprawdę z tej skali, a co jest analogią z LLM

**Naprawdę bliskie skali:** fastText.zip bada modele o pamięci 65-122 MB na CPU (ten sam typ: embedding-dominated, bag-of-ngrams) [J16b]; hash embeddings: 40M parametrów [S17]; LID hash-size: SVM na 12 językach [MD17]; PQ w NNLM [SY18]; DHE i kompresja tabel w rekomenderach [K21][Z24][Z24b].

**Tylko analogia:** Q8BERT/Q-BERT/Bondarenko dotyczą BERTa (~110M, embeddingi to mniejszość parametrów) [Z19][QG20][B21]; SLMQuant to transfomery 135M-0,5B [W25]; Kumar i in. to gęste modele językowe [K25]; binarne embeddingi w retrieval dotyczą dużych modeli embeddingów z możliwością rescoringu [SA24]. Te wyniki mówią o kierunku zależności (QAT > PTQ, 8 bitów > 4 bity bez adaptacji), ale nie o jej wielkości dla 8-milionowej tabeli lookup.

## 3. Ranking opcji

Kolejność wg oczekiwanej wartości: PQ → dokończenie B/d → k = 2 → pruning → QAT jako mnożnik PQ.

**(c) PQ zamiast int8.**
Literatura: fastText.zip 10× bez straty, 4 bity na wymiar niemal pełne; `lid.176.ftz` już tak działa [J16b][PRS].
Efekt: przy k = 32 (4 bity/wym.) oczekuję −0,0 do −0,2 pp od samego PQ [ekstrapolacja z J16b] i +0,2 do +0,4 pp z podwojenia B (2× wiersze) [ekstrapolacja z Exp C]. Przy k = 16: 4× wierszy, ale ryzyko −0,3 do −0,8 pp od PQ [ekstrapolacja].
Koszt: k-means na 131k wektorów (minuty), kod dekodowania w numpy (1-2 dni), 1 retraining na wariant.
Ryzyko: artefakty przy 1-2 bitach na wymiar; trzeba osobno kodować normę.
Najmniejszy eksperyment: **post-hoc PQ na istniejącym checkpointcie, bez retreningu** (k = 32 i k = 16, norma osobno), eksport i jedna ewaluacja FLORES full/≤20 + CommonLID. Kryterium sukcesu: k = 16 traci <0,3 pp na ≤20 i <0,2 pp na full. Porażka: >0,5 pp przy k = 16. Ten test jest deterministyczny (1 przebieg, stałe ziarno k-means).

**(a) Zwiększenie B kosztem d.**
Literatura: kolizje ∝ 1/B [W09][CM05]; nasycenie hash size w LID [MD17]; brak kanonu [G23][O23][F16].
Efekt: 262k×32 zmierzone: +0,23 pp ≤20, −0,11 pp >100. 524k×16: ekstrapolacja +0,3 do +0,6 pp ≤20, ale ryzyko −0,3 pp full przez d = 16 (C2 pokazuje, że d = 32 kosztuje na krótkich).
Koszt: 1 trening na wariant (godziny CPU) + 2 seedy.
Ryzyko: d = 16 za mało na 100 klas i długi tekst; przy B↑ każdy kubełek dostaje mniej aktualizacji (choć przy 11 tys. wystąpień na kubełek na epokę przy 524k to nie jest wąskie gardło średnio).
Najmniejszy eksperyment: 524 288 × 16 int8, 2 seedy, ten sam przepis i liczba epok; kryterium porażki: <+0,3 pp na ≤20 lub >0,2 pp spadku full na obu seedach. Najpierw jednak powtórzyć C3 (262k×32) z 2 seedami, bo obecny wynik to 1 seed.

**(b) Drugi hash (k = 2).**
Literatura: kolizja |T|/B^k [S17]; w praktyce równy wynik przy 5× mniej parametrów, bez wykazanego zysku [S17]; multiple hashing obniża maksymalną amplitudę, ale podnosi wariancję [W09].
Efekt: +0 do +0,5 pp na ≤20 [ekstrapolacja; teoria mówi tylko o kolizjach].
Koszt: 2× lookup i 2× gather; tabela ważności K×k. Przy K = 2¹⁸ i fp16 to 1 MB, przy K = B = 131k tylko 0,5 MB.
Ryzyko: tabela ważności zjada budżet; bez wag (równe 1/√2) to inny estimator niż w [S17].
Najmniejszy eksperyment: k = 2 z równymi wagami i B/2 wierszy na hash (ten sam budżet), 2 seedy. Sukces: +0,3 pp na ≤20 bez straty full. Porażka: <0,2 pp. Dopiero potem wagi importance.

**(e) Pruning kubełków po normie.**
Literatura: norma bez pokrycia zawodzi (45,4 → 41,6), max-cover nie [J16b].
Efekt: zwolnione 25-50% bajtów można przeznaczyć na 1,3-2× więcej kubełków; oczekiwany zysk +0,1 do +0,4 pp [ekstrapolacja], pod warunkiem, że masa wystąpień w obciętych wierszach jest mała.
Koszt: najpierw zero (diagnostyka), potem 1 retraining.
Ryzyko: ogon językowy traci jakość, a globalna metryka tego nie widzi; mierzyć minimalne F1 per język.
Najmniejszy eksperyment: policzyć histogram masy wystąpień na kubełkach (FLORES + CommonLID + próbka języków z ogona) i pokrycie dla cięcia 25%/50% po normie. Warunek wejścia do retreningu: 50% wierszy <2% masy. Kryterium porażki: >10% masy w obciętej połowie.

**(d) QAT.**
Literatura: na int8 nie ma miejsca (≤0,03 pp u nas) [nasz pomiar][Z19][W25]; przy 2-4 bitach QAT odzyskuje większość [B21][QG20][Z24b].
Efekt: 0 pp na int8; +0,3 do +1,0 pp przy PQ/4-bit vs ten sam format bez adaptacji [ekstrapolacja].
Koszt: średni (STE w numpy lub retrening głowy z zamrożonymi kodami).
Ryzyko: niestabilność STE; łatwiejszy wariant to retrening MLP + głowy przy zamrożonej tabeli PQ.
Najmniejszy eksperyment: po wybraniu PQ k = 16, retrening MLP i głowy (tabela zamrożona), 2 seedy; sukces: odzyskane >50% straty PQ. Pełny STE tylko jeśli to nie wystarczy.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (teoria vs pomiar).** Z N/B ≈ 44 tys. i gwarancji count-min εN ≈ 121 tys. na kubełek wynikałoby, że tabela 131k powinna być zaszumiona do granic możliwości, a model ma 99,14% pełnego FLORES [CM05][nasz pomiar]. Wyjaśnienie: granice dotyczą liniowego estymatora pojedynczego wektora w najgorszym przypadku; trenowany MLP uśrednia gradient po milionach przykładów i tolerują szum. Precyzyjna prognoza z tych granic jest niemożliwa.
- **SPRZECZNOŚĆ (4-bitowe embeddingi).** Q-BERT: warstwa embeddingów najczulsza, 4 bity → 10-20% straty [QG20]. DQRM: INT4 tabela rekomendera bez straty [Z24b]. Bondarenko: 2-bitowe token embeddingi z QAT → 0,77 pkt GLUE [B21]. Różnica to QAT vs PTQ, zadanie i rozmiar tabeli, nie sprzeczność co do faktu.
- **SPRZECZNOŚĆ (norma jako ważność).** fastText.zip: ranking po normie i po entropii daje inne słowa, a cięcie po normie traci 3,8 pp przy zachowaniu 2M embeddingów, podczas gdy max-cover nie [J16b]. „Większa norma = ważniejsza cecha” jest prawdziwe lokalnie, ale nie przy cięciu, które psuje pokrycie.
- **SPRZECZNOŚĆ (prawa skalowania precyzji).** Kumar i in. przewidują większą degradację przy większej liczbie tokenów na parametr [K25], a nasz int8 (bardzo dużo danych na parametr) traci ≤0,03 pp [nasz pomiar]. To pokazuje granicę analogii: ich modele mają gęste wagi, nasza tabela jest rzadko aktualizowana.
- **LUKA.** Brak opublikowanej ablacji B×d przy stałym budżecie bajtów dla LID; brak QAT dla tabel LID; brak ablacji PQ dla LID (poza samym faktem użycia w `lid.176.ftz`); brak ablacji k = 1 vs 2 dla LID. Nasze Exp C to 1 seed i 4 epoki, więc jest wskazówką, nie dowodem.
- **LUKA.** CommonLID ma licencję „other” na HF [za raportem fali 1]; przed użyciem jako metryki trzeba potwierdzić warunki. Wszystkie liczby z różnych harnessów LID różnią się o ±1-2 pp z powodu normalizacji etykiet, więc porównuję tylko w obrębie jednego protokołu.

## 5. Źródła

1. [W09] Weinberger, Dasgupta, Langford, Smola, Attenberg. *Feature Hashing for Large Scale Multitask Learning.* ICML 2009. https://arxiv.org/abs/0902.2206
2. [CM05] Cormode, Muthukrishnan. *An Improved Data Stream Summary: The Count-Min Sketch and its Applications.* Journal of Algorithms 55(1):58-75, 2005. https://doi.org/10.1016/j.jalgor.2003.12.001
3. [S17] Svenstrup, Hansen, Winther. *Hash Embeddings for Efficient Word Representations.* NeurIPS 2017. https://arxiv.org/abs/1709.03933
4. [K21] Kang, Cheng, Yao, Yi, Chen, Hong, Chi. *Learning to Embed Categorical Features without Embedding Tables for Recommendation (DHE).* KDD 2021. https://arxiv.org/abs/2010.10784
5. [J16] Joulin, Grave, Bojanowski, Mikolov. *Bag of Tricks for Efficient Text Classification.* 2016. https://arxiv.org/abs/1607.01759
6. [J16b] Joulin, Grave, Bojanowski, Douze, Jégou, Mikolov. *FastText.zip: Compressing Text Classification Models.* 2016. https://arxiv.org/abs/1612.03651
7. [Z19] Zafrir, Boudoukh, Izsak, Wasserblat. *Q8BERT: Quantized 8Bit BERT.* 2019. https://arxiv.org/abs/1910.06188
8. [B21] Bondarenko, Nagel, Blankevoort. *Understanding and Overcoming the Challenges of Efficient Transformer Quantization.* EMNLP 2021. https://aclanthology.org/2021.emnlp-main.627.pdf
9. [QG20] Shen i in. *Q-BERT: Hessian Based Ultra Low Precision Quantization of BERT.* AAAI 2020. https://doi.org/10.1609/aaai.v34i05.6409
10. [W25] Wang, Zeng, Guo, Ma, Liu, Liu. *SLMQuant: Benchmarking Small Language Model Quantization for Practical Deployment.* 2025. https://arxiv.org/abs/2511.13023
11. [K25] Kumar i in. *Scaling Laws for Precision.* ICLR 2025. https://arxiv.org/abs/2411.04330
12. [MD17] Malmasi, Dras. *Feature Hashing for Language and Dialect Identification.* ACL 2017. https://aclanthology.org/P17-2063.pdf
13. [K26] Kisako, Tsukagoshi, Sasano. *When Is 0.1% Enough? Analyzing the Combined Effects of Dimensionality Reduction and Quantization on Text Embedding Compression.* 2026. https://arxiv.org/abs/2606.01074
14. [Z24] Zhang, Zhao, Miao, Shao, Liu, Yang, Cui. *Experimental Analysis of Large-scale Learnable Vector Storage Compression.* 2024. https://arxiv.org/abs/2311.15578
15. [Z24b] Zhou, Dong, Chan, Kalamkar, Marculescu, Keutzer. *DQRM: Deep Quantized Recommendation Models.* 2024. https://arxiv.org/abs/2410.20046
16. [SA24] Shakir, Aarsen, Lee. *Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval.* Hugging Face Blog 2024. https://huggingface.co/blog/embedding-quantization
17. [GK24] Kargaran i in. *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages.* NeurIPS 2024 (Datasets & Benchmarks). https://proceedings.neurips.cc/paper_files/paper/2024/file/1e6057620ed314b0020b3a30284b0f83-Paper-Datasets_and_Benchmarks_Track.pdf
18. [G23] Kargaran, Imani, Yvon, Schütze. *GlotLID: Language Identification for Low-Resource Languages.* Findings of EMNLP 2023 + repozytorium. https://github.com/cisnlp/GlotLID
19. [O23] Burchell, Birch, Bogoychev, Heafield. *An Open Dataset and Model for Language Identification (OpenLID).* ACL 2023. https://aclanthology.org/2023.acl-short.75.pdf
20. [F16] fastText documentation. *Language Identification.* https://github.com/facebookresearch/fastText/blob/main/docs/language-identification.md
21. [PRS] silvermine. *fasttext-pure-rs* README (port `lid.176.ftz`: 16-wymiarowy wektor, format `.ftz` = product quantization). https://github.com/silvermine/fasttext-pure-rs
22. [SY18] Shi, Yu. *Structured Word Embedding for Low Memory Neural Network Language Model.* Interspeech 2018. https://www.isca-archive.org/interspeech_2018/shi18_interspeech.pdf
23. [vdG25] van der Goot. *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891.pdf
