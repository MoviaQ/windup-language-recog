# 05 – Kalibracja, selektywna predykcja, abstencja i OOD dla LID

Data: 2026-12-09. Zakres: calibration (temperature/vector/matrix/Dirichlet, focal loss), conformal prediction, selective classification, risk–coverage/AURC, ECE/ACE/Brier, abstention, open-set recognition, OOD scores (MSP, ODIN, energy, Mahalanobis, k-NN), per-class thresholds, margin, ensemble disagreement, Bayesian UQ, oraz prace LID-specific (fastText lid.176, GlotLID, OpenLID, OpenLID-v3).

Konwencja: **[Z]** = liczba zmierzona w cytowanej pracy; **[P]** = dane tego projektu podane w briefie; **[S]** = wniosek/spekulacja dla naszego projektu, nie zmierzona.

## 1) Najważniejsze wnioski

1. **Kalibracja nie poprawia rankingu.** Temperature scaling (TS) nie zmienia argmax, więc nie zmienia dokładności. W klasyfikacji ticketów izotoniczna kalibracja obniżyła ECE z 0.332–0.594 do 0.014–0.049 (86–98% redukcji), ale AUROC zmienił się o co najwyżej 0.007, a AURC nie poprawiło się spójnie [Z]. Dla bramki „und” metryką decyzyjną jest AURC/risk@coverage, nie ECE. (Guo et al. 2017; Gupta 2026)

2. **Selektywna predykcja realnie obniża ryzyko.** Na CIFAR-10 przy docelowym ryzyku 1% uzyskano 78.56% pokrycia (test risk 0.92%); na ImageNet top-5 przy 2% ryzyka – 53.51% pokrycia [Z]. Przy 60% pokrycia na ImageNet top-1 max-softmax dawał 10% błędu, a MC dropout ponad 20% [Z]. (Geifman & El-Yaniv 2017)

3. **W LID próg pewności naprawdę zmienia kompromis F1/FPR, ale nie wszędzie.** GlotLID na FLORES-200 (subset 177 języków): θ=0 → F1 .957, FPR .0029; θ=.5 → F1 .924, FPR .0010. Na UDHR: F1 .784 → .770, FPR .0014 → .0006 [Z]. Czyli próg obniża FPR, ale poza domeną treningową prawie nie poprawia F1. (Kargaran et al. 2023)

4. **Zbalansowany benchmark przecenia precyzję.** Dla wielu niskoresursowych języków human-judged accuracy gotowych korpusów wynosiła ~5%, a mediana precyzji wzrosła z 5.5% do 71.2% po filtrach [Z]. FPR .01 przy bazowej częstości .01 daje 50% szumu w korpusie [Z]. (Caswell et al. 2020; Kargaran et al. 2023)

5. **Progi per język mają sens, ale są wariancyjnie drogie.** FineWeb2 dobiera próg per język: Arabic/Russian > 0.8, Swahili ~0.3 (usuwa ~65% danych), formuła `max{0.3, min{0.9, Med(X) − σ(X)}}` [Z]. Przy 10 punktach kalibracyjnych na klasę pokrycie klasy ma rozkład ~Beta(10,1), czyli 10.7% szansy na pokrycie < 80% przy nominalnym 90% [Z]. (Penedo et al. 2025; Ding et al. 2023)

6. **Ensemble/agreement: precyzja w górę, pokrycie w dół.** OpenLID-v3 + GlotLID na ITDI: precyzja 98.47 vs 97.60 (GlotLID) / 96.51 (OpenLID-v3), ale recall 68.95 vs 75.15 / 74.22 [Z]. Na BCMS Twitter ensemble nie miał żadnej poprawnej predykcji (pokrycie 0) [Z]. (Fedorova et al. 2026)

7. **OOD: energy zwykle bije MSP, ale nie ma jednego zwycięzcy.** FPR@95TPR (średnia po 6 zbiorach OOD): CIFAR-10 – MSP 51.04, energy 33.01, ODIN 35.71, Mahalanobis 37.08; CIFAR-100 – 80.41, 73.60, 74.64, 54.64 [Z]. (Liu et al. 2020)

8. **Jawny model OOS/„und” pomaga, gdy języki OOS są znane.** Cllr na LRE09: pojedyncze detektory OOS .184, pooled .211, brak modelu OOS .225; na BABEL: .348 / .384 / .429 [Z]. (McLaren et al. 2017)

9. **Conformal daje gwarancję tylko marginalną.** Nominalne 90% na ImageNet dało 89.8% pokrycia średnio, przy klasach niedopokrytych i innych na 99.2% [Z]. n=1000 punktów kalibracyjnych wystarcza w praktyce; gwarancja to `1−α ≤ P(Y∈C) ≤ 1−α+1/(n+1)` [Z]. (Angelopoulos & Bates 2023; Ding et al. 2023)

10. **Kalibracja nie przenosi się na shifted data.** Ovadia et al. pokazali, że kalibracja w i.i.d. nie gwarantuje kalibracji pod shiftem, a TS wypadał gorzej niż prawie wszystkie inne metody pod względem Brier score [Z]. (Ovadia et al. 2019)

## 2) Szczegóły

### 2.1 Kalibracja wieloklasowa

Kalibracja to zgodność prawdopodobieństw z częstością poprawnych odpowiedzi. Wyróżnia się calibration (cały wektor prawdopodobieństw) i classwise calibration (każda klasa osobno). Guo et al. (2017) pokazali, że nowoczesne sieci są źle skalibrowane: ECE zwykle 4–10% [Z]. Temperature scaling (jeden parametr T, dopasowany przez NLL na zbiorze walidacyjnym) obniżył ECE z 16.53% do 1.26% na CIFAR-100 (ResNet-110), z 5.48% do 1.86% na ImageNet (ResNet-152) i z 8.02% do 4.11% na 20 News [Z]. TS nie zmienia argmax, więc nie zmienia accuracy; matrix scaling przy 1000 klasach nie zbiegł [Z]. Wniosek autorów: miscalibration jest „niskowymiarowa” – prosty skalar zwykle wystarcza.

Dirichlet calibration (Kull et al. 2019) uogólnia beta calibration na wiele klas i dodaje regularyzację ODIR. Autorzy raportują poprawę confidence-ECE, classwise-ECE, log-loss i Brier na szerokim zestawie danych; w materiałach konferencyjnych: najlepsza lub równorzędna metoda na 21 zbiorach × 11 klasyfikatorach [Z]. To jednak metoda wymagająca danych walidacyjnych i regularyzacji; przy tysiącach klas parametry rosną kwadratowo.

Focal loss (Mukhoti et al. 2020) działa inaczej: to strata treningowa, nie post-hoc. Autorzy pokazują najniższe ECE przed i po TS bez utraty dokładności oraz lepszy OOD AUROC niż cross-entropy [Z]. Focal loss nie jest proper scoring rule, ale działa jak regularyzator entropii; to jedna z jawnych sprzeczności w literaturze (patrz §4).

Pomiar kalibracji też jest problemem. Nixon et al. (2019) pokazali, że ECE: używa tylko prawdopodobieństwa wybranej klasy, zależy od binarnego podziału na równe przedziały, a przy nierównomiernym rozkładzie predykcji kilka binów dominuje wynik; zaproponowali SCE, ACE i TACE, rekomendując ACE (a przy 100+ klasach TACE) [Z]. ECE nie jest proper scoring rule, więc jego poprawa nie musi oznaczać lepszych decyzji.

Wreszcie shift: Ovadia et al. (2019) mierzyli kalibrację na coraz silniej przesuniętych danych i stwierdzili, że „calibration in the i.i.d. setting does not guarantee calibration on shifted data”, a TS był gorszy od niemal wszystkich metod pod względem Brier score pod shiftem [Z]. To bezpośrednio dotyczy naszego FLORES dev → CommonLID.

### 2.2 Selektywna predykcja, risk–coverage, AURC

Podstawowe pojęcia: selektor `g(x)∈{0,1}`, coverage `ϕ=E[g(X)]`, selective risk `R=E[ℓ(f(X),Y)g(X)]/ϕ`. Krzywa risk–coverage (RC) opisuje cały kompromis; AURC to pole pod nią (dolna wartość lepsza) [El-Yaniv et al. 2010; Geifman & El-Yaniv 2017].

Geifman i El-Yaniv (2017) zaproponowali SGR: dobór progu pewności tak, by z prawdopodobieństwem `1−δ` zagwarantować docelowe ryzyko. Wyniki przy δ=0.001: CIFAR-10, cel 1% → test coverage 78.56%, risk 0.92%; CIFAR-100, cel 10% → 59.52%, risk 9.38%; cel 25% → 88.26%; ImageNet top-5, cel 2% → 53.51%, risk 1.79% [Z]. SR (softmax response) było lepsze od MC dropout na ImageNet: przy 60% pokrycia top-1 SR ~10% błędu, MC dropout >20% [Z]. SelectiveNet (Geifman 2019) trenuje selektor i klasyfikator łącznie, poprawiając RC end-to-end [Z].

Do oceny metryk jest kilka pułapek. AURC nadmiernie waży błędy przy wysokiej pewności; NeurIPS 2024 zaproponował AUGRC (Area under Generalized Risk–Coverage) jako metrykę lepiej odseparowującą jakość rankingu od bazowej dokładności [Z]. Wcześniej zaproponowano e-AURC (różnica do optymalnego AURC) i NAURC (normalizacja do błędu klasyfikatora) [Z; Heng & Soh 2026]. Praktycznie: raportuj AURC, AUGRC, NAURC oraz risk@coverage i coverage@risk, a przy remisach scalaj równe score’y w bloki.

Heng i Soh (2026) patrzą na selekcję przez lemat Neymana–Pearsona: optymalny selektor to test ilorazu wiarygodności `p_c(x)/p_w(x)` (gęstość poprawnych vs błędnych). Pokazują, że MSP i logit-margin (RLog) są monotonicznymi transformacjami tego ilorazu przy pewnych założeniach, a warianty ∆-KNN i ∆-Mahalanobis z RLog dały ok. 50% redukcji średniego AURC/NAURC względem bazowych MDS/KNN na CLIP [Z]. Margin ma tę zaletę, że jest odporny na temperature scaling (skala logitów się skraca). Deep ensembles (M=5) poprawiają NLL i jakość niepewności (Lakshminarayanan et al. 2017), ale Abe et al. (2022) pokazują, że po kontroli jakości pojedynczych członków diversity nie wyjaśnia poprawy OOD.

### 2.3 Conformal prediction

Split conformal: na zbiorze kalibracyjnym liczymy nonconformity score `s(x,y)`, bierzemy kwantyl `q̂ = Quantile(s_1..s_n; ⌈(n+1)(1−α)⌉/n)` i zwracamy `C(x)={y: s(x,y)≤q̂}`. Przy wymienialności (exchangeability) `P(Y∈C)≥1−α`, bez założeń o modelu [Z]. To gwarancja marginalna, nie warunkowa: nie dla każdego języka czy długości. Autorzy tutorialu piszą, że n=1000 punktów kalibracyjnych wystarcza w większości zastosowań [Z].

Dla klasyfikacji wieloklasowej są różne score’y: zwykły softmax (APS) i RAPS (regularized APS). Na ImageNet z ResNeXt-101 przy α=10% APS dawał średni rozmiar zbioru 19, a RAPS – 2 [Z] (Angelopoulos et al. 2021). Class-conditional conformal (Ding et al. 2023) pokazał, że standardowe 90% na ImageNet to 89.8% średnio, ale niektóre klasy są wyraźnie niedopokryte, a inne mają 99.2%; classwise wymaga wielu próbek na klasę, bo przy 10 punktach pokrycie klasy ~Beta(10,1) (10.7% szansy na <80%) [Z]. Autorzy proponują grupowanie klas o podobnych score’ach.

Wniosek dla LID: conformal jest dobry do **diagnostyki i gwarancji odrzuceń**, nie do poprawy rankingu. Nie znalazłem pracy stosującej CP do tekstowego LID (patrz §4).

### 2.4 OOD detection i open-set LID

OOD (out-of-distribution) to wejście spoza rozkładu treningowego. W LID mamy dwa różne zjawiska: (a) **nowy język** (semantic OOD), (b) **nowa domena** tego samego języka (covariate shift). Detektory:

- **MSP** (max softmax probability) – tani baseline, ale sieci ReLU mogą dawać wysoką pewność na OOD [Liu et al. 2020].
- **ODIN** – temperatura + mała perturbacja wejścia; na CIFAR-10 FPR95 35.71 vs MSP 51.04 [Z].
- **Energy score** `−T logsumexp(logits/T)` – FPR95 33.01 na CIFAR-10, 73.60 na CIFAR-100; redukcja średniego FPR95 o 18.03 pp względem MSP na CIFAR-10 [Z].
- **Mahalanobis** – odległość w przestrzeni cech od średnich klasowych; 37.08 / 54.64 [Z].
- **k-NN** – odległość do k-tego sąsiada w embeddingu; na ImageNet zredukował FPR@95 o 24.77 pp względem SSD+ [Z].

Dla LID open-set: McLaren et al. (2017) są jednym z niewielu źródeł – ich OOS modeling daje realne zyski Cllr (wyżej). W tekstowym LID praktyka jest inna: GlotLID używa progu softmax, OpenLID-v3 dodał klasę `zxx`, a Caswell et al. pokazali „out-of-model cousin errors” – język nieobjęty modelem jest przypisywany do bliskiego krewnego, bo softmax zawsze coś wybierze [Z].

Praktyczna rada: OOD mierz na kuzynach (np. nno vs nb, hbs warianty) i na językach dalekich osobno. Same metryki AUROC/AUPR nie wystarczą – raportuj FPR@95TPR i TPR@1%FPR, bo operacyjnie liczy się odrzucenie przy małym fałszywym alarmie. Dla połączenia „czy to OOD” i „czy się mylę” teoria (Franc et al. 2023) mówi, że optymalny jest liniowy kompromis dwóch score’ów, nie jeden score.

### 2.5 „und” jako klasa treningowa

Są trzy różne rozwiązania:

1. **Próg na softmax** (GlotLID/OpenLID/HPLT): „und”, gdy `max p < θ`. Zaleta: prostota i regulacja pokrycia; wada: nie wie o nieznanym języku, tylko o niskiej pewności. GlotLID stosuje właśnie próg na softmax (decyzja „undetermined”), a nie jawną klasę abstencji w API [Kargaran et al. 2023].
2. **Jawna klasa** (`und`/`zxx`/OOS): OpenLID-v3 dodał `zxx_Zxxx` (194 języki + „not-a-language”), używając danych GlotLID oznaczonych `und_*`/`zxx_*` [Z]. Autorzy najpierw próbowali osobnych klas `und` i `zxx`, ale walidacja ich nie miała; według ręcznej inspekcji wybór między nimi był losowy, więc je scalili [Z]. McLaren pokazuje, że pojedyncze detektory OOS są lepsze od pooled, gdy języki OOS nie są znane [Z].
3. **Strata z abstencją** (Deep Abstaining Classifier): dodatkowy logit „⊥” trenowany tak, by model mógł się wstrzymać na trudnych lub zaszumionych przykładach; używana do czyszczenia danych (opis w Gu & Hopkins 2023).

Bilans: klasa `und` pomaga jako detektor **śmieci** (kod, zepsute kodowanie, losowe znaki), bo daje im masę prawdopodobieństwa. Szkodzi, gdy zjada masę rzadkim językom albo gdy uczymy ją na niereprezentatywnych negatywach – wtedy nie wykryje niewidzianego krewnego. Nie znalazłem kontrolowanej ablacji „z und vs bez und” dla tekstowego LID (patrz §4), więc to nadal hipoteza, nie zmierzony fakt.

### 2.6 LID-specific: co wiadomo o pewności

FastText `lid.176` (176 języków, 126 MB / 917 kB) nie ma klasy „und” – zawsze zwraca jeden z 176 labeli; próg stosuje użytkownik (mC4: 0.70, CC-100: 0.50, FineWeb: 0.65) [Z; fastText docs; Penedo et al. 2025]. GlotLID wprost pisze, że .7 „severely reduces the number of positive predictions” dla FastText, więc używa .3/.5 [Z]. GlotLID pokazuje reliability diagram: prawie identyczność na GlotLID-C test, ale gorsza kalibracja przy niskich pewnościach, bo wiele języków jest do siebie podobnych [Z].

OpenLID-v3 pokazuje, jak mylące są średnie: na FLORES+ modele mają >99% precyzji, a na Twitterze czy ParlaSent precyzja dla bośniackiego spada do 9–37% [Z]. CHALIS (2026) znalazł, że ponad 8% próbek w pięciu popularnych zbiorach LID ma złą etykietę języka [Z]; transliteracja cyrylica→łacina jest katastrofalna: FastText, OpenLID i GlotLID dają F1=0, GCLD3 częściowo .76/.68 dla rosyjskiego/bułgarskiego, a wszystkie 0 dla kazachskiego w arabskim piśmie [Z]. Same Pages (2026) na prawdziwych korpusach: podwójne kryterium fastText+GlotLID flaguje od 7.4% (Swahili) do 76.5% (Sundanese) dokumentów mC4, a w FineWeb-2 tylko 0.18–2.98% [Z]. To nie znaczy, że mC4 jest gorszy – to znaczy, że flagi zależą od rozkładu i od klasyfikatora.

### 2.7 Co sprawdziło się w innych projektach

- **FineWeb2**: per-language threshold z formułą `clip(median−σ, 0.3, 0.9)`, oraz dodatkowy wordlistowy filtr precyzji dla niskoresursowych języków – poprawa precyzji o prawie 30% dla niektórych języków [Z].
- **Caswell et al.**: wordlisty o regulowanej precyzji + semi-supervised LID; mediana precyzji 5.5% → 71.2% [Z].
- **GlotLID**: próg .3/.5 zamiast klasy „und”; szerokie pokrycie języków obniża błędy „cousin”.
- **OpenLID-v3**: klasa `zxx` + ensemble top-1; ensemble wybrano do HPLT 4.0, mimo spadku pokrycia, bo FPR był najważniejszy [Z].
- **fastText**: brak abstencji; próg jest częścią pipeline’u, nie modelu.

## 3) Wnioski dla projektu: eksperymenty wg zysku do kosztu

Kolejność: najpierw pomiar, potem progi, potem OOD, na końcu trening.

### E1. Audyt metryk selektywnych i score’ów (najwyższy priorytet)

- **Efekt**: odpowiedź, czy obecny `margin+cutoff` jest lepszy od MSP, logit-margin, entropii i energy przy równym pokryciu; literatura przewiduje, że margin/energy mogą pobić MSP [Heng & Soh 2026; Liu et al. 2020].
- **Koszt**: 1–2 dni, bez treningu – logity już liczy `fit_acceptance.py`.
- **Ryzyko**: małe różnice AURC między score’ami; remisy; różne rozkłady długości.
- **Metryka**: AURC, AUGRC, NAURC, risk@coverage (90/95/97%), coverage@risk (1%), osobno dla ≤20 znaków i dłuższych, na FLORES devtest, public test i CommonLID; bootstrap CI.
- **Kryterium porażki**: żaden score nie poprawia AURC o >2% względnie na dwóch benchmarkach → zostaw obecny.

### E2. Audyt kalibracji i transferu temperatury

- **Efekt**: ile wynosi ECE/ACE/classwise-ECE/Brier/NLL przed i po TS oraz czy temperatura z FLORES dev poprawia NLL na devtest i CommonLID.
- **Koszt**: kilka godzin.
- **Ryzyko**: ECE zależy od binów; łatwo „poprawić” ECE bez poprawy decyzji.
- **Metryka**: ECE (15 binów), ACE, TACE, classwise-ECE, Brier, NLL, reliability diagram z CI.
- **Kryterium porażki**: TS z dev nie poprawia NLL/ECE na devtest → nie używać TS do bramki; zostawić tylko NLL na dev.

### E3. Benchmark OOD dla języków spoza 100

- **Efekt**: czy OOD w ogóle da się wykryć i który score jest najlepszy. To decyduje, czy „und” ma być tylko niepewnością, czy też detektorem OOD.
- **Koszt**: 2–3 dni; `fit_acceptance.py` ma już `--flores-negative`.
- **Ryzyko**: FLORES jako OOD jest czysty i tłumaczony – może zawyżać AUROC; trzeba dodać prawdziwe śmieci (kod, HTML, losowe znaki) i kuzynów.
- **Metryka**: AUROC, AUPR, FPR@95TPR, TPR@1%FPR – osobno kuzyni (np. nno vs nb) i języki dalekie; embedding kNN i Mahalanobis na średnim wektorze.
- **Kryterium porażki**: najlepszy score ma AUROC < 0.80 albo ≤ MSP → brak detektora OOD; nie dodawać klasy `und` treningowej.

### E4. Conformal (Mondrian) na istniejącym modelu

- **Efekt**: gwarancja marginalna i mapa języków, gdzie pokrycie jest złamane; alternatywa dla ręcznego progu kosztowego.
- **Koszt**: 2 dni.
- **Ryzyko**: małe n na język (Beta); exchangeability łamana przez domain shift; zbiory mogą być bezużytecznie duże.
- **Metryka**: empiryczne pokrycie per język i per długość przy α=.05/.10, średni rozmiar zbioru/abstention, porównanie z obecnym pokryciem 96.70%/81.64% [P].
- **Kryterium porażki**: przy α=.10 abstencja > 3.3% (czyli pokrycie < 96.7%) albo >20% języków ma pokrycie < nominalne − 10 pp → wróć do progów kosztowych.

### E5. Progi per język i per długość z shrinkage

- **Efekt**: sprawdzenie, czy `language+length` bije globalny próg na held-out; literatura wspiera per-language, ale z dużą wariancją [Penedo et al. 2025; Ding et al. 2023].
- **Koszt**: 1 dzień – kandydaci już są w `CANDIDATES`.
- **Ryzyko**: overfit do FLORES dev; języki z n<200 (fallback `min_samples`).
- **Metryka**: held-out objective, risk@equal coverage, worst-language coverage, liczba języków bez fallbacku.
- **Kryterium porażki**: zysk held-out < 1% albo worst-language coverage spada > 2 pp → zostaw globalny.

### E6. Double-score reject (OOD + misclassification)

- **Efekt**: po E3 połączyć najlepszy OOD score z marginem; teoria mówi, że optymalny próg to kombinacja liniowa [Franc et al. 2023].
- **Koszt**: 1 dzień po E3.
- **Ryzyko**: dwa progi zamiast jednego – trudniejszy tuning i wyjaśnienie.
- **Metryka**: AUGRC na mieszance in-set + OOD, FPR@95, coverage przy 1% ryzyka.
- **Kryterium porażki**: poprawa AUGRC < 1% względem pojedynczego score → jeden score.

### E7. Ensemble disagreement jako gate

- **Efekt**: sprawdzenie, czy agreement gate daje lepszą precyzję przy akceptowalnym pokryciu; literatura: precyzja↑, pokrycie↓ [Fedorova et al. 2026].
- **Koszt**: 2–3 dni (zależnie od dostępnych checkpointów).
- **Ryzyko**: na krótkich tekstach ensemble może prawie nic nie akceptować (jak BCMS Twitter – 0).
- **Metryka**: risk@equal coverage, coverage@equal risk, per-language coverage.
- **Kryterium porażki**: przy równym ryzyku pokrycie niższe niż single → odrzucić.

### E8. „und”/`zxx` jako klasa treningowa

- **Efekt**: sprawdzenie hipotezy, że jawna klasa poprawia OOD i precyzję. To jedyny eksperyment wymagający treningu.
- **Koszt**: wysoki – jeden trening (godziny CPU) + ewaluacja.
- **Ryzyko**: klasa zjada masę softmaxu rzadkim językom; nie generalizuje na niewidzianych kuzynów; zmienia kalibrację całego modelu.
- **Metryka**: in-set macro F1, OOD AUROC, AURC, odsetek `und` na OOD i na in-set, per-language coverage.
- **Kryterium porażki**: brak poprawy OOD AUROC > 2 pp względem E3 albo spadek in-set macro F1 > 0.3 pp → nie wdrażać.

### E9. Focal loss / label smoothing fine-tune (najniższy priorytet)

- **Efekt**: poprawa ECE, prawdopodobnie bez poprawy AURC [Mukhoti et al. 2020; Gupta 2026].
- **Koszt**: średni/wysoki trening.
- **Ryzyko**: zmiana kalibracji bez zmiany rankingu; regresja rzadkich języków.
- **Metryka**: ECE, Brier, AURC.
- **Kryterium porażki**: poprawa AURC < 1% → odrzucić.

## 4) Luki i sprzeczności

**SPRZECZNOŚĆ 1 – kalibracja vs selektywność.** Guo et al. traktują ECE jako główną metrykę i TS jako zwycięzcę; literatura RC/AURC pokazuje, że monotoniczna kalibracja nie zmienia rankingu, a więc nie poprawia AURC [Gupta 2026; Nixon et al. 2019]. Obie rzeczy są prawdziwe: kalibracja poprawia *wartości* prawdopodobieństw, selektywność zależy od *rankingu*.

**SPRZECZNOŚĆ 2 – TS najlepszy vs TS najgorszy pod shiftem.** Guo: TS najlepszy na większości zbiorów. Ovadia: pod shiftem TS gorszy od niemal wszystkich metod wg Brier. Różnica: i.i.d. walidacja vs shifted test.

**SPRZECZNOŚĆ 3 – focal loss nie jest proper, a dobrze kalibruje.** Mukhoti et al. pokazują najlepsze ECE bez utraty dokładności; teoretycznie focal loss jest nieproper i powinien być gorszy. Autorzy tłumaczą to regularizacją entropii i generalizacją, nie poprawnością probabilistyczną.

**SPRZECZNOŚĆ 4 – Dirichlet najlepszy vs matrix scaling zawodzi.** Kull et al. raportują najlepsze wyniki na wielu zbiorach; Guo et al. widzą, że matrix scaling nie zbiega na ImageNet (1000 klas). Różnica to regularyzacja (ODIR) i liczba parametrów.

**SPRZECZNOŚĆ 5 – AURC powszechny vs wadliwy.** AURC jest standardem w SC [Geifman et al.], a NeurIPS 2024 pokazuje jego wady i proponuje AUGRC. Nie ma zgody, która metryka jest kanoniczna; raportuj obie.

**SPRZECZNOŚĆ 6 – ensemble: precyzja vs pokrycie.** OpenLID-v3 mówi „ensemble improves precision but reduces coverage”, a mimo to HPLT 4.0 go używa, bo FPR jest ważniejszy niż pokrycie. To nie sprzeczność, tylko różne funkcje celu.

**LUKA 1 – conformal dla tekstowego LID.** Nie znalazłem pracy stosującej CP do LID; są prace dla ASR, POS, MLM i klasyfikacji tekstu ogólnie. To pole do własnego eksperymentu (E4).

**LUKA 2 – brak benchmarku OOD dla LID.** Open-set LID istnieje głównie dla mowy (McLaren 2017), a dla tekstu nie ma wspólnego zbioru z kontrolowanym dystansem językowym. Można użyć FLORES-negative, ale to nie jest prawdziwy web.

**LUKA 3 – „und” jako klasa bez ablacji.** OpenLID-v3 używa `zxx`, ale nie raportuje osobno, ile daje sama klasa. Nie wiemy, czy pomaga, czy szkodzi – E8 ma to rozstrzygnąć.

**LUKA 4 – brak wspólnej metryki LID.** Prace raportują accuracy, F1, macro-F1, FPR – wyniki nie są porównywalne [GlotLID; OpenLID; Caswell]. To utrudnia stwierdzenie, który model jest lepszy.

**LUKA 5 – per-length thresholds.** Praktyka (to repo, FineWeb2) je stosuje, ale nie znalazłem kontrolowanego badania, że per-length progi biją per-language/global przy równym pokryciu.

## 5) Źródła (sprawdzone)

1. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. *On Calibration of Modern Neural Networks*. ICML 2017. https://proceedings.mlr.press/v70/guo17a/guo17a.pdf
2. Kull, M., Perello-Nieto, M., Kängsepp, M., Silva Filho, T., Song, H., Flach, P. *Beyond Temperature Scaling: Obtaining Well-Calibrated Multi-Class Probabilities with Dirichlet Calibration*. NeurIPS 2019. https://proceedings.neurips.cc/paper/2019/file/8ca01ea920679a0fe3728441494041b9-Paper.pdf
3. Mukhoti, J., Kulharia, V., Sanyal, A., Golodetz, S., Torr, P., Dokania, P. *Calibrating Deep Neural Networks using Focal Loss*. NeurIPS 2020. https://arxiv.org/pdf/2002.09437
4. Nixon, J., Dusenberry, M., Zhang, L., Jerfel, G., Tran, D. *Measuring Calibration in Deep Learning*. CVPRW 2019. https://openaccess.thecvf.com/content_CVPRW_2019/papers/Uncertainty%20and%20Robustness%20in%20Deep%20Visual%20Learning/Nixon_Measuring_Calibration_in_Deep_Learning_CVPRW_2019_paper.pdf
5. Ovadia, O., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J., Lakshminarayanan, B., Snoek, J. *Can You Trust Your Model’s Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*. NeurIPS 2019. https://arxiv.org/pdf/1906.02530
6. Geifman, Y., El-Yaniv, R. *Selective Classification for Deep Neural Networks*. NeurIPS 2017. https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf
7. El-Yaniv, R., Wiener, Y. *On the Foundations of Noise-free Selective Classification*. JMLR 2010. https://jmlr.org/papers/v11/el-yaniv10a.html
8. Geifman, Y., El-Yaniv, R. *SelectiveNet: A Deep Neural Network with an Integrated Reject Option*. ICML 2019. https://proceedings.mlr.press/v97/geifman19a.html
9. Traub, F. et al. *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*. NeurIPS 2024. https://proceedings.neurips.cc/paper_files/paper/2024/file/047c84ec50bd8ea29349b996fc64af4b-Paper-Conference.pdf
10. Ding, T., Angelopoulos, A., Bates, S., Jordan, M., Tibshirani, R. *Class-Conditional Conformal Prediction with Many Classes*. NeurIPS 2023. https://arxiv.org/pdf/2306.09335
11. Angelopoulos, A., Bates, S. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. 2023. https://arxiv.org/pdf/2107.07511
12. Angelopoulos, A., Bates, S., Malik, J., Jordan, M. *Conformal Classification with RAPS*. https://people.eecs.berkeley.edu/~angelopoulos/publications/downloads/conformal-classification.pdf
13. Liu, W., Wang, X., Owens, J., Li, Y. *Energy-based Out-of-distribution Detection*. NeurIPS 2020. https://arxiv.org/pdf/2010.03759
14. Liang, S., Li, Y., Srikant, R. *Enhancing the Reliability of Out-of-distribution Image Detection in Neural Networks (ODIN)*. ICLR 2018. https://arxiv.org/pdf/1706.02690
15. Sun, Y., Ming, Y., Zhu, X., Li, Y. *Out-of-Distribution Detection with Deep Nearest Neighbors*. ICML 2022. https://arxiv.org/pdf/2204.06507
16. Heng, A., Soh, H. *Know When to Abstain: Optimal Selective Classification with Likelihood Ratios*. ICLR 2026. https://arxiv.org/abs/2505.15008
17. Lakshminarayanan, B., Pritzel, A., Blundell, C. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS 2017. https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf
18. Abe, T. et al. *Deep Ensembles Work, But Are They Necessary?* 2022. https://arxiv.org/html/2202.06985v2
19. Kargaran, A. H., Imani, A., Yvon, F., Schütze, H. *GlotLID: Language Identification for Low-Resource Languages*. EMNLP Findings 2023. https://aclanthology.org/2023.findings-emnlp.410.pdf
20. Burchell, L., Birch, A., Bogoychev, N., Heafield, K. *An Open Dataset and Model for Language Identification (OpenLID)*. ACL 2023. https://aclanthology.org/2023.acl-short.75.pdf
21. Fedorova, M., Arefyev, N., Buljan, M., Helcl, J., Oepen, S., Rønningstad, E., Scherrer, Y. *OpenLID-v3: Improving the Precision of Closely Related Language Identification – An Experience Report*. VarDial 2026. https://aclanthology.org/2026.vardial-1.23/
22. Caswell, I., Breiner, T., van Esch, D., Bapna, A. *Language ID in the Wild: Unexpected Challenges on the Path to a Thousand-Language Web Text Corpus*. COLING 2020. https://aclanthology.org/2020.coling-main.579
23. McLaren, M., Ferrer, L., Castan, D., Lawson, A. *Calibration Approaches for Language Detection*. Interspeech 2017. https://www.isca-archive.org/interspeech_2017/mclaren17_interspeech.pdf
24. Penedo, G. et al. *FineWeb2: One Pipeline to Scale Them All – Adapting Pre-Training Data Processing to Every Language*. 2025. https://arxiv.org/abs/2506.20920
25. Tichý, M., Libovický, J. *CHALIS: A Challenge Dataset for Language Identification in Difficult Scenarios*. WAC 2026. https://aclanthology.org/2026.wac-1.1.pdf
26. Zhang, G. *Same Pages, Cleaner Labels: Language Identification for Eight Low-Resource Languages in mC4 and FineWeb-2*. WAC 2026. https://aclanthology.org/2026.wac-1.15.pdf
27. Gupta, S. *Cost-Aware Abstention for LLM-Based IT Ticket Classification*. 2026. https://arxiv.org/abs/2610.31657
28. Franc, V., Prusa, D., Paplham, J. *Reject Option Models Comprising Out-of-Distribution Detection*. 2023. https://arxiv.org/abs/2307.05199
29. Gu, Z., Hopkins, M. *On the Evaluation of Neural Selective Prediction Methods for Natural Language Processing*. ACL 2023. https://aclanthology.org/2023.acl-long.437.pdf
30. Joulin, A., Grave, E., Bojanowski, P., Mikolov, T. *FastText Language Identification (lid.176)*. https://fasttext.cc/docs/en/language-identification.html
