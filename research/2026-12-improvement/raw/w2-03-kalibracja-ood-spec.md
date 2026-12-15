# W2-3 – Kalibracja, OOD i „und”: plan pomiaru i reguły decyzji

Data: 2026-12-09. Projekt: Wind-Up Language Recognition (v23, 100 kodów, 8,3 MB, numpy). Konwencja: **[Z]** liczba z publikacji, **[P]** liczba projektu z briefu, **[W]** wyliczenie własne (prosta arytmetyka, nie eksperyment), **[S]** hipoteza/spekulacja. Metryki na FLORES opisują formalny, tłumaczony tekst – nie produkt.

## 1) Wnioski

1. **Dla LID nie znalazłem opublikowanego rankingu score’ów pewności.** SLIDE (skandynawski benchmark wieloetykietowy) stwierdza, że nie ma progu, który konsekwentnie poprawia wyniki, i radzi traktować modele jako single-label [Z]; GlotLID pokazuje reliability diagram prawie idealny in-domain, ale gorszy przy niskich pewnościach, bo języki są do siebie podobne [Z]. Wniosek: zmierzyć wszystkie tanie score’y na tym samym modelu, nie wybierać zwycięzcy z literatury.
2. **AURC nie może być jedyną metryką.** Traub i in. pokazują, że AUGRC zmienia ranking top-3 metod na 5 z 6 zbiorów względem AURC [Z]. AURC nadmiernie waży błędy przy wysokiej pewności, a przy skrzyżowanych krzywych jedna liczba ukrywa, gdzie system jest lepszy.
3. **AUGRC przy stałym klasyfikatorze to przebrana AUROC_f.** Dla błędu 0/1 zachodzi `AUGRC = (1−AUROC_f)·a(1−a) + ½(1−a)²`, gdzie `a` to accuracy [Z: Traub, wzór 7]. Skoro `a` jest stałe, AUGRC porządkuje score’y dokładnie tak jak AUROC_f – AURC może je uporządkować inaczej [W]. Dlatego raportujemy AUGRC i AURC razem.
4. **NAURC normalizuje AURC, nie naprawia go.** `NAURC = (AURC − AURC*)/(R(f) − AURC*)` [Z: Cattelan i Silva 2023]. Dla losowego selektora NAURC = 1, dla oracle 0 [W]. Nadal dziedziczy wady AURC.
5. **OOD AUROC jest zawyżona, gdy negatywy są dalekie.** OpenOOD rozdziela near-OOD (tylko przesunięcie semantyczne) i far-OOD (dodatkowo domena) [Z]; realny benchmark obrazowy (Recalcati i in.) pokazuje, że ranking metod zmienia się przy near-OOD, a proste metody pewności mogą wygrywać [Z]. Dla LID near-OOD to kuzyni: `nno` vs `nb`, warianty `hbs`, `ms` vs `id`.
6. **Energy nie zawsze bije MSP.** Liu i in.: FPR@95TPR na CIFAR-10 niższy o 18,03 pp względem softmax [Z]. Ale na tekście (Amazon Reviews, DistilBERT) NAURC energy wynosi 0,397 vs MSP 0,368 – energy jest gorszy [Z: Heng i Soh 2026, Tab. 2].
7. **Iloraz wiarygodności jest optimum teoretycznym, ale zysk zależy od zadania.** Heng i Soh: na CLIP Δ-KNN-RLog ma NAURC 0,163 vs MSP 0,387; na tekście Δ-MDS-MSP 0,354 vs MSP 0,368 [Z]. Optymalność Neymana–Pearsona nie gwarantuje dużej poprawy w praktyce.
8. **Progi per-language działają, ale kosztują pokrycie.** Przy docelowym 90% i jednym progu pooled: Somali 77,5%, Tigrinya 83,7%, dwa języki niewidziane 77,5%/81,2%; progi per-language sprowadzają wszystkie do 89,1–91,0% bez retreningu, ale deferral rośnie do 43% dla Somali i >80% dla Amharic/Xitsonga (dla Nigerian Pidgin <8%) [Z: Vangala i Navya 2026]. 100–200 etykiet na język wystarcza (SD pokrycia ~0,03 przy n=100 i ~0,02 przy n=200) [Z].
9. **Heurystyka per-language nie jest gwarancją.** FineWeb2 ustawia próg `max{0,3, min{0,9, Med(X) − σ(X)}}`; trafia w najlepszy zakres dla 7 z 9 języków canary, ale nie dla Chinese (0,7415 vs wymagane 0,895–0,937) i Hindi (0,6827 vs 0,483–0,557) [Z: Penedo i in. 2025, Tab. 15].
10. **„und” jako klasa nie ma kontrolowanej ablacji.** GlotLID trenuje 157 etykiet `und_*` (np. 100 tys. losowych zdań na skrypt, przykład Talu) oraz 3 etykiety `zxx_*` dla sześciu typów szumu [Z: GlotCC], a mimo to przy inferencji stosuje próg na softmax [Z: GlotLID]. OpenLID-v3 dodał `zxx_Zxxx`; osobne klasy `und` i `zxx` scalono, bo walidacja ich nie miała, a ręczna inspekcja pokazała losowy wybór [Z]. Nie wiadomo, ile daje sama klasa.

## 2) Szczegóły

### 2.1 Definicje i wzory

Niech `D = {(xᵢ, yᵢ)}`, `ŷᵢ = argmax pᵢ`, `eᵢ = 1[ŷᵢ ≠ yᵢ]`, a `sᵢ` będzie score’em pewności (większy = pewniejszy). Sortujemy malejąco po `s`.

- **Pokrycie** przy progu τ: `φ(τ) = (1/N) Σ 1[sᵢ ≥ τ]`.
- **Selektywne ryzyko**: `R(τ) = Σ eᵢ·1[sᵢ ≥ τ] / Σ 1[sᵢ ≥ τ]`.
- **Ryzyko uogólnione (generalized risk)**: `G(τ) = (1/N) Σ eᵢ·1[sᵢ ≥ τ] = φ(τ)·R(τ)` [Z: Traub 2024].
- **Krzywa risk–coverage**: `{(φ(τ), R(τ))}`.
- **AURC** `= ∫₀¹ R(φ) dφ`. Dolna wartość lepsza.
- **AURC oracle** `= 1 − a + a·ln a`, gdzie `a = 1 − (1/N)Σeᵢ` [W]. Bo dla φ > a: `R(φ) = 1 − a/φ`.
- **e-AURC** `= AURC − AURC*`.
- **NAURC** `= (AURC − AURC*)/(R(f) − AURC*)`, `R(f) = 1 − a` [Z].
- **AUGRC** `= ∫₀¹ G(φ) dφ = ∫₀¹ φ·R(φ) dφ`, zakres [0, ½] [Z].
- **risk@coverage c**: `R(c)`; **coverage@risk r**: `sup{c : R(c) ≤ r}` przy wymuszonej monotoniczności (lower envelope).

**Kiedy która metryka myli.**
- AURC: nadmiernie waży błędy przy wysokiej pewności; przy niskim pokryciu ryzyko jest z definicji małe, więc pojedynczy pewny błąd może zdominować ranking. Nie porównuj między modelami o różnej accuracy – do tego NAURC.
- AUGRC: przy stałym klasyfikatorze to funkcja AUROC_f, więc nie jest niezależnym dowodem; przy zmiennym klasyfikatorze miesza jakość klasyfikacji i selektora.
- risk@coverage: zależy od wybranego punktu; raportuj kilka (90/95/97/99%) albo całą krzywą.
- coverage@risk: kruche przy ogonie – kilka dokumentów zmienia wynik; zawsze z CI.
- AUROC OOD: niezależna od częstości, ale nieoperacyjna; AUPR zależy od częstości, więc podaj proporcję ID:OOD; FPR@95TPR i TPR@1%FPR są operacyjne, ale mierzą różne strony kompromisu.

**Porównywanie score’ów przy różnym pokryciu i niezbalansowanych klasach.**
1. Dominacja: A jest lepszy od B, gdy `R_A(c) ≤ R_B(c)` dla wszystkich `c`. Przy przecięciu krzywych raportuj region przecięcia i region operacyjny (np. `c ≥ 0,9`).
2. Równe pokrycie: porównuj `R(c)` dla `c ∈ {0,5; 0,8; 0,9; 0,95; 0,97; 0,99}`.
3. Równe ryzyko: porównuj `C(r)` dla `r ∈ {0,5%; 1%; 2%}`.
4. Holistycznie: AUGRC (główna), AURC i NAURC (pomocnicze).
5. Klasy niezbalansowane: raportuj micro po dokumentach i macro po językach (tylko języki z n ≥ 30), plus worst-5. Macro nie może ukryć języka z F1 = 0.

**Remisy.** Nigdy nie łam remisu indeksem. Scal równe score’y w blok `(b, e)` (b elementów, e błędów) i licz AUGRC dokładnie: wkład bloku `= (b/N²)(E + e/2)`, gdzie `E` to błędy przed blokiem [W]. Dla AURC interpoluj liniowo `R` między końcami bloku. Inaczej wynik zależy od kolejności wiersza w pliku.

### 2.2 Score’y do przetestowania

Niech `z_(1) ≥ z_(2) ≥ …`, `p_(k) = softmax(z)_(k)`, `φ(x)` = średni embedding przed MLP.

| score | wzór | co mierzy | koszt |
|---|---|---|---|
| MSP | `p_(1)` | pewność top-1 | 0 |
| margin prob. | `p_(1) − p_(2)` | separacja dwóch najlepszych | 0 |
| RLog (logit margin) | `z_(1) − z_(2)` | to samo bez softmaxu; niezmienny na temperature scaling | 0 |
| entropia | `−Σ p log p` (jako pewność: `−H`) | niepewność całego rozkładu | 0 |
| energy | `logsumexp(z)` (ID ma wyższe) | zgodna z gęstością, używa wszystkich logitów | 0 |
| Mahalanobis (MDS) | `max_k −(φ−μ_k)ᵀΣ⁻¹(φ−μ_k)` | odległość od klas w embeddingu | Σ⁻¹: 64×64 |
| kNN | `−(1/k)Σᵢ log dᵢ(φ)` | lokalna gęstość w embeddingu | O(N·d) na zapytanie |
| Δ-MDS | `D_MDS(φ; μ^c,Σ^c) − D_MDS(φ; μ^w,Σ^w)` | różnica „poprawny vs błędny” | wymaga held-out |
| Δ-KNN | `D_KNN(φ;A_c) − D_KNN(φ;A_w)` | jak wyżej, bez założeń | wymaga held-out |
| ensemble disagreement | `−mean_{i≠j} JS(pᵢ‖pⱼ)` | spór modeli | M modeli |
| iloraz wiarygodności | `log p̂_c(x) − log p̂_w(x)` | optimum Neymana–Pearsona | model gęstości |

**Co mówi literatura o kolejności.**
- MSP jest mocnym baseline’em, ale sieci ReLU bywają pewne na OOD [Z: Hendrycks i Gimpel 2017; Liu 2020].
- Energy: zwykle lepszy od MSP dla OOD w wizji (FPR95 −18,03 pp na CIFAR-10) [Z: Liu 2020], ale na tekście Heng i Soh dostali energy gorszy od MSP [Z].
- RLog: niezmienny na temperature scaling; na CLIP najlepszy z czystych score’ów logitowych (NAURC 0,200 vs MSP 0,387), na tekście MSP i RLog blisko (0,368 vs 0,376) [Z: Heng i Soh].
- Margin: w LID naturalny, bo typowy błąd jest parowy (`bs`/`hr`, `ms`/`id`, `nb`/`nn`), ale przy naprawdę dwujęzycznym lub mieszanym tekście mały margin może być poprawną informacją, nie błędem.
- MDS/kNN: na obrazach silne [Z: Lee 2018; Sun 2022], na tekście Heng i Soh dostali je na końcu (MDS NAURC 0,739, kNN 0,686 vs MSP 0,368); Δ-wersje poprawiły wynik (Δ-KNN-RLog 0,358) [Z]. Nasz `φ` to dokładnie cecha, na której uczy się MLP, więc MDS jest lepiej dopasowany niż w DistilBERT – to hipoteza do zmierzenia [S].
- Ensemble: precyzja w górę, pokrycie w dół; OpenLID-v3 + GlotLID na ITDI: precyzja 98,47 vs 97,60 / 96,51, recall 68,95 vs 75,15 / 74,22 [Z]. Na krótkich tekstach agreement może odrzucać prawie wszystko [S].
- Iloraz wiarygodności: teoretycznie optymalny selektor [Z: Heng i Soh 2026], ale wymaga oszacowania gęstości `p_c` i `p_w`; przy 100 klasach prościej globalnie niż per klasa.

### 2.3 Zbiór OOD dla LID

OOD w LID nie jest binarne: tekst w języku spoza setki może być wzajemnie zrozumiały z językiem z setki (`nno`/`nb`) albo zupełnie obcy (japoński). Dodatkowo softmax zawsze coś wybierze: język spoza modelu trafia do bliskiego krewnego („out-of-model cousin errors”) [Z: Caswell i in. 2020]. Najstarsze podejście open-set to one-class SVM per język; na 10 językach różnych skryptów dało F = 0,99 [Z: Malmasi 2017] – to łatwe far-OOD, nie kuzyni. Dlatego **warstwy** (tiers), każda raportowana osobno:

- **T0 – ID in-set**: FLORES devtest (raport).
- **T1 – near-OOD, kuzyni (najważniejsza warstwa)**: pary `nno`↔`nb`, warianty `hbs` (`bs`/`hr`/`sr`), `ms`↔`id`, ewentualnie `pt`↔`gl`. Oba kierunki: raz jeden jest ID, raz OOD. 300 zdań na kierunek.
- **T2 – far-OOD, ten sam skrypt**: 15 języków FLORES+ spoza setki, ten sam system pisma (np. inne łacińskie, inne cyrylickie). 300 zdań.
- **T3 – far-OOD, inny skrypt**: 15 języków, inny skrypt. 300 zdań.
- **T4 – nie-język**: kod (Python/JS/C/HTML), URL i e-mail, losowe znaki Unicode, mojibake (latin-1↔UTF-8), tekst binarny, ANTspeak, powtórzony U+FFFD. Po 500 na typ.
- **T5 – domain shift in-set**: CommonLID, linie webowe dla języków z setki, z podziałem na długość.
- **T6 – mieszane i romanizowane**: code-switching i tekst transliterowany (np. hindi/urdu łaciną). 1000 pozycji.

**Jak nie zawyżyć AUROC.**
1. Nie raportuj jednej AUROC po wszystkich warstwach. Podaj per warstwa plus średnią ważoną równo po warstwach, nie po liczbie przykładów.
2. Długość jest confoundem: OOD z FLORES jest długi i czysty, a śmieci często krótkie. Wyrównaj histogram długości (albo raportuj per bin 1–10/11–20/21–50/51–100/101–200/>200 znaków). Dla FLORES używaj tych samych numerów linii dla ID i OOD – są to tłumaczenia tego samego zdania, więc długość i temat są sparowane.
3. Deduplikuj near-duplicates (MinHash) i sprawdź nakładkę n-gramową z danymi treningowymi (word 4-gramy jak GlotLID). Jeśli OOD pochodzi z tego samego źródła co trening (np. kod w negatywach treningowych), wynik jest skażony.
4. Nie dobieraj progów na zbiorze raportowym. `fit_acceptance.py` dzieli negatywy na fit/report przez stabilny hash – zachowaj ten podział.
5. Podaj AUPR z ustaloną częstością (np. 1% OOD) obok AUROC, oraz FPR@95TPR i TPR@1%FPR.
6. Czysty, tłumaczony FLORES z innego skryptu da AUROC ≈ 1 – to nie dowód detektora. Osobno raportuj T2/T4 (trudne) i T3 (łatwe).

### 2.4 „und”: próg, klasa czy strata z abstencją?

Trzy mechanizmy, które często się myli:

1. **Próg na softmax** (obecny release): `und`, gdy `max p < θ`; opcjonalnie per-language i margin floor. GlotLID ma dokładnie taką regułę: `undetermined if max_{l∈B} P_m(l|s) < θ`, inaczej argmax [Z]. LIBE stroi próg na FLORES dev; przy τ = 0,5 pokrycie GlotLID-M na UDHR wynosi 0,806 w open-set i 0,935 w closed-set [Z: LIBE 2026]. Koszt: brak retreningu. Wada: przy pewnym błędzie kuzyna próg nie pomoże – model jest pewny.
2. **Jawna klasa** `und`/`zxx`: GlotLID ma etykiety `und_*`/`zxx_*` [Z: GlotCC]; OpenLID-v3 dodał `zxx_Zxxx` [Z]. Koszt: pełny trening, dodatkowy wiersz wag, zmiana kalibracji wszystkich klas. Ryzyko: klasa zjada masę trudnym przykładom z języków niskoresursowych; prior klasy w treningu ustala operating point, którego nie widać w API.
3. **Strata z abstencją (DAC)**: dodatkowy logit `k+1` i strata
   `L(x) = (1−p_{k+1})(−Σᵢ tᵢ log(pᵢ/(1−p_{k+1}))) + α log(1/(1−p_{k+1}))` [Z: Thulasidasan i in. 2019].
   `α` karze abstencję: duże α → brak abstencji, małe → abstencja na wszystkim. DAC było używane w NLP do selektywnej predykcji [Z: Gu i Hopkins 2023]. Koszt: trening; ryzyko: model abstynuje na trudnych językach, nie na OOD, bo nie widział OOD.

**Co wiadomo.** GlotLID łączy klasę (trening) z progiem (inferencja) – to nie jest „albo-albo” [Z]. OpenLID-v3 pokazał, że rozróżnienie `und` vs `zxx` bywa nieidentyfikowalne [Z]. McLaren i in. dla mowy: modelowanie OOS osobnymi detektorami jest najlepsze, gdy języki OOS nie są znane [Z]. Brak ablacji „z und vs bez und” dla tekstowego LID [LUKA].

**Czysta ablacja (projekt).**
- Cel: rozdzielić „czy OOD informacja pomaga” od „czy retrening klasy pomaga”.
- Warunki stałe: ten sam korpus treningowy, liczba epok, seed(y), architektura; ten sam pool negatywów; ten sam podział fit/report.
- Armie:
  - **A** – baseline 100 klas + obecna polityka (próg).
  - **B** – 100 klas + tania głowa binarna OOD na `φ` (logistic regression), trenowana na tym samym poolu negatywów; próg na głowie. To „virtual und” bez retreningu.
  - **C** – 101 klas (und) z treningiem na poolu; argmax bez progu.
  - **D** – 101 klas + próg na rozkładzie 100 klas (część nie-und).
  - **E** – DAC z `α` wybranym na walidacji.
- Pool negatywów (stały dla B–E): 1/3 śmieci (T4), 1/3 far-OOD (T2/T3), 1/3 kuzyni (T1); połowa fit, połowa report.
- Metryki: in-set macro-F1 (100 klas), coverage@1% risk, OOD AUROC/AUPR/FPR95/TPR@1%FPR per warstwa, AUGRC na mieszance z częstością OOD 1% i 10%, odsetek `und` per język i długość, worst-language recall.
- Reguła decyzji: C wchodzi tylko jeśli TPR@1%FPR ≥ A + 5 pp, macro-F1 ≥ A − 0,3 pp i żaden język nie traci >1 pp recall. D wchodzi nad C, jeśli przy równym pokryciu dodaje ≥2 pp TPR. E nad C, jeśli poprawia AUGRC i nie abstynuje częściej niż o 1 pp na żadnym języku. B wchodzi, jeśli daje ≥70% zysku C przy zerowym retreningu.

### 2.5 Progi per-language i per-length: estymacja, shrinkage, walidacja

**Model.** Dla komórki `c` (język, ewentualnie grupa długości) i progu τ mamy `n_c(τ)` przyjętych i `k_c(τ)` poprawnych. Rodzic `0` to szersza komórka (language×length → language → length → global). Punkt wyjścia: SGR wybiera najniższy próg tak, by z prawdopodobieństwem `1−δ` selektywne ryzyko nie przekroczyło celu [Z: Geifman i El-Yaniv 2017]. Kontekst: cross-domain jest najtrudniejszy, a 1000 instancji na język i 100 znaków wystarcza do solidnego LID [Z: van der Goot 2025].

- **Shrinkage progu**: `τ_c' = (n_c·τ_c + m·τ_0)/(n_c + m)`.
- **Shrinkage precyzji (lepszy)**: prior Beta z średnią `p_0` rodzica i siłą `m`: `a = m·p_0`, `b = m(1−p_0)`; posterior `Beta(k_c + a, n_c − k_c + b)`. Wybierz τ maksymalizujące dolny 5% kwantyl precyzji (albo `E[correct − λ·wrong]`).
- **m**: wybierz z `{25, 50, 100, 200}` cross-fittingiem; raportuj krzywą czułości. `m = 100` oznacza, że komórka z `n = 100` waży pół na pół z rodzicem.

**Minimalne n.**
- Per language: `n ≥ 200` (obecny `min_samples` w `fit_acceptance.py`) [P: repo].
- Language×length: `n ≥ 500`, bo dzielimy jeszcze po długości.
- Uzasadnienie: przy precyzji p = 0,9 SD posterioru Beta wynosi `sqrt(p(1−p)/n)` ≈ 0,021 dla n = 200 i 0,013 dla n = 500 [W].
- Conformal: pokrycie klasy przy n punktach ~ `Beta(n+1−l, l)`, `l = floor((n+1)α)`; przy n = 10 i α = 0,1 to `Beta(10,1)`, czyli 10,7% szansy na pokrycie <80% [Z: Ding 2023]. Praktycznie 100–200 etykiet na język daje SD 0,03/0,02 [Z: Vangala i Navya].

**Walidacja bez overfitu.**
1. Podział po dokumentach/liniach FLORES (wszystkie prefiksy i tłumaczenia jednej linii razem), jak robi `fit_acceptance.py` [P].
2. Wewnętrzne 2-fold cross-fitting do wyboru kandydatów (już jest: `CANDIDATES`).
3. Zewnętrzny test: CommonLID (web) i FLORES devtest (zamrożony, tylko raport).
4. Raport: held-out objective, coverage@1% risk, worst-language coverage, odsetek komórek na fallbacku.
5. Poprawka na wielokrotność: Holm–Bonferroni w rodzinie kandydatów; inaczej traktuj jako exploratory i potwierdź zwycięzcę na świeżym splicie.
6. Reguła: przyjąć tylko przy poprawie held-out objective ≥1% i worst-language coverage ≥+2 pp, bez spadku >1 pp na zewnętrznym teście. Odrzucić, jeśli >20% języków spada na fallback albo któryś język traci >2 pp.

### 2.6 Conformal (Mondrian) dla LID

**Budowa.** Score niezgodności `s(x,y)`; dla LAC `s = 1 − p_y(x)`; dla APS `s = Σ_{y': p_{y'} ≥ p_y} p_{y'}`; RAPS dodaje karę za rozmiar zbioru [Z: Angelopoulos i Bates 2023]. Kwantyl `q̂ = ⌈(n+1)(1−α)⌉/n` z kalibracji. Zbiór `C(x) = {y : s(x,y) ≤ q̂}`.

**Mondrian.** Osobny `q̂_c` dla każdej klasy/języka `c` – gwarancja klasowa: `P(Y∈C | Y=c) ≥ 1−α` przy exchangeability w obrębie klasy [Z: Ding 2023; Vangala i Navya 2026]. Przy `n_c < 1/α − 1` kwantyl to maksimum, więc `C(x)` = wszystkie etykiety; dla α = 0,1 potrzeba `n_c ≥ 9` tylko na formalność, a 100–200 na użyteczny zbiór [W z wzoru].

**Przy 100 klasach.** FLORES dev ma ~997 zdań na język, ale z ~300 artykułów, więc efektywne n jest mniejsze. Przy kalibracji 100–200 zdań na język estymacja kwantyla jest możliwa; przy `n_c` ~10 – nie. Główny problem to efektywność: dla podobnych języków `C(x)` może zawierać wiele etykiet. Rozwiązanie: **clustered conformal** – grupuj klasy o podobnych score’ach (skrypt, rodzina, macierz pomyłek), kalibruj per klaster [Z: Ding 2023]. Gwarancja klasowa w klastrze jest przybliżona; raportuj pokrycie per klasa.

**Co gwarantuje, a co nie.**
- Gwarantuje marginalne lub klasowe pokrycie przy exchangeability, nie warunkowo dla długości, domeny czy konkretnego tekstu [Z].
- Reguła „akceptuj tylko singleton” daje realną gwarancję ryzyka: jeśli zbiór jednoelementowy nie zawiera prawdy, to jest to miscoverage, więc `P(błędna etykieta automatyczna) ≤ α` [W z definicji; Z: Vangala i Navya].
- **Nie wykrywa OOD**: dla tekstu w nieznanym języku prawdziwa etykieta nie należy do rozważanej przestrzeni, więc nie ma czego pokrywać.
- **Domain shift łamie gwarancję.** Tibshirani i in.: nominalne 90% daje 90,2% bez shiftu, 82,2% przy covariate shift; ważona conformal z oracle weights wraca do 90,8% [Z]. Waga `w(x) = p_test(x)/p_cal(x)` jest estymowana logistic regression na [długość, skrypt, domena], ale gwarancja dotyczy marginesu testowego, nie każdego języka.
- **Inne pułapki**: remisy w softmaxie; zaszumione etykiety kalibracji; „und” jako etykieta nie jest poprawną etykietą dla OOD; duże zbiory są bezużyteczne operacyjnie.

## 3) Plan pomiaru

### 3.1 Dokładne score’y (kolejność wykonania)

1. `msp`, `margin_prob`, `rlog`, `neg_entropy`, `energy` – zero treningu, z logitów.
2. `mds`, `knn` – z `φ`; statystyki klasowe z treningu (albo z fit-half walidacji), kowariancja ze shrinkage (Ledoit–Wolf), `k ∈ {10, 25, 50}`.
3. `delta_mds`, `delta_knn` – statystyki `A_c`/`A_w` z fit-half; to wersje „ilorazu wiarygodności” bez modelu gęstości.
4. `lr_score` – logistic regression na `[φ, msp, rlog, margin]` przewidująca poprawność, cross-fitted; to praktyczna aproksymacja `p_c/p_w`.
5. `ensemble_disagreement` – tylko jeśli są ≥3 checkpointy; inaczej pomiń i zapisz „brak”.
6. `ood_head` – logistic regression ID vs OOD na `φ` (armia B z §2.4); trenowana wyłącznie na poolu fit.

### 3.2 Zbiory i podziały

- **Fit**: FLORES dev (połowa linii), pool negatywów fit-half, CommonLID-fit (jeśli licencja pozwala).
- **Report ID**: FLORES devtest (zamrożony), druga połowa FLORES dev, CommonLID-report.
- **Report OOD**: T1–T4, T6 z §2.3.
- **Zakaz**: nie licz statystyk MDS/kNN na zdaniach, na których potem raportujesz; nie wybieraj progów na T1–T4.

### 3.3 Metryki (komplet)

- Selektywne: AURC, AUGRC, NAURC, `R@c` dla `c ∈ {0,5; 0,8; 0,9; 0,95; 0,97; 0,99}`, `C@r` dla `r ∈ {0,5%; 1%; 2%}`, per długość i per język.
- OOD: AUROC, AUPR (przy 1% i 10% OOD), FPR@95TPR, TPR@1%FPR, detection error, per warstwa T1–T4.
- Mieszanka: AUGRC z wagą OOD 1% i 10%, precision przy tych częstościach.
- Zgodność: pokrycie nominalne vs empiryczne, średni rozmiar zbioru, singleton rate, ryzyko singletonów.
- Kalibracja (diagnostyka, nie decyzja): ECE/ACE/TACE, Brier, NLL.

### 3.4 Pseudokod

```python
# 1. Policz raz i zapisz: logity, phi, metadane (język gold, długość, grupa/dokument)
for text in fit + report_id + report_ood:
    z[text]  = model.logits(text)          # 100
    phi[text]= mean_embedding(text)        # przed MLP
    meta[text] = (gold, n_chars, cluster_id, tier)

# 2. Score'y: wyższy = pewniejszy
s["msp"]      = softmax(z / T)[top1]
s["margin"]   = p[top1] - p[top2]
s["rlog"]     = z[top1] - z[top2]
s["neg_ent"]  = -sum(p * log(p))
s["energy"]   = logsumexp(z)
s["mds"]      = max_k(-mahalanobis(phi, mu[k], Sigma))
s["knn"]      = -mean(log(dist_to_k_nearest(phi, train_phi, k)))
s["delta_knn"]= knn_score(phi, A_correct) - knn_score(phi, A_wrong)
# parametry powyżej: tylko z fit-half

# 3. Krzywe i metryki (tie-aware)
for dataset, tier in groups:
    for score in s:
        order = stable_sort_desc(s[score])
        blocks = merge_equal_scores(order)          # (b, e) na blok
        R = selective_risk(blocks); G = generalized_risk(blocks)
        out[dataset, tier, score] = {
            "AURC": integrate(R), "AUGRC": integrate(G),
            "NAURC": (AURC - AURC_star) / (R_full - AURC_star),
            "R@90": R_at(0.90), "C@1%": coverage_at(0.01),
            "AUROC_ood": auroc(s[score][id], s[score][ood]),
            "FPR95": fpr_at_tpr95(...), "TPR@1FPR": tpr_at_fpr01(...)}

# 4. Sparowany bootstrap po klastrach (dokument/linia FLORES)
for b in range(B):                                  # B = 2000, finalnie 1e4 (p-value: 1e4–1e6)
    clusters_b = resample_with_replacement(clusters)
    for score in s:
        M[b, score] = metric_on(clusters_b, score)  # te same indeksy dla wszystkich score'ów
    delta[b] = M[b, "new"] - M[b, "baseline"]
CI = percentile(delta, [2.5, 97.5])
P_better = mean(delta > 0)

# 5. Wiele porównań
family = ["msp", "margin", "rlog", "neg_ent", "energy", "mds", "knn", "delta_knn"]
p_holm = holm(paired_bootstrap_pvalue(delta))
# B dobierz tak, by p-value przy granicy 0,05 było stabilne: 1e4–1e6 [Z: Berg-Kirkpatrick 2012]
```

### 3.5 Reguły decyzyjne

**Score (zastąpić obecny margin+cutoff):**
- Przyjmij nowy score, jeśli: AUGRC poprawia się ≥2% względnie na ≥2 z 3 benchmarków (FLORES devtest, CommonLID, mieszanka OOD), sparowane 95% CI różnicy wyklucza 0, `P(better) ≥ 0,75`, a worst-language `R@90` nie pogarsza się >1 pp.
- Odrzuć, jeśli poprawa znika po normalizacji NAURC albo jeśli score jest gorszy od MSP na 2 benchmarkach.
- Zawsze zostaw MSP jako fallback.

**OOD:**
- Jeśli najlepszy score ma AUROC < 0,80 na T1 (kuzyni) albo ≤ MSP, to nie ma detektora OOD → nie dodawaj klasy `und` treningowej; pozostaje próg.
- Osobny próg OOD i osobny próg pomyłki tylko jeśli połączony score poprawia AUGRC ≥1% (teoria: optimum to kombinacja liniowa [Z: Franc 2023]).

**„und”:**
- Reguła z §2.4; dodatkowo: jeśli klasa `und` ma na in-set > 1,5× większy odsetek niż obecna abstencja przy równym ryzyku, odrzuć.

**Progi per-language/per-length:**
- Reguła z §2.5; dodatkowo odrzuć, jeśli którykolwiek język z `n ≥ 200` dostaje próg gorszy niż globalny na zewnętrznym teście.

**Conformal:**
- Utrzymaj jako diagnostykę.
- Jako politykę przyjmij tylko jeśli przy α = 0,10 deferral ≤ 3,30% dla pełnego tekstu (zachowanie obecnego pokrycia 96,70% [P]) albo ≤ 18,36% dla ≤20 znaków [P], a worst-language coverage poprawia się ≥10 pp.
- W przeciwnym razie wróć do progów kosztowych.

## 4) Luki i sprzeczności

- **SPRZECZNOŚĆ: „progi per-language zawsze lepsze”.** FineWeb2: heurystyka `Med−σ` zawodzi dla Chinese i Hindi [Z]. Vangala i Navya: per-language conformal sprowadza wszystkie języki do 89–91% [Z]. Obie prawdy: heurystyka na rozkładzie pewności ≠ kalibracja z celem pokrycia i wystarczającym n.
- **SPRZECZNOŚĆ: „klasa und pomaga”.** GlotLID i OpenLID-v3 jej używają [Z], ale nie ma ablacji, a OpenLID-v3 scalił `und`/`zxx`, bo różnica była nieidentyfikowalna [Z]. Możliwe, że pomaga na śmieciach, a szkodzi na rzadkich językach.
- **SPRZECZNOŚĆ: „energy bije MSP”.** Liu 2020: tak, dla wizji [Z]. Heng i Soh na tekście: nie (NAURC 0,397 vs 0,368) [Z]. Zależy od modelu i danych.
- **SPRZECZNOŚĆ: „kalibracja poprawia decyzje”.** Guo 2017: temperature scaling świetnie poprawia ECE [Z], ale nie zmienia argmax, więc nie poprawia rankingu selektywnego [W]. To różne cele: wartości prawdopodobieństw vs kolejność predykcji.
- **SPRZECZNOŚĆ: „AUROC ≈ 1 znaczy dobry detektor OOD”.** Preprint Mishry (Hybrid Reliability Scoring, 2025) raportuje near-perfect AUROC na niewidzianych językach [Z: preprint, nierecenzowany]. OpenOOD i realny benchmark pokazują, że near-OOD jest znacznie trudniejsze [Z]. Najprawdopodobniej tam OOD był daleki (inny skrypt/domena).
- **LUKA 1:** brak wspólnego benchmarku selektywnego LID i brak pracy conformal dla LID.
- **LUKA 2:** brak kontrolowanej ablacji „und jako klasa” dla tekstowego LID.
- **LUKA 3:** brak badań per-length thresholds; nasz podział short/long to >3 słowa lub ≥8 CJK [P: repo], a nie długość znakowa – trzeba je rozdzielić w pomiarze.
- **LUKA 4:** „und” w macro-F1 nie ma ustalonej definicji; raportuj macro-F1 po 100 klasach na in-set i osobno metryki abstencji.

## 5) Źródła

1. Traub, J., Bungert, T. J., Lüth, C. T., Baumgartner, M., Maier-Hein, K. H., Maier-Hein, L., Jäger, P. F. (2024). *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*. NeurIPS 2024. https://arxiv.org/abs/2407.01032
2. Heng, A., Soh, H. (2026). *Know When to Abstain: Optimal Selective Classification with Likelihood Ratios*. ICLR 2026. https://arxiv.org/abs/2505.15008
3. Cattelan, L. F. P., Silva, D. (2023). *How to Fix a Broken Confidence Estimator: Evaluating Post-hoc Methods for Selective Classification with Deep Neural Networks*. https://arxiv.org/abs/2305.15508
4. Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I., Tibshirani, R. J. (2023). *Class-Conditional Conformal Prediction with Many Classes*. NeurIPS 2023. https://arxiv.org/abs/2306.09335
5. Liu, W., Wang, X., Owens, J. D., Li, Y. (2020). *Energy-based Out-of-distribution Detection*. NeurIPS 2020. https://arxiv.org/abs/2010.03759
6. Franc, V., Prusa, D., Paplham, J. (2023). *Reject option models comprising out-of-distribution detection*. https://arxiv.org/abs/2307.05199
7. McLaren, M., Ferrer, L., Castan, D., Lawson, A. (2017). *Calibration Approaches for Language Detection*. Interspeech 2017, 2804–2808. https://www.isca-archive.org/interspeech_2017/mclaren17_interspeech.html
8. Kargaran, A. H., Imani, A., Yvon, F., Schütze, H. (2023). *GlotLID: Language Identification for Low-Resource Languages*. Findings of EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410.pdf
9. Kargaran, A. H. et al. (2024). *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages*. NeurIPS 2024 D&B. https://arxiv.org/abs/2410.23825
10. Fedorova, M., Arefyev, N., Buljan, M., Helcl, J., Oepen, S., Rønningstad, E., Scherrer, Y. (2026). *OpenLID-v3: Improving the Precision of Closely Related Language Identification – An Experience Report*. VarDial 2026. https://arxiv.org/abs/2602.13139
11. Penedo, G. et al. (2025). *FineWeb2: One Pipeline to Scale Them All – Adapting Pre-Training Data Processing to Every Language*. https://arxiv.org/abs/2506.20920
12. Vangala, B. P., Navya, V. (2026). *One Threshold Does Not Fit All Languages: Language-Conditional Deferral for Reliable and Efficient Low-Resource Text Classification*. NeurIPS 2026 GlobalSouthAI. https://arxiv.org/abs/2609.37861
13. Tibshirani, R. J., Barber, R. F., Candès, E. J., Ramdas, A. (2019). *Conformal Prediction Under Covariate Shift*. NeurIPS 2019. https://arxiv.org/abs/1904.06019
14. Yang, J. et al. (2022). *OpenOOD: Benchmarking Generalized Out-of-Distribution Detection*. NeurIPS 2022 D&B. https://arxiv.org/abs/2210.07242
15. Ortiz Suarez, P., Burchell, L. et al. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data*. ACL 2026. https://arxiv.org/abs/2601.18026
16. van der Goot, R. (2025). *Identifying Open Challenges in Language Identification*. ACL 2025. https://aclanthology.org/2025.acl-long.891/
17. Tripodi, R. (2026). *Representation Learning Enables Language Identification in Zero- and Few-Shot Settings* (LIBE). TACL 14:2555–2573. https://aclanthology.org/2026.tacl-1.118/
18. Malmasi, S. (2017). *Open-Set Language Identification*. https://arxiv.org/abs/1707.04817
19. Mishra, V. (2025). *Hybrid Reliability Scoring for Open-Set Language Identification*. Preprint. https://doi.org/10.5281/zenodo.17401346
20. Recalcati, P., Garcea, F., Piano, L., Lamberti, F., Morra, L. (2024). *Toward a Realistic Benchmark for Out-of-Distribution Detection*. arXiv:2404.10474 (DSAA 2023). https://arxiv.org/abs/2404.10474
21. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017. https://arxiv.org/abs/1706.04599
22. Geifman, Y., El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks*. NeurIPS 2017. https://arxiv.org/abs/1705.08500
23. Hendrycks, D., Gimpel, K. (2017). *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*. ICLR 2017. https://arxiv.org/abs/1610.02136
24. Lee, K., Lee, K., Lee, H., Shin, J. (2018). *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*. NeurIPS 2018. https://arxiv.org/abs/1807.03888
25. Sun, Y., Ming, Y., Zhu, X., Li, Y. (2022). *Out-of-Distribution Detection with Deep Nearest Neighbors*. ICML 2022. https://arxiv.org/abs/2204.06507
26. Angelopoulos, A. N., Bates, S. (2023). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. https://arxiv.org/abs/2107.07511
27. Thulasidasan, S., Bhattacharya, T., Bilmes, J., Chennupati, G., Mohd-Yusof, J. (2019). *Combating Label Noise in Deep Learning Using Abstention*. ICML 2019. https://arxiv.org/abs/1905.10964
28. Gu, Z., Hopkins, M. (2023). *On the Evaluation of Neural Selective Prediction Methods for Natural Language Processing*. ACL 2023. https://aclanthology.org/2023.acl-long.437.pdf
29. Caswell, I., Breiner, T., van Esch, D., Bapna, A. (2020). *Language ID in the Wild: Unexpected Challenges on the Path to a Thousand-Language Web Text Corpus*. COLING 2020. https://aclanthology.org/2020.coling-main.579
30. Berg-Kirkpatrick, T., Burkett, D., Klein, D. (2012). *An Empirical Investigation of Statistical Significance in NLP*. EMNLP 2012. https://aclanthology.org/D12-1091/
31. Fedorova, M., Frydenberg, J. S., Handford, V., Langø, V. O. C., Willoch, S. H., Midtgaard, M. L., Scherrer, Y., Mæhlum, P., Samuel, D. (2025). *Multi-label Scandinavian Language Identification (SLIDE)*. arXiv:2502.06692. https://arxiv.org/abs/2502.06692
