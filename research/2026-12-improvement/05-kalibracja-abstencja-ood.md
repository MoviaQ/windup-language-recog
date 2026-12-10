# 05 - Kalibracja, abstencja, selektywna predykcja i OOD

> Synteza raportów `raw/05-kalibracja-i-abstencja.md` i `raw/w2-03-kalibracja-ood-spec.md`.

## 1. Krótka odpowiedź

1. **Kalibracja ≠ selektywność.** Temperature scaling poprawia ECE (CIFAR-100:
   16,53% → 1,26%), ale nie zmienia argmax, więc nie poprawia rankingu
   selektywnego. W klasyfikacji ticketów izotoniczna kalibracja ścięła ECE
   o 86-98%, a AUROC zmienił się ≤0,007, AURC bez spójnej poprawy. Bramkę
   `und` oceniaj przez AUGRC/AURC i risk@coverage, nie przez ECE.
2. **AUGRC ma być metryką główną, AURC pomocniczą.** Traub i in. (2024)
   pokazują, że AUGRC zmienia ranking top-3 metod na 5 z 6 zbiorów względem
   AURC. AURC nadmiernie waży błędy przy wysokiej pewności; przy skrzyżowanych
   krzywych jedna liczba ukrywa, gdzie system jest lepszy.
3. **Przy stałym klasyfikatorze AUGRC to przebrana AUROC_f.** Zachodzi
   `AUGRC = (1-AUROC_f)·a(1-a) + ½(1-a)²`, gdzie `a` to accuracy. Skoro `a`
   jest stałe, AUGRC porządkuje score'y dokładnie jak AUROC_f - dlatego
   raportuj oba.
4. **Nie ma opublikowanego rankingu score'ów pewności dla LID.** SLIDE pisze,
   że nie ma progu, który konsekwentnie poprawia wyniki; GlotLID ma prawie
   idealny reliability diagram in-domain, ale gorszy przy niskiej pewności.
   Zmierz wszystkie tanie score'y na tym samym modelu, nie wybieraj zwycięzcy
   z literatury.
5. **Energy nie zawsze bije MSP.** W wizji: FPR@95 niższy o 18,03 pp na
   CIFAR-10. W tekście (DistilBERT, Amazon Reviews): NAURC energy 0,397 vs MSP
   0,368 - energy gorszy.
6. **OOD trzeba mierzyć warstwami.** Kuzyni (`nno` vs `nb`, `hbs`, `ms`/`id`)
   są znacznie trudniejsi niż dalekie języki i śmieci. Jedna AUROC po
   wszystkich warstwach jest bezużyteczna.
7. **Progi per język mają sens, ale kosztują pokrycie.** Przy jednym progu
   pooled pokrycie dla tureckich języków spada do 77-84%;
   progi per-language sprowadzają je do 89-91% bez retreningu, ale deferral
   rośnie do 43% dla Somali i >80% dla amharskiego/tsonga. 100-200 etykiet
   na język wystarcza (SD pokrycia ~0,03 przy n=100).
8. **Heurystyka per-language nie jest gwarancją.** FineWeb2 używa
   `max{0,3, min{0,9, Med(X) - σ(X)}}`; trafia w najlepszy zakres dla 7 z 9
   języków canary, ale nie dla chińskiego (0,7415 vs wymagane 0,895-0,937)
   i hindi (0,6827 vs 0,483-0,557).
9. **Klasa `und` nie ma kontrolowanej ablacji.** GlotLID trenuje 157 etykiet
   `und_<skrypt>` i 3 `zxx_*`, ale przy inferencji i tak stosuje próg softmax.
   OpenLID-v3 dodał `zxx_Zxxx` i scalił `und`/`zxx`, bo walidacja ich nie
   rozróżniała. Możliwe, że klasa pomaga na śmieciach, a szkodzi rzadkim
   językom - nie wiadomo, póki nie zmierzymy.
10. **Conformal daje gwarancję tylko marginalną (lub klasową przy Mondrian)**
    i nie wykrywa OOD. Domain shift łamie gwarancję: nominalne 90% daje 82,2%
    przy covariate shift (Tibshirani 2019).

## 2. Definicje, które trzeba rozróżniać

- **Pokrycie** `φ(τ) = (1/N) Σ 1[s_i ≥ τ]`.
- **Selektywne ryzyko** `R(τ) = Σ e_i·1[s_i ≥ τ] / Σ 1[s_i ≥ τ]`.
- **Ryzyko uogólnione** `G(τ) = φ(τ)·R(τ)`.
- **AURC** `= ∫ R(φ) dφ`; **AUGRC** `= ∫ φ·R(φ) dφ`; **NAURC**
  `= (AURC - AURC*)/(R(f) - AURC*)`.
- **risk@coverage c** i **coverage@risk r** - operacyjne punkty na krzywej.

Kiedy która myli:
- AURC: zdominowane przez kilka pewnych błędów; nie porównuj między modelami
  o różnej accuracy (do tego NAURC).
- AUGRC: przy stałym klasyfikatorze to funkcja AUROC_f, nie niezależny dowód.
- risk@coverage: zależy od wybranego punktu - raportuj kilka (90/95/97/99%)
  albo całą krzywą.
- AUROC OOD: niezależna od częstości, ale nieoperacyjna; AUPR zależy od
  częstości, więc podaj proporcję ID:OOD; FPR@95TPR i TPR@1%FPR są operacyjne,
  ale mierzą różne strony kompromisu.

**Remisy.** Nigdy nie łam remisu indeksem. Scal równe score'y w blok `(b, e)`
i licz AUGRC dokładnie: wkład bloku `= (b/N²)(E + e/2)`, gdzie `E` to błędy
przed blokiem. Inaczej wynik zależy od kolejności wierszy w pliku.

## 3. Score'y do przetestowania

| score | wzór | co mierzy | koszt |
|---|---|---|---|
| MSP | `p_(1)` | pewność top-1 | 0 |
| margin prob. | `p_(1) - p_(2)` | separacja dwóch najlepszych | 0 |
| RLog | `z_(1) - z_(2)` | jak wyżej bez softmaxu; odporny na temperature | 0 |
| entropia | `-Σ p log p` | niepewność całego rozkładu | 0 |
| energy | `logsumexp(z)` | zgodna z gęstością, używa wszystkich logitów | 0 |
| Mahalanobis (MDS) | `max_k -(φ-μ_k)ᵀΣ⁻¹(φ-μ_k)` | odległość od klas w embeddingu | Σ⁻¹ 64×64 |
| kNN | `-(1/k)Σ log d_i(φ)` | lokalna gęstość | O(N·d) |
| Δ-MDS / Δ-kNN | różnica „poprawny vs błędny" | wersja ilorazu wiarygodności | held-out |
| ensemble disagreement | `-mean JS(p_i‖p_j)` | spór modeli | M modeli |
| iloraz wiarygodności | `log p̂_c - log p̂_w` | optimum Neymana-Pearsona | model gęstości |

Literatura o kolejności: MSP to mocny baseline; RLog jest niezmienny na
temperature scaling i na CLIP był najlepszy z czystych score'ów logitowych
(NAURC 0,200 vs MSP 0,387), na tekście MSP i RLog blisko (0,368 vs 0,376);
MDS/kNN na tekstach wypadły słabo (NAURC 0,739 / 0,686), ale ich Δ-wersje
poprawiły wynik (Δ-KNN-RLog 0,358). Nasze `φ` to dokładnie cecha, na której
uczy się MLP, więc MDS może być lepiej dopasowany niż w DistilBERT - to
hipoteza do zmierzenia, nie fakt.

## 4. Zbiór OOD dla LID - warstwy

OOD w LID nie jest binarne. Ten sam tekst może być wzajemnie zrozumiały
(`nno`/`nb`) albo zupełnie obcy. Softmax zawsze coś wybierze, więc język spoza
modelu trafia do bliskiego krewnego („out-of-model cousin errors").

- **T0 - ID in-set:** FLORES devtest (tylko raport).
- **T1 - near-OOD, kuzyni (najważniejsza):** `nno`↔`nb`, warianty `hbs`,
  `ms`↔`id`, ewentualnie `pt`↔`gl`; 300 zdań na kierunek.
- **T2 - far-OOD, ten sam skrypt:** 15 języków FLORES+ spoza setki.
- **T3 - far-OOD, inny skrypt:** 15 języków.
- **T4 - nie-język:** kod, URL/e-mail, losowe znaki Unicode, mojibake,
  tekst binarny, ANTspeak, powtórzony U+FFFD; po 500 na typ.
- **T5 - domain shift in-set:** CommonLID, linie webowe dla języków z setki.
- **T6 - mieszane i romanizowane:** code-switching, transliteracja.

**Jak nie zawyżyć AUROC:**
1. Raportuj per warstwa, nie jedną AUROC; średnia ważona równo po warstwach.
2. Wyrównaj długość (histogram albo biny 1-10/11-20/21-50/51-100/101-200/>200).
   Dla FLORES użyj tych samych numerów linii dla ID i OOD - to tłumaczenia
   tego samego zdania.
3. Deduplikuj MinHash i sprawdź nakładkę 4-gramową z treningiem.
4. Nie dobieraj progów na zbiorze raportowym; `fit_acceptance.py` dzieli
   negatywy stabilnym hashem - zachowaj ten podział.
5. Podaj AUPR przy ustalonej częstości OOD (1% i 10%), FPR@95TPR, TPR@1%FPR.
6. Czysty FLORES w innym skrypcie da AUROC≈1 - to nie dowód detektora.
   Osobno raportuj T2/T4 (trudne) i T3 (łatwe).

## 5. „und": próg, klasa czy strata z abstencją

Trzy mechanizmy, które często się myli:

1. **Próg na softmax** (obecny release): `und`, gdy `max p < θ`; opcjonalnie
   per-language i margin floor. Koszt: zero retreningu. Wada: przy pewnym
   błędzie kuzyna próg nie pomoże - model jest pewny.
2. **Jawna klasa** `und`/`zxx`: koszt pełnego treningu, dodatkowego wiersza wag,
   zmiany kalibracji wszystkich klas. Ryzyko: klasa zjada masę trudnych
   przykładów z języków niskich zasobów; prior klasy ustala operating point,
   którego nie widać w API.
3. **Strata z abstencją (DAC)**: dodatkowy logit `k+1` i strata ważona `α`.
   Duże α → brak abstencji, małe → abstencja na wszystkim. Ryzyko: model
   abstynuje na trudnych językach, nie na OOD, bo OOD nie widział.

**Czysta ablacja (5 armii, ten sam korpus, seed, pool negatywów):**
A = baseline 100 klas + próg; B = 100 klas + binarna głowa OOD na `φ`
(logistic regression); C = 101 klas (`und`) bez progu; D = 101 klas + próg na
części nie-`und`; E = DAC.
Pool negatywów: 1/3 śmieci (T4), 1/3 far-OOD (T2/T3), 1/3 kuzyni (T1);
połowa fit, połowa report.

Reguły decyzji:
- C wchodzi tylko jeśli TPR@1%FPR ≥ A + 5 pp, macro-F1 ≥ A - 0,3 pp i żaden
  język nie traci >1 pp recall.
- D nad C, jeśli przy równym pokryciu dodaje ≥2 pp TPR.
- E nad C, jeśli poprawia AUGRC i nie abstynuje częściej niż o 1 pp na żadnym
  języku.
- B wchodzi, jeśli daje ≥70% zysku C przy zerowym retreningu.

## 6. Progi per język i per długość

**Shrinkage precyzji (lepszy niż shrinkage progu).** Prior Beta ze średnią
`p_0` rodzica i siłą `m`: `a = m·p_0`, `b = m(1-p_0)`; posterior
`Beta(k_c + a, n_c - k_c + b)`. Wybierz próg maksymalizujący dolny 5% kwantyl
precyzji (albo `E[correct - λ·wrong]`). `m` wybierz z `{25, 50, 100, 200}`
cross-fittingiem.

**Minimalne n:** per język ≥200 (obecny `min_samples`), language×length ≥500.
Uzasadnienie: przy precyzji 0,9 SD posterioru to ok. 0,021 dla n=200 i 0,013
dla n=500.

**Walidacja bez overfitu:** podział po dokumentach (wszystkie prefiksy jednej
linii razem), 2-fold cross-fitting kandydatów, zewnętrzny test na CommonLID
i zamrożonym FLORES devtest, Holm-Bonferroni w rodzinie kandydatów.
Reguła: przyjąć tylko przy poprawie held-out objective ≥1% i worst-language
coverage ≥+2 pp, bez spadku >1 pp na zewnętrznym teście. Odrzucić, jeśli >20%
języków spada na fallback albo któryś traci >2 pp.

## 7. Conformal

- **Split conformal:** `q̂ = ⌈(n+1)(1-α)⌉/n`; zbiór `C(x) = {y: s(x,y) ≤ q̂}`.
  Gwarancja marginalna przy wymienialności.
- **Mondrian (klasowy):** osobny `q̂_c` per język. Przy `n_c < 1/α - 1`
  kwantyl to maksimum, więc zbiór = wszystkie etykiety. Dla α=0,10 formalnie
  wystarczy `n_c ≥ 9`, użytecznie 100-200.
- **Przy 100 klasach:** efektywne n jest mniejsze niż liczba zdań, bo pochodzą
  z ~300 artykułów. Rozwiązanie: clustered conformal - grupuj klasy o podobnych
  score'ach (skrypt, rodzina, macierz pomyłek).
- **Co gwarantuje:** pokrycie marginalne lub klasowe przy wymienialności.
  Nie warunkowe dla długości, domeny czy tekstu. **Nie wykrywa OOD.**
- **Reguła „akceptuj tylko singleton"** daje realną gwarancję ryzyka:
  `P(błędna etykieta automatyczna) ≤ α`.
- **Domain shift łamie gwarancję:** nominalne 90% → 90,2% bez shiftu, 82,2%
  przy covariate shift; ważona conformal z oracle weights wraca do 90,8%.

**Reguła przyjęcia:** tylko jeśli przy α=0,10 deferral ≤3,30% dla pełnego tekstu
(zachowanie obecnego pokrycia 96,70%) albo ≤18,36% dla ≤20 znaków, a
worst-language coverage poprawia się ≥10 pp. Inaczej wracamy do progów
kosztowych.

## 8. Plan pomiaru - kolejność

1. **Audyt score'ów (1-2 dni, bez treningu).** MSP, margin, RLog, entropia,
   energy na zamrożonych logitach FLORES devtest + CommonLID. Metryki: AUGRC
   (główna), AURC, NAURC, R@90/95/97, C@1%, per długość i per język,
   sparowany bootstrap po dokumentach, Holm.
   Porażka: żaden score nie poprawia AUGRC o >2% względnie na dwóch benchmarkach.
2. **Audyt kalibracji i transferu temperatury (godziny).** ECE/ACE/TACE,
   classwise-ECE, Brier, NLL przed i po TS; sprawdź, czy temperatura z FLORES
   dev poprawia NLL na devtest i CommonLID.
   Porażka: TS z dev nie poprawia NLL/ECE na devtest → nie używać TS do bramki.
3. **Benchmark OOD (2-3 dni).** T1-T4, T6; AUROC/AUPR/FPR95/TPR@1%FPR per
   warstwa; MDS/kNN/Δ na `φ`; głowa binarna.
   Porażka: najlepszy score ma AUROC <0,80 na T1 albo ≤ MSP → brak detektora
   OOD; nie dodawać klasy `und` treningowej.
4. **Ablacja `und` (5 armii, pełny trening).** Reguły z sekcji 5.
5. **Progi per-language/per-length z shrinkage.** Reguły z sekcji 6.
6. **Conformal (Mondrian / clustered) jako diagnostyka.** Reguła z sekcji 7.
7. **Double-score reject (OOD + pomyłka).** Tylko jeśli po 3 i 5 połączony
   score poprawia AUGRC ≥1% (teoria: optimum to kombinacja liniowa).
8. **Ensemble disagreement** tylko jeśli są ≥3 checkpointy.

## 9. Co robią inne projekty

- **FineWeb2:** próg per język `clip(median-σ, 0,3, 0,9)` + filtr listowy dla
  niskich zasobów.
- **Caswell i in.:** listy słów o regulowanej precyzji + semi-supervised LID;
  mediana precyzji 5,5% → 71,2%.
- **GlotLID:** próg 0,3/0,5 zamiast klasy `und`; szerokie pokrycie języków
  zmniejsza błędy „kuzynów".
- **OpenLID-v3:** klasa `zxx` + ensemble top-1; ensemble wybrano do HPLT 4.0
  mimo spadku pokrycia, bo FPR był najważniejszy.
- **fastText:** brak abstencji; próg jest częścią pipeline'u, nie modelu.

## 10. Sprzeczności

- **„Progi per-language zawsze lepsze":** FineWeb2 heurystyka zawodzi na
  chińskim i hindi; Vangala i Navya per-language conformal sprowadza wszystkie
  języki do 89-91%. Obie prawdy: heurystyka na rozkładzie pewności ≠
  kalibracja z celem pokrycia i wystarczającym n.
- **„Klasa und pomaga":** GlotLID i OpenLID-v3 jej używają, ale nie ma
  ablacji, a OpenLID-v3 scalił `und`/`zxx`, bo różnica była nieidentyfikowalna.
- **„Energy bije MSP":** w wizji tak, w tekście nie.
- **„Kalibracja poprawia decyzje":** TS poprawia ECE, ale nie zmienia argmax,
  więc nie poprawia rankingu selektywnego. To różne cele.
- **„AUROC≈1 = dobry detektor":** preprint raportuje near-perfect AUROC na
  niewidzianych językach, ale OpenOOD pokazuje, że near-OOD jest znacznie
  trudniejsze - najpewniej tam OOD było dalekie (inny skrypt/domena).

## 11. Luki

- Brak wspólnego benchmarku selektywnego LID i brak pracy conformal dla LID.
- Brak kontrolowanej ablacji „und jako klasa" dla tekstowego LID.
- Brak badań per-length thresholds; nasz podział short/long to >3 słowa lub
  ≥8 znaków CJK - nie długość znakowa - trzeba je rozdzielić w pomiarze.
- „und" w macro-F1 nie ma ustalonej definicji; raportuj macro-F1 po 100 klasach
  na in-set i osobno metryki abstencji.

## 12. Źródła (wybrane, sprawdzone)

1. Traub i in. *Overcoming Common Flaws in the Evaluation of Selective Classification Systems.* NeurIPS 2024. https://arxiv.org/abs/2407.01032
2. Heng, Soh. *Know When to Abstain: Optimal Selective Classification with Likelihood Ratios.* ICLR 2026. https://arxiv.org/abs/2505.15008
3. Guo i in. *On Calibration of Modern Neural Networks.* ICML 2017. https://arxiv.org/abs/1706.04599
4. Geifman, El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017. https://arxiv.org/abs/1705.08500
5. Liu i in. *Energy-based Out-of-distribution Detection.* NeurIPS 2020. https://arxiv.org/abs/2010.03759
6. Ding i in. *Class-Conditional Conformal Prediction with Many Classes.* NeurIPS 2023. https://arxiv.org/abs/2306.09335
7. Tibshirani i in. *Conformal Prediction Under Covariate Shift.* NeurIPS 2019. https://arxiv.org/abs/1904.06019
8. Franc i in. *Reject option models comprising out-of-distribution detection.* 2023. https://arxiv.org/abs/2307.05199
9. McLaren i in. *Calibration Approaches for Language Detection.* Interspeech 2017. https://www.isca-archive.org/interspeech_2017/mclaren17_interspeech.html
10. Penedo i in. *FineWeb2.* 2025. https://arxiv.org/abs/2506.20920
11. Vangala, Navya. *One Threshold Does Not Fit All Languages.* NeurIPS 2026 GlobalSouthAI. https://arxiv.org/abs/2609.37861
12. Kargaran i in. *GlotLID.* Findings EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410
13. Fedorova i in. *OpenLID-v3.* VarDial 2026. https://arxiv.org/abs/2602.13139
14. Caswell i in. *Language ID in the Wild.* COLING 2020. https://aclanthology.org/2020.coling-main.579
