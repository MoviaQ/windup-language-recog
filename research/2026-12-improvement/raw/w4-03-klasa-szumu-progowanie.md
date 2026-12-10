# W4-3 – Klasa szumu i tryby progowania: co wiadomo, co mierzyć, co trenować

Data: 2026-12-10. Projekt: Wind-Up Language Recognition (v23, 100 kodów, 8,3 MB int8, numpy). Konwencja: **[Z]** publikacja/karta, **[P]** projekt z briefu, **[W]** arytmetyka własna, **[S]** hipoteza.

## 1) Wnioski

1. **Szum w webie to nie przypadek brzegowy.** mC4 ma 11,40% treści niejęzykowej i 15,98% złego języka, CCAligned 31,42% niejęzykowej [Z: Kreutzer i in. 2022]. To uzasadnia pomiar, nie rozstrzyga o trenowaniu klasy.

2. **GlotLID inwestuje w odrzucanie ogromne dane, a i tak decyduje progiem softmax.** W v3 jest 157 etykiet `und_*` po 100 tys. linii = 15,7 mln [Z: GlotCC §2.1.2; languages-v3.md; W]. W tabeli per-label `zxx_Latn` ma 672 481 linii, `zxx_Zzzz` 100 602, `zxx_Arab` 1 448 – Latin noise dominuje 465× [Z; W]. Mimo to przy inferencji działa próg na softmax [Z: Kargaran i in. 2023].

3. **Klasa szumu GlotLID nie jest czysta.** `zxx_Latn`: precision 0,800 (v3) i 0,680 (v4), recall 0,998/0,985 [Z: languages-v3.md/v4.md] – 20–32% predykcji „to nie język” to język [W: 1−precision]. Nowe `zxx_Code` (F1 0,972), `zxx_Zmth` (0,985) i `zxx_Zsym` (0,954) są lepsze, ale `zxx_Latn` pozostaje workiem.

4. **OpenLID-v3 pokazuje koszt klasy zxx w produkcji.** `und_*` i `zxx_*` z GlotLID trafiły do jednej klasy `zxx_Zxxx`; autorzy scalili je, bo walidacja nie miała takiej klasy, a przy ręcznej inspekcji wybór między `und` i `zxx` był losowy [Z: Fedorova i in. 2026]. W ewaluacji ITDI (Ligurian/Venetian/Friulian) `zxx_Zxxx` jest trzecią najczęstszą predykcją OpenLID-v3, a niesgramatyczny BCS najczęściej dostaje `zxx_Zxxx` [Z]. To dosłownie „trash bin phenomenon”, nie hipoteza.

5. **Olaverse twierdzi, że klasa szumu działa, ale to tylko karta modelu.** `lid-lite-608`: 608 języków + `zxx_Zxxx`, F1 szumu 0,961, 7,86 mln próbek treningowych [Z: model card]. Brak publikacji, liczby próbek szumu i składu testu (240 tys.); traktować jako hipotezę, nie dowód.

6. **„Traffic” vs „coverage” to dwa priory, nie dwa modele.** `coverage` = argmax `p(y|x)`; `traffic` = argmax `log p(y|x) + α·log_prior_ratio(y)` z `priors.json` [Z: Olaverse]. Dla lite: +2,2 pp web-weighted accuracy i +6,6 pp na wejściach 1–5 słów względem coverage; 0,954 web-weighted accuracy (neural 0,960) [Z]. To da się policzyć na v23 bez treningu.

7. **fastText nie ma klasy `und`, a CLD3 ma tylko sentinel.** `lid.176` obsługuje 176 języków i zawsze zwraca etykietę – próg jest w pipeline użytkownika [Z: fastText docs]. CLD3 ma `kUnknown = "und"` tylko gdy nie ma wyniku, oraz `is_reliable` z progiem 0,7 globalnie i **0,5 dla `hr`/`bs`** [Z: cld3 source] – produkcyjne progowanie per język, nie klasa szumu.

8. **Progi per język mają poparcie, ale nie są darmowe.** GlotLID README wprost: próg powinien zależeć od języka. FineWeb2 `max{0,3, min{0,9, Med−σ}}` mija się z optimum dla Chinese i Hindi (w2-03 za Penedo i in. 2025, Tab. 15). UniLID: wspólny próg daje wyższy wynik agregatowy, per-language poprawia głównie niskoresursowe [Z: Meister i in. 2026]. Vangala i Navya: per-language conformal wyrównuje pokrycie do 89–91%, ale deferral rośnie do 43% (Somali) i >80% (Amharic/Xitsonga) (w2-03).

9. **Nasz model nie ma zmierzonego FPR na szumie.** Pokrycie akceptacji 96,70% (pełne) i 81,64% (≤20 znaków) [P] dotyczy czystych danych, nie odrzucania szumu; brakuje FPR na szumie przy obecnym progu.

10. **Przy 100 etykietach klasa 101 kosztuje prawie nic; ryzyko jest w priorze i tożsamości klasy.** Jeden wiersz wyjścia to kilkadziesiąt parametrów wobec 8,3 MB [W/S], ale prior ustawia operating point, a klasa przejmuje rzadkie języki (punkt 4). Dlatego najpierw głowa binarna na `φ`, potem 101 klas.

## 2) Szczegóły: jak inne projekty budują szum i progi

### 2.1 GlotLID: `und_*` – „nieznany skrypt”, nie śmieci

W v3 dodano 157 etykiet `und_<Skrypt>` dla pism, dla których nie było wiarygodnego tekstu. Dane są w pełni syntetyczne: `gen_und.py` losuje znaki z zakresów skryptu (GlotScript), po 1–100 znaków na linię i 0–10 spacji [Z: GlotLID `assets/train/gen_und.py`]. Papier i tabela v3 mówią o 100 tys. linii na skrypt (przykład `und_Talu`) [Z: GlotCC; languages-v3.md]. W v4 pozostawiono `und_` tylko dla skryptów bez żadnej etykiety językowej, dodano 7 nowych skryptów, a wsparcia w tabeli spadły do ~8,4 tys. linii na etykietę [Z: languages-v4.md]. To uczy „ten skrypt nie jest żadnym znanym językiem”, a nie „to jest śmieć”.

**Uwaga:** dzisiejszy `gen_und.py` ma domyślnie 10 tys. linii, nie 100 tys. [Z: kod]; build v3 wymaga `--num-sentences 100000`.

### 2.2 GlotLID: `zxx_*` – sześć typów szumu

GlotCC §2.1.3 wymienia sześć typów: (1) źle wyrenderowany PDF – gibberish `i/j/l` z zapytań Google; (2) ANTSpeak – znaki rozdzielone spacjami; (3) pliki binarne otwarte jak tekst; (4) mojibake Latin – UTF-8 zdekodowany niewłaściwym kodowaniem łacińskim, seed to powtarzane akcentowane samogłoski; (5) mojibake Arabic; (6) powtarzany U+FFFD przez losową zamianę znaków [Z]. Mapowanie na trzy etykiety: `zxx_Latn` = typy 1–4, `zxx_Arab` = typ 5, `zxx_Zzzz` = typ 6 [Z].

Karta korpusu dodaje, że foldery `zxx_*` są nazwane od rodzaju tekstu, np. `zxx_Zmth_latex` (matematyka LaTeX) i `zxx_Latn_hex` (tablice hex) [Z: glotlid-corpus]. v4 dokłada `zxx_Code`, `zxx_Zmth`, `zxx_Zsym` [Z: languages-v4.md]. Czyli `zxx` obejmuje i zepsuty tekst, i poprawny kod/matematykę – dwie różne rzeczy.

Zmierzona jakość (tabela per-label, protokół nieopisany – sygnał, nie czysty test): v3 `zxx_Latn` F1 0,888 / P 0,800 / R 0,998 / FPR 1,3e-4; v4 F1 0,805 / P 0,680 / R 0,985 / FPR 2,6e-4 [Z]. `zxx_Arab` i `zxx_Zzzz` mają F1 ≈ 1,0 [Z].

### 2.3 OpenLID-v3: `zxx_Zxxx`

OpenLID-v3 (194 języki + `zxx_Zxxx`) użył danych GlotLID oznaczonych `und_*` i `zxx_*`. Najpierw próbowano osobnych klas `und` i `zxx`; walidacja nie miała takiej klasy, a języki spoza inwentarza trafiały do jednej z nich – przy ręcznej inspekcji wybór był losowy, więc klasy scalono [Z: Fedorova i in. 2026, App. B]. Stosowany próg softmax to 0,5; z nim OpenLID-v3 wypada nieco lepiej, a GlotLID nieco gorzej, co autorzy tłumaczą „trash bins” GlotLID poza ocenianymi klasami [Z].

Najważniejsza lekcja: klasa zxx nie jest darmowym detektorem śmieci. Przejmuje też teksty trudne, niesgramatyczne i rzadkie języki – czyli dokładnie te, dla których chcemy mieć osobną decyzję.

### 2.4 Olaverse: `zxx_Zxxx` i tryby

Karty `lid-lite-608` i `lid-neural-608`: 608 języków (567 kodów ISO 639-3, 36 skryptów) + klasa szumu `zxx_Zxxx` dla liczb, URL-i, kodu i innego tekstu niejęzykowego; F1 szumu 0,961 (lite) [Z]. Trening: 7,86 mln próbek; w kartach nie ma liczby próbek szumu ani ich proporcji [Z].

Tryby są w kodzie karty: dla `traffic` bierzemy `k=40` etykiet i `log p + alpha * log_prior_ratio[l]`; `coverage` to argmax bez poprawki [Z]. `priors.json` zawiera `alpha` i `log_prior_ratio`, czyli dokładnie posterior `p_π(y|x) ∝ p(y|x)·π(y)` (dla α=1) [W].

### 2.5 fastText i CLD3

`lid.176` ma 176 języków i żadnej etykiety `und` na liście; zwraca `__label__X` z prawdopodobieństwem, a próg stosuje użytkownik [Z: fastText docs]. CLD3 ma ok. 107 etykiet; `und` to wartość domyślna wyniku, gdy nie ma żadnego wyniku (puste/niepoprawne wejście, padding top-N), a nie wytrenowana klasa. `is_reliable` jest liczone progiem 0,7 – z wyjątkiem `hr`/`bs`, gdzie próg wynosi 0,5 [Z: cld3 source]. To per-language threshold w kodzie produkcyjnym, ale tylko dla dwóch języków.

### 2.6 Progi per język: co mówi literatura

- GlotLID README: próg musi zależeć od języka; 0,6 dla jednego to dużo, 0,9 dla innego może nie wystarczyć [Z].
- FineWeb2: `max{0,3, min{0,9, Med(X)−σ(X)}}`; dla Chinese optimum 0,895–0,937 przy wyliczonym 0,7415, dla Hindi 0,483–0,557 przy 0,6827 (w2-03 za Penedo i in. 2025, Tab. 15).
- UniLID: wspólny próg daje wyższy wynik agregatowy; per-language poprawia głównie niskoresursowe [Z: Meister i in. 2026].
- Vangala i Navya: progi klasowe (conformal) wyrównują pokrycie do 89–91% przy celu 90%, ale deferral rośnie do 43% (Somali) i >80% (Amharic/Xitsonga) (w2-03).
- LIBE przy τ=0,5: coverage na UDHR 0,884/0,895/0,806 (bi/cross/GlotLID-M) w open-set i 0,840/0,920/0,935 w closed-set [Z: Tripodi 2026]; ten sam próg daje bardzo różne pokrycie.
- Anuvani-LID (mowa): AUROC odrzucania 0,89–0,91 dla muzyki i języków nieindyjskich, ale 0,84 dla bliskiego krewnego Chhattisgarhi [Z: Fernandes i Choudhary 2026].

## 3) Konkretny plan

### 3.1 Pool szumu (co zbudować)

Zasada: **jeden typ = jedna etykieta**, bez jednego worka. Pool treningowy i raportowy rozdzielone hashem, stratyfikowane po typie.

| Typ | Jak wygenerować | Źródło |
|---|---|---|
| `code` | pliki `.py/.js/.c/.html/.json/.sql` bez komentarzy prozy | własne repo + permissive |
| `url_num` | URL-e, e-maile, ID, same liczby, daty | własne logi bez PII + regex |
| `mojibake_latn` | UTF-8 → latin-1/cp1252 (też podwójnie) na zdaniach treningowych | własne zdania spoza ewaluacji |
| `mojibake_arab` | UTF-8 → cp1256 | jak wyżej |
| `mojibake_cyrl` | UTF-8 → cp1251 | jak wyżej |
| `antspeak` | znaki zdania rozdzielone spacjami | zdania treningowe |
| `binary_pdf` | bajty PNG/JPEG/PDF jako tekst; gibberish `i/j/l` | własne pliki + synteza |
| `fffd` | losowa zamiana 20–60% znaków na U+FFFD | zdania treningowe |
| `random_script` | losowe znaki z zakresów skryptów spoza 100 | GlotScript |
| `math_hex_log` | LaTeX, tablice hex, logi, CSV liczb | własne |

Po 500 linii na typ w raporcie i 2 000 w fit. Czysta strona: 300–500 linii na język z FLORES dev (połowa) i z wewnętrznych zdań treningowych; CommonLID tylko do raportu (evaluation-only) [P: licencja].

Proporcje: nieznana jest realna częstość typów w ruchu, więc **nie zgaduję jednej mieszanki**. Trenować na `uniform` po typach, a raportować na trzech: `uniform`, `web-like` (ciężki kod/URL/mojibake) i `worst-case` (mojibake + U+FFFD). Wagi `web-like` są [S], jawnie oznaczone – inaczej wynik zależy od wymyślonej liczby.

Ontologia etykiety (ważna dla IAA): `zxx` = brak odzyskiwalnego języka naturalnego (czysty kod, matematyka, binarne, symbole, U+FFFD). Kod z prozą angielską = `en`, nie `zxx`. URL z samymi słowami = `zxx`. Same liczby = `zxx`. Mieszany język i code-switching = nie `zxx`.

Źródła zewnętrzne: CHALIS (sekcje antspeak/homoglyphs) tylko do ewaluacji, bo CC BY-NC [P]. Korpus GlotLID `zxx` tylko do ewaluacji, jeśli dostęp zostanie przyznany (gated, mieszane licencje) [Z]. Nie używać cudzych danych szumowych do treningu bez sprawdzonej licencji.

### 3.2 Metryki

Dla polityki `s(x)` i progu τ:

- `R_l(τ)` – recall języka `l` na czystych danych.
- `F_noise(τ)` – odsetek szumu zaakceptowanego jako **język** (etykieta `zxx` lub odrzucenie = sukces; dla obecnej polityki bez `zxx`: każda akceptacja = fałszywy alarm).
- **Główna metryka: `F_noise` przy ustalonym `R_lang`.** Ustalamy τ tak, by pooled recall języków wynosił 99% (albo każdy język miał ≥95% swojego maksymalnego recall), i porównujemy `F_noise`.
- `TPR_noise@1%FPR_clean` i `FPR_noise@95%TPR_noise` – operacyjnie, dla rankingu score’ów.
- `AUGRC` na mieszance czystych + szum z prevalence 1% i 10% [Z: Traub i in. 2024].
- Per język: pokrycie, precyzja, recall, zxx-rate, share predykcji.
- Traffic: macro-F1 (coverage) i web-weighted accuracy (traffic) dla tych samych predykcji.

### 3.3 Eksperymenty i kryteria

**K0 – audyt v23 na szumie (0 treningu, godziny).** Policz obecną politykę na poolu raportowym: `F_noise` przy obecnym pokryciu, pełne ROC dla MSP, marginesu i energy. Kryterium: jeśli `F_noise` ≤ 2%, headroom jest mały i przechodzimy tylko do rankingu; jeśli ≥ 10%, trenowana klasa ma co poprawiać; pomiędzy – tylko test rankingu.

**K1 – głowa binarna na `φ` (1 dzień, bez retreningu głównego modelu).** Logistic regression na `φ` (fit-half), próg dobrany na fit-half do pokrycia równego obecnej polityce. Porównanie: MSP, margines, energy, głowa. Kryterium wejścia do K2: `Δ TPR@1%FPR ≥ 5 pp` względem najlepszego obecnego score’u, sparowany bootstrap 95% CI wyklucza 0, a żaden język nie traci >1 pp recall. Jeśli `Δ < 2 pp` – hipoteza „klasa szumu ma sens przy naszej pojemności” odpada i zapisujemy to jako wynik negatywny.

**K2 – 101 klas (tylko jeśli K1 przejdzie).** Reguły decyzji z w2-03 §2.4 zostają; dodatkowo: `zxx`-rate na każdym języku in-set ≤ 2× baseline’owe `und`-rate, i noise recall ≥ 50% w każdym z 10 typów (żaden typ nie może być ignorowany).

**K3 – traffic vs coverage (0 treningu).** Dodaj prior do logitów: `log p + α·log π`, α ∈ {0; 0,5; 1}. Priory: `uniform`, `corpus` (z częstości naszego korpusu treningowego), `web` (z niezależnego źródła web, nie z testu), `ticket` (z ruchu zgłoszeń). Raport: macro-F1 i web-weighted accuracy na CommonLID, per język. Kryterium: tryb `traffic` przyjmujemy jako opcję wdrożeniową, jeśli α=1 daje ≥2 pp web-weighted accuracy bez spadku recall żadnego języka >2 pp. Nigdy nie zastępuje raportu `coverage`.

**K4 – progi per język z shrinkage (1 dzień).** Reguła z w2-03 §2.5; dodatkowo raport krzywej α=0 (globalny) vs shrinkage `m ∈ {25,50,100,200}` i worst-language coverage. Kryterium: tylko jeśli held-out objective poprawia się ≥1% i worst-language coverage ≥+2 pp.

### 3.4 Ablacja A–E: doprecyzowania implementacyjne

Armie (A próg, B głowa binarna, C 101 klas, D 101+próg, E DAC) są zdefiniowane w w2-03 §2.4. Brakujące szczegóły:

1. **Co wchodzi do klasy w C/D/E.** Tylko szum niejęzykowy (`zxx`), **nie** języki spoza setki i nie kuzyni. Far-OOD i near-OOD zostają w poolu tylko dla głowy B i metryk OOD. Inaczej klasa uczy się „nie moja setka”, nie „to nie język”, i nie da się tego rozdzielić.
2. **Prior i mieszanka klasy.** Trzy udziały `zxx` w treningu (1%, 5%, 20%) × dwie mieszanki (`uniform`, `web-like`); przy ewaluacji wyrównać operating point, bo prior treningowy to nie wdrożeniowy. Jeśli klasa działa tylko na jednej mieszance, wynik jest kruchy.
3. **Wyrównana ekspozycja językowa.** Dodanie 5% szumu nie może zmniejszyć ekspozycji na języki: nadpróbkować języki albo zablokować liczbę kroków.
4. **Inicjalizacja.** Wiersz 101 zerowany, żeby C startowało dokładnie z A przy tym samym seedzie. Porównanie z A potem mierzy efekt klasy, nie inicjalizacji.
5. **Dwa seedy** (42, 43) dla każdej trenowanej armii; wcześniejszy spread 0,2–0,3 pp macro-F1 [P: memoriał] oznacza, że mniejsze różnice to szum.
6. **Dokładna reguła D.** `zxx` akceptujemy, gdy `p_zxx ≥ max_l p_l`; w przeciwnym razie stosujemy ten sam próg τ_A do softmaxu przeliczonego bez `zxx`. Inaczej D nie jest „C + próg”, tylko inną polityką.
7. **DAC (E).** α dobrane na walidacji do abstencji równej abstencji A na czystych danych; warm-up bez abstencji, potem ramp. Logit abstencji mapowany na `und` z `und_reason="abstain"`, nie na `zxx` (to różne rzeczy).
8. **Podział fit/report.** Połowa na fit, połowa na report, stratyfikowany po typie szumu; FLORES dev = fit, devtest = report.
9. **Metryka wspólna.** Porównywać krzywe risk–coverage i `F_noise` przy równym recall, nie sam macro-F1. Macro-F1 nie widzi, że model zjadł rzadki język.

## 4) Luki i sprzeczności

**SPRZECZNOŚĆ 1 – GlotLID trenuje 15,7 mln linii `und` i 774 tys. `zxx`, ale przy inferencji używa progu softmax.** Jeśli klasa działa, próg jest zbędny; jeśli nie, po co 15,7 mln linii? Możliwe wytłumaczenie: klasy uczą rozkład, próg reguluje operating point [S]. Nie ma ablacji, która to rozdziela.

**SPRZECZNOŚĆ 2 – OpenLID-v3 chwali `zxx` i dokumentuje jego koszt.** OpenLID-v3 z tą klasą wszedł do ensemble'u HPLT 4.0, ale `zxx_Zxxx` przejmuje liguryjski i niesgramatyczny BCS [Z]. Obie rzeczy są prawdziwe: klasa łapie śmieci i trudne języki, a jej precyzja zależy od definicji „języka”.

**SPRZECZNOŚĆ 3 – Olaverse deklaruje F1 szumu 0,961 bez publikacji, składu szumu i testu.** Karta modelu to jedyne źródło; nie odróżnimy dobrego detektora od dobrze dobranego testu [Z/S].

**SPRZECZNOŚĆ 4 – CLD3 „zwraca und”.** Raport 01 tak twierdzi, ale kod pokazuje: `und` to sentinel braku wyniku; przy niepewnej predykcji CLD3 zwraca etykietę i `is_reliable=false` [Z: cld3 source]. CLD3 nie ma klasy `und`.

**SPRZECZNOŚĆ 5 – `gen_und.py` domyślnie 10 tys. linii vs 100 tys. w tabeli v3 i papierze.** To różnica wersji skryptu; przyszłe buildy nie odtworzą v3 bez jawnej flagi [Z].

**SPRZECZNOŚĆ 6 – progi per język pomagają ogonowi, mogą szkodzić średniej.** UniLID wprost to pisze; FineWeb2 heurystyka zawodzi dla Chinese/Hindi; Vangala i Navya wyrównują pokrycie kosztem ogromnego deferralu. Nie ma zgody, którą funkcję celu optymalizować.

**LUKA 1 – brak benchmarku z gold `zxx`.** FLORES i UDHR nie mają klasy szumu; GlotTest ma, ale jest in-domain. Nie ma wspólnego testu „to nie język” na realnym webie.

**LUKA 2 – brak kontrolowanej ablacji „z und vs bez und”.** Nadal nikt jej nie opublikował; nasz K1/K2 to jedyny konkretny plan.

**LUKA 3 – brak wspólnej metryki FPR szumu przy stałym recall.** Prace raportują F1/FPR dla języków, nie dla szumu; „klasa szumu działa” nie ma jednej liczby do porównania.

## 5) Źródła

1. Kargaran, A. H., Imani, A., Yvon, F., Schütze, H. (2023). *GlotLID: Language Identification for Low-Resource Languages*. Findings EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410.pdf
2. Kargaran, A. H., Yvon, F., Schütze, H. (2024). *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages*. NeurIPS 2024 D&B. https://arxiv.org/abs/2410.23825
3. Fedorova, M., Arefyev, N., Buljan, M., Helcl, J., Oepen, S., Rønningstad, E., Scherrer, Y. (2026). *OpenLID-v3: Improving the Precision of Closely Related Language Identification – An Experience Report*. VarDial 2026. https://arxiv.org/abs/2602.13139
4. Olaverse (2026). *lid-lite-608*. https://huggingface.co/olaverse/lid-lite-608
5. Olaverse (2026). *lid-neural-608*. https://huggingface.co/olaverse/lid-neural-608
6. Joulin, A., Grave, E., Bojanowski, P., Mikolov, T. (2016). *fastText Language Identification (lid.176)*. https://fasttext.cc/docs/en/language-identification.html
7. Google (2016). *Compact Language Detector v3 (CLD3)*. https://github.com/google/cld3 (progi: `src/nnet_language_identifier.cc`)
8. Kreutzer, J. i in. (2022). *Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets*. TACL. https://aclanthology.org/2022.tacl-1.4.pdf
9. Caswell, I., Breiner, T., van Esch, D., Bapna, A. (2020). *Language ID in the Wild: Unexpected Challenges on the Path to a Thousand-Language Web Text Corpus*. COLING 2020. https://aclanthology.org/2020.coling-main.579
10. Penedo, G. i in. (2025). *FineWeb2: One Pipeline to Scale Them All – Adapting Pre-Training Data Processing to Every Language*. https://arxiv.org/abs/2506.20920
11. Meister, C., Yavuz, A., Lesci, P., Pimentel, T. (2026). *What Language is This? Ask Your Tokenizer*. ICML 2026. https://arxiv.org/abs/2602.17655
12. Vangala, B. P., Navya, V. (2026). *One Threshold Does Not Fit All Languages: Language-Conditional Deferral for Reliable and Efficient Low-Resource Text Classification*. arXiv:2609.37861. https://arxiv.org/abs/2609.37861
13. Tripodi, R. (2026). *Representation Learning Enables Language Identification in Zero- and Few-Shot Settings* (LIBE). TACL. https://aclanthology.org/2026.tacl-1.118/
14. Malmasi, S. (2017). *Open-Set Language Identification*. https://arxiv.org/abs/1707.04817
15. McLaren, M., Ferrer, L., Castan, D., Lawson, A. (2017). *Calibration Approaches for Language Detection*. Interspeech 2017. https://www.isca-archive.org/interspeech_2017/mclaren17_interspeech.pdf
16. Fernandes, S., Choudhary, N. (2026). *Anuvani-LID: Robust and Calibrated Spoken Language Identification for Indian Languages*. https://arxiv.org/abs/2610.20263
17. Traub, J. i in. (2024). *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*. NeurIPS 2024. https://arxiv.org/abs/2407.01032
18. Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I., Tibshirani, R. J. (2023). *Class-Conditional Conformal Prediction with Many Classes*. NeurIPS 2023. https://arxiv.org/abs/2306.09335
19. Thulasidasan, S., Bhattacharya, T., Bilmes, J., Chennupati, G., Mohd-Yusof, J. (2019). *Combating Label Noise in Deep Learning Using Abstention*. ICML 2019. https://arxiv.org/abs/1905.10964
20. Oepen, S., Burchell, L., Fedorova, M. i in. (2025). *HPLT 3.0: Very Large-Scale Multilingual Resources for LLMs and MT*. arXiv:2511.01066. https://arxiv.org/abs/2511.01066
21. Tichý, M., Libovický, J. (2026). *CHALIS: A Challenge Dataset for Language Identification in Difficult Scenarios*. WAC 2026. https://aclanthology.org/2026.wac-1.1.pdf
22. Ortiz Suarez, P. i in. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data*. ACL 2026. https://arxiv.org/abs/2601.18026
