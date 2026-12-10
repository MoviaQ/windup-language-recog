# 08 - LLM-y jako detektory języka, nauczyciele i generatorzy danych

Data: 2026-12-09. Zakres: prace i materiały 2023-2026. Liczby podane ze źródłem; własne wyliczenia są oznaczone jako "wyliczenie własne". Terminy techniczne zostawiam po angielsku.

## 1. Najważniejsze wnioski

1. **Na ogólnym multilingwalnym LID LLM przegrywa z GlotLID.** CommonLID: GlotLID 90,0 macro F1 na 1351 językach vs GPT-5 70,3, GPT-4o 62,0, GPT-4o-mini 48,5; na 294 językach afrykańskich 90,6 vs 66,6 (GPT-5); na 76 "core" językach różnica jest mała (-1,8 pkt F1 dla GPT-5). Autorzy podsumowują: "Despite requiring magnitudes more resources, the GPT models are outperformed by GlotLID" [2].
2. **Na 670 językach GPT-4 jest daleko od wyspecjalizowanych narzędzi.** Hard/0-shot: 28,32% (alias-dialect-accepting) i 20,02% (exact) dla GPT-4; easy/5-shot: 68,42%. W tym ustawieniu 382 języki dostały F1 = 0. Na 517 językach afrykańskich AfroLID ma 89,04 F1, a GPT-4 4,79 F1 [1].
3. **Duże pipeline'y nadal wybierają fastText/GlotLID, nie LLM.** FineWeb2 (20 TB, 5 mld dokumentów, >1000 języków) użył GlotLID v3 [4]; HPLT v2 (8 bln tokenów, 193 języki) użył OpenLID opartego na fastText, trenowanego na 121 mln zdań [5].
4. **LLM wygrywa w wąskich domenach: code-mixed, dialekty, krótkie wiadomości z kontekstem.** COMI-LINGUA: GPT-4o 92,7 F1 token-level LID na Hinglish vs Microsoft LID 74,4 [7]. Ada: 94,9% vs fastText 91,8% na ~367 tys. przykładów w 55 językach, z największymi zyskami dla Haitian Creole +37,6 pkt [6].
5. **Prompt zmienia wynik bardziej niż model.** GPT-4: 68,42% (easy, 5-shot) vs 28,79% (hard, 5-shot); alias-dialect-accepting podnosi 20,02% → 28,32% [1].
6. **Syntetyczne dane lepiej działają jako trening małego ucznia niż jako etykiety.** W "Better as Generators Than Classifiers" małe modele trenowane na syntetyce biją generator, zwłaszcza w low-resource [17]. Luka do danych realnych spada w dobrych konfiguracjach do 5% [16]. W jednym z badań 10 tys. przykładów na język wystarcza do wysycenia zysku [15].
7. **Nauczyciel nie musi być największy.** Polyglot Teachers: Gemma 3 27B ma PG-Score 0,726, a Llama 3.1 70B 0,140; rozmiar nauczyciela nie był istotnym predyktorem (p = 0,507), a cechy danych wyjaśniały 93,3% wariancji (R² = 0,664 dla wyniku ucznia) [15].
8. **LLM generuje tekst w złym języku.** BhashaKritika: ponad 10% niespójności językowej dla Gujarati i Hindi w syntetyce (najwięcej w tych dwóch językach) [14]. "Language confusion" jest mierzalna i dotyczy nawet najlepszych modeli: LCB obejmuje 15 języków [11], a Qwen3-235B-A22B-Instruct-2507 ma 2,27% confusion dla CJ i 5,07% dla Latin [12].
9. **Koszt: LLM do LID jest o rzędy wielkości droższy niż fastText.** GPT-4o-mini: $0,15 za 1M tokenów wejścia i $0,60 za 1M wyjścia (cennik 2025) [27]. Wyliczenie własne: 1M krótkich tekstów (30 tokenów wejścia + 5 wyjścia) to ~$7,5. fastText działa ~1 ms na wywołanie [6], czyli 1M tekstów to ~17 min na jednym rdzeniu.
10. **Destylacja z LLM do modelu <10 MB dla tekstowego LID: brak bezpośredniej pracy.** Najbliższe dowody: CMX z 0,28M parametrów osiągał 96,6% zdaniowej dokładności, a CMX-small (237k parametrów, 0,9 MB) 94,6% [19]; modele trenowane na etykietach GPT-4 dorównywały tym trenowanym na etykietach ludzi w 14 zadaniach klasyfikacji tekstu [18].

## 2. Szczegóły

### 2.1 LLM jako detektor języka (LID)

**Fumbling in Babel (NAACL 2024) [1].** Autorzy zbudowali Babel-670: 670 języków, 24 rodziny, 30 pism, od high- do very low-resource. Testowali GPT-3.5 i GPT-4 w promptach o nazwę języka (LNP) i o kod ISO (LCP), 0/1/5-shot, z trzema poziomami trudności: easy (złoty zbiór etykiet), medium (złote + dystraktory), hard (bez zbioru etykiet). Najlepszy wynik GPT-4 to 68,42% (LNP, alias-dialect, easy, 5-shot). W hard/0-shot GPT-4 ma 28,32% (ADA) i 20,02% (exact), a GPT-3.5 12,70% (exact). Rozkład umiejętności jest skrajnie nierówny: 100 języków ma F1 > 90%, a 382 języki F1 = 0. Na 581 językach w piśmie łacińskim średnie F1 to 17,64 [1].

W porównaniu z narzędziami (GPT-4 w LCP, hard, 0-shot): GPT-4 ma wyższą dokładność niż FastText (88,05% vs 83,77%), ale niższe F1 (64,25 vs 74,02). CLD2 ma 96,03% dokładności i 91,22 F1, GPT-4 95,45% i 83,81 F1. LangDetect: 99,03%/99,01 vs 97,78%/92,69. Na językach afrykańskich AfroLID: 92,90% dokładności i 89,04 F1 vs GPT-4 7,72% i 4,79 F1 [1]. Wniosek autorów: ChatGPT pozostaje daleko od obsługi zróżnicowanych społeczności językowych.

**CommonLID (2026) [2].** Community-driven, human-annotated benchmark z webu: 109 odmian językowych, 373 230 linii, średnio 215,5 znaku, 78 klas ma >100 przykładów, 12,9% linii ma więcej niż jedną anotację. Porównano osiem modeli LID oraz GPT-4o, GPT-4o-mini, GPT-5 i GPT-5-mini (zero-shot, DSPy, bez optymalizacji promptu). Na pełnym CommonLID GlotLID ma macro F1 60,4 (68,6 na językach, które pokrywa), fastText 49,3, OpenLID-v2 47,4, CLD2 49,5, CLD3 34,3 [2]. W tabeli z LLM (połączone zbiory, próbka 15k) GlotLID ma 90,0 F1, GPT-5 70,3, GPT-4o 62,0, GPT-5-mini 60,4, GPT-4o-mini 48,5 na 1351 językach; na 294 językach afrykańskich 90,6 vs 66,6 (GPT-5) [2]. Dwie liczby dla GlotLID (60,4 i 90,0) pochodzą z różnych tabel i różnych zestawów testowych - nie wolno ich mieszać.

**mSTEB (ASRU 2025) [23].** W zadaniu LID baseline zadaniowy (GlotLID) jest lepszy od najlepszego LLM o +5 pkt na tekście. Dla mowy różnica jest większa: MMS-LID ma ponad 10 pkt więcej niż najlepszy LLM [23]. To niezależne potwierdzenie kierunku z CommonLID.

**Ada Labs (blog, 2025) [6].** Firma zastąpiła własny fastText wywołaniem narzędzia przez LLM w agencie. Na ~367 tys. przykładów w 55 językach (etykiety oczekiwane z Google Translate) LLM ma 94,9%, a fastText 91,8% (+3,1 pkt). Największe zyski: Haitian Creole +37,6, Croatian +25,6, Slovenian +17,8, Catalan +17,3; Afrikaans i Swahili +14,5, Norwegian +11,9, Malay/Indonesian/Japanese +11,1. Chinese (Traditional) to jedyny język, gdzie fastText był lepszy (-12,92), ale autorzy zastrzegają, że część etykiet zh-tw jest niejednoznaczna znakowo, a LLM testowano bez historii konwersacji. Osobno mierzono "czy narzędzie zostało wywołane, gdy powinno": 78,6% → 97,9% po dwóch zmianach promptu [6]. To dane przemysłowe, nie recenzowane, i etykiety referencyjne pochodzą z tłumacza, nie od native speakerów.

**Code-mixed i krótkie teksty.** COMI-LINGUA (Findings EMNLP 2025) to 125 615 ręcznie anotowanych instancji Hinglish i 376 845 anotacji eksperckich (3 anotatorów na instancję, Fleiss kappa ≥ 0,81). W token-level LID (en/hi/other) GPT-4o ma 92,7 F1, Claude 3.5 Sonnet 92,1, Microsoft LID 74,4. Llama 3.3 70B w zero-shot 73,3, a w one-shot 89,3 [7]. CodeMixBench (EMNLP 2025) pokazuje drugą stronę: na 18 językach z 7 rodzin LLM-y konsekwentnie wypadają gorzej na code-mixed danych między różnymi rodzinami językowymi, choć więcej danych, większy model i few-shot mogą pomóc [8]. Autorzy CodeMixBench generują syntetyczny code-mixed przez word substitution + GPT-4 prompting [8].

**Podsumowanie.** LLM wygrywa na code-mixed i dialektach, przegrywa na długim ogonie języków i w stabilności etykiet [1][2][6][7][23].

### 2.2 Halucynacje i spójność językowa

"Mówienie w złym języku" to w literaturze **language confusion**: model generuje tekst częściowo lub całkowicie w języku innym niż zamierzony [11]. Marchisio i in. zbudowali Language Confusion Benchmark (15 języków, prompty angielskie i multilingwalne, generacja monolingwalna i cross-lingual). Llama Instruct i Mistral wykazują wysokie confusion, a nawet najsilniejsze modele nie odpowiadają konsekwentnie w dobrym języku; base i English-centric instruct są gorsze, confusion zaostrza się przy złożonych promptach i wysokiej temperaturze, a pomagają few-shot, multilingual SFT i preference tuning [11]. Language Confusion Gate mierzy skalę: Qwen3-235B-A22B-Instruct-2507 ma 2,27% confusion dla CJ i 5,07% dla Latin; po własnej destylacji bramki Qwen3-30B-A3B spada z 1,0% do 0,0% (CJ) i z 4,4% do 0,4% (Latin) [12].

Dla generatorów danych ważniejsza jest **niespójność językowa w syntetyce**: BhashaKritika (540 mld tokenów, 10 języków Indii, 5 technik generacji) musiała dodać filtr LID, bo modele generowały tekst w mieszanym lub innym języku niż zamierzony; problem był największy dla Gujarati i Hindi, ponad 10% [14]. To bezpośredni dowód, że syntetyczne korpusy wymagają filtra LID - a filtr LID sam bywa modelem fastText/GlotLID [4][14].

Osobno: **multilingual hallucination gaps** - Chataigner i in. rozszerzyli FActScore na 19 języków i pokazali, że częstość halucynacji w swobodnej generacji różni się między językami, szczególnie między high- i low-resource [13]. To nie to samo co LID, ale pokazuje, że "znajomość języka" przez LLM jest nierówna.

### 2.3 LLM jako nauczyciel etykiet i relabeling korpusów

**Czy LLM daje lepszy korpus niż GlotLID?** Nie ma bezpośredniego eksperymentu "korpus etykietowany przez LLM vs przez GlotLID" i to jest luka. Są natomiast porównania trafności etykiet: na ogólnym multilingwalnym tekście GlotLID wygrywa z GPT-4o/5 [2][23], a w Babel-670 GPT-4 przegrywa z AfroLID, CLD2, LangDetect i innymi [1]. W produkcji FineWeb2 i HPLT wybrały GlotLID/OpenLID [4][5]. Wniosek pośredni: dla ogólnego korpusu LLM nie jest lepszym źródłem etykiet niż GlotLID.

**Dlaczego etykiety korpusu i tak są problemem.** GlotLID analizuje "incorrect corpus metadata", leakage z języków high-resource i trudność rozdzielenia bliskich języków [3]. CommonLID zauważa, że etykiety wielu dużych zbiorów treningowych nie były weryfikowane przez ludzi, a wcześniejsze prace wykazały, że automatyczne etykiety w dużych korpusach są niedokładne [2]. FineWeb2 używa GlotLID, ale CommonLID przytacza obserwację, że GlotLID wskazuje teksty religijne na heterogenicznych danych webowych [2][4]. Wniosek: każda etykieta automatyczna ma bias i trzeba go mierzyć.

**Relabeling przez LLM - co udowodniono.** W ogólnej klasyfikacji tekstu Pangakis i Wolken zreplikowali 14 zadań z nauk społecznych: klasyfikatory trenowane na etykietach GPT-4 wypadły porównywalnie z trenowanymi na etykietach ludzi, ale autorzy ostrzegają, że klasyfikator nie naprawi biasu etykiet nauczyciela i trzeba walidować względem ludzi [18]. To poparcie dla użycia LLM jako nauczyciela do małego modelu, ale nie dla ślepego zaufania etykietom.

**Jak mierzyć zgodność nauczycieli (proponowany protokół na podstawie źródeł):**
- Zbior referencyjny: human-verified, stratyfikowany po języku, piśmie, długości i domenie (wzór: CommonLID) [2].
- Metryki główne: macro F1 i false positive rate per język (GlotLID/CommonLID używają F1 i FPR) [2][3].
- Zgodność z poprawką na przypadek: Fleiss/Cohen kappa lub Krippendorff alpha, raportowane per język, nie tylko zbiorczo. COMI-LINGUA raportuje Fleiss kappa ≥ 0,81 dla trzech anotatorów [7]; CommonLID na wielokrotnie anotowanym podzbiorze ma 2,3% rzeczywistych rozbieżności po odfiltrowaniu boilerplate'u [2].
- Normalizacja etykiet: ISO 639-3, aliasy, makrojęzyki i warianty; bez tego "Spanish" i "Español" liczą się jako błąd [1][2].
- Zgodność powtórzeń: wielokrotne uruchomienie tego samego promptu (temperatura 0 lub 0,1) i raportowanie wariancji; w [1] wszyscy dostali jakąś predykcję, ale to nie znaczy, że poprawną.
- Coverage/abstention: ile razy model zwrócił etykietę spoza zbioru, "unknown" lub niepoprawny format.
- Baseline na tej samej próbce: fastText i GlotLID, żeby różnica była mierzona względem aktualnego stanu, nie względem zera.

**Koszt relabelingu.** Przy cenach z 2025 [27] i własnym wyliczeniu: 100 tys. tekstów × ~40 tokenów wejścia to 4M tokenów ≈ $0,6 dla GPT-4o-mini (wejście) + ~$0,3 za 0,5M tokenów wyjścia ≈ $1; GPT-4o byłby ~17x droższy. To tanio wobec pracy anotatorów, ale drogo wobec fastText (~1 ms/tekst) [6]. Prawdziwym kosztem jest audyt ludzki etykiet, nie API.

### 2.4 LLM jako generator danych

**Polyglot Teachers (EMNLP 2026) [15].** 10 nauczycieli, 6 języków (ar, cs, de, es, id, ja), 1,4M przykładów SFT, 240 modeli uczniów. PG-Score łączy jakość danych i wynik ucznia. Najlepsi nauczyciele: Gemma 3 27B (0,726) i Aya Expanse 32B (0,706); Llama 3.1 70B ma 0,140. Regresja mieszana nie wykazała istotności rozmiaru (log size β = 0,053, p = 0,507) ani średniego wyniku na benchmarkach multilingwalnych (β = 1,387, p = 0,529). Cztery komponenty PCA wyjaśniają 93,3% wariancji cech danych i przewidują wynik ucznia z R² = 0,664. Zysk z liczby przykładów wysyca się po ~10 tys. na język. Dopasowanie rodziny nauczyciel-uczeń daje co najmniej +20,5% PG-Score względem niedopasowania [15].

**A Rigorous Evaluation of LLM Data Generation Strategies (EMNLP 2025) [16].** 11 języków, 3 zadania, 4 open-source LLM-y. Najlepsze kombinacje to demonstracje w języku docelowym + self-revision; luka do danych realnych spada w niektórych ustawieniach do 5%. Inteligentne promptowanie zmniejsza przewagę większych LLM [16].

**Better as Generators Than Classifiers (EACL 2026) [17].** 11 języków, 4 zadania klasyfikacji, generator Llama-3-70B-Instruct, po 200 syntetycznych próbek na klasę i etykietę, z self-revision jako filtrem i ręcznym sprawdzeniem podzbioru. Małe modele trenowane na tych danych przewyższają generator, szczególnie w low-resource. Autorzy formułują wniosek: LLM najlepiej użyć jako generatora/nauczyciela, nie jako klasyfikatora [17].

**BhashaKritika (AAAI 2026) [14].** 540 mld tokenów syntetycznego korpusu dla 10 języków Indii, 5 technik, grounding w dokumentach, personach i tematach, filtr języka i skryptu oraz KenLM perplexity. Największy znany mi dowód, że syntetyka na skalę jest wykonalna, ale wymaga wielostopniowego filtra.

**Romanizacja i krótkie stringi [9].** Dla 20 języków indic w Bhasha-Abhijnaanam: wcześniej raportowane 74,7 F1 (pretrained neural), potem 85,4 F1 dla liniowego klasyfikatora trenowanego wyłącznie na syntetycznych romanizacjach ze zmiennością pisowni, i 88,2 F1 po dodaniu zebranego tekstu. Autorzy podkreślają, że syntetyczna zmienność pisowni daje więcej niż naturalne przykłady albo większy model [9]. To najlepszy bezpośredni dowód, że syntetyka może poprawić krótkie/niejednoznaczne teksty - ale dla romanizacji, nie dla ogólnego LID.

**Krótkie teksty - co wiadomo bezpośrednio.** Van der Goot (ACL 2025) mierzył wpływ długości wejścia, rozmiaru treningu, domeny, liczby języków, pism i rodzin: cross-domain jest najtrudniejszy, liczba języków/pism/rodzin ma mały wpływ, a 1000 instancji na język i maks. 100 znaków wystarcza do solidnego LID; jego model na 2034 językach osiąga 94,41% [10]. To mówi, ile danych potrzeba, ale nie rozstrzyga, czy syntetyka LLM poprawia krótkie teksty.

### 2.5 Destylacja z LLM do modeli <10 MB

Literatura nie ma pracy, która destylowałaby LLM do tekstowego detektora języka o rozmiarze <10 MB. Najbliższe dowody:

- **CMX [19]:** 0,28M parametrów, 96,6% zdaniowej dokładności na KB-Mono56; CMX-small 237k parametrów i 0,9 MB pamięci w runtime, 94,6% (strata 2,5 pkt). Dla porównania fastText-full 94,4%, CLD2 95,5% na tym samym teście. To dowód, że bardzo mały model LID może być konkurencyjny, ale to praca z 2018 r. i inna architektura.
- **Rozmiary modeli fastText [28]:** lid.176.bin 126 MB, lid.176.ftz 917 kB, 176 języków, licencja CC-BY-SA 3.0; NLLB lid218e.bin 1,2 GB, CC-BY-NC 4.0. Czyli "mały LID" to nie nowość - nowością jest int8 MLP 8,3 MB z 100 językami.
- **Etykiety LLM → mały klasyfikator [18]:** działa porównywalnie z etykietami ludzi w 14 zadaniach, ale bez gwarancji na błędy nauczyciela.
- **Generalna destylacja [17]:** mały uczeń na syntetyce potrafi bić generator; to najbliższe poparcie dla "LLM jako nauczyciel, nie klasyfikator".

Wniosek: dowody są pośrednie; nie ma zmierzonego "LLM teacher → 8 MB LID student".

### 2.6 Koszt

- Cennik GPT-4o-mini (2025): $0,15/1M input, $0,60/1M output [27].
- Wyliczenie własne: 1M tekstów × (30 tokenów input + 5 output) = 30M input i 5M output → 30×$0,15 + 5×$0,60 = $4,50 + $3,00 = **$7,50**. Przy 100k tekstów ~$0,75. Nie uwzględnia retry, długich promptów systemowych i batchowania.
- fastText: ~1 ms/call [6] → 1M tekstów ≈ 1000 s ≈ **17 min** na jednym rdzeniu, bez kosztu API.
- Koszt treningu ucznia: w [15] 240 modeli uczniów, w [17] setki próbek na klasę. Konkretnych kwot nie ma; to rząd godzin GPU, nie tysięcy dolarów.

### 2.7 Licencje, prywatność i ryzyka

**Licencje:**
- OpenAI Terms of Use: między użytkownikiem a OpenAI, w zakresie dozwolonym prawem, użytkownik zachowuje prawa do Input i jest właścicielem Output [24].
- Gemini API Additional Terms: "Google won't claim ownership over that content. You acknowledge that Google may generate the same or similar content for others and that we reserve all rights to do so." Zakaz użycia usług do tworzenia modeli konkurencyjnych; dla usług niepłatnych Google używa treści i odpowiedzi do ulepszania produktów, a ludzie mogą je przeglądać [25].
- Llama 3.1: licencja pozwala używać outputów do ulepszania innych modeli (zmiana względem Llama 3), ale wymaga m.in. umieszczenia "Llama" na początku nazwy modelu tworzonego z outputów [26].
- fastText LID: CC-BY-SA 3.0 [28]; NLLB LID: CC-BY-NC 4.0 (niekomercyjna) [28].

**Prywatność:** wysyłanie danych użytkowników do niepłatnych usług Gemini oznacza użycie do ulepszania produktów i możliwy przegląd przez ludzi [25]; do relabelingu trzeba używać płatnych usług lub modeli lokalnych i usuwać PII.

**Ryzyka jakościowe:**
- **Bias:** GPT-4/5 są najsłabsze na językach afrykańskich [1][2]; w Babel-670 382 języki mają F1 = 0 [1].
- **Halucynacje:** generacja w złym języku >10% w niektórych językach Indii [14]; language confusion w najlepszych modelach [11][12].
- **Model collapse:** trening wyłącznie na danych generowanych prowadzi do utraty ogonów rozkładu [20]; accumulate real + synthetic jest stabilny [21].
- **Amplifikacja biasu:** trening na syntetyce może wzmacniać uprzedzenia i pogarszać reprezentację mniejszości [22].
- **Kontaminacja benchmarków:** modele mogły widzieć FLORES/UDHR w pretreningu; to ryzyko, nie zmierzony fakt w tych pracach.

## 3. Wnioski dla projektu: konkretne eksperymenty

Kolejność według zysku do kosztu. Wszystkie eksperymenty zakładają ten sam podział testowy i raport per język.

**E1. Audyt: czy LLM wnosi jakikolwiek sygnał ponad GlotLID i fastText (najwyższy priorytet).**
- Co: 3000 tekstów - 1000 z FLORES dev, 1000 krótkich (≤20 znaków) z publicznych źródeł, 1000 z CommonLID. Puszczasz GlotLID, fastText lid.176, jeden LLM (GPT-4o-mini/GPT-5-mini lub lokalny Qwen z zamkniętą listą 100 etykiet + "unknown") i nasz model.
- Koszt: API ~$1-5 (wyliczenie własne z [27]); realny koszt to ludzki audyt 300-500 rozbieżności.
- Ryzyko: etykiety LLM są błędne w low-resource, a FLORES jest "czysty" i nie reprezentuje webu.
- Metryka: macro F1 vs human gold, Cohen/Fleiss kappa parami, recall per język, FPR.
- Kryterium porażki: LLM nie przebija GlotLID o ≥5 pkt F1 na żadnym z trzech slice'ów → zamknąć wątek "LLM jako etykieta" i nie wydawać więcej.

**E2. Destylacja etykiet LLM do naszego modelu 8,3 MB.**
- Co: 20 tys. trudnych przykładów (krótkie, pary bliskich języków: bs/hr, ms/id, nb/nn), etykiety LLM z zamkniętym zbiorem 100 + "unknown", consensus 2 z 3 modeli; do treningu wchodzą tylko próbki o wysokiej pewności, rozbieżności idą do audytu.
- Koszt: 20k × ~40 tokenów = 0,8M input ≈ $0,12-2 (zależnie od modelu) + zwykły trening.
- Ryzyko: uczeń dziedziczy błędy nauczyciela i jego bias geograficzny.
- Metryka: FLORES devtest, slice ≤20 znaków, CommonLID; regresja per język.
- Kryterium porażki: < +0,5 pkt średnio albo regresja >0,5 pkt na FLORES.

**E3. Syntetyczne krótkie teksty w 10 słabych językach.**
- Co: 5 tys. tekstów na język, generator open-weight (licencja + lokalnie), filtry: zgodność 2 z 3 LID, zgodność skryptu, deduplikacja, audyt 100 tekstów na język.
- Koszt: GPU + audyt 1000 tekstów; większy niż E1-E2, więc dopiero po nich.
- Ryzyko: >10% złego języka [14], bias nauczyciela, model collapse przy recyklingu [20].
- Metryka: ≤20 znaków per język, FLORES jako kontrola regresji.
- Kryterium porażki: brak zysku na krótkich albo spadek >0,5 pkt na FLORES.

**E4. Odporność na romanizację/transliterację.**
- Co: syntetyczna romanizacja danych treningowych (pair n-gram lub transliteracja LLM), test na zromanizowanym FLORES.
- Oczekiwany efekt: literatura dla 20 języków indic daje 74,7 → 85,4 F1 (syntetyka) → 88,2 (syntetyka + zebrany tekst) [9]; u nas nie wiadomo, bo model nie był testowany na romanizacji.
- Koszt: niski, bez API.
- Ryzyko: różne systemy romanizacji w 100 językach; można nauczyć model nieprawidłowych wzorców.
- Metryka: F1 na zromanizowanym slice, F1 na natywnym skrypcie (kontrola).
- Kryterium porażki: < +3 pkt F1 na romanizacji lub regresja >0,5 pkt na natywnym.

**E5. Decyzja "nie zastępować GlotLID" (koszt 0).**
- Jeśli E1 nie wykaże przewagi, LLM zostaje tylko jako druga opinia dla code-mixed/dialektów, a pipeline korpusowy zostaje na GlotLID/OpenLID - tak jak FineWeb2 i HPLT [4][5].
- Kryterium zmiany decyzji: E1 pokaże ≥5 pkt F1 przewagi na slice istotnym dla produktu i audyt potwierdzi etykiety.

## 4. Luki i sprzeczności

**SPRZECZNOŚĆ 1 - GPT-4 vs fastText.** W [1] GPT-4 ma wyższą dokładność (88,05 vs 83,77), ale niższe F1 (64,25 vs 74,02). W [2] i [23] GlotLID zdecydowanie wygrywa z LLM. To nie musi być sprzeczność: inne zbiory testowe, inne listy języków, inna metryka (dokładność vs macro F1), inny prompt. Ale pokazuje, że "LLM lepszy od fastText" zależy od metryki.

**SPRZECZNOŚĆ 2 - dane przemysłowe vs benchmark.** Ada raportuje 94,9% LLM vs 91,8% fastText [6], a CommonLID 70,3 GPT-5 vs 90,0 GlotLID [2]. Różnice: fastText ≠ GlotLID, etykiety Google Translate vs ludzkie, domena obsługi klienta vs web, 55 języków vs 1351. Cytowanie samego [6] jako "LLM bije LID" byłoby nadużyciem.

**SPRZECZNOŚĆ 3 - code-mixed.** COMI-LINGUA daje GPT-4o 92,7 F1 [7], a CodeMixBench ostrzega przed słabymi wynikami LLM na code-mixed między rodzinami [8]. Różnica: token-level 3 klasy na Hinglish vs różne zadania i 18 języków, inne prompty i metryki.

**SPRZECZNOŚĆ 4 - rozmiar nauczyciela.** Polyglot Teachers pokazuje, że rozmiar nie przewiduje jakości nauczyciela [15], a praktyka domyślnie bierze największy model. To spór o heurystykę wyboru, nie o wyniki.

**SPRZECZNOŚĆ 5 - model collapse.** Trening zastępujący dane syntetyką prowadzi do kolapsu [20], ale akumulowanie syntetyki z realną jest stabilne [21]. Wniosek zależy od workflow, nie od samej syntetyki.

**LUKI:**
- Brak pracy destylującej LLM do tekstowego LID <10 MB.
- Brak bezpośredniego eksperymentu "syntetyka LLM dla krótkich tekstów LID".
- Brak kosztowego studium relabelingu LID (API vs ludzie).
- Rzadko raportowana zgodność nauczycieli per język; dominują średnie.
- Możliwa kontaminacja benchmarków LID (FLORES, UDHR) w pretreningu LLM - niezmierzona; warunki licencji outputów różnią się między dostawcami.
- GlotLID ma własny bias (m.in. w stronę tekstów religijnych na webie) [2][4], więc "GlotLID jako gold" też nie jest czysty.

## 5. Źródła

1. Chen, W.-R., Adebara, I., Doan, K.D., Liao, Q., Abdul-Mageed, M. *Fumbling in Babel: An Investigation into ChatGPT's Language Identification Ability*. Findings of NAACL 2024, s. 4387-4413. https://aclanthology.org/2024.findings-naacl.274/
2. Ortiz Suarez, P., Burchell, L., Arnett, C., Mosquera-Gómez, R., Hincapie-Monsalve, S., et al. *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data*. 2026. arXiv:2601.18026 (także ACL 2026, DOI 10.18653/v1/2026.acl-long.1527). https://arxiv.org/abs/2601.18026
3. Kargaran, A.H., Imani, A., Yvon, F., Schütze, H. *GlotLID: Language Identification for Low-Resource Languages*. Findings of EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410/
4. Penedo, G., Kydlíček, H., Sabolčec, V., Messmer, B., Foroutan, N., Kargaran, A.H., Raffel, C., Jaggi, M., Von Werra, L., Wolf, T. *FineWeb2: One Pipeline to Scale Them All - Adapting Pre-Training Data Processing to Every Language*. 2025. arXiv:2506.20920. https://arxiv.org/abs/2506.20920
5. Burchell, L., de Gibert, O., Arefyev, N., Aulamo, M., Bañón, M., Chen, P., et al. *An Expanded Massive Multilingual Dataset for High-Performance Language Technologies (HPLT)*. ACL 2025, s. 17452-17485. https://aclanthology.org/2025.acl-long.854/
6. Algor, A., Levesque, A. *LLM-powered language detection*. Ada Labs, blog, październik 2025. https://www.ada.cx/labs/research/llm-powered-language-detection/
7. Sheth, R., Beniwal, H., Singh, M. *COMI-LINGUA: Expert Annotated Large-Scale Dataset for Multitask NLP in Hindi-English Code-Mixing*. Findings of EMNLP 2025, s. 7973-7992. https://aclanthology.org/2025.findings-emnlp.422/
8. Yang, Y., Chai, Y. *CodeMixBench: Evaluating Code-Mixing Capabilities of LLMs Across 18 Languages*. EMNLP 2025, s. 2139-2169. https://aclanthology.org/2025.emnlp-main.109/
9. Benton, A., Gutkin, A., Kirov, C., Roark, B. *Improving Informally Romanized Language Identification*. EMNLP 2025; arXiv:2504.21540. https://arxiv.org/abs/2504.21540
10. van der Goot, R. *Identifying Open Challenges in Language Identification*. ACL 2025, s. 18207-18227. https://aclanthology.org/2025.acl-long.891/
11. Marchisio, K., Ko, W.-Y., Bérard, A., Dehaze, T., Ruder, S. *Understanding and Mitigating Language Confusion in LLMs*. EMNLP 2024, s. 6653-6677. https://aclanthology.org/2024.emnlp-main.380/
12. Zhang, C., Huang, F., Yuan, C., Lin, J. *Language Confusion Gate: Language-Aware Decoding Through Model Self-Distillation*. ICLR 2026; arXiv:2510.17555. https://arxiv.org/abs/2510.17555
13. Chataigner, C., Taïk, A., Farnadi, G. *Multilingual Hallucination Gaps*. PMLR 279:133-155, 2025. https://proceedings.mlr.press/v279/chataigner25a.html
14. Manoj, G., Rachamalla, N.P., Kulkarni, A., Rajeev, G., Piplodiya, J., Menezes, A., Khan, S., Rana, S., Sah, M., Khatri, C., Agarwal, S. *BhashaKritika: Building Synthetic Pretraining Data at Scale for Indic Languages*. AAAI 2026; arXiv:2511.10338. https://arxiv.org/abs/2511.10338
15. Miranda, L.J.V., Vulić, I., Korhonen, A. *Polyglot Teachers: Evaluating Language Models for Multilingual Synthetic Data Generation*. EMNLP 2026, s. 10116-10144. https://aclanthology.org/2026.emnlp-main.440/
16. Anikina, T., Cegin, J., Simko, J., Ostermann, S. *A Rigorous Evaluation of LLM Data Generation Strategies for Low-Resource Languages*. EMNLP 2025, s. 8282-8303. https://aclanthology.org/2025.emnlp-main.418/
17. Pecher, B., Cegin, J., Belanec, R., Srba, I., Simko, J., Bielikova, M. *Better as Generators Than Classifiers: Leveraging LLMs and Synthetic Data for Low-Resource Multilingual Classification*. Findings of EACL 2026, s. 2840-2857. https://aclanthology.org/2026.findings-eacl.148/
18. Pangakis, N., Wolken, S. *Knowledge Distillation in Automated Annotation: Supervised Text Classification with LLM-Generated Training Labels*. NLP+CSS 2024, s. 113-131. https://aclanthology.org/2024.nlpcss-1.9/
19. Zhang, Y., Riesa, J., Gillick, D., Bakalov, A., Baldridge, J., Weiss, D. *A Fast, Compact, Accurate Model for Language Identification of Codemixed Text*. EMNLP 2018. https://aclanthology.org/D18-1030/
20. Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., Gal, Y. *AI models collapse when trained on recursively generated data*. Nature 631:755-759, 2024. https://www.nature.com/articles/s41586-024-07566-y
21. Kazdan, J., Schaeffer, R., Dey, A., Gerstgrasser, M., Rafailov, R., Donoho, D.L., Koyejo, S. *Collapse or Thrive: Perils and Promises of Synthetic Data in a Self-Generating World*. ICML 2025, PMLR 267:29469-29494. https://proceedings.mlr.press/v267/kazdan25a.html
22. Wyllie, S., Shumailov, I., Papernot, N. *Fairness Feedback Loops: Training on Synthetic Data Amplifies Bias*. FAccT 2024. https://facctconference.org/static/papers24/facct24-144.pdf
23. Beyene, L.H., Verma, V., Ma, M., Alabi, J.O., Schmidt, F.D., Nakatumba-Nabende, J., Adelani, D.I. *mSTEB: Massively Multilingual Evaluation of LLMs on Speech and Text Tasks*. ASRU 2025; arXiv:2506.08400. https://arxiv.org/abs/2506.08400
24. OpenAI. *Terms of Use*. 2026. https://openai.com/policies/terms-of-use/
25. Google. *Gemini API Additional Terms of Service*. 2026. https://ai.google.dev/gemini-api/terms
26. Meta. *Introducing Llama 3.1* (i Llama 3.1 Community License Agreement). 2024. https://ai.meta.com/blog/meta-llama-3-1/ ; licencja: https://huggingface.co/meta-llama/Llama-3.1-70B
27. OpenAI. *GPT-4o mini - model details i cennik*. 2025. https://developers.openai.com/api/docs/models/gpt-4o-mini
28. Facebook/Meta. *Language identification - fastText docs*. 2017 (aktualizowane). https://fasttext.cc/docs/en/language-identification.html
