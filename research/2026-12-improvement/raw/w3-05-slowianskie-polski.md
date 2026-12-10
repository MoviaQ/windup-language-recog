# W3-5: Polski i języki słowiańskie w LID

Data: 2026-12-09. Projekt: Wind-Up Language Recognition, model v23, 100 kodów ISO 639-1. Zakres: trudności LID dla polskiego, blisko spokrewnione języki słowiańskie, warianty skryptu, korpusy i benchmarki, opublikowane wyniki, wsparcie komercyjne. **(zmierzone)** = liczba z publikacji lub oficjalnego zasobu; **(obliczone)** = arytmetyka na podanych liczbach; **(ekstrapolacja)** = mój wniosek bez pomiaru.

## 1. Wnioski

1. **Polski jako pełne, czyste zdanie jest łatwy; jako krótka, zaszumiona wiadomość - nie.** OpenLID na FLORES: F1 0,9956, FPR 0,0045 (NLLB: 0,9849 / 0,0153) **(zmierzone)**. GlotLID v4 na GlotTeście: `pol_Latn` 0,9726, czeski 0,9965, słowacki 0,9895 **(zmierzone, różne supporty - to nie ranking)**.
2. **Diakrytyki to najsilniejszy pojedynczy sygnał ortograficzny.** Na 13 językach F1 dla 10 znaków rośnie z 49% (bez diakrytyków) do 62% (z), a dla 20 znaków z 65% do 78% **(zmierzone)**. W polskich tweetach 10,93% wiadomości nie ma diakrytyków **(zmierzone)**.
3. **Fleksja polskiego karze cechy słownikowe, nie znakowe.** PoliMorf: 44 tys. leksemów, 4 mln form, 6,5 mln interpretacji **(zmierzone)**. N-gramy znakowe i sufiksy są więc właściwe, a słownikowe cechy trzeba traktować ostrożnie.
4. **Mieszanie polskiego z angielskim jest normą.** W korpusie 60 tys. słów z Facebooka: 370 przełączeń, 82% wewnątrzzdaniowych **(zmierzone)**. W ticketach techniczne terminy angielskie są prawdopodobnie jeszcze częstsze - jednoetykietowy model musi świadomie wybrać język dominujący.
5. **Najtrudniejsza grupa słowiańska to BCMS (bs/hr/sr).** GlotLID v4: `bos_Latn` 0,9348, `hrv_Latn` 0,9417, `srp_Latn` 0,9521, `srp_Cyrl` 0,9970 **(zmierzone)**. FastSpell: `bs` 0,370, `hr` 0,541, `sr` 0,493, ale `hbs` 0,983 **(zmierzone)**. Nawet rodowici annotatorzy w DSL 2014 mieli najlepszy wynik 25% na 12 zdaniach **(zmierzone, mała próba)**.
6. **Czeski/słowacki jest łatwy na gazetach i trudny, gdy zdanie jest poprawne w obu językach.** DSL 2014: kilka systemów osiągnęło 100% na grupie cz/sk **(zmierzone)**. W CHALIS na zdaniach wspólnych OpenLID przypisał 91% do czeskiego, GlotLID 83%, fastText 62% do słowackiego **(zmierzone)**; wspólne słownictwo top-10k to 2 339 słów.
7. **Ru/uk/be mylą się najmocniej w mowie, a w tekście nierówno.** W słuchowym LID 11 języków słowiańskich najgorsza para to białoruski-ukraiński, dalej cz/sk/pl i sr/hr/sl **(zmierzone)**. GlotLID v4: `rus_Cyrl` 0,9257, `ukr_Cyrl` 0,9722, `bel_Cyrl` 0,9980 **(zmierzone)**. Na tokenach UA-RU: GlotLID F1 0,75, BERT 0,98; 7,6% lematów ukraińskich pokrywa się z rosyjskimi **(zmierzone)**.
8. **Bułgarski/macedoński są łatwe w natywnym skrypcie, a katastrofalne po transliteracji.** DSL 2015: praktycznie 100% poprawnych odpowiedzi, dlatego w 2016 wykluczono te języki **(zmierzone)**. W CHALIS transliteracja cyrylica→łacina dała F1 0,00 dla fastText, OpenLID i GlotLID dla bg, mk, ru i sr **(zmierzone)**.
9. **Cecha skryptu pomaga wariantom serbskim i miksom, ale nie polskiemu.** FastSpell: cyrylica→serbski, łacina→chorwacki **(zmierzone)**; `srp_Cyrl` 0,9970 vs `srp_Latn` 0,9521 **(zmierzone)**. Polski jest tylko w łacinie, a ru/uk/be wszystkie w cyrylicy - jawna cecha skryptu ich nie rozdzieli.
10. **Nasz główny webowy benchmark nie mówi nic o polskim.** W CommonLID polski ma 1 linię, czeski 933, bułgarski 109, ukraiński 2, rosyjski 4 003; brak słowackiego, chorwackiego, bośniackiego, serbskiego, słoweńskiego, macedońskiego i białoruskiego **(zmierzone z tabeli pokrycia)**. Nasze 95,65% ogółem nie jest dowodem dla polskiego.

## 2. Szczegóły

### 2.1. Co jest realnie trudne dla polskiego

**Fleksja.** Jeden leksem ma wiele form, więc słowniki puchną, a rzadkie formy są rzadkie w danych. PoliMorf: 44 tys. leksemów, 4 mln form i 6,5 mln interpretacji morfosyntaktycznych (Ogrodniczuk i in., 2017). To argument za n-gramami znakowymi, które uczą się końcówek i wzorców liter, a nie całych haseł.

**Diakrytyki.** `ą ć ę ł ń ś ź ż` (i `ó`) są wysoce dyskryminacyjne, ale w nieformalnym pisaniu znikają. W polskich tweetach politycznych 10,93% wiadomości miało brakujące diakrytyki, 26,23% - skróty, 12% - emotikony, a jakikolwiek „problem leksykalny" dotyczył 49,40% **(zmierzone)**. Usunięcie diakrytyków kosztowało w CHALIS czeski/słowacki 8-18 punktów F1 w fastText/OpenLID/GlotLID i 23-35 punktów w GCLD3 **(zmierzone)**; dla polskiego analogicznego pomiaru nie ma - to luka, nie liczba.

**Krótkie teksty.** Na 10 znakach bi-LSTM miał 91,37% acc@1 na OpenSubtitles, fastText dotrenowany 84,13%, langid.py 53,47% (Toftrup i in., 2021) **(zmierzone)**. Nasze 93,30% na prefiksach FLORES ≤20 znaków **(nasz pomiar)** dotyczy czystych zdań formalnych, nie tytułów ticketów.

**Mieszanie z angielskim.** Pańka (2021): 60 tys. słów z Facebooka, 370 przełączeń, 82% wewnątrzzdaniowych, 11% międzyzdaniowych, 7% tag-switching. W supportcie dochodzi terminologia techniczna („login", „error 500", „payment failed") i nazwy produktów. Fragment ma dwa języki, a model zwraca jeden.

**Domena i nazwy własne.** Nazwy miast, osób i firm bywają głównym sygnałem - i główną pułapką. W DSL 2014 ludzcy annotatorzy mylili się na zdaniach z nazwami własnymi **(zmierzone jakościowo)**.

**Warianty regionalne.** Brak etykiet dla kaszubskiego (`csb`), śląskiego (`szl`) i rusińskiego (`rue`) oznacza, że taki tekst siłą trafi do polskiego (albo innego języka). Dla routingu to może być akceptowalne - trzeba to tylko udokumentować.

### 2.2. Które pary słowiańskie są mylone i dlaczego

**Bośniacki / chorwacki / serbski (BCMS).** Wszystkie standardy opierają się na dialekcie sztokawskim; różnice są głównie leksykalne, ortograficzne i polityczne. langid.py na 600 dokumentach SETimes: 87,7% ogółem, ale tylko 69,5% recall dla bośniackiego; naiwny Bayes 95,7%, blacklist 97% (Tiedemann i Ljubešić, 2012) **(zmierzone)**. DSL 2014: najlepszy system 93,6% na grupie A, gdy cz/sk miała 100% **(zmierzone)**. GlotLID v4 ma 0,93-0,95 dla łacińskich wariantów, FastSpell 0,37-0,54 indywidualnie i 0,983 dla `hbs` **(zmierzone)**. OpenLID-v3 na Twitterze: precyzja 37,2 (bs), 80,0 (hr), 100 (sr-Latn); recall 76,2 / 54,5 / 30,9 **(zmierzone)**. Bośniacki zbiera najwięcej fałszywych trafień, serbski łaciński ma najniższy recall.

Dlaczego: te same słowa i gramatyka, wspólna historia standardów, a różnice leksykalne (`hljeb`/`hleb`/`kruh`, `kahva`/`kava`/`kafa`) są rzadsze niż wspólne słownictwo. Dochodzi skrypt: serbski ma cyrylicę i łacinę, bośniacki i chorwacki tylko łacinę. Vitas (2016) pokazuje, że SETimes jest stronniczy korpusowo **(zmierzone jakościowo)**.

**Czeski / słowacki.** W długim tekście gazetowym `ě ř ů` vs `ô ä ĺ ŕ` prawie całkowicie rozwiązują zadanie: najlepsze systemy miały 99,9-100% w DSL 2014 **(zmierzone)**. Problem zaczyna się, gdy zdanie jest poprawne w obu językach. Wtedy klasyfikator wieloklasowy wybiera język lepiej reprezentowany w danych: w CHALIS OpenLID dał 91% czeski/9% słowacki, GlotLID 83%/17%, fastText 38%/62% **(zmierzone)**. Usunięcie diakrytyków obniża F1 do 0,81-0,92 **(zmierzone)**.

**Polski / czeski / słowacki.** Nie znalazłem dedykowanego benchmarku tekstowego - to luka. W słuchowym LID 11 języków pomyłki PL↔CZ i PL↔SK były w czołówce po białorusko-ukraińskiej **(zmierzone)**. Wszystkie trzy są zachodniosłowiańskie i dzielą rdzenie oraz końcówki; pełna ortografia daje mocny sygnał (`ą ę ł` vs `ě ř ů` vs `ô ĺ ŕ`), ale po usunięciu diakrytyków znacznie mniej.

**Rosyjski / ukraiński / białoruski.** Wspólna cyrylica i wiele kognatów. GlotLID v4: `rus_Cyrl` 0,9257, `ukr_Cyrl` 0,9722, `bel_Cyrl` 0,9980 - różne supporty, więc to nie ranking trudności **(zmierzone, ostrzeżenie)**. Na tokenach UA-RU 7,6% lematów ukraińskich pokrywa się z rosyjskimi, a GlotLID dostał F1 0,75 wobec 0,98 BERT **(zmierzone)**. W mowie najgorsza para to BY↔UA: są sobie bliższe fonetycznie niż rosyjskiemu (Mateju i in., 2018) **(zmierzone)**.

**Bułgarski / macedoński.** W natywnej cyrylicy różnice (`ъ щ ѝ` vs `ќ ѓ ѕ`) wystarczają: DSL 2015 dał praktycznie 100%, a w 2016 języki wykluczono **(zmierzone)**. Po transliteracji na łacinę różnice znikają i systemy dostały F1 0,00 (CHALIS) **(zmierzone)**.

**Słoweński / chorwacki.** FastSpell: `sl` 0,925, `hr` 0,641 (osobne zbiory) **(zmierzone)**; w słuchowym LID grupa SI/RS/HR była trudna **(zmierzone)**.

**Warianty skryptu i `hbs`.** Serbski ma cyrylicę jako oficjalną, ale Serbowie piszą też łaciną. GlotLID v4: `srp_Cyrl` 0,9970, `srp_Latn` 0,9521, `hrv_Latn` 0,9417, `bos_Latn` 0,9348 **(zmierzone)**. GlotLID v3 miał `cnr_Latn` (0,7622), ale v4 ją wykluczył jako „not reliable on independent benchmarks" **(zmierzone)**. FastSpell grupuje bs/hr/sr/me jako `hbs` i osiąga 0,983 wobec 0,37-0,54 indywidualnie **(zmierzone)**. W {bs,hr,sr}WaC na `.rs` 16,7% dokumentów było w >90% cyrylicą, na `.ba` 3,2%; twórcy przekonwertowali wszystko na łacinę, aby wspólnie anotować (Ljubešić i Klubička, 2014) **(zmierzone)**.

### 2.3. Korpusy i benchmarki: rozmiary i licencje

- **Wikipedia** (2026-12-09): pl 1 717 215 artykułów, cs 604 168, sk 262 829, hr 237 181, sr 712 039, bs 99 242, sl 200 193, bg 313 577, mk 167 469, uk 1 446 354, be 278 127, ru 2 133 901. CC BY-SA.
- **Tatoeba**: pl 137 259 zdań, cs 90 347, sk 33 444, hr 6 603, sr 52 127, bs 1 760, sl 3 618, bg 25 725, mk 78 262, uk 188 996, be 14 430, ru 1 245 183. Domyślnie CC BY 2.0 FR.
- **OpenSubtitles v2018 (OPUS)**: en-pl 41 998 942 par, 213 590 656 tokenów polskich. Warunki zależą od źródła (napisy użytkowników) - przed redystrybucją sprawdzić ToU.
- **CLARIN.si**: hrWaC 2.1 - 1 397 757 548 tokenów; bsWaC 1.1 - 286 865 790; srWaC 1.1 - 554 627 647. CC BY-SA 4.0. Najlepsze otwarte źródła dla BCMS z szumową etykietą języka.
- **NKJP**: 1,8 mld segmentów (ok. 1,5 mld słów), w tym 300 mln zrównoważonych i 1 mln ręcznie anotowanych. W pełni dostępny jest 1M podkorpus (CC BY); reszta tylko do przeszukiwania z powodu praw autorskich. Wyszukiwarka PELCRA: CC BY-NC-SA 3.0.
- **FLORES-200**: 997 dev / 1012 devtest na język, CC BY-SA 4.0.
- **CHALIS (2026)**: 4 pary „kuzynów" (cs/sk, es/ca, pt/gl, da/no) + szum ortograficzny. CC BY-NC 4.0 - tylko ewaluacja. Nie ma polskiego.
- **DSLCC (VarDial)**: gazety, 18 tys. treningu + 2 tys. dev + 1 tys. testu na język (v1.0); 20 tys. treningu na język (v3.0/v4.0). Grupy bs/hr/sr, cs/sk (2014), bg/mk (2015). Do badań.
- **BENCHić-lang**: Twitter (ok. 123 userów w teście) + SETimes dla bs/cnr/hr/sr; ParlaSent BCS ok. 18 tys. zdań (wg OpenLID-v3).
- **Surzhyk**: OCUS ok. 730 tys. form słownych (niepubliczny), ParlMix-UA-RU 150 tys. tokenów, CC BY 4.0.

### 2.4. Opublikowane efekty i co pomaga

- **Char n-gramy > słowa i > sieci na małych danych.** DSL 2016: najlepszy SVM na znakowych n-gramach 1-7 (F1 89,4 na 12 językach), Uppsala CNN na słowach 82,5 **(zmierzone)**. DSL 2017: najlepszy ważony F1 0,927 **(zmierzone)**.
- **Dwustopniowość: najpierw grupa, potem język.** Tak działało wiele zwycięskich systemów - to bezpośrednio odpowiada naszym grupom typu `hbs`.
- **Słowniki pomagają tylko z drugą opinią.** FastSpell łączy fastText z Hunspellem: dla BCMS indywidualnie 0,37-0,54, jako `hbs` 0,983 **(zmierzone)**. Spell-check potwierdza makrojęzyk, nie rozdziela standardów.
- **Diakrytyki mają wysoką moc na krótkich stringach** (Konstantopoulos, 2007) **(zmierzone)**; w CHALIS ich usunięcie obniża czeski/słowacki o 8-18 pkt F1 w fastText/OpenLID/GlotLID i 23-35 pkt w GCLD3 **(zmierzone)**.

### 2.5. Wsparcie komercyjne i znane skargi

- **DeepL.** Wspiera polski, czeski, słowacki, słoweński, bułgarski, macedoński, ukraiński, rosyjski oraz - od listopada 2025 - chorwacki, bośniacki i serbski. Wcześniej BCMS nie był wspierany: w repo `deepl-api-issues` był wniosek #47 „Add Serbo-Croatian to the language list" (2025). Nadal występują ograniczenia funkcji (glosariusze, ton formalny).
- **Google.** Osobne kody dla bs, hr, sr, cs, sk, pl, sl, bg, mk, uk, be, ru; serbski jest „experimental support" w liście modeli tłumaczeniowych, polski i czeski - pełne.
- **Azure (Microsoft Translator).** Bosnian (Latin), Croatian, Czech, Polish, Serbian Cyrillic, Serbian Latin, Slovak, Slovenian, Bulgarian, Macedonian, Ukrainian, Russian. Bośniacki tylko w łacinie, serbski ma dwa osobne kody - dobra praktyka, której nasze API nie ma (mamy `sr` z wariantami w raportach).
- **AWS Translate.** 75 języków, w tym pl, cs, sk, hr, bs, sr, sl, bg, mk, uk, ru; brak białoruskiego. Serbski ma jeden kod `sr`.
- **Dla klienta:** listy języków nie mówią, jak dobrze działa LID. DeepL do 2025 nie miał BCMS, Google oznacza serbski jako eksperymentalny, AWS nie ma białoruskiego. Naszą przewagą może być mierzona obsługa wariantów skryptu i grup `hbs`, nie sama obecność kodu.

## 3. Co z tego wynika: eksperymenty i zmiany dla naszego projektu

Kolejność według zysku do kosztu. „Efekt" to ekstrapolacja, nie nasz pomiar.

**A. Diagnostyka słowiańska bez trenowania.**
Efekt: mapa tego, gdzie tracimy. Koszt: 0,5-1 dnia. Ryzyko: małe supporty dla bs/sr_Latn/sl/mk dają szerokie CI. Metryka: per-język F1, FPR, top-20 par pomyłek, długości 1-20/21-50/51-100/100+ znaków. Kryterium porażki: brak pary z supportem ≥100 i F1 < 0,8 - wtedy nic nowego się nie dowiemy.

**B. Raport grupy `hbs` obok strict (bs/hr/sr).**
Efekt: 0 na jakości, uczciwa liczba dla produktu (już mamy 96,28% grouped vs 63,86% raw dla bs/hr). Koszt: 2 godziny. Ryzyko: utrwalenie złudzenia, że „grupowe" = poprawne. Metryka: grouped accuracy, strict macro-F1. Kryterium porażki: grouped nie poprawia o ≥10 pkt ponad strict.

**C. Stress test polskiego: diakrytyki, obcięcie, homoglify.**
Efekt (ekstrapolacja): spadek F1 po usunięciu diakrytyków o 5-15 pkt na krótkich tekstach. Koszt: 0,5 dnia (FLORES + Wikipedia + OpenSubtitles, warianty bez diakrytyków, prefiksy 10/20 znaków, homoglify). Ryzyko: kontaminacja - najpierw shingle/near-dup z treningiem. Metryka: ΔF1 per warunek. Kryterium porażki: spadek <2 pkt po usunięciu diakrytyków - wtedy priorytet diakrytyków jest błędny.

**D. Kalibracja progów per język dla polskiego i sąsiadów.**
Efekt: lepsza precyzja akceptacji przy stałym FPR (cel ≤1% FP na klasę). Koszt: 0,5-1 dnia, bez treningu. Ryzyko: przeuczenie progów na małym zbiorze - użyć held-out. Metryka: coverage, accepted precision, FPR per język, ECE. Kryterium porażki: accepted precision nie rośnie albo coverage spada >5 pkt.

**E. Augmentacja: losowe usuwanie diakrytyków + wstawki angielskie.**
Efekt (ekstrapolacja): +0,5-2 pkt na zaszumionym krótkim polskim; ryzyko pogorszenia cz/sk. Koszt: 1 dzień + 1 trening. Ryzyko: model przestanie odróżniać cz/sk od pl i od siebie. Metryka: Δ na ≤20 znaków po korekcji błędów, Δ na cz/sk FLORES, Δ na pełnych zdaniach. Kryterium porażki: poprawa <0,5 pkt na pl albo spadek >0,5 pkt na cz/sk.

**F. Cecha skryptu / osobna normalizacja cyrylica-łacina.**
Efekt (ekstrapolacja): 0-1 pkt dla sr_Latn i grupy hbs; prawdopodobnie 0 dla polskiego. Koszt: 1-2 dni + trening. Ryzyko: pogorszenie tekstu transliterowanego (CHALIS: F1 0 po transliteracji). Metryka: F1 sr_Latn, F1 hbs-grouped, F1 pl, F1 na tekście transliterowanym. Kryterium porażki: brak wzrostu sr_Latn/hbs lub spadek pl >0,2 pkt.

**G. Zbiór produktowy: 200-300 polskich ticketów (2 adnotatorów + adjudykacja).**
Efekt: jedyna prawdziwa miara produktowa; przy 200 polskich ticketach połowa CI to 3-6 pp (dla trafności 0,95-0,8), przy 400 - 2-4 pp **(obliczone)**. Koszt: 1-2 tygodnie pracy ludzkiej + zgoda właściciela danych. Ryzyko: dane osobowe (anonimizacja przed adnotacją), IAA < 0,667. Metryka: F1 pl, coverage, accepted precision, % mixed PL-EN, macierz pomyłek pl↔cs/sk/uk/ru/en. Kryterium porażki: α < 0,667 albo <100 polskich przykładów.

**H. Dane PL-EN mixed i etykieta drugiego języka (multi-label).**
Efekt (spekulacja): +1-3 pkt exact match na wiadomościach mieszanych. Koszt: 2-4 dni + trening. Ryzyko: syntetyczne mieszanki nie przypominają realnych; może spaść monolingwalny F1. Metryka: FM/PM na własnym zbiorze mixed, F1 monolingwalny pl/en. Kryterium porażki: FM nie rośnie o ≥2 pkt albo F1 en/pl spada >0,5 pkt.

## 4. Luki i sprzeczności

- **Luka: brak polskich liczb LID na krótkich, zaszumionych tekstach.** Najbliższe dowody: CHALIS (cz/sk) i 13-językowy eksperyment na stringach (Konstantopoulos). To ekstrapolacja, nie pomiar polskiego.
- **Luka: brak benchmarku pl/cs/sk.** CHALIS nie ma polskiego; DSL nigdy nie miał grupy polskiej. „Pl jest łatwy" opiera się na FLORES i GlotTeście, nie na trudnych parach.
- **Sprzeczność: „polski łatwy" vs „średni".** OpenLID 0,9956 (FLORES) vs GlotLID 0,9726 (GlotTest) to różne benchmarki i supporty - nie ranking.
- **Sprzeczność w CHALIS.** Tekst mówi, że OpenLID i GlotLID dają >90% czeskiego na zdaniach wspólnych, ale tabela daje GlotLID 83% czeskiego i 17% słowackiego.
- **Sprzeczność: status BCMS.** Część prac traktuje je jako jeden makrojęzyk (`hbs`), część jako cztery języki. GlotLID v4 wykluczył `cnr_Latn`, FastSpell grupuje `hbs` - to różne decyzje o etykiecie, nie o danych. Zawsze raportować strict i grouped.
- **Luka: IAA dla BCMS.** 25% najlepszego annotatora w DSL 2014 to 12 zdań - nie „niemożliwe", tylko „bardzo trudne".
- **Luka: polskie zgłoszenia supportu.** Nie znalazłem badania LID na polskich ticketach. Są tweety i code-switching PL-EN, ale nie support.
- **Sprzeczność: DeepL.** Skargi sprzed listopada 2025 mówią „brak BCMS", ale od listopada 2025 BCMS jest wspierany. Aktualne ograniczenia dotyczą funkcji i wariantów regionalnych, nie listy języków.
- **Luka: serbski w Google.** „Experimental" w liście Translation LLM, ale pełne kody w NMT - nie wiadomo, czy to jakość wykrywania, czy tylko model LLM.

## 5. Źródła

1. Tiedemann, J., Ljubešić, N. (2012). *Efficient Discrimination Between Closely Related Languages*. COLING. https://aclanthology.org/C12-1160.pdf
2. Ljubešić, N., Klubička, F. (2014). *{bs,hr,sr}WaC - Web Corpora of Bosnian, Croatian and Serbian*. WaC-9. https://aclanthology.org/W14-0405.pdf
3. Zampieri, M. i in. (2014). *A Report on the DSL Shared Task 2014*. VarDial. https://aclanthology.org/W14-5307.pdf
4. Malmasi, S. i in. (2016). *Discriminating between Similar Languages and Arabic Dialect Identification: A Report on the Third DSL Shared Task*. VarDial. https://aclanthology.org/W16-4801.pdf
5. Zampieri, M. i in. (2017). *Findings of the VarDial Evaluation Campaign 2017*. https://aclanthology.org/W17-1201.pdf
6. Goutte, C. i in. (2016). *Discriminating Similar Languages: Evaluations and Explorations*. LREC. https://aclanthology.org/L16-1284.pdf
7. Rupnik, P., Kuzman, T., Ljubešić, N. (2023). *BENCHić-lang: A Benchmark for Discriminating between Bosnian, Croatian, Montenegrin and Serbian*. VarDial. https://aclanthology.org/2023.vardial-1.11.pdf
8. Fedorova, M. i in. (2026). *OpenLID-v3: Improving the Precision of Closely Related Language Identification - An Experience Report*. VarDial. https://arxiv.org/abs/2602.13139
9. Kargaran, A. H. i in. (2023). *GlotLID: Language Identification for Low-Resource Languages*. Findings of EMNLP. https://aclanthology.org/2023.findings-emnlp.410/ ; tabele per-language v3/v4: https://github.com/cisnlp/GlotLID
10. Burchell, L. i in. (2023). *An Open Dataset and Model for Language Identification*. ACL Short. https://aclanthology.org/2023.acl-short.75v2.pdf
11. Tichý, M., Libovický, J. (2026). *CHALIS: A Challenge Dataset for Language Identification in Difficult Scenarios*. WaC-13. https://aclanthology.org/2026.wac-1.1.pdf
12. Bañón, M. i in. (2024). *FastSpell: The LangId Magic Spell*. LREC-COLING. https://aclanthology.org/2024.lrec-main.626.pdf
13. Toftrup, M. i in. (2021). *A reproduction of Apple's bi-directional LSTM models for language identification in short strings*. EACL SRW. https://aclanthology.org/2021.eacl-srw.6.pdf
14. Konstantopoulos, S. (2007). *What's in a Name?* arXiv:0710.1481. https://arxiv.org/abs/0710.1481
15. Ogrodniczuk, M. i in. (2017). *Lexical Correction of Polish Twitter Political Data*. LaTeCH-CLfL. https://aclanthology.org/W17-2215.pdf
16. Pańka, D. (2021). *Polish-English Code-Switching in the Language of Polish Facebook Users*. TAPSLA 7(1). https://doi.org/10.31261/TAPSLA.7791
17. Kanishcheva, O. i in. (2026). *Study of Language Identification Task on the Token Level for Ukrainian-Russian Code-Mixing Dataset*. NEJLT. https://doi.org/10.3384/nejlt.2000-1533.2026.5725
18. Mateju, L. i in. (2018). *Using Deep Neural Networks for Identification of Slavic Languages from Acoustic Signal*. Interspeech. https://www.isca-archive.org/interspeech_2018/mateju18_interspeech.pdf
19. Przepiórkowski, A. i in. (2012). *National Corpus of Polish*. https://nlp.ipipan.waw.pl/Bib/prz:etal:11a.pdf ; PELCRA NKJP: https://pelcra-nkjp.clarin-pl.eu/
20. OPUS - OpenSubtitles v2018. https://opus.nlpl.eu/ (liczby przez `opusapi`)
21. Tatoeba - statystyki języków: https://tatoeba.org/en/stats/sentences_by_language ; warunki: https://tatoeba.org/en/terms_of_use
22. Wikimedia - List of Wikipedias: https://meta.wikimedia.org/wiki/List_of_Wikipedias
23. CLARIN.si: hrWaC 2.1 https://hdl.handle.net/11356/1064 ; bsWaC 1.1 https://hdl.handle.net/11356/1062 ; srWaC 1.1 https://hdl.handle.net/11356/1063
24. Ortiz Suarez, P. i in. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data*. ACL. https://arxiv.org/abs/2601.18026
25. Vitas, D. (2016). *How to Differentiate the Closely Related Standard Languages?* CLIB. https://aclanthology.org/2016.clib-1.1.pdf
26. FLORES-200 - karta zbioru: https://huggingface.co/datasets/facebook/flores
27. DeepL - Translator languages: https://support.deepl.com/hc/en-us/articles/360019925219-DeepL-Translator-languages ; zapowiedź 100+ języków (2025-11-05): https://www.linkedin.com/feed/update/urn:li:activity:7391817840112271360
28. Google Cloud Translation - language support: https://docs.cloud.google.com/translate/docs/languages
29. Azure Translator - language support: https://learn.microsoft.com/en-us/azure/ai-services/translator/language-support
30. Amazon Translate - supported languages: https://docs.aws.amazon.com/translate/latest/dg/what-is-languages.html
31. DeepL API issues #47: https://github.com/deeplcom/deepl-api-issues/issues/47
