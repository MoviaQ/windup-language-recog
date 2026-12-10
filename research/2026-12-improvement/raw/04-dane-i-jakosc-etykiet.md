# 04 - Dane treningowe, jakość etykiet i budowa korpusu LID

Data: 2026-12-09. Zakres: korpusy wielojęzyczne i ich licencje, udokumentowane błędy etykiet, metody czyszczenia, deduplikacja i leakage, miks domenowy, krótkie teksty, makrojęzyki, klasa „und", dane syntetyczne, nowości 2025-2026.

## 1. Najważniejsze wnioski

- **Skala danych nie jest wąskim gardłem - precyzja na prawdziwym webie jest.** Modele LID z F1 powyżej 95% na testach dawały w realnym crawl-u medianę tylko 5,5% tekstu we właściwym języku; po przejściu na semi-supervised LID i filtry słownikowe mediana wzrosła do 71,2% (Caswell et al., 2020). W 2026 r. najlepszy z ośmiu testowanych modeli na CommonLID (109 języków, tekst web) osiąga ok. 60 macro-F1, podczas gdy na FLORES+ modele osiągają ok. 99 F1 (Ortiz Suarez et al., 2026; Fedorova et al., 2026).
- **Audyty ludzkie znajdują zepsute korpusy w każdym dużym zbiorze.** Na 205 przeaudytowanych korpusach z pięciu zbiorów 15 nie miało ani jednego użytecznego zdania, a 87 miało mniej niż 50% użytecznego tekstu; średnia macro „poprawnych" zdań wahała się od 24% (WikiMatrix) do 87% (OSCAR) (Kreutzer et al., 2022).
- **Najwięcej złego języka było w mC4:** macro 15,98% zdań w innym języku i 11,40% treści nielingwistycznej; OSCAR odpowiednio 6,26% i 6,54%, CCAligned 9,44% i 31,42% (Kreutzer et al., 2022).
- **Kody językowe to osobna warstwa błędów.** Udokumentowano 83 problematyczne korpusy: 70 w JW300, 8 w CCAligned, 3 w OSCAR, po 1 w mC4 i WikiMatrix; 48 z 417 etykiet JW300 to rzekome języki migowe, w rzeczywistości głównie angielski lub hiszpański (Kreutzer et al., 2022).
- **Długi ogon to w dużej mierze teksty religijne.** W audycie MADLAD-400 141 z 498 języków miało znaczący udział Biblii, a 37 - publikacji JW; w GlotCC dla języków z mniej niż 100 dokumentami 43-44% treści pochodziło ze stron religijnych (Kudugunta et al., 2023; Kargaran et al., 2024).
- **Bliskie języki pozostają nierozwiązane.** GlotLID v3 notuje najniższe F1 dla bos_Latn/hrv_Latn/cnr_Latn: 0,72/0,75/0,76; w HPLT 3.0 połowa „bośniackiego" okazała się serbskim w łacince; 40% próbek „nynorsk" z FastSpell było też poprawnych w bokmål (Kargaran et al., 2024; Fedorova et al., 2026).
- **Kontaminacja benchmarków jest realna i mierzalna.** GlotLID usuwa z treningu zdania pokrywające się z UDHR - dla 25 języków kontaminacja przekraczała 10%, głównie przez Wikipedię i Tatoeba; UDHR jest jednocześnie często używane jako dane treningowe, co zawyża wyniki (Kargaran et al., 2023; Ortiz Suarez et al., 2026).
- **Deduplikacja ma mierzalny zysk.** W C4 jedno 61-słowne zdanie występowało 61 036 razy; 4,6% walidacji C4 miało near-duplikat w treningu; po deduplikacji modele generowały ok. 10 razy mniej tekstu skopiowanego z treningu przy tej samej lub lepszej perplexity (Lee et al., 2022).
- **Krótkie i hałaśliwe teksty to najsłabszy punkt LID.** GlotLID: F1 93,3 na FLORES, ale 64,6 na SMOL i 71,8 na TweetLID; OpenLID 86,8 → 46,1 na SMOL; code-switching w pełnym dopasowaniu to prawie wszędzie 0, najlepszy wynik 16,0 (eu-es) (Ojo et al., 2025). GlotLID v4 wytrenowano na losowych krótkich fragmentach linii właśnie z tego powodu (cisnlp, 2026).
- **Nowy stan rzeczy (2025-2026):** FineWeb2 (20 TB, 5 mld dokumentów, 1870 etykiet), HPLT 4.0 (194 języki), CommonLID (373 tys. linii web), OpenLID-v3 (194 języki + klasa zxx), GlotLID v4 (2060 etykiet).

## 2. Szczegóły

### 2.1 Korpusy i licencje

- **HPLT 2.0 / 4.0** - 191 języków w wersji 2.0, 194 w 4.0; wersja 2.0 ma łącznie ok. 3,0×10^11 segmentów. Licencja CC0-1.0, źródła to głównie Internet Archive i Common Crawl (HPLT, 2025; HPLT, 2026). To najczystsza licencyjnie opcja dla 188 języków.
- **FineWeb-2** - 20 TB, 5 mld dokumentów, 1870 podzbiorów język-script, licencja ODC-By. LID robi GlotLID v3, progi dobierane per język, a dla języków niskich zasobów stosowano filtry słownikowe z GlotLID-C (Penedo et al., 2025).
- **OpenLID-v2 / v3** - v2: 121 mln linii, 201 klas, dane treningowe w pełni otwarte (Burchell et al., 2023); v3: 194 języki + „not-a-language", źródła to OpenLID-v2, GlotLID-C (tylko podzbiory uznane za niehałaśliwe) i Wikipedia (Fedorova et al., 2026).
- **GlotCC** - 2 TB, 1275 etykiet język-skrypt, 685 mln dokumentów. Pipeline na licencji Apache 2.0, dane na warunkach Common Crawl Terms of Use (Kargaran et al., 2024).
- **OSCAR 23.01** - 151 języków. Metadane i adnotacje są CC0-1.0, ale treść to crawl z Common Crawl, do którego OSCAR nie rości praw autorskich; dostęp jest gate'owany, a w 2026 r. zawieszony (OSCAR, 2023).
- **GlotLID-C** - 289 mln zdań, 40 GB, 1832 języki. Model na Apache 2.0, korpus tylko do badań na wniosek (Kargaran et al., 2023; cisnlp, 2026).
- **MADLAD-400** - ok. 3 bln tokenów clean (2,8 bln w tabeli) i 5 bln noisy, 419 języków (Kudugunta et al., 2023). Licencji korpusu nie potwierdziłem w karcie HF - do sprawdzenia przed użyciem.
- **Tłumaczenia i teksty społecznościowe:** Tatoeba (domyślnie CC BY 2.0 FR, licencje per zdanie), MASSIVE (51 języków, 1 mln wypowiedzi asystenta, CC BY 4.0), Wikipedia (CC BY-SA), MT560 (473,8 mln zdań, 560 języków, pakiet OPUS z deklaracją CC-BY 4.0, ale zawiera JW300) (Tatoeba Association, 2022; FitzGerald et al., 2023; Gowda et al., 2021; van Gassen et al., 2026).
- **Benchmarki - nie do treningu:** FLORES+ (231 wariantów język-script, CC BY-SA 4.0, wprost „should not be used as training data"), CommonLID (373 230 linii, 109 języków, Common Crawl ToU, tylko ewaluacja), UDHR, WiLI-2018 (23 500 akapitów, 235 języków z Wikipedii) (OLDI, 2026; Ortiz Suarez et al., 2026; Thoma, 2018).
- **Teksty religijne:** Biblia/NT i inne korpusy religijne są dla wielu języków jedynym źródłem; ich licencje różnią się per tłumaczenie. JW300 zostało usunięte z OPUS po audycie prawnym potwierdzającym naruszenie ToS jw.org (Agić i Vulić, 2019; van Gassen et al., 2026).

**Które korpusy dla 100 języków:** OpenLID-v3, HPLT, FineWeb-2/GlotCC (domena web), Wikipedia, MASSIVE (krótkie wypowiedzi), Tatoeba. Dla 188 języków najszersze pokrycie dają GlotCC i FineWeb-2 (ponad tysiąc etykiet), potem GlotLID-C (badawczo), MADLAD-400 (419), HPLT i OpenLID-v3 (ok. 190), OSCAR (151). Licencje preferowane: HPLT (CC0), FineWeb-2 (ODC-By), OpenLID (otwarte), Tatoeba/MASSIVE/Wikipedia (CC BY / CC BY-SA). Korpusy badawcze (GlotLID-C) i niejasne (MADLAD-400, MT560) traktowałbym jako uzupełnienie, nie fundament.

### 2.2 Udokumentowane błędy etykiet

**JW300 i MT560.** JW300 obejmowało 343 języki, 109 mln zdań i 1,48 mld tokenów, było deklarowane jako „freely available for all non-commercial use" (Agić i Vulić, 2019), a OPUS usunęło je po audycie prawnym (van Gassen et al., 2026). Audyt Kreutzera i in. (2022) znalazł w JW300 70 niestandardowych lub błędnych kodów, 12% etykiet języków migowych (48/417) opisujących zwykły angielski/hiszpański oraz 12 kodów „jw_" nieoznaczających jawajskiego. MT560 to pakiet many-to-English z OPUS korzystający m.in. z JW300, Tatoeba, WikiMatrix i PMIndia (Gowda et al., 2021); jego błędy etykiet dziedziczą się po tych źródłach - to wniosek z zależności, nie zmierzony bezpośrednio.

**OSCAR.** Audyt 51 języków: macro 6,26% zdań w złym języku, 7 języków z 0% poprawnych zdań i 11 z mniej niż 50% (Kreutzer et al., 2022). Karta OSCAR sama ostrzega, że LID działa na poziomie dokumentu, więc w podzbiorze językowym są linie w innych językach; podaje też znany przykład niemieckiego ze szwajcarskim/alemańskim (OSCAR, 2023). Znany błąd kodu „als": Wikipedia alemańska używa kodu als, który w ISO oznacza dialekt albański (tosk), co zatruwa każdy korpus oparty na Wikipedii, w tym fastText (Kreutzer et al., 2022).

**Common Crawl / mC4.** Macro 15,98% zdań w złym języku; 4 z 48 audytowanych języków miały ponad 50% treści w innych językach (Kreutzer et al., 2022). Przykłady: shona oznaczona jako sn była głównie kinyarwanda; hawajski okazał się twi. W crawl-u Caswella i in. (2020) 50% „oromo" to angielskie zdania z słowem „essay", „ujgurski" to kazachski i kirgiski w arabskim, a „czeczeński" to głównie rosyjski zapisany rozdzielonymi literami.

**MADLAD-400.** Po audycie odrzucono 79 języków (z 498 → 419), pięć zbiorów przemianowano lub scalono, sześć sprawdzono z native speakerami. Osobne filtry naprawiły viramę w ok. 40 językach i konwersję Zawgyi; filtr pornografii chińskiej zmniejszył liczbę dokumentów o 17% i rozmiar o 56% (Kudugunta et al., 2023).

**Wikipedia.** Jest głównym źródłem treningowym GlotLID, ale ma własne problemy: błąd kodu „als", templated data i znaki specjalne (Caswell et al., 2020 §3.6), a w językach zagrożonych zdarzają się artykuły generowane przez tłumaczenie maszynowe/AI (MIT Technology Review, 2025).

**UDHR i FLORES.** UDHR to ok. 400-500 tłumaczeń tekstu prawnego; w wersji OpenLID-v3 w podzbiorze oksytańskim 4 z 7 tłumaczeń były w rzeczywistości frankoprowansalskie (Fedorova et al., 2026). FLORES+ jest profesjonalnie tłumaczony (231 wariantów), ale nie wolno na nim trenować; prace z 2026 r. wykazały też „cross-direction contamination" w ewaluacji MT na FLORES-200 (OLDI, 2026; Tan et al., 2026).

**Tatoeba.** Regulamin wprost mówi, że poprawność tłumaczeń nie jest gwarantowana i nie ma profesjonalnej weryfikacji (Tatoeba Association, 2022).

### 2.3 Metody czyszczenia etykiet - co robiły zespoły GlotLID/OpenLID/MADLAD

- **Zaufane źródła zamiast webu (GlotLID, OpenLID).** GlotLID-C budowano z Wikipedii, tekstów religijnych, tłumaczeń społecznościowych, książek dla dzieci i newsów, świadomie bez crawl-i. OpenLID dodatkowo audytował ręcznie po 500 linii z każdego źródła i języka, a przy treningu próbkował proporcjonalnie do p_l^0.3, żeby ograniczyć nierównowagę klas (Kargaran et al., 2023; Burchell et al., 2023).
- **Spójność na poziomie dokumentu.** MADLAD liczył LID zdanie po zdaniu, brał większość jako etykietę dokumentu i odrzucał dokumenty, w których ponad 20% zdań było „questionable" (m.in. niezgodne z etykietą dokumentu, listy, nietypowe długości, techniczne znaki, „cursed regex"). GlotCC oznacza dokument jako LID-inconsistent, gdy co najmniej 60% linii nie zgadza się z etykietą dokumentu (Kudugunta et al., 2023; Kargaran et al., 2024).
- **Filtry skryptu.** GlotLID używa GlotScript-T/GlotScript-R do sprawdzania pisma i usuwa niezgodne linie; OpenLID wymaga co najmniej jednego znaku w oczekiwanym piśmie; MADLAD usuwał w parach zdań te, które były w mniej niż 50% w oczekiwanym skrypcie (Kargaran et al., 2023; Burchell et al., 2023; Kudugunta et al., 2023).
- **Filtry „language guess".** Najpierw tanie modele (fastText 176 języków, CLD3), potem mocniejszy teacher (GlotLID, NLLB LID). Caswell i in. (2020) dodali listy słów tf-idf-iif (top 100 dla ok. 500 języków) i pokazali wzrost precyzji z 5,5% do 47,5-52,5% (mediana) dla filtra słownikowego i do 71,2% dla semi-supervised LID.
- **Teacher relabeling.** MADLAD trenował własny semi-supervised LID na 500 językach i nim adnotował crawl. OpenLID-v3 rozszerzył trening o podzbiory GlotLID-C uznane za niehałaśliwe i o świeże dumpy Wikipedii, a przy wątpliwościach łączył predykcje GlotLID i OpenLID top-1. GlotCC porównało GlotLID vs NLLB LID na 20 losowych stronach języków niskich zasobów: GlotLID był poprawny 13 razy tam, gdzie NLLB się mylił, a NLLB 5 razy tam, gdzie GlotLID się mylił (Kudugunta et al., 2023; Fedorova et al., 2026; Kargaran et al., 2024).
- **Konsolidacja wariantów.** OpenLID-v3 scalił 8 dialektów arabskiego w ara_Arab, pes_Arab i prs_Arab w fas_Arab oraz bambara/dyula (wzajemnie zrozumiałe). Wprowadził też klasę zxx_Zxxx z danych und_/zxx_ GlotLID (Fedorova et al., 2026).
- **Confident learning.** Metoda Northcutt i in. (2021) szacuje wspólny rozkład zaszumionych etykiet i predykcji modelu i wskazuje przykłady o największym prawdopodobieństwie błędu. Nie znalazłem publikacji stosującej ją do LID - to eksperyment do zrobienia, nie sprawdzona metoda.

**Co z tego wyszło.** MADLAD: 419 języków i 2,8 bln tokenów clean. GlotCC: 1275 etykiet, 685 mln dokumentów, audyt 653 języków z macro 0,93. OpenLID-v3: wyniki na parze z GlotLID lub lepsze, najlepsza precyzja przy ensemblu, mniejsze pokrycie. GlotLID v3: F1 0,991 na GlotTest, 0,967 na FLORES-200, 0,882 na UDHR (Kargaran et al., 2024; Fedorova et al., 2026).

### 2.4 Deduplikacja i leakage

- **Deduplikacja treningu.** ExactSubstr (sufix array, próg 50 tokenów) usuwa powtarzające się fragmenty, NearDup (MinHash + próg podobieństwa edycyjnego) usuwa całe near-duplikaty. W C4 jedno 61-słowne zdanie powtarzało się 61 036 razy; near-duplikaty to ok. 3% C4 i 14% RealNews; 4,6% walidacji C4 miało near-duplikat w treningu; po deduplikacji modele generowały ok. 10 razy mniej zapamiętanego tekstu (Lee et al., 2022).
- **Leakage benchmarków.** GlotLID uznaje zdanie testowe za obecne w treningu, gdy wszystkie jego 4-gramy słowne występują w jednym zdaniu korpusu. Na 374 językach wspólnych z UDHR: dla 292 brak kontaminacji, dla 57 poniżej 10%, dla 25 powyżej 10% - wszystkie to języki wysokie lub średnie; źródła to głównie Wikipedia i Tatoeba (Kargaran et al., 2023).
- **Powtórzenie w GlotCC.** GlotCC usuwa kontaminację UDHR/FLORES/GlotTest przed podziałem 0,8/0,1/0,1 i deduplikuje zdania (Kargaran et al., 2024).
- **Ostrzeżenia zewnętrzne.** FLORES+ wprost zabrania treningu; dokumentacja CommonLID zauważa, że UDHR bywa częścią danych treningowych, więc wyniki na nim są zawyżone (OLDI, 2026; Ortiz Suarez et al., 2026). Dlatego trzeba sprawdzić przecięcie treningu z każdym zbiorem ewaluacyjnym (FLORES, UDHR, CommonLID, WiLI, MASSIVE, własne testy) i raportować liczby usuniętych linii.

### 2.5 Miks domenowy

Dane webowe są zdominowane przez nieliczne domeny. MADLAD pokazał, że długi ogon to często Biblia i strony JW (141/498 i 37/498 języków), a GlotCC - że dla języków z małą liczbą dokumentów strony religijne stanowią 43-44% treści. Wikipedia ma charakter encyklopedyczny i templated data, FLORES to tekst formalny, MASSIVE - krótkie wypowiedzi asystenta, a CommonLID - surowy web. Różnice między domenami są większe niż między modelami: GlotLID ma F1 93,3 na FLORES, 90,3 na opowiadaniach Bloom, 71,8 na TweetLID, 69,3 na Common Voice i 64,6 na SMOL (Ojo et al., 2025).

Dla zgłoszeń supportowych oznacza to, że miks powinien zawierać: krótkie wypowiedzi użytkownika (styl MASSIVE), surowy web z szumem (GlotCC/FineWeb-2), tekst formalny (Wikipedia/news) oraz ograniczony udział tekstów religijnych (cap per język), bo inaczej model uczy się języka modlitw, a nie języka wiadomości.

### 2.6 Krótkie teksty

- GlotLID v4 trenowano na losowych krótkich fragmentach i znormalizowanych liniach, co „markedly better on short text and calibrated" (cisnlp, 2026).
- W DIVERS-Bench modele tracą 20-30 punktów F1 między FLORES a SMOL/TweetLID - długość ma większy wpływ niż język (Ojo et al., 2025).
- Klasyczne podejście to hierarchiczny naiwny Bayes z leksykonem; bez leksykonu jakość mocno spada (Duvenhage, 2019). CommonLID ma średnio 215,5 znaku na linię, więc krótkie wiadomości czatu trzeba budować osobno (Ortiz Suarez et al., 2026).

### 2.7 Makrojęzyki i warianty dialektalne

GlotLID wprost opisuje problem granulacji: makrojęzyk i jego warianty bywają osobnymi etykietami, a użytkownik może je scalać sumując prawdopodobieństwa. W v3 zespół usunął makrojęzyki, gdy miał już dobre dane dla wariantów, scalił prs/pes w fas i przełączył tgl na fil (Kargaran et al., 2024; cisnlp, 2026). OpenLID-v3 zrobił to samo dla arabskiego i perskiego, ale BCMS (bos/hrv/sr/cnr) zostawił osobno - i tam F1 spada do 0,72-0,76 (Fedorova et al., 2026).

Decyzję o scaleniu powinien dyktować produkt: jeśli bs, hr i sr prowadzą do tej samej akcji, scalenie zwiększa użyteczność; jeśli różnica ma znaczenie, trzeba ją mierzyć osobno i pogodzić się z niższą precyzją.

### 2.8 Klasy „not-a-language" i „und"

GlotLID v3 dodał 157 etykiet und_<skrypt> (losowe ciągi znaków z pism, dla których brak wiarygodnych danych, np. und_Talu) oraz trzy etykiety zxx (zxx_Latn, zxx_Arab, zxx_Zzzz) dla sześciu typów szumu: źle wyrenderowane PDF-y, ANTS (litery rozdzielone spacjami), pliki binarne, mojibake łaciński i arabski, znak zastępczy U+FFFD. OpenLID-v3 dodał jedną klasę zxx_Zxxx z tych danych. GlotLID zaleca próg θ=0,5, ale zaznacza, że dla każdego języka „wysoki" próg może być inny (Kargaran et al., 2024; cisnlp, 2026; Fedorova et al., 2026).

### 2.9 Dane syntetyczne

- **Szum syntetyczny.** GlotLID generuje syntetyczne dane dla und_/zxx - losowe znaki, ANTS, mojibake, fragmenty plików binarnych. To udokumentowany przykład użycia syntetyki do odrzucania, nie do nauki języków (cisnlp, 2026).
- **Warianty pisowni.** Benton i in. (2025) dla 20 języków Indii zromanizowanych: dane syntetyczne z modelem zmienności pisowni dały F1 85,4 (z samej syntetyki) i 88,2 (z dołączonym tekstem naturalnym), wobec 74,7 raportowanych wcześniej. Dodanie noisy MADLAD-400 aktywnie psuło wynik; „label quality is paramount".
- **Generowanie tekstu przez LLM.** Polyglot Teachers (Miranda et al., 2026) na 10 modelach, 6 językach i 240 modelach-studentach pokazuje, że skala nauczyciela nie przewiduje jakości syntetyki; lepsze bywa dopasowanie rodziny teacher-student i tłumaczenie istniejących promptów. To wynik z SFT/MT, nie z LID - przenoszę go ostrożnie.
- **Wniosek.** Syntetyka nadaje się do (a) szumu i odrzucania, (b) wariantów pisowni/romanizacji, (c) testów stresowych. Nie powinna być głównym źródłem rozkładu języków, bo uczy model nauczyciela, w tym jego błędów.

## 3. Wnioski dla projektu: eksperymenty wg zysku do kosztu

Każdy eksperyment: efekt, koszt, ryzyko, metryka, kryterium porażki. Kolejność od najlepszego stosunku zysku do kosztu.

1. **Decontaminacja zbiorów ewaluacyjnych.** Efekt: wiarygodne liczby FLORES/UDHR/CommonLID/WiLI/MASSIVE. Koszt: niski (skrypt 4-gramowy + exact substring). Ryzyko: usunięcie legalnych zdań. Metryka: liczba linii treningu pokrywających się z każdym zbiorem, zmiana accuracy przed/po. Kryterium porażki: spadek FLORES o więcej niż 1 punkt po usunięciu przecieku - to znaczy, że model opierał się na kontaminacji i trzeba to naprawić.

2. **Augmentacja krótkich tekstów przez losowe fragmenty.** Efekt: poprawa dla ≤20 znaków, gdzie wg kontekstu projektu jest 93,30% na FLORES, ale nieznane na webie. Koszt: niski (transformacja danych, bez nowych źródeł). Ryzyko: model zaczyna klasyfikować pojedyncze słowa/podciągi jako całe języki. Metryka: accuracy w przedziałach ≤10, 11-20, 21-50, >50 znaków na MASSIVE, CommonLID i wewnętrznym zbiorze zgłoszeń. Kryterium porażki: brak poprawy ≥2 punktów w ≤20 znaków albo spadek >1 punktu dla >50 znaków.

3. **Deduplikacja treningu i przecięć z ewaluacją.** Efekt: mniejszy wyciek i mniejszy model. Koszt: niski-średni (sufix array lub MinHash). Ryzyko: usunięcie powtórzeń, które niosą realne słownictwo domenowe. Metryka: odsetek usuniętych linii, zmiana F1 na FLORES/CommonLID, rozmiar treningu. Kryterium porażki: spadek FLORES o więcej niż 0,5 punktu przy braku wzrostu CommonLID.

4. **Audyt etykiet wieloma teacher-ami.** Efekt: wykrycie błędnych etykiet w 100 językach bez native speakerów. Koszt: średni (uruchomienie GlotLID v4 i OpenLID-v3 na całym treningu). Ryzyko: potwierdzanie wspólnych błędów obu modeli. Metryka: odsetek zgodnych etykiet, F1 na CommonLID/FLORES, lista języków o największej rozbieżności. Kryterium porażki: zgodność poniżej 70% (wtedy nie filtrujemy automatycznie) albo brak wzrostu F1 przy utracie ponad 20% danych.

5. **Miks domenowy i cap na teksty religijne.** Efekt: lepsza odporność na zgłoszenia i web. Koszt: średni (nowe podzbiory GlotCC/FineWeb-2/MASSIVE). Ryzyko: rozmycie klas. Metryka: accuracy per domena (web, czat, formal, religijny) i per język. Kryterium porażki: brak wzrostu na CommonLID/krótkich wiadomościach albo spadek FLORES o więcej niż 1 punkt.

6. **Klasa zxx/und.** Efekt: mniej fałszywych akceptacji kodu, HTML, URL-i, logów i języków spoza zbioru. Koszt: średni (nowa etykieta + retraining). Ryzyko: model zaczyna nadużywać „und" i traci pokrycie. Metryka: FPR na ręcznie zbudowanym zbiorze zxx przy ustalonym recall języków, udział „und" na CommonLID. Kryterium porażki: spadek accuracy dla ≤20 znaków o więcej niż 2 punkty albo „und" dla ponad 10% poprawnych zdań.

7. **Polityka makrojęzyków (bs/hr, ms/id, nb/nn).** Efekt: spójna definicja produktu. Koszt: niski (analiza macierzy pomyłek), średni przy zmianie etykiet. Ryzyko: utrata funkcji oczekiwanej przez użytkowników. Metryka: F1 per para i macro F1 przy scaleniu vs rozdzieleniu. Kryterium porażki: scalenie daje mniej niż 2 punkty macro F1 - wtedy nie zmieniamy etykiet.

8. **Audyt etykiet confident learning.** Efekt: naprawa rzeczywistych błędów w GlotLID-C/OpenLID-v2 dla naszych 100 języków. Koszt: średni-wysoki (trening, ranking, ręczna weryfikacja). Ryzyko: metoda wskazuje zdania krótkie lub nietypowe, nie błędne. Metryka: odsetek potwierdzonych błędów w top-500, zmiana F1 po korektach. Kryterium porażki: mniej niż 50% potwierdzonych błędów w top-500 lub brak wzrostu F1.

9. **Syntetyczny szum i krótkie wiadomości domenowe.** Efekt: lepsza kalibracja na wejściach typu „nie mogę się zalogować". Koszt: średni (generacja + weryfikacja). Ryzyko: model uczy się stylu generatora. Metryka: odsetek błędnych etykiet w audycie 200 przykładów, zmiana F1 na MASSIVE/CommonLID. Kryterium porażki: powyżej 5% błędnych etykiet w audycie lub spadek F1 na prawdziwych danych.

10. **Audyt licencji i pochodzenia.** Efekt: możliwość legalnego wdrożenia i rozszerzenia do 188 języków. Koszt: niski, ale obowiązkowy. Ryzyko: utrata części danych (JW300, MT560, niejasny MADLAD-400). Metryka: odsetek linii z jasną licencją i źródłem. Kryterium porażki: w treningu pozostaje korpus bez jednoznacznej licencji lub z potwierdzonym naruszeniem ToS - wtedy go usuwamy, niezależnie od zysku jakościowego.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ:** CommonLID raportuje dla najlepszego modelu ok. 60 macro-F1 na webie (Ortiz Suarez et al., 2026), a kontekst projektu podaje 95,65% „raw" na CommonLID. To prawdopodobnie inna metryka (accuracy vs macro-F1) i inne pokrycie języków; bez dokładnej definicji nie da się tego porównać. Do zweryfikowania przed publikacją jakichkolwiek liczb.
- **SPRZECZNOŚĆ:** GlotLID i OpenLID traktują Wikipedię jako zaufane źródło etykiet, ale Wikipedia ma własne błędy językowe - znany błąd „als" (alemański vs toskijski albański) psuje korpusy oparte na Wikipedii, a w językach zagrożonych zdarzają się artykuły z MT/AI (Kreutzer et al., 2022; MIT Technology Review, 2025).
- **SPRZECZNOŚĆ:** UDHR jest używane jako benchmark (GlotLID v3: F1 0,882), choć bywa też danymi treningowymi - CommonLID wprost ostrzega, że wyniki na nim są zawyżone (Kargaran et al., 2024; Ortiz Suarez et al., 2026).
- **SPRZECZNOŚĆ:** GlotLID deklaruje F1 0,991 na własnym teście i 0,967 na FLORES (Kargaran et al., 2024), a CommonLID i DIVERS-Bench pokazują 60-65 F1 na realnym webie - test własny nie reprezentuje domeny docelowej.
- **SPRZECZNOŚĆ:** Tatoeba jest domyślnie licencjonowana jako otwarta (CC BY 2.0 FR, per zdanie), ale sama nie gwarantuje poprawności tłumaczeń, a równolegle służy jako źródło etykiet treningowych (Tatoeba Association, 2022; Kargaran et al., 2023).
- **SPRZECZNOŚĆ:** MT560 jest deklarowany jako CC-BY 4.0, ale pakuje JW300, który OPUS usunęło po audycie prawnym (Gowda et al., 2021; van Gassen et al., 2026).
- **LUKA:** Nie znalazłem publikacji stosującej confident learning/cleanlab do LID - propozycja eksperymentu 8 nie ma potwierdzenia w literaturze.
- **LUKA:** Brak publicznego benchmarku bardzo krótkich wiadomości czatowych w ponad 100 językach; MASSIVE ma 51 języków i domenę asystenta, CommonLID średnio 215,5 znaku.
- **LUKA:** Licencji MADLAD-400 nie potwierdziłem w karcie HF; wymaga sprawdzenia przed użyciem.
- **LUKA:** Pary bs/hr/sr i nb/nn pozostają nierozwiązane mimo prób (hierarchiczny model nie dał różnicy w tym projekcie, GlotLID i OpenLID-v3 ciągle je mylą).

## 5. Źródła

1. Kargaran A.H., Imani A., Yvon F., Schütze H. (2023). *GlotLID: Language Identification for Low-Resource Languages.* Findings of EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410/
2. Kargaran A.H., Yvon F., Schütze H. (2024). *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages.* NeurIPS 2024. https://arxiv.org/abs/2410.23825
3. cisnlp (2026). *GlotLID README - Language Identification with Support for More Than 2000 Labels (v4).* https://github.com/cisnlp/GlotLID
4. Burchell L., Birch A., Bogoychev N., Heafield K. (2023). *An Open Dataset and Model for Language Identification.* ACL 2023 Short Papers. https://aclanthology.org/2023.acl-short.75/
5. Fedorova M., Arefyev N., Buljan M., Helcl J., Oepen S., Rønningstad E., Scherrer Y. (2026). *OpenLID-v3: Improving the Precision of Closely Related Language Identification - An Experience Report.* VarDial 2026. https://arxiv.org/abs/2602.13139
6. Kreutzer J., Caswell I., Wang L., et al. (2022). *Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets.* TACL 10. https://aclanthology.org/2022.tacl-1.4/
7. Caswell I., Breiner T., van Esch D., Bapna A. (2020). *Language ID in the Wild: Unexpected Challenges on the Path to a Thousand-Language Web Text Corpus.* COLING 2020. https://aclanthology.org/2020.coling-main.579/
8. Kudugunta S., Caswell I., Zhang B., et al. (2023). *MADLAD-400: A Multilingual And Document-Level Large Audited Dataset.* NeurIPS 2023. https://arxiv.org/abs/2309.04662
9. Ortiz Suarez P., Burchell L., Arnett C., et al. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data.* ACL 2026. https://arxiv.org/abs/2601.18026
10. Common Crawl Foundation (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data* (blog). https://commoncrawl.org/blog/commonlid-re-evaluating-state-of-the-art-language-identification-performance-on-web-data
11. OSCAR (2023). *OSCAR 23.01 dataset card.* https://huggingface.co/datasets/oscar-corpus/OSCAR-2301
12. Abadji J., Ortiz Suárez P., Romary L., Sagot B. (2022). *Towards a Cleaner Document-Oriented Multilingual Crawled Corpus.* LREC 2022. https://aclanthology.org/2022.lrec-1.463/
13. Penedo G., Kydlíček H., Sabolčec V., et al. (2025). *FineWeb2: One Pipeline to Scale Them All - Adapting Pre-Training Data Processing to Every Language.* https://arxiv.org/abs/2506.20920
14. HPLT (2025). *HPLT 2.0 cleaned dataset card.* https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned
15. HPLT (2026). *Final Release of Monolingual [and Parallel] Data Sets* (D2.2). https://hplt-project.org/HPLT_D2_2_Final_release_of_monolingual_and_parallel_data_sets.pdf
16. Lee K., Ippolito D., Nystrom A., Zhang C., Eck D., Callison-Burch C., Carlini N. (2022). *Deduplicating Training Data Makes Language Models Better.* ACL 2022. https://aclanthology.org/2022.acl-long.577/
17. Northcutt C.G., Jiang L., Chuang I.L. (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels.* JAIR. https://arxiv.org/abs/1911.00068
18. Gowda T., Zhang Z., Mattmann C., May J. (2021). *Many-to-English Machine Translation Tools, Data, and Pretrained Models.* ACL 2021 Demo. https://arxiv.org/abs/2104.00290 ; korpus: https://opus.nlpl.eu/MT560
19. van Gassen E.A.P., et al. (2026). *Open but Unvetted: The Ethics of African Language Data.* RAIL 2026. https://aclanthology.org/2026.rail-1.13.pdf
20. Thoma M. (2018). *The WiLI benchmark dataset for written language identification.* https://arxiv.org/abs/1801.07779
21. FitzGerald J., Hench C., Peris C., et al. (2023). *MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages.* ACL 2023. https://aclanthology.org/2023.acl-long.235/
22. OLDI (2026). *FLORES+ dataset card.* https://huggingface.co/datasets/openlanguagedata/flores_plus
23. Tan D., et al. (2026). *When Flores Bloomz Wrong: Cross-Direction Contamination in Machine Translation Evaluation.* EACL 2026 Short Papers. https://aclanthology.org/2026.eacl-short.26.pdf
24. Burchell L., Birch A., Thompson R., Heafield K. (2024). *Code-Switched Language Identification is Harder Than You Think.* EACL 2024. https://aclanthology.org/2024.eacl-long.38/
25. Ojo J., Kamel Z., Adelani D.I. (2025). *DIVERS-Bench: Evaluating Language Identification Across Domain Shifts and Code-Switching.* https://arxiv.org/abs/2509.17768
26. van der Goot R. (2025). *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891/
27. Benton A., Gutkin A., Kirov C., Roark B. (2025). *Improving Informally Romanized Language Identification.* EMNLP 2025. https://aclanthology.org/2025.emnlp-main.117/
28. Miranda L.J.V., Vulić I., Korhonen A. (2026). *Polyglot Teachers: Evaluating Language Models for Multilingual Synthetic Data Generation.* EMNLP 2026. https://aclanthology.org/2026.emnlp-main.440/
29. Tatoeba Association (2022). *Terms of Use.* https://tatoeba.org/en/terms_of_use
30. Agić Ž., Vulić I. (2019). *JW300: A Wide-Coverage Parallel Corpus for Low-Resource Languages.* ACL 2019. https://aclanthology.org/P19-1310/
31. MIT Technology Review (2025). *How AI and Wikipedia have sent vulnerable languages into a doom spiral.* 2025-09-25. https://www.technologyreview.com/2025/09/25/1124005/ai-wikipedia-vulnerable-languages-doom-spiral/
