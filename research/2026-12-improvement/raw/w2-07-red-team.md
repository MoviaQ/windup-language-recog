# W2-7 Red team: co podważa obecną strategię

Data: 2026-12-09. Zakres: krytyczna analiza strategii Wind-Up Language Recognition (model 100 języków, plan 188, tablica embeddingów, augmentacja krótkich tekstów, kalibracja, czyszczenie danych, rozszerzenie API). Metoda: lektura raportów W1 01-08 i dokumentacji projektu (README, model card, evaluation-validity, roadmap, label-noise-audit, datasets), przegląd literatury i wyszukiwanie źródeł.

Konwencja: liczby podaję ze źródłem; **P** (prawdopodobieństwo) i **W** (wpływ) to moja ocena w skali niskie / średnie / wysokie, nie pomiar. „Zmierzone" = wynik z publikacji, repo albo dokumentu projektu. „Spekulacja" = wniosek bez pomiaru.

## 1. Najważniejsze pięć ryzyk

Ranking po iloczynie prawdopodobieństwa i wpływu, nie po tym, jak trudno je naprawić.

1. **R1 - wartość produktowa nieudowodniona.** Nie ma publicznego dowodu, że ktoś potrzebuje dokładnie 100 języków w 8,3 MB offline. Darmowe zamienniki pokrywają od 75 do 2060 języków, a jedyny publiczny „zbiór produktowy" to 84 tickety napisane przez AI.
2. **R2 - ewaluacja mierzy FLORES, nie produkt.** FLORES to wąski rejestr tłumaczonych zdań, „≤20 znaków" to prefiks zdania, devtest był czytany przy eksperymentach A-G, każdy eksperyment to jeden seed, a 84 tickety mają CI ±6,4 pp. Decyzje są podejmowane na mierze, która nie odpowiada na pytanie produktowe.
3. **R3 - polityka akceptacji daje fałszywe poczucie bezpieczeństwa.** Globalny cutoff plus margin floor to selektywność, nie detekcja OOD ani języka mieszanego. Pokrycie jest bardzo nierówne: 81,64% na „≤20 znaków", 65,6% dla angielskiego, 2,6% i 5,6% dla bośniackiego i chorwackiego.
4. **R4 - sufit etykiet i szumu danych.** Testy mają udokumentowane 3-8% błędnych etykiet, FLORES w Hausie wymagał korekty 63,4% dev, a nasz audyt nauczyciela dał 25,3% „uncertain". Poprawy rzędu 0,1-0,3 pp są poniżej rozdzielczości tych zbiorów.
5. **R5 - licencje i pochodzenie danych.** Trening zawiera MT560, który zawiera JW300 usunięte z OPUS po audycie naruszenia ToS; wagi są na CC BY-SA 4.0; OpenLID-v3 ma minimum „free non-commercial research use". To ryzyko rzadkie w egzekwowaniu, ale o wysokim koszcie, gdy ktoś zapyta.

**Najmocniejszy wariant sceptyka.** „To nie jest ani najmniejszy, ani najszerszy, ani najszybszy LID. fastText `lid.176.ftz` ma 917 kB i 176 języków, GlotLID v4 ma 2060 etykiet i w pomiarze projektu jest szybszy (0,13 ms/item vs 0,19 ms), CLD3 ma 1,52 MB i 107 języków, Lingua 75 języków, a Chrome wystawia eksperymentalne API detekcji języka w przeglądarce. Unikatowe są: konkretny zestaw 100 etykiet, API ticketowe i int8 numpy. To wybór produktowy, nie wynik - i nie ma ani jednego płacącego użytkownika ani realnego zbioru produktowego." Odpowiedź, która musi zostać udowodniona, a nie założona: wąski, prywatny, on-prem routing zgłoszeń, gdzie klient nie chce wysyłać tekstu na zewnątrz i chce własnego zestawu etykiet. Jeśli ten use case nie istnieje, projekt zostaje dobrym ćwiczeniem inżynierskim, nie produktem.

## 2. Pełna lista ryzyk

### R1. Wartość produktowa i różnicowanie

**P: wysokie. W: wysokie.**
Dowody: ekosystem jest gęsty - fastText 176 języków w 917 kB po kompresji [S9], GlotLID v4 2060 etykiet (pełna 747 MB, wersja small 131 MB) [S5], Lingua 75 języków z filozofią „quality over quantity" [S10], a przeglądarki wystawiają wbudowany `LanguageDetector` działający client-side [S11]. Dokumentacja projektu sama notuje, że względem GlotLID „we win on size, not on speed" (0,19 ms vs 0,13 ms). W supportcie Gorgias deklaruje 54 języki detekcji, ServiceNow 20 [raport 02] - więc 100 języków nie jest oczywistą przewagą, a realistyczne wdrożenia i tak używają kilku-kilkunastu. Nie znalazłem niezależnego dowodu popytu na „100 języków, 8 MB, offline, numpy".
Wczesny sygnał: po dwóch kwartałach brak design partnera albo płatnego wdrożenia; wszystkie claims oparte na FLORES; klienci pytają „czym to się różni od GlotLID/fastText".
Tania mitigacja: wybrać jeden konkretny scenariusz (routing zgłoszeń on-prem), zbudować integrację i policzyć, ile decyzji poprawia względem darmowego baseline'u - zanim doda się języki albo warstwy.

### R2. Ewaluacja nie mierzy produktu

**P: wysokie. W: wysokie.**
Dowody: FLORES to profesjonalnie tłumaczony, formalny tekst z angielskich źródeł; modele tracą na nim 20-40 punktów F1 po przejściu na web i social media [S1][S2][S3]. „≤20 znaków" to obcięty początek poprawnego zdania, bez literówek, skrótów, identyfikatorów i składni czatu - dokument `evaluation-validity.md` mówi to wprost. Devtest był wielokrotnie używany adaptacyjnie, co unieważnia p-value [S19], a każdy eksperyment A-G to jeden seed; drugi seed v23 był gorszy na każdej paczce o 0,06-0,14 pp [S20, dokumentacja]. 84 tickety są napisane przez AI, bez IAA, z CI ±6,4 pp. Przy 400 porównaniach (100 języków × 4 długości) i α=0,05 oczekuje się ~20 fałszywych dodatnich.
Wczesny sygnał: zmiana wygrywa na FLORES, ale nie na CommonLID ani na realnych wiadomościach; decyzje oparte na różnicach 0,1-0,3 pp; kolejny „rekord" bez nowego zbioru.
Tania mitigacja: zamrozić devtest jako raport, przenieść selekcję na dev, przed każdym eksperymentem policzyć MDE, raportować Δ z CI i P(A>B), a każdą poważną decyzję potwierdzać na jednym nietkniętym zbiorze produktowym [S21].

### R3. Polityka akceptacji jako fałszywe bezpieczeństwo

**P: wysokie. W: wysokie.**
Dowody: Google wprost deprecjonuje pola `confidence` i `isReliable` w detect API [S12]. SLIDE nie znajduje jednego progu, który konsekwentnie poprawia wyniki LID [S13]. Progowanie obniża FPR, ale nie wykrywa języka drugiego: OpenLID zwracał pustą predykcję dla 12% zdań code-switched hiszpańsko-angielskich [S14]. OpenLID-v3 ostrzega, że precyzja dla bośniackiego na Twitterze/ParlaSent spada do 9-37%, mimo >99% na FLORES [S6]. FineWeb2 używa progów per język, bo jeden globalny próg nie pasuje do wszystkich (arabski/rosyjski >0,8, suahili ok. 0,3) [S15]. Nasz model: globalny cutoff + margin floor per długość, pokrycie 81,64% na ≤20 znaków, 65,6% dla `en`, 2,6%/5,6% dla `bs`/`hr`, brak detektora OOD (model card mówi to wprost).
Wczesny sygnał: accepted precision na świeżym webie spada poniżej 95%; `und` koncentruje się w kilku językach; użytkownicy nadpisują decyzje modelu; klient traktuje `und` jako „bezpieczne".
Tania mitigacja: opublikować tabelę pokrycia i precyzji per język (nie tylko globalną), raportować risk-coverage/AURC obok ECE, dodać benchmark OOD (języki spoza setki, kod, HTML, mojibake, kuzyni), a `und` opisać jako „niska pewność", nie „nie ten język".

### R4. Sufit szumu etykiet

**P: wysokie. W: średnio-wysokie.**
Dowody: w 10 popularnych benchmarkach wykryto średnio co najmniej 3,3% błędnych etykiet testowych (ImageNet ≥6%), a model o niższej pojemności bywa lepszy po korekcie etykiet [S16]. W pięciu popularnych zbiorach LID ponad 8% próbek ma złą etykietę języka [S17]. FLORES w Hausie wymagał korekty 632/997 zdań dev (63,4%), w isiZulu 19,1-22,3% [S18]. W CommonLID 3,2% wielokrotnie anotowanych linii różniło się etykietą, a po odfiltrowaniu boilerplate'u 2,3% [S2]. Nasz pełny audyt: 73,89% `agree`, 25,30% `uncertain`, tylko 0,67% pewnych rozbieżności - ale nauczyciel GlotLID sam myli się na bliskich parach [S5, `label-noise-audit.md`].
Wczesny sygnał: poprawa na FLORES bez poprawy na skorygowanym podzbiorze; utrzymujący się 25% `uncertain`; kolejne poprawki mapowania etykiet nauczyciela zmieniają „szum" o rząd wielkości.
Tania mitigacja: ręcznie skorygowany podzbiór testowy (200-300 przykładów na język w krytycznych parach), raportowanie „noise ceiling", zaprzestanie optymalizacji poniżej niego.

### R5. Licencje i pochodzenie danych

**P: średnie (egzekwowanie), W: wysokie.**
Dowody: regulamin jw.org zakazuje masowego pobierania i wykorzystywania treści [S26]. Audyt prawny CIPIT potwierdził naruszenie ToS przy JW300; OPUS usunął korpus, a prośba Masakhane o zgodę została odrzucona [S22]. `MODEL_LICENSE.md` projektu stwierdza, że wiersze MT560 zawierają JW300, a właściciel zaakceptował to ryzyko dla v23; wagi są na CC BY-SA 4.0. CC sama wskazuje, że share-alike może obejmować model lub wyniki oparte na treści SA [S23]; praktyka prawnicza jest podzielona - jedni odradzają CC-BY-SA wag w produkcie komercyjnym [S24], inni argumentują, że wytrenowany model zwykle nie jest „adapted material" [S25]. OpenLID-v3 ma minimum „free non-commercial research use" [dokumentacja projektu]; zgoda właściciela na użycie treningowe nie rozstrzyga, co wolno z wagami.
Wczesny sygnał: pytanie prawne od klienta przy due diligence; prośba o redystrybucję wag; jakikolwiek kontakt od właściciela danych.
Tania mitigacja: pisemna opinia prawna przed sprzedażą, rebuild bez MT560/JW300 i porównanie jakości, jawna decyzja o licencji wag, manifest źródło→wiersz dla każdej linii.

### R6. Pojemność tabeli i kolizje hashowe

**P: średnie. W: średnio-wysokie.**
Dowody: tabela ma 131 072 kubełków - o dwa rzędy mniej niż fastText (10-100 mln) i osiem razy mniej niż GlotLID (1 mln) [S5, `evaluation-validity.md`]; LiteLID podniósł do 2 mln i sugeruje, że kolizje przy 1 mln dla 2000+ etykiet mogą tłumaczyć część błędów GlotLID [raport 01]. W pracy o feature hashing dla LID kolizje realnie obniżały jakość przy małych rozmiarach hasha, choć 86% redukcji wymiaru było bez strat [S8]. Wewnętrzny Exp C dał +0,23 pp na ≤20 znaków i -0,11 pp na >100 dla 262k×32, ale to jeden seed.
Wczesny sygnał: po podwojeniu B ogon języków poprawia się spójnie na dwóch seedach; języki z dużą liczbą OOV-ów są najgorsze.
Tania mitigacja: sweep B/d przy stałym budżecie z kontrolą seeda, zanim wyda się treningi na nowe dane.

### R7. Architektura worka n-gramów

**P: pewne dla tekstu mieszanego. W: średnie (zależy od produktu).**
Dowody: średnia embeddingów nie modeluje kolejności słów ani granic językowych. Na DIVERS-CS najlepszy full match to 16,0% (eu-es), większość par <1% [S3]. Przy ocenie zdaniowej exact match na code-switched danych spada do 0,02-0,42 [S14]. MaskLID w najlepszym przypadku łapie 91/333 = 27,3% (tr-en) [raport 02]. To nie wada implementacji, tylko konsekwencja single-label softmax.
Wczesny sygnał: zgłoszenia mieszane (np. polski tytuł + angielski opis) są systematycznie przypisywane do jednego języka; użytkownicy proszą o spany.
Tania mitigacja: nie obiecywać detekcji miksu; mierzyć ją osobno; ewentualnie top-k + iteracyjne maskowanie (MaskLID/ILP), zanim zmieni się architekturę.

### R8. Krótki tekst realny

**P: wysokie. W: wysokie.**
Dowody: na 10-znakowych stringach dedykowany bi-LSTM miał 91,37% acc@1, fastText pretrained 67,73% [S30]; Lingua dla pojedynczych słów niemieckich osiąga 73,9%, dla par słów 94,1% [S10]. Nasze 93,30% na „≤20" to prefiksy FLORES przy pokryciu 81,64%; realne wiadomości mają literówki, skróty i identyfikatory. Blog Fin.ai pokazuje, że usunięcie cedille zmienia pewność z 95% na 68%, a `im julia` jest klasyfikowane jako niemiecki z 99% pewnością [raport 07].
Wczesny sygnał: wynik na prawdziwych krótkich wiadomościach spada >15 pp względem FLORES-prefixów; odsetek `und` na zgłoszeniach jednosłownych rośnie.
Tania mitigacja: prawdziwy zbiór krótkich wiadomości, augmentacja obcięciami i literówkami, kontekst (poprzednia wiadomość, locale) jako opcjonalny prior.

### R9. Zakres etykiet: makrojęzyki, warianty, skrypty

**P: wysokie (definicyjne). W: średnie.**
Dowody: ISO 639-3 ma makrojęzyki - ponad 30 odmian arabskiego i 13 języków chińskich pod jedną etykietą [S27]. GlotLID dokumentuje 15 par „conflated", m.in. arabskie, chińskie, perskie i hindi; sam scala 27 odmian keczua [S5]. Lingua świadomie ogranicza się do 75 języków, GlotLID po wyrzuceniu 179 etykiet ma 2060. Van der Goot pokazuje, że liczba języków ma mały wpływ na wynik w porównaniu ze zmianą domeny [S4]. W naszym modelu `bs`/`hr` mają pokrycie 2,6%/5,6%, a 100 etykiet nie znaczy 100 równie użytecznych.
Wczesny sygnał: języki z ogona mają pokrycie <10%; klienci proszą o warianty spoza setki (np. `nno`, `yue`); mylenie wewnątrz `ar`/`zh`/`sr`.
Tania mitigacja: opublikować tabelę mapowania makro→wariant, decyzje merge per para, opcjonalny feature skryptu zamiast etykiety skryptowej, dobierać setkę do rozkładu zgłoszeń, nie do FLORES.

### R10. int8, numpy, wydajność i kontrakt API

**P: niskie-średnie dla obecnej skali. W: średnie.**
Dowody: znak zysku z INT8 zależy od ISA - na i9 bez VNNI int8 był 1,76× wolniejszy, na A53 1,65× wolniejszy, a na A76 1,83× szybszy dla tego samego modelu i runtime'u [S28]. W numpy int8 i tak jest dekwantyzowany do float32, więc zysk dotyczy pamięci, nie mnożeń [raport 07]. Nasz pomiar: 0,19 ms mediany, p95 0,58 ms, 56 MB RSS, jeden wątek. `predict_many` w `language_detector.py:202` zwraca `[result for result in results if result is not None]`, więc przy jakimkolwiek `None` lista odpowiedzi skróci się względem wejścia.
Wczesny sygnał: p99 przy 4-8 wątkach rośnie nieliniowo; batch zwraca mniej wyników niż wejść; RSS rośnie z batchem.
Tania mitigacja: naprawić kontrakt N-wejść/N-wyjść, zmierzyć p50/p95/p99 i RSS dla batch 1/128/1024 na 1 i N wątkach, zostawić int8 dla pamięci i nie obiecywać przyspieszenia.

### R11. Metodologia: seed, wielokrotne testowanie, best-of

**P: wysokie (już występuje). W: wysokie.**
Dowody: eksperymenty A-G to po jednym seedzie, a rozrzut seedów to 0,1-0,15 pp i może być systematyczny [dokumentacja]. Bouthillier pokazuje, że wariancja procesu benchmarku dominuje nad „znaczącą" różnicą metod i zaleca randomizację wszystkich źródeł oraz decyzję przez P(A>B) [S20]. Dwork formalizuje, że adaptacyjne użycie holdout zawyża fałszywe odkrycia [S19]. Przy 400 porównaniach bez korekty oczekuje się ~20 fałszywych dodatnich; w ACL 2017 tylko 3 z 110 prac używały wielu zbiorów korygowało na wielokrotność [raport 06].
Wczesny sygnał: komunikat „+0,1-0,2 pp" bez drugiego seeda; ponowne czytanie devtest; zmiana rankingu po zmianie splitu.
Tania mitigacja: sztywna reguła 0,3 pp / drugi seed, pre-registered plan, McNemar + sparowany bootstrap + Holm/BH, raport P(A>B).

### R12. Kontaminacja i leakage

**P: średnie. W: średnie.**
Dowody: model card przyznaje 0,49% dokładnego nakładania (1765 linii) CommonLID z korpusem treningowym, mimo że CommonLID jest „evaluation-only". FLORES usuwano przez exact match lub 50% shingle, co nie łapie parafraz i tłumaczeń pośrednich. Prace o kontaminacji pokazują, że w wielojęzycznych benchmarkach niemal wszystkie badane modele miały ślady kontaminacji, a proste wykrywanie nakładek bywa niewystarczające [S29].
Wczesny sygnał: nakładka n-gramowa >1% dla nowego zbioru; wynik na nowym zbiorze znacząco wyższy niż na równoległym innym.
Tania mitigacja: pełny audyt word-4-gram + MinHash dla każdego zbioru raportowanego, usunięcie trafień i podanie liczby usuniętych linii.

### R13. Szum etykiet treningowych i nauczyciel nie-gold

**P: wysokie. W: średnie.**
Dowody: nasz audyt z GlotLID jako nauczycielem: 73,89% `agree`, 25,30% `uncertain`, 0,67% pewnych rozbieżności; nauczyciel myli `bs`/`hr` i `nb`/`nno` [model card, `label-noise-audit.md`]. OpenLID-v3 pokazuje, że połowa „bośniackiego" w HPLT 3.0 to serbski w łacince, a 31% „occitan" klasyfikował jako liguryjski [S6]. W mC4 macro 15,98% zdań było w innym języku [S7].
Wczesny sygnał: czyszczenie 0,7% danych nie zmienia żadnej metryki; nauczyciel zmienia zdanie po zmianie mapowania etykiet.
Tania mitigacja: dwóch niezależnych nauczycieli + ręczny przegląd tylko rozbieżności; nie usuwać par uznanych za nierozróżnialne; raportować szum jako [0,7%, 26%], nie jako 0,7%.

### R14. Brak obserwowalności i dryfu po wdrożeniu

**P: średnie. W: średnie.**
Dowody: biblioteka nie ma hooka metryk; API dopiero ma dostać top-k i `und_reason` [raport 07]. Bez rozkładu `und`, confidence i nadpisań użytkownika nie da się zauważyć dryfu danych ani regresji po zmianie modelu. AWS Well-Architected zaleca monitorowanie jakości wejścia, dryfu i lineage [raport 07].
Wczesny sygnał: wzrost `und` o 5 pp w 15 minut, spadek średniego confidence, wzrost odsetka nadpisań.
Tania mitigacja: opcjonalny hook metryk bez zależności, logowanie hasha/długości/wyniku zamiast tekstu, alert na zmianę rozkładu.

### R15. Roadmapa ukształtowana przez FLORES

**P: wysokie. W: średnie.**
Dowody: roadmapa 188 języków wynika z tego, że „FLORES-200 yields 188 trainable languages under one-label-per-language"; obecny set to 185 po scaleniu `acm`/`ajp`/`apc` [roadmap]. Jeśli FLORES jest wąski i częściowo skażony [S2][S4], to cel 188 dziedziczy jego bias - a nie rozkład języków realnych zgłoszeń. Sześć języków FLORES nie ma źródła treningowego, co pokazuje, że setka/twoja setka jest ograniczona dostępnością danych, nie potrzebą.
Wczesny sygnał: decyzja o dodaniu języka uzasadniona tylko „jest w FLORES"; brak rozkładu języków z prawdziwych zgłoszeń.
Tania mitigacja: inwentarz danych po języku (domena, licencja, udział tekstów religijnych) i rozkład języków z produktu przed każdym rozszerzeniem.

## 3. Co z tego wynika: założenia do przetestowania przed dalszym rozwojem

Kolejność od największego ryzyka do najtańszego testu.

**A1. „Jest produkt, który tego potrzebuje".** Test: 3-5 rozmów z zespołami supportu/security + jeden design partner; sprawdzić, czy potrzebują >20 języków, czy offline/on-prem jest wymogiem, i jakie języki faktycznie przychodzą. Kryterium porażki: <20 języków pokrywa 95% zgłoszeń, a offline nie jest wymagane - wtedy wąska setka nie ma uzasadnienia.

**A2. „100 języków to właściwy zakres".** Test: rozkład języków z realnych zgłoszeń (anonimizowany) vs obecna setka; pokrycie per język i udział `und`. Kryterium porażki: >10% ruchu w językach spoza setki albo >20% języków z pokryciem <10% - wtedy set trzeba zmienić, nie rozszerzać.

**A3. „Model działa na krótkich wiadomościach".** Test: 300-500 prawdziwych, zanonimizowanych ticketów, dwóch anotatorów, adjudykacja, Cohen κ / Krippendorff α, raport w paczkach długości. Kryterium porażki: κ <0,6; F1 <80% na ≤50 znaków; CI szersze niż ±6 pp - wtedy zbiór jest za mały albo model nie jest gotowy.

**A4. „Próg akceptacji jest bezpieczny".** Test: risk-coverage (AURC/AUGRC/NAURC), pokrycie i precyzja per język, accepted precision na świeżym webie i na OOD (kuzyni, języki spoza setki, kod, HTML, mojibake). Kryterium porażki: najgorszy język ma pokrycie <50% albo accepted precision na webie <95% - wtedy globalny próg jest nieobroniony.

**A5. „FLORES przenosi się na produkt".** Test: Spearman r między rankingiem modeli (v22/v23/GlotLID/fastText) na FLORES i na zbiorze produktowym/CommonLID. Kryterium porażki: r <0,8 - wtedy FLORES nie jest proxy do wyboru modelu.

**A6. „Więcej pojemności/danych da zysk".** Test: sweep B/d (131k×64, 262k×64, 262k×32) z dwoma seedami i krzywą uczenia danych. Kryterium porażki: różnica <0,5 pp lub poniżej rozrzutu seedów - wtedy architektura jest nasycona i nie warto zmieniać tablicy.

**A7. „Wagi można legalnie sprzedać".** Test: opinia prawna + rebuild bez MT560/JW300 + porównanie jakości i decyzja o licencji wag. Kryterium porażki: jakość spada >1 pp bez MT560 albo prawnik nie potrafi obronić komercyjnej redystrybucji - wtedy trzeba zmienić dane albo licencję.

**A8. „int8/numpy wystarcza produkcyjnie".** Test: p50/p95/p99, RSS i stabilność dla batch 1/128/1024 na 1/4/8 wątkach; test kontraktu N-wejść/N-wyjść. Kryterium porażki: p99 >50 ms dla pojedynczego zgłoszenia albo jakikolwiek błąd długości listy - wtedy API wymaga naprawy przed dalszą pracą.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (wewnętrzna, selekcja).** Model card: „No test data selected anything" (sekcja Provenance). `evaluation-validity.md`: „experiments A-G were each evaluated on devtest, and the v23 release was chosen after seeing those numbers... repeated reporting is an implicit selection channel". Jedno z tych zdań musi zostać poprawione.
- **SPRZECZNOŚĆ (wewnętrzna, licencje).** README reklamuje „Clear licensing". Model card i `MODEL_LICENSE.md` mówią, że MT560 zawiera JW300 o niejasnych warunkach, a właściciel zaakceptował ryzyko; OpenLID-v3 ma minimum badawcze.
- **SPRZECZNOŚĆ („100 języków" vs pokrycie).** Etykieta istnieje dla 100 języków, ale pokrycie akceptacji to 2,6%/5,6% dla `bs`/`hr`, 65,6% dla `en` i 81,64% na krótkich. „Supported" nie znaczy „użyteczny".
- **SPRZECZNOŚĆ („93,30% na krótkich").** To prefiksy FLORES z pokryciem 81,64%, nie realne krótkie wiadomości; Toftrup i Lingua pokazują, że realny krótki tekst jest inny [S30][S10].
- **SPRZECZNOŚĆ (CommonLID 95,65%).** To surowa top-1 accuracy na 57 pokrytych etykietach, a literatura raportuje 60,4 macro-F1 dla GlotLID na pełnym zbiorze [S2]; sam model card przyznaje, że to inna statystyka i inne podzbiory.
- **SPRZECZNOŚĆ (architektura nie jest wąskim gardłem).** Raport 01 tak twierdzi (CLD3 to ta sama rodzina), a `evaluation-validity.md` mówi, że tabela jest „certainly overfull" i o dwa rzędy mniejsza niż fastText; Exp C dał +0,23/-0,11 pp na jednym seedzie. To hipoteza otwarta, nie rozstrzygnięta.
- **SPRZECZNOŚĆ (int8 = mały i szybki).** int8 daje przewagę pamięciową, ale znak zysku czasowego zależy od ISA; a fastText ftz jest 9× mniejszy [S9][S28].
- **SPRZECZNOŚĆ (szum etykiet mały vs duży).** Audyt: 0,67% pewnych rozbieżności, ale 25,3% `uncertain`; nauczyciel myli się na bliskich parach, więc nie mierzy własnego błędu. Prawdziwy szum jest między tymi liczbami.
- **LUKA:** brak produktowego zbioru z IAA, brak realnych krótkich wiadomości, brak ewaluacji code-switchingu na naszych 100 językach, brak p99/wielowątkowości, brak per-language coverage dla wszystkich 100, brak dowodu popytu, brak opinii prawnej, brak inwentarza danych dla 188.

## 5. Źródła

Oznaczenie: ✔ - sprawdzone w tej sesji (strona/abstrakt); pozostałe - za raportami W1, które podają dokładne strony i liczby.

1. [S1] Caswell, Breiner, van Esch, Bapna. *Language ID in the Wild: Unexpected Challenges on the Path to a Thousand-Language Web Text Corpus.* COLING 2020. https://aclanthology.org/2020.coling-main.579/ ✔
2. [S2] Ortiz Suarez, Burchell i in. *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data.* ACL 2026. https://aclanthology.org/2026.acl-long.1527/ ✔
3. [S3] Ojo, Kamel, Adelani. *DIVERS-Bench: Evaluating Language Identification Across Domain Shifts and Code-Switching.* 2025. https://arxiv.org/abs/2509.17768 ✔
4. [S4] van der Goot. *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891/ ✔
5. [S5] Kargaran, Imani, Yvon, Schütze. *GlotLID: Language Identification for Low-Resource Languages.* Findings EMNLP 2023. https://arxiv.org/abs/2310.16248 ✔
6. [S6] Fedorova, Arefyev, Buljan, Helcl, Oepen, Rønningstad, Scherrer. *OpenLID-v3: Improving the Precision of Closely Related Language Identification - An Experience Report.* VarDial 2026. https://arxiv.org/abs/2602.13139
7. [S7] Kreutzer i in. *Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets.* TACL 2022. https://aclanthology.org/2022.tacl-1.4/
8. [S8] Malmasi, Dras. *Feature Hashing for Language and Dialect Identification.* ACL 2017. https://aclanthology.org/P17-2063/ ✔
9. [S9] Meta. *Language identification* (fastText docs). 2017-2022. https://fasttext.cc/docs/en/language-identification.html
10. [S10] Pemistahl. *Lingua* (README, 75 languages, quality over quantity). 2026. https://github.com/pemistahl/lingua-rs ✔
11. [S11] MDN. *LanguageDetector* (Web API). Mozilla, 2025. https://developer.mozilla.org/en-US/docs/Web/API/LanguageDetector ✔
12. [S12] Google Cloud. *Detecting languages* / `detect` v2 reference. 2025-2026. https://cloud.google.com/translate/docs/detect-language
13. [S13] *Multi-label Scandinavian Language Identification (SLIDE).* 2025. https://arxiv.org/abs/2502.06692
14. [S14] Burchell, Birch, Thompson, Heafield. *Code-Switched Language Identification is Harder Than You Think.* EACL 2024. https://aclanthology.org/2024.eacl-long.38/
15. [S15] Penedo i in. *FineWeb2: One Pipeline to Scale Them All.* 2025. https://arxiv.org/abs/2506.20920
16. [S16] Northcutt, Jiang, Chuang. *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks.* 2021. https://arxiv.org/abs/2103.14749 ✔
17. [S17] Tichý, Libovický. *CHALIS: A Challenge Dataset for Language Identification in Difficult Scenarios.* WAC 2026. https://aclanthology.org/2026.wac-1.1.pdf
18. [S18] Abdulmumin i in. *Correcting FLORES Evaluation Dataset for Four African Languages.* 2024. https://arxiv.org/abs/2409.00626
19. [S19] Dwork i in. *The Reusable Holdout: Preserving Validity in Adaptive Data Analysis.* Science 2015. https://www.science.org/doi/10.1126/science.aaa9375
20. [S20] Bouthillier i in. *Accounting for Variance in Machine Learning Benchmarks.* MLSys 2021. https://arxiv.org/abs/2103.03098
21. [S21] Bean i in. *Measuring what Matters: Construct Validity in Large Language Model Benchmarks.* NeurIPS 2025 (Datasets and Benchmarks). https://proceedings.neurips.cc/paper_files/paper/2025/file/1967e0fc3aa6cbbace562f5cb8e3954e-Paper-Datasets_and_Benchmarks_Track.pdf ✔
22. [S22] van Gassen i in. *Open but Unvetted: The Ethics of African Language Data.* RAIL 2026. https://aclanthology.org/2026.rail-1.13.pdf ✔
23. [S23] Creative Commons. *Using CC-Licensed Works for AI Training.* 2025. https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/ ✔
24. [S24] Tucker Law. *Gen AI Open-Source: Licensing Dumpster Fire.* 2024. https://tuckercounsel.com/gen-ai-open-source-licensing-dumpster-fire/ ✔
25. [S25] SourceX. *Share-alike data licenses (CC BY-SA, ODbL, CDLA-Sharing) and trained models.* 2026. https://sourcex.si/ai-data/licensing/share-alike-licenses-trained-models ✔
26. [S26] Watch Tower. *Terms of Use - Legal Notices.* jw.org, 2026. https://www.jw.org/en/terms-of-use/ ✔
27. [S27] SIL International. *Scope of Denotation* (ISO 639-3). 2026. https://iso639-3.sil.org/about/scope ✔
28. [S28] Shin. *Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators.* 2026. https://arxiv.org/abs/2609.16085 ✔
29. [S29] Ahuja, Gumma, Sitaram. *Contamination Report for Multilingual Benchmarks.* 2024. https://arxiv.org/abs/2410.16186 ✔
30. [S30] Toftrup, Sørensen, Ciosici, Assent. *A reproduction of Apple's bi-directional LSTM models for language identification in short strings.* 2021. https://arxiv.org/abs/2102.06282
