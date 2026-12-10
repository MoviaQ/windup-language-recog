# 09 - Ryzyka i sprzeczności: co może pogrążyć projekt

> Synteza raportu `raw/w2-07-red-team.md` z sygnałami z pozostałych raportów.
> Prawdopodobieństwo (P) i wpływ (W) to oceny, nie pomiary.

## 1. Pięć najważniejszych ryzyk

Ranking po iloczynie prawdopodobieństwa i wpływu, nie po trudności naprawy.

| # | Ryzyko | P | W | W jednym zdaniu |
|---|---|---|---|---|
| R1 | Wartość produktowa nieudowodniona | wysokie | wysokie | Nie ma dowodu, że ktoś potrzebuje dokładnie 100 języków w 8,3 MB offline; darmowe zamienniki pokrywają 75-2060 języków. |
| R2 | Ewaluacja mierzy FLORES, nie produkt | wysokie | wysokie | Devtest czytany wielokrotnie, prefiksy to nie krótkie wiadomości, 84 tickety mają CI ±6,4 pp. |
| R3 | Polityka akceptacji daje fałszywe bezpieczeństwo | wysokie | wysokie | Globalny cutoff + margin to selektywność, nie detekcja OOD ani języka mieszanego; pokrycie jest bardzo nierówne (81,64% krótkie, 65,6% en, 2,6%/5,6% bs/hr). |
| R4 | Sufit szumu etykiet | wysokie | średnio-wysokie | Testy mają udokumentowane 3-8% błędnych etykiet; poprawy 0,1-0,3 pp są poniżej rozdzielczości zbiorów. |
| R5 | Licencje i pochodzenie danych | średnie (egzekwowanie) | wysokie | MT560 zawiera JW300 usunięte z OPUS po audycie ToS; wagi są CC BY-SA 4.0. |

**Najmocniejszy wariant sceptyka.** „To nie jest ani najmniejszy, ani najszerszy,
ani najszybszy LID. fastText `lid.176.ftz` ma 917 kB i 176 języków, GlotLID v4
ma 2060 etykiet i w pomiarze projektu jest szybszy (0,13 vs 0,19 ms/item), CLD3
ma 1,52 MB i 107 języków, Lingua 75, a Chrome wystawia eksperymentalne API
detekcji języka. Unikatowe są: konkretny zestaw 100 etykiet, API ticketowe
i int8 numpy. To wybór produktowy, nie wynik - i nie ma ani jednego płacącego
użytkownika ani realnego zbioru produktowego."

Odpowiedź, która musi zostać udowodniona, a nie założona: wąski, prywatny,
on-prem routing zgłoszeń, gdzie klient nie chce wysyłać tekstu na zewnątrz
i chce własnego zestawu etykiet. Jeśli ten use case nie istnieje, projekt
zostaje dobrym ćwiczeniem inżynierskim, nie produktem.

## 2. Pełna lista ryzyk

| # | Ryzyko | P | W | Wczesny sygnał | Tania mitigacja |
|---|---|---|---|---|---|
| R1 | Wartość produktowa i różnicowanie | wysokie | wysokie | brak design partnera po 2 kwartałach; pytania „czym to się różni od GlotLID" | jeden konkretny scenariusz (routing on-prem), integracja, policzenie poprawionych decyzji względem darmowego baseline'u |
| R2 | Ewaluacja nie mierzy produktu | wysokie | wysokie | wygrana na FLORES, brak na CommonLID/produkcie; decyzje z 0,1-0,3 pp | zamrozić devtest, MDE przed eksperymentem, Δ z CI i P(A>B), niezależny zbiór produktowy |
| R3 | Próg akceptacji = fałszywe bezpieczeństwo | wysokie | wysokie | accepted precision na świeżym webie <95%; `und` skoncentrowane w kilku językach; klient traktuje `und` jako „bezpieczne" | tabela pokrycia/precyzji per język, risk-coverage/AURC obok ECE, benchmark OOD, `und` opisane jako „niska pewność", nie „nie ten język" |
| R4 | Sufit szumu etykiet | wysokie | średnio-wysokie | poprawa na FLORES bez poprawy na skorygowanym podzbiorze; 25% `uncertain` utrzymuje się | ręcznie skorygowany podzbiór 200-300 na język w krytycznych parach, raport „noise ceiling", stop poniżej niego |
| R5 | Licencje i pochodzenie | średnie | wysokie | pytanie prawne od klienta przy due diligence; prośba o redystrybucję wag | opinia prawna przed sprzedażą, rebuild bez MT560/JW300 + porównanie jakości, jawna decyzja o licencji wag, manifest źródło→wiersz |
| R6 | Pojemność tabeli i kolizje | średnie | średnio-wysokie | po podwojeniu B ogon poprawia się spójnie na 2 seedach | sweep B/d przy stałym budżecie z kontrolą seeda |
| R7 | Architektura worka n-gramów | pewne dla tekstu mieszanego | średnie | zgłoszenia mieszane systematycznie przypisywane do jednego języka; prośby o spany | nie obiecywać detekcji miksu; mierzyć osobno; top-k + iteracyjne maskowanie przed zmianą architektury |
| R8 | Krótki tekst realny | wysokie | wysokie | wynik na prawdziwych krótkich spada >15 pp względem prefiksów FLORES | prawdziwy zbiór krótkich, augmentacja obcięciami i literówkami, kontekst jako opcjonalny prior |
| R9 | Zakres etykiet: makrojęzyki, warianty, skrypty | wysokie (definicyjne) | średnie | języki z ogona mają pokrycie <10%; klienci proszą o warianty spoza setki | tabela makro→wariant, decyzje merge per para, opcjonalna cecha skryptu, setka wg rozkładu zgłoszeń |
| R10 | int8/numpy/wydajność/kontrakt API | niskie-średnie | średnie | p99 przy 4-8 wątkach rośnie nieliniowo; batch zwraca mniej wyników niż wejść | naprawić N-in/N-out, zmierzyć p50/p95/p99 i RSS, int8 dla pamięci bez obietnicy przyspieszenia |
| R11 | Metodologia: seed, wielokrotne testowanie | wysokie (już występuje) | wysokie | „+0,1-0,2 pp" bez drugiego seeda; ponowne czytanie devtest | reguła 0,3 pp / drugi seed, pre-registered plan, McNemar + bootstrap + Holm/BH, P(A>B) |
| R12 | Kontaminacja i leakage | średnie | średnie | nakładka n-gramowa >1% dla nowego zbioru | audyt word-4-gram + MinHash dla każdego raportowanego zbioru, usunięcie trafień i podanie liczby |
| R13 | Szum etykiet treningowych i nauczyciel nie-gold | wysokie | średnie | czyszczenie 0,7% danych nie zmienia żadnej metryki; nauczyciel zmienia zdanie po zmianie mapowania | dwóch niezależnych nauczycieli + ręczny przegląd rozbieżności; nie usuwać par nierozróżnialnych; raportować szum jako [0,7%, 26%] |
| R14 | Brak obserwowalności i dryfu | średnie | średnie | wzrost `und` o 5 pp w 15 min, spadek confidence, wzrost nadpisań | opcjonalny hook metryk, logowanie hasha/długości/wyniku zamiast tekstu, alert na zmianę rozkładu |
| R15 | Roadmapa ukształtowana przez FLORES | wysokie | średnie | decyzja o języku uzasadniona tylko „jest w FLORES"; brak rozkładu języków z prawdziwych zgłoszeń | inwentarz danych po języku i rozkład języków z produktu przed każdym rozszerzeniem |

## 3. Osiem założeń do przetestowania (z kryteriami porażki)

**A1. „Jest produkt, który tego potrzebuje."**
Test: 3-5 rozmów z zespołami supportu/security + jeden design partner;
czy potrzebują >20 języków, czy offline/on-prem jest wymogiem, jakie języki
faktycznie przychodzą.
Porażka: <20 języków pokrywa 95% zgłoszeń, a offline nie jest wymagane -
wtedy wąska setka nie ma uzasadnienia.

**A2. „100 języków to właściwy zakres."**
Test: rozkład języków z realnych zgłoszeń (anonimizowany) vs obecna setka;
pokrycie per język i udział `und`.
Porażka: >10% ruchu w językach spoza setki albo >20% języków z pokryciem <10% -
wtedy set trzeba zmienić, nie rozszerzać.

**A3. „Model działa na krótkich wiadomościach."**
Test: 300-500 prawdziwych, zanonimizowanych ticketów, 2 anotatorów,
adjudykacja, κ/α, raport w paczkach długości.
Porażka: κ <0,6; F1 <80% na ≤50 znaków; CI szersze niż ±6 pp.

**A4. „Próg akceptacji jest bezpieczny."**
Test: risk-coverage (AURC/AUGRC/NAURC), pokrycie i precyzja per język,
accepted precision na świeżym webie i OOD (kuzyni, języki spoza setki, kod,
HTML, mojibake).
Porażka: najgorszy język ma pokrycie <50% albo accepted precision na webie
<95% - wtedy globalny próg jest nieobroniony.

**A5. „FLORES przenosi się na produkt."**
Test: Spearman r między rankingiem modeli (v22/v23/GlotLID/fastText) na FLORES
i na zbiorze produktowym/CommonLID.
Porażka: r <0,8 - wtedy FLORES nie jest proxy do wyboru modelu.

**A6. „Więcej pojemności/danych da zysk."**
Test: sweep B/d (131k×64, 262k×64, 262k×32) z dwoma seedami i krzywą uczenia
danych.
Porażka: różnica <0,5 pp lub poniżej rozrzutu seedów - architektura nasycona.

**A7. „Wagi można legalnie sprzedać."**
Test: opinia prawna + rebuild bez MT560/JW300 + porównanie jakości + decyzja
o licencji wag.
Porażka: jakość spada >1 pp bez MT560 albo prawnik nie potrafi obronić
komercyjnej redystrybucji - wtedy zmienić dane albo licencję.

**A8. „int8/numpy wystarcza produkcyjnie."**
Test: p50/p95/p99, RSS i stabilność dla batch 1/128/1024 na 1/4/8 wątkach;
test kontraktu N-wejść/N-wyjść.
Porażka: p99 >50 ms dla pojedynczego zgłoszenia albo jakikolwiek błąd długości
listy - API wymaga naprawy przed dalszą pracą.

## 4. Sprzeczności zebrane z całego researchu

### 4.1 Wewnętrzne (w repo)

- **Selekcja na devtest:** `docs/model-card.md` mówi „No test data selected
  anything" (o epoce/checkpoincie), a `docs/evaluation-validity.md` przyznaje,
  że „v23 release was chosen after seeing those numbers". Zdanie w model
  cardzie jest za mocne - wymaga doprecyzowania, że chodzi o wybór epoki,
  a nie o decyzję o release.
- **„Clear licensing" w README** vs model card/MODEL_LICENSE: MT560 zawiera
  JW300 o niejasnych warunkach, a właściciel zaakceptował ryzyko; OpenLID-v3
  ma minimum badawcze.
- **„100 języków" vs pokrycie:** etykieta istnieje dla 100, ale pokrycie
  akceptacji to 2,6%/5,6% dla bs/hr, 65,6% dla en, 81,64% na krótkich.
  „Supported" nie znaczy „użyteczny".
- **„93,30% na krótkich"** to prefiksy FLORES z pokryciem 81,64%, nie realne
  krótkie wiadomości.
- **„CommonLID 95,65%"** to surowa top-1 accuracy na 57 pokrytych etykietach,
  nie 60,4 macro-F1 na 109 odmianach.
- **„Architektura nie jest wąskim gardłem"** (raport 01) vs
  `evaluation-validity.md`: tabela jest „certainly overfull", o dwa rzędy
  mniejsza niż fastText. To hipoteza otwarta, nie rozstrzygnięta.
- **„int8 = mały i szybki":** int8 daje przewagę pamięciową, ale znak zysku
  czasowego zależy od ISA (na i9 bez VNNI int8 był 1,76× wolniejszy,
  na A76 1,83× szybszy). fastText `ftz` jest 9× mniejszy.
- **Szum etykiet mały vs duży:** audyt daje 0,67% pewnych rozbieżności,
  ale 25,3% `uncertain`; nauczyciel myli się na bliskich parach, więc nie
  mierzy własnego błędu. Prawdziwy szum jest między tymi liczbami.
- **RSS:** deklarowane ~56 MB vs zmierzony peak 83,4 MB w benchmarku.

### 4.2 Międzyliteraturowe (pozorna sprzeczność, różne protokoły)

- fastText na FLORES: 85,6 F1 (DIVERS-Bench), 80,3 macro-F1 (CommonLID),
  0,375 (Omneity harness).
- NLLB lid218e: 98,5 micro-F1 w papierze vs 80,3 macro-F1 w CommonLID.
- GlotLID: 94,2 / 93,3 / 95,5 zależnie od harnessu.
- GlotLID „lepszy na krótkim tekście" (karta v4) vs README „avoid very short
  sentences".
- Kalibracja: GlotLID deklaruje lepszą; SLIDE twierdzi, że confidence
  w LID jest niewiarygodne.
- Energy: w wizji bije MSP, w tekście przegrywa.
- Progi per-language: heurystyka FineWeb2 zawodzi na chińskim i hindi,
  a kalibrowane per-language conformal sprowadza języki do 89-91%.
- Klasa `und`: GlotLID i OpenLID-v3 jej używają, ale nie ma ablacji;
  OpenLID-v3 scalił `und`/`zxx`, bo różnica była nieidentyfikowalna.

### 4.3 Licencje i pochodzenie

- MADLAD-400: `odc-by` (HF) vs `CC-BY-4.0` (karta).
- MT560 deklaruje CC-BY 4.0, ale pakuje JW300, którego jw.org zakazuje.
- HPLT 2.0: 191 vs 193 języków w różnych dokumentach.
- OpenLID-v2 „research use" vs v3 „permissive".
- CommonLID: papier „open, permissive" vs repo „Common Crawl ToU, tylko
  ewaluacja" vs HF metadata `other`.
- Share-alike wag: praktyka prawna podzielona (CC wskazuje, że może obejmować
  model; inni argumentują, że model nie jest „adapted material").

## 5. Wniosek

Projekt nie ma problemu z architekturą - ma trzy problemy z dowodami:
(1) czy produkt ma wartość, (2) czy pomiar odpowiada produktowi,
(3) czy dane i licencje pozwalają go legalnie wydać. Każdy z nich da się
zaatakować tanio i szybko: rozmowy produktowe, zbiór 300-500 ticketów,
CommonLID z pełnymi metrykami i pisemna decyzja licencyjna. Dalsze ulepszanie
modelu przed domknięciem tych trzech rzeczy to optymalizacja poniżej szumu.

## 6. Źródła (wybrane)

1. Caswell i in. *Language ID in the Wild.* COLING 2020. https://aclanthology.org/2020.coling-main.579
2. Ortiz Suarez i in. *CommonLID.* ACL 2026. https://aclanthology.org/2026.acl-long.1527
3. Ojo, Kamel, Adelani. *DIVERS-Bench.* 2025. https://arxiv.org/abs/2509.17768
4. van der Goot. *Identifying Open Challenges in LID.* ACL 2025. https://aclanthology.org/2025.acl-long.891
5. Kargaran i in. *GlotLID.* Findings EMNLP 2023. https://arxiv.org/abs/2310.16248
6. Fedorova i in. *OpenLID-v3.* VarDial 2026. https://arxiv.org/abs/2602.13139
7. Kreutzer i in. *Quality at a Glance.* TACL 2022. https://aclanthology.org/2022.tacl-1.4
8. Northcutt i in. *Pervasive Label Errors in Test Sets.* 2021. https://arxiv.org/abs/2103.14749
9. Tichý, Libovický. *CHALIS.* WAC 2026. https://aclanthology.org/2026.wac-1.1
10. Abdulmumin i in. *Correcting FLORES for Four African Languages.* 2024. https://arxiv.org/abs/2409.00626
11. Dwork i in. *The Reusable Holdout.* Science 2015. https://www.science.org/doi/10.1126/science.aaa9375
12. Bouthillier i in. *Accounting for Variance in ML Benchmarks.* MLSys 2021. https://arxiv.org/abs/2103.03098
13. van Gassen i in. *Open but Unvetted.* RAIL 2026. https://aclanthology.org/2026.rail-1.13
14. Watch Tower. *Terms of Use.* https://www.jw.org/en/terms-of-use/
15. Shin. *Is INT8 Portable?* 2026. https://arxiv.org/abs/2609.16085
16. Ahuja, Gumma, Sitaram. *Contamination Report for Multilingual Benchmarks.* 2024. https://arxiv.org/abs/2410.16186
17. Toftrup i in. *Reproduction of Apple's bi-LSTM.* 2021. https://arxiv.org/abs/2102.06282
18. Malmasi, Dras. *Feature Hashing for Language and Dialect Identification.* ACL 2017. https://aclanthology.org/P17-2063
