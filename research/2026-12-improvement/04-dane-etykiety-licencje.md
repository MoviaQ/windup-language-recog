# 04 - Dane, jakość etykiet i licencje

> Synteza raportów `raw/04-dane-i-jakosc-etykiet.md`, `raw/w2-05-audyt-danych-licencji.md`
> i `raw/08-llm-i-dane-syntetyczne.md`.

## 1. Krótka odpowiedź

1. **Skala danych nie jest wąskim gardłem - precyzja na prawdziwym webie jest.**
   Modele LID z F1 >95% na testach dawały w realnym crawl-u medianę 5,5%
   tekstu we właściwym języku; semi-supervised LID + filtry słownikowe
   podniosły to do 71,2% (Caswell i in., 2020).
2. **Audyty ludzkie znajdują zepsute korpusy w każdym dużym zbiorze.**
   Z 205 przeaudytowanych korpusów 15 nie miało ani jednego użytecznego
   zdania, a 87 miało <50% (Kreutzer i in., 2022).
3. **Najwięcej złego języka było w mC4:** macro 15,98% zdań w innym języku
   i 11,40% treści nielingwistycznej; OSCAR 6,26% / 6,54%; CCAligned
   9,44% / 31,42% (Kreutzer i in., 2022).
4. **Kody językowe to osobna warstwa błędów.** 70 problematycznych korpusów
   w JW300, 48/417 „języków migowych" to w rzeczywistości angielski lub
   hiszpański; znany błąd kodu `als` (alemański vs toskijski albański).
5. **Długi ogon to w dużej mierze teksty religijne.** W MADLAD 141/498
   języków miało znaczący udział Biblii, 37 - publikacji JW; w GlotCC dla
   języków z <100 dokumentami 43-44% treści było religijne.
6. **Licencyjnie najczystszy fundament to HPLT (CC0 na pakowanie) +
   FineWeb-2 (ODC-By) + OpenLID-v3.** JW300 i MT560 wypadają z fundamentu;
   MADLAD-400 ma sprzeczne deklaracje (`odc-by` vs `CC-BY-4.0`).
7. **Kolejność czyszczenia:** skrypt → tani LID + spójność dokumentu →
   teacher-consensus → dedup per język → decontaminacja → mapowanie etykiet
   → cap religijny → podział. Dedup przed LID może usunąć jedyną kopię zdania
   w języku o małych zasobach na rzecz kopii wysokozasobowej.
8. **Deduplikacja ma mierzalny zysk:** w C4 jedno 61-słowne zdanie
   występowało 61 036 razy; 4,6% walidacji C4 miało near-duplikat w treningu;
   po dedup modele generowały ok. 10× mniej zapamiętanego tekstu.
9. **Kontaminacja benchmarków jest realna i mierzalna.** GlotLID usuwał
   zdania UDHR obecne w treningu; dla 25 z 374 języków kontaminacja >10%.
   UDHR bywa też danymi treningowymi, co zawyża wyniki.
10. **Syntetyka lepiej działa jako trening małego ucznia niż jako etykiety.**
    W klasyfikacji tekstu klasyfikatory trenowane na etykietach GPT-4 dorównywały
    ludzkim w 14 zadaniach, ale dziedziczą błąd nauczyciela; 10 tys. przykładów
    na język wysyca zysk w jednym z badań; rozmiar nauczyciela nie przewiduje
    jakości syntetyki (Polyglot Teachers).

## 2. Pejzaż korpusów i licencji

| Korpus | Licencja (deklaracja) | Komercja | Share-alike | Komentarz |
|---|---|---|---|---|
| HPLT 2.0 / 4.0 | CC0 na pakowanie; „nie posiadamy tekstu" | tak, ale prawa do tekstu u autorów | nie | 194 języki (4.0), najczystszy fundament |
| FineWeb-2 | ODC-By + Common Crawl ToU | tak, z ToU | nie | 20 TB, 1870 etykiet język-skrypt; GlotLID bez native weryfikacji |
| OpenLID-v2/v3 | model GPL-3.0; dane per źródło; v3 „permissive" | zależy od źródła | zależy | 194 + zxx |
| GlotCC | tekst CC ToU; metadane CC0; pipeline Apache-2.0 | tak, z ToU | nie | 2 TB, 1275 etykiet; ogon 44% religijny |
| GlotLID-C | metadane CC0; treść per źródło; gated „research" | nie jako fundament | zależy | 1832 języki, tylko badania |
| MADLAD-400 | HF `odc-by` vs karta `CC-BY-4.0` | tak, ale sprzeczność | nie | 419 języków; do potwierdzenia u wydawcy |
| OSCAR 23.01 | metadane CC0; treść Common Crawl | gated, **zawieszony w 2026** | nie | LID na poziomie dokumentu |
| Wikipedia | CC BY-SA 4.0 | tak | tak | błąd `als`, templated data |
| Tatoeba | CC BY 2.0 FR per zdanie, część CC0 | tak | nie | brak gwarancji poprawności |
| MASSIVE | CC BY 4.0 | tak | nie | 51-52 języki, domena asystenta |
| WiLI-2018 | ODbL 1.0 | tak, z ODbL | tak (baza) | z Wikipedii - ryzyko nakładki |
| MT560 / JW300 | MT560 deklaruje CC-BY 4.0; JW300 zakazuje TDM | MT560 nominalnie, JW300 nie | nie | JW300 usunięte z OPUS po audycie prawnym |
| Biblia / NT | mieszane, często CC BY-NC-ND | zwykle nie | zależy | NC/ND; dla wielu języków jedyne źródło |

**Dwie rzeczy, których ta tabela nie rozstrzyga:** czy wagi modelu są utworem
pochodnym bazy na CC BY-SA/ODbL (otwarte pytanie prawne), oraz czy licencja
pakowania danych daje prawa do samego tekstu (HPLT, GlotCC i OSCAR piszą wprost,
że nie). To decyzje właściciela, nie projektowe.

**Dla 188 języków:** HPLT i OpenLID-v3 (~194) mają pełny inwentarz; FineWeb-2
i GlotCC szersze pokrycie z mniejszą kontrolą etykiet; dla najsłabszych języków
rośnie udział Biblii (NC/ND) i GlotLID-C (research-only) - czyli najgorsze
licencje tam, gdzie danych najmniej.

## 3. Udokumentowane błędy etykiet

- **JW300/MT560:** 70 niestandardowych lub błędnych kodów; 12% etykiet „języków
  migowych" opisuje zwykły angielski/hiszpański; 12 kodów `jw_` nie oznacza
  jawajskiego (Kreutzer i in., 2022).
- **OSCAR:** 7 języków z 0% poprawnych zdań, 11 z <50% w audycie 51 języków.
- **mC4:** 4 z 48 audytowanych języków miały >50% treści w innych językach;
  „shona" była głównie kinyarwanda, „hawajski" okazał się twi.
- **Common Crawl (Caswell):** 50% „oromo" to angielskie zdania z słowem
  „essay"; „ujgurski" to kazachski i kirgiski w arabskim piśmie.
- **HPLT 3.0:** błąd LID dla bośniackiego 66-75% (95% CI), segmentowo 16%
  jako bośniacki, 58% jako serbski; asturyjski 19-31%, chorwacki 6-12%,
  serbski 0-6%.
- **UDHR (OpenLID-v3):** w podzbiorze oksytańskim 4 z 7 tłumaczeń było
  faktycznie frankoprowansalskich.
- **Tatoeba:** regulamin wprost nie gwarantuje poprawności tłumaczeń.

Wniosek: żadne źródło nie jest „gold". Każdą etykietę automatyczną trzeba
traktować jako podejrzenie, a nie prawdę.

## 4. Pipeline czyszczenia - kolejność i progi

| # | Krok | Narzędzie | Próg | Oczekiwane usunięcie |
|---|---|---|---|---|
| 0 | Inwentarz/provenance | własny manifest | każda linia ma źródło i licencję | 0% |
| 1 | Normalizacja | NFC, ftfy, boilerplate | - | mało |
| 2 | Skrypt | GlotScript-T/R | brak oczekiwanego skryptu → odrzuć; dokument ≥10% niezgodny → flag | do zmierzenia |
| 3 | Tani LID (linia + dokument) | GlotLID v4 | próg per język, nie globalne 0,5 | przykłady: Swahili 0,3 → ~65% |
| 4 | Spójność dokumentu | GlotCC/MADLAD | ≥60% niezgodnych linii → odrzuć; >20% questionable → odrzuć; <5 zdań → odrzuć | MADLAD łącznie -44% tokenów, -49% dokumentów |
| 5 | zxx/und | GlotLID v4 | etykieta zxx/und → odrzuć lub osobna klasa | do zmierzenia |
| 6 | Teacher-consensus | GlotLID v4 + OpenLID-v3 + lid218e | 2 z 3 lub głos ważony; brak zgody → abstencja | brak ogólnej liczby; ensemble OpenLID+GlotLID usunął 45% próbek weneckich na ITDI |
| 7 | Dedup dokumentów | MinHash (datatrove) | 14×8 hashy, 5-gramy, próg ~0,72 | C4 3,04%, RealNews 13,63% |
| 8 | Dedup dokładny | ExactSubstr | 50 tokenów | C4 7,18% tokenów |
| 9 | Decontaminacja | 4-gramy słowne + exact + MinHash | FLORES/UDHR zero pełnych trafień | UDHR: 25/374 języków >10% |
| 10 | Mapowanie etykiet | tabela ISO 639-3 + skrypt | każda etykieta ma mapowanie | - |
| 11 | Cap religijny | metadane URL/źródło | 20-25% linii, gdy są alternatywy | brak optimum |
| 12 | Podział i miks | po dokumentach | dev/devtest stale | - |

**Dlaczego taka kolejność.** FineWeb-2 robi LID → dedup → filtry, HPLT 4.0
adnotuje dwoma modelami → dedup → filtry. Nasza rekomendacja łączy je:
najpierw odrzuć oczywiste śmieci i dokumenty wewnętrznie niespójne (tanio),
potem drogi teacher-consensus, potem dedup per język (żeby nie zgubić rzadkich
języków), na końcu decontaminację i miks.

**Spójność dokumentu - dokładne progi.** GlotCC: ≥60% linii niezgodnych
z etykietą dokumentu to `LID-inconsistent`; ≥10% niezgodnego skryptu to
`script-inconsistent`. MADLAD: `percent_questionable` >20% usuwa dokument;
„questionable" to m.in. LID zdania ≠ LID dokumentu, >50% tokenów z wielkiej
litery, długość <20 lub >500 znaków, >20% znaków technicznych.

**Teacher-consensus.** Brak opublikowanej macierzy zgodności trzech modeli.
Wiadomo, że OpenLID-v3 i GlotLID potrafią nie zgadzać się w 100% na BCMS
z Twittera (ensemble ma wtedy zerowe metryki) oraz że GlotLID vs NLLB to
13:5 na 20 stronach języków niskich zasobów. GlotLID i OpenLID są skorelowane
(oba fastText, oba trenowały na Wikipedii/Tatoeba), więc 2 z 3 może
potwierdzać wspólną pomyłkę. Kryterium porażki: zgodność teacherów <70% →
nie filtruj automatycznie.

**Decontaminacja - progi per zbiór.** FLORES+: exact substring po normalizacji
+ word 4-gram, zero pełnych trafień. UDHR: word 4-gram, zero; >5% zdań
z trafieniem = zbiór nieczysty. CommonLID: 50-znakowy substring + MinHash;
nie da się w pełni oczyścić (web), raportować %. WiLI: MinHash + exact, bo
pochodzi z Wikipedii. MASSIVE: exact + MinHash 0,9, bo krótkie wypowiedzi
dają fałszywe trafienia.

## 5. Teksty religijne i miks domenowy

Teksty religijne są dla wielu języków jedynym źródłem, ale uczą rejestru
modlitewnego, nie języka wiadomości. Opublikowanego optimum capu nie ma.
Rekomendacja: 20-25% linii na język, gdy są alternatywy; gdy religijne jest
jedynym źródłem - zostaw, oznacz źródło i raportuj osobno. JW300 wyklucz
całkowicie. Kryterium skuteczności: brak spadku na CommonLID i krótkich
wiadomościach przy poprawie na domenie supportu.

Dla zgłoszeń supportowych miks powinien zawierać: krótkie wypowiedzi
użytkownika (styl MASSIVE), surowy web z szumem (GlotCC/FineWeb-2), tekst
formalny (Wikipedia/news) i ograniczony udział religijny. Różnice między
domenami są większe niż między modelami: GlotLID ma 93,3 F1 na FLORES,
90,3 na Bloom, 71,8 na TweetLID, 69,3 na Common Voice i 64,6 na SMOL.

## 6. Deduplikacja i kontaminacja

Dedup ma trzy poziomy: dokumentowy near-dup (MinHash), dokładny podciąg
(ExactSubstr, 50 tokenów) i linia/zdanie. W C4 near-duplikaty to ~3%,
w RealNews 14%; 4,6% walidacji C4 miało near-duplikat w treningu.
Po dedup modele generowały ~10× mniej zapamiętanego tekstu.

Kontaminacja ewaluacji: licz nakładkę n-gramową (word 4-gramy jak GlotLID),
exact substring po normalizacji i MinHash. Próg roboczy: >5% zdań
z dopasowaniem = zbiór nie jest czysty, usuń i przelicz. Krótkie n-gramy dają
fałszywe trafienia, więc wymagaj całego zdania lub długiego n-gramu.

## 7. Confident learning

Ma sens jako **narzędzie audytu**, nie automatyczny cleaner. Wymaga:
(1) prawdopodobieństw out-of-sample per dokument (k-fold CV po dokumentach),
(2) macierzy szumu per para języków (błędy są asymetryczne, klasy skrajnie
niezbalansowane - grupuj warianty bliskie jak BCMS albo użyj makrojęzyka),
(3) progów per klasa,
(4) ręcznego audytu top-500 przez native speakera,
(5) punktu odniesienia: prosty ranking po marginesie `p(top1)-p(top2)`.
Nie znalazłem publikacji stosującej CL do LID - to eksperyment, nie standard.

## 8. Syntetyka i LLM jako nauczyciel

- **LLM jako detektor LID:** na ogólnym multilingwalnym tekście przegrywa
  z GlotLID - CommonLID: GlotLID 90,0 macro-F1 na 1351 językach vs GPT-5 70,3,
  GPT-4o 62,0, GPT-4o-mini 48,5; na 294 językach afrykańskich 90,6 vs 66,6.
  Na 670 językach GPT-4: 68,4% (easy, 5-shot) i 28,3% (hard, 0-shot),
  382 języki z F1 = 0.
- **Gdzie LLM wygrywa:** code-mixed i krótkie wiadomości z kontekstem -
  GPT-4o 92,7 F1 na Hinglish vs 74,4 Microsoft LID.
- **W produkcji:** FineWeb2 i HPLT nadal używają GlotLID/OpenLID.
- **Jako generator danych:** małe modele trenowane na syntetyce potrafią bić
  generator; 10 tys. przykładów na język wysyca zysk; rozmiar nauczyciela nie
  przewiduje jakości; największym ryzykiem jest „language confusion" -
  >10% niespójności językowej w niektórych językach Indii - i bias nauczyciela.
- **Destylacja LLM → LID <10 MB:** brak bezpośredniej pracy. Najbliższe dowody:
  CMX (0,28 mln parametrów, 96,6% zdaniowej dokładności), etykiety LLM → mały
  klasyfikator (porównywalne z ludzkimi w 14 zadaniach).

**Rekomendacja:** nie zastępować GlotLID LLM-em do ogólnego etykietowania.
LLM użyć jako: (a) drugiej opinii na code-mixed i dialektach, (b) generatora
syntetycznych krótkich tekstów po filtrach LID, (c) źródła miękkich etykiet
dla trudnych przykładów - po audycie. Nie wydawać na to więcej niż na produktowy
zbiór referencyjny.

## 9. Co robić, w kolejności

1. **Decontaminacja zbiorów ewaluacyjnych** (FLORES/UDHR/CommonLID/WiLI/MASSIVE).
   Metryka: % linii treningu pokrywających się z każdym zbiorem, zmiana accuracy
   przed/po. Porażka: spadek FLORES >1 pp po usunięciu przecieku - znaczy, że
   model opierał się na kontaminacji.
2. **Augmentacja krótkich tekstów** (dokument 02).
3. **Deduplikacja treningu i przecięć z ewaluacją.**
4. **Audyt etykiet wieloma teacher-ami** (GlotLID v4 + OpenLID-v3 + lid218e na
   warstwowej próbce). Porażka: zgodność <70%.
5. **Miks domenowy i cap religijny.**
6. **Klasa zxx/und** (dokument 05).
7. **Polityka makrojęzyków** (bs/hr, ms/id, nb/nn).
8. **Confident learning** tylko jeśli 4 da sygnał.
9. **Syntetyczne krótkie wiadomości** dopiero po 1-4.
10. **Audyt licencji i provenance** - obowiązkowy przed dalszą publikacją.

## 10. Decyzje dla właściciela

1. Czy zostawiamy MT560/JW300 w obecnym korpusie v23? Audyt prawny wskazuje
   na naruszenie ToS u źródła. To decyzja licencyjna, nie techniczna.
2. Czy akceptujemy HPLT (CC0 na pakowanie, bez praw do tekstu) jako fundament
   dla 188 języków?
3. Czy wagi modelu mogą mieć share-alike (CC BY-SA) przy danych BY-SA/ODbL?
4. Czy redystrybuujemy model dla klientów komercyjnych - i jak wtedy traktujemy
   Biblia NC/ND i GlotLID-C research-only?

## 11. Sprzeczności

- MADLAD-400: `odc-by` (HF) vs `CC-BY-4.0` (karta).
- MT560: deklaruje CC-BY 4.0, ale pakuje JW300, którego jw.org zakazuje.
- HPLT 2.0: karta 191 języków vs strona 193 vs D2.2 191.
- OpenLID-v2: „research use" vs v3 „permissive" - to nie to samo.
- GlotLID deklaruje F1 0,991 na własnym teście i 0,967 na FLORES, ale
  CommonLID i DIVERS-Bench dają 60-65 F1 na realnym webie - test własny nie
  reprezentuje domeny docelowej.
- Wikipedia jest „zaufanym źródłem etykiet" w GlotLID/OpenLID, ale ma znany
  błąd `als` i artykuły generowane przez MT/AI.

## 12. Źródła (wybrane, sprawdzone)

1. Caswell i in. *Language ID in the Wild.* COLING 2020. https://aclanthology.org/2020.coling-main.579
2. Kreutzer i in. *Quality at a Glance.* TACL 2022. https://aclanthology.org/2022.tacl-1.4
3. Kargaran i in. *GlotLID.* Findings EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410
4. Kargaran i in. *GlotCC.* NeurIPS 2024. https://arxiv.org/abs/2410.23825
5. Kudugunta i in. *MADLAD-400.* NeurIPS 2023. https://arxiv.org/abs/2309.04662
6. Fedorova i in. *OpenLID-v3.* VarDial 2026. https://arxiv.org/abs/2602.13139
7. Penedo i in. *FineWeb2.* 2025. https://arxiv.org/abs/2506.20920
8. HPLT. *HPLT 2.0 cleaned dataset card.* 2025. https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned
9. Lee i in. *Deduplicating Training Data Makes Language Models Better.* ACL 2022. https://aclanthology.org/2022.acl-long.577
10. Northcutt i in. *Confident Learning.* JAIR. https://arxiv.org/abs/1911.00068
11. van Gassen. *Open but Incompatible.* RAIL 2026. https://arxiv.org/abs/2606.28867
12. Hutchinson. *Modeling the Sacred.* 2025. https://arxiv.org/abs/2404.14740
13. Ortiz Suarez i in. *CommonLID.* ACL 2026. https://arxiv.org/abs/2601.18026
14. Ojo, Kamel, Adelani. *DIVERS-Bench.* 2025. https://arxiv.org/abs/2509.17768
15. Miranda i in. *Polyglot Teachers.* EMNLP 2026. https://aclanthology.org/2026.emnlp-main.440
16. Pangakis, Wolken. *Knowledge Distillation in Automated Annotation.* NLP+CSS 2024. https://aclanthology.org/2024.nlpcss-1.9
