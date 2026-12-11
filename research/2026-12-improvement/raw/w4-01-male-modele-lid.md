# W4-1: Małe modele LID (<5 mln parametrów) i co z nich przenieść do nas

Data: 2026-12-10. Zakres: CommonLingua, Olaverse lid-lite-608 / lid-neural-608, MillID tiny, Dihya-5M, Tongue, Polyglot Tagger i klasyczne małe detektory. Każda liczba ma źródło; **[zmierzone]** = liczba z dokumentu lub oficjalnego harnessu, **[spekulacja]** = mój wniosek bez pomiaru. Raporty fal 1-3 (`01-sota-lid-systems.md`, `w3-01-kompletnosc-2026.md`, `03-architektura-i-trening.md`) są punktem wyjścia, ale liczby w tym raporcie sprawdziłem ponownie w źródłach.

## 1. Wnioski

1. **CommonLingua w oficjalnym harnessie przegrywa z GlotLID, mimo 2,35M parametrów.** W `commoncrawl/commonlid-results` summary.json daje macro F1 gold-only **0,5726** (micro F1 0,8034), a GlotLID **0,6037** (micro 0,7036) na tych samych 373 230 liniach i 109 językach złotych. **[zmierzone]**
2. **Liczba 0,7879 z karty CommonLingua nie jest makro-F1 z papieru CommonLID.** Papier podaje GlotLID v4 = 60,4 i harness daje 0,6037 - zgadzają się. Karta podaje GlotLID v3 = 0,6729 i fastText-218 = 0,6590, gdy papier daje fastText 49,3. To inny pipeline (własne „equivalence-class collapsing”), nie CommonLID z papieru. **[zmierzone]**
3. **Papier CommonLID nie zawiera CommonLingua.** To model z 28 kwietnia 2026, papier v2 z 8 czerwca 2026; przeszukałem tabelę 1 i sekcję 5 - modelu tam nie ma. Niezależna ocena istnieje tylko w harnessie, i wypada słabiej niż karta. **[zmierzone]**
4. **Olaverse „traffic” to zwykła korekta priora, nie magia.** Wzór z karty: `log p + alpha * log_prior_ratio`, `alpha = 0.2`; plik `priors.json` ma np. `eng_Latn 3.33`, `fra_Latn 1.98`, `hau_Latn -4.40`. „Web-weighted accuracy 0,954” to ten sam test ważony udziałem języka w webie - metryka częściowo okrężna, bo prior i wagi pochodzą z tego samego założenia. Źródła priorów nie ma w karcie ani w docs. **[zmierzone dla wzoru i pliku; spekulacja co do źródła priorów]**
5. **MillID tiny pokazuje, że 2,9M parametrów wystarcza na 1641 etykiet, ale nie bije GlotLID.** Na 213 wspólnych językach macro F1 **0,9513 vs 0,9846**, na pełnym teście 0,9554 vs 0,9755, na UDHR 0,8764 vs 0,8873. Przewaga MillID: 11 MB ONNX zamiast 1,7 GB, 491 fragmentów/s na 4 rdzeniach Arm. **[zmierzone]**
6. **Dihya-5M jest najbliższym dowodem, że 5M parametrów rozróżnia bardzo bliskie języki.** 5,09M parametrów, byte-level Conv-Transformer, 6 odmian berberyjskich + `NOT_AMAZIGH`: macro F1 **0,8562** na 7 klasach; GlotLID 0,6837, NLLB lid218e 0,6022 na wspieranych klasach. To wąskie zadanie rodzinne, nie 100 języków. **[zmierzone]**
7. **Tongue pokazuje sufit 2 MB na krótkim tekście.** 2,01 MiB int8, 84 języki (59 leksykalnych + 25 po skrypcie): FLORES 5 słów **0,974**, zdania 0,971, pojedyncze słowa 0,759; lingua o rozmiarze 293 MB ma 0,985/0,752. Krótkie teksty da się robić w 2 MB - ale nie 100 języków i nie open-weights. **[zmierzone]**
8. **Konwolucja i attention są drogie na CPU, a zysk nieudowodniony.** CommonLingua: 44 teksty/s na CPU 1 wątek fp32 (114 bf16), vs fastText lid-lite ~6800/s. Jedyne publiczne ablacje CommonLingua to trigramy bajtów (+1,2 macro F1); nie ma ablacji conv vs attention. **[zmierzone dla przepustowości; spekulacja dla zysku]**
9. **Najbardziej przenośne są decyzje o danych i wyjściu, nie architektura:** krótkie fragmenty w treningu (MillID 25% 20-80 znaków; GlotLID v4 random spans), jawna klasa `zxx` (Olaverse F1 0,961) i prior/logit adjustment. **[zmierzone w źródłach, przenośność spekulacja]**
10. **Polyglot Tagger nie jest małym modelem.** `polyglot-tagger/language-identification` to dostrojony `xlm-roberta-base` (0,3B parametrów). `DerivedFunction/polyglot-tagger-100L-4M` ma tylko config, tokenizer i trainer_state - **zero wag** (`usedStorage 0`), więc „4M” w nazwie nie jest dowodem rozmiaru. **[zmierzone]**

## 2. Tabela modeli i szczegóły

| Model | Parametry / rozmiar | Architektura | Etykiety | Dane | Główne liczby |
| --- | --- | --- | --- | --- | --- |
| CommonLingua (PleIAs) | 2,35M; 14,4 MB wag | byte-level: 3× Conv1D k=15 → attention + RoPE → SwiGLU; d=256; 512 bajtów; trigram rolling hash → 4096 kubełków | 334 | 2 482 568 akapitów z Common Corpus (Wikipedia, VOA Africa, WaxalNLP, Pralekha, OpenAlex, eBible…) | harness: macro F1 0,5726 / micro 0,8034; karta: 0,7879, strict acc 77,63%, equiv 82,92% |
| lid-lite-608 (Olaverse) | fastText dim 128, 37 MB, parametrów nie podano | fastText: char n-gramy 1-5 + bigramy słów, skwantyzowany | 608 (567 ISO 639-3, 36 skryptów) + `zxx_Zxxx` | 7,86M próbek: FineWeb-2, MADLAD-400, Aya, WURA, MasakhaNews, Tatoeba | held-out 240k: 0,858; 1-5 słów 0,672; noise F1 0,961; macro F1 coverage 0,856 |
| lid-neural-608 (Olaverse) | 140M (98M vocab) | mmBERT-small, mean pooling | jak wyżej | jak wyżej | 0,867 acc / 0,862 macro F1; 1-5 słów traffic 0,906; traffic web-weighted 0,960 |
| MillID tiny v1.5 (Baobab Tech) | 2,9M (2,93M); ONNX 11 MB | byte + skrypt + byte-in-char + hashed 2/3/4-gramy (4096) → conv stem k=5 → 3 bloki (RoPE, SwiGLU, d=192) → masked mean | 1641 (1550 języków, 56 skryptów, 37 `und_<Script>`) | 1,94M fragmentów: FinePDFs i FineWeb-2 (etykiety GlotLID), GlotStoryBook, GlotSparse, CAWST | test 1621 jęz.: 0,9554 vs GlotLID 0,9755; 213 wspólnych: 0,9513 vs 0,9846; UDHR 0,8764 |
| Dihya-5M (AƔBALU) | 5,09M (5 089 408 opublikowane; 5 187 712 trenowane); 20,4 MB fp32 | byte-level 258 tokenów → 3 równoległe depthwise-separable Conv1D (k=3,5,7) → 6 warstw transformer d=256, FF 704, 8 głów, RoPE → attentive pooling → cosine classifier | 6 berberyjskich + `NOT_AMAZIGH` | 77 756 zdań, 20 komórek (język, domena) | 7 klas: 85,52% acc / 0,8562 macro F1; 6 klas amazigh: 84,44% vs GlotLID 41,78%, NLLB 28,33% |
| Tongue (Desert Ant Labs) | 2,01 MiB int8 (int4 1,01 MiB); liczby parametrów nie podano | brak tokenizera; haszowane cechy → int8 głowica; ONNX tylko głowica | 84 (59 leksykalnych + 25 po skrypcie) | nie ujawniono | FLORES 5 słów 0,974; zdania 0,971; 1 słowo 0,759; eld tweety 0,992 |
| fastText lid.176.ftz | 917 kB; dim 16 | fastText | 176 | Wikipedia, Tatoeba, SETimes | punkt odniesienia |
| CLD3 | rozmiaru nie zweryfikowałem | hashowane n-gramy 1-3 → średnie per typ → ReLU → softmax | 107 | nie ujawniono | CommonLID: 34,3 macro F1 (papier) |
| Polyglot Tagger | 0,3B | xlm-roberta-base, BIO token-level | 100 | 17,6M zdań, 7 zbiorów | precision 0,9507 / recall 0,9644 / F1 0,9575 / acc 0,9917 (własny eval) |

### 2.1 CommonLingua

- **Co potwierdzone w karcie:** 2,35M parametrów, byte-level bez tokenizera, 512 bajtów, 3 warstwy Conv1D k=15, jedna dwukierunkowa warstwa attention z RoPE, SwiGLU, d=256, 334 etykiety, rolling hash trigramów bajtów do 4096 kubełków, ablacja +1,2 macro F1 nad wersją bez trigramów, Apache-2.0.
- **Dane:** 2,48M akapitów treningowych; cały udostępniony zbiór ma 2,76M wierszy (2,48M train + 273k validation). Źródła są otwarte, ale licencje są „per-source” - model jest Apache-2.0, dane niekoniecznie.
- **Ewaluacja:** tylko karta i blog; brak paperu. Karta: „376 k held-out paragraphs, 200+ languages”, normalizacja `iso639-lang` i equivalence-class collapsing. Papier CommonLID ma 373 230 linii i 109 odmian, bez collapsing.
- **Ograniczenie cytowane wprost:** „CommonLingua was not assessed on very short text segments and will likely perform less well than alternatives”.
- **Wydajność:** 44 teksty/s CPU 1 wątek fp32; H100 10 962 (fp32) / 26 236 (bf16).

### 2.2 Olaverse

- **lid-lite-608:** fastText dim 128, 37 MB, trenowany od zera na 7,86M próbek. To nie jest model <5M parametrów w sensie liczby wag - parametrów nie podano, a 37 MB wskazuje na więcej niż 5M przy int8. Kryterium spełnia tylko rozmiarem pamięci, nie liczbą parametrów. Nie przypisuję mu liczby, której nie ma w karcie.
- **Tryby:** `coverage` = argmax; `traffic` = argmax po dodaniu `0,2 * log_prior_ratio` (wzór z karty, `priors.json` publiczny). Karta deklaruje +2,2 pp web-weighted i +6,6 pp na 1-5 słów względem coverage.
- **Jak sprawdzane:** held-out 100 próbek na kubełek długości na język ze stron niewidzianych w treningu; FLORES+ i UDHR-LID nieużywane do treningu; Tatoeba held-out. Modele porównywane po mapowaniu etykiet do 608, „scored on their best guess among our 608 languages” - to sprzyja modelom o większym pokryciu.
- **Czego nie ma:** publikacji, źródła priorów, definicji „share of web text”.

### 2.3 MillID tiny

Pełna architektura jest w karcie: UTF-8 bytes (NFKC), każdy bajt jako embedding bajtu + skryptu + pozycji w znaku + haszowanych n-gramów znakowych 2-4 do 4096 kubełków, potem splotowy stem i 3 bloki transformer. To najbliższy naszemu przepisowi publiczny model: haszowane n-gramy w małej tabeli, średni pooling, mnóstwo etykiet. Trening: 25% fragmentów przyciętych do 20-80 znaków, próbkowanie języków `n^0.3`, label smoothing 0,1. Ograniczenia z karty: bliskie języki (hr 0,62, bs 0,65, ms 0,77, id 0,81, nb 0,81), brak klasy „no language” i mylenie legacy fontów. Wagi Apache-2.0, dane zawierają tekst CC BY-NC.

### 2.4 Dihya-5M

Jedyne zadanie, gdzie mały model jest porównany z GlotLID na identycznym splicie i wygrywa o dziesiątki punktów - ale to 7 klas jednej rodziny, z 77 tys. zdań i treningiem z LDAM, Group-DRO i SupCon. Nie przenosi się wprost na 100 języków; przenosi się metoda (kalibracja konforemna, attentive pooling, cosine classifier) i wniosek, że 5M parametrów może rozdzielać języki o wspólnym słownictwie.

### 2.5 Tongue

2 MB int8, 84 języki, 31 skryptów. Karta podaje dokładne metryki na FLORES-200 (2/3/5 słów), zbiorze lingua i eld, ale **nie podaje liczby parametrów** - dla 2 MB int8 rząd wielkości to ~1M wag, ale tego nie twierdzę jako faktu. Licencja source-available, więc nie jest to model do skopiowania; jest to dowód sufitu rozmiaru dla krótkich tekstów.

### 2.6 Polyglot Tagger

`xlm-roberta-base` dostrojony do BIO-tagowania 100 języków; eval F1 0,9575 przy acc 0,9917 na własnym podziale. Minimum 4 tokeny, brak reprezentacji dla romanizacji. To model 0,3B - w tym raporcie służy jako kontekst dla token-level, nie jako dowód dla małych modeli. Karta `multilabel-language-identification` również wskazuje `xlm-roberta-base`; nie weryfikowałem jej liczb.

## 3. Co przenieść do nas: ranking

Kolejność: dowód × koszt × ryzyko. Nasz budżet: 8 MB, numpy, 100 etykiet, mean pooling, haszowane n-gramy znakowe 1-5 + słowa.

**1. Krótkie fragmenty w treningu (truncation augmentation).**
- Dowód: MillID 25% fragmentów 20-80 znaków i osobny pomiar krótkich (top-1 0,9333 vs 0,9833 dla akapitów); GlotLID v4 losowe fragmenty 5-40 znaków; LiteLID izolowane słowa +0,14 pp na 6-10 znakach. Nasz model ma 93,30% na ≤20 znakach - słabość potwierdzoną w kontekście.
- Zmiana: z p=0,15-0,25 przycinać przykład do losowego fragmentu 5-40 znaków (albo pozostawić oryginał obok przyciętego).
- Oczekiwany efekt [spekulacja]: +1-3 pp na ≤20 znakach; 0 na pełnych zdaniach.
- Koszt: niski - loader, jeden trening.
- Ryzyko: zapomnienie długich zdań przy zbyt dużej frakcji; gorsza kalibracja.
- Kryterium porażki: <+0,5 pp na ≤20 znakach albo >0,2 pp spadku na >100 znakach, przy 2 seedach.

**2. Jawna klasa `zxx`/`und` zamiast samego progu.**
- Dowód: Olaverse `zxx_Zxxx` F1 0,961; GlotLID ma serie `zxx`/`und`; OpenLID-v3 dodał `zxx_Zxxx`; MillID nie ma i wprost raportuje mylenie legacy fontów. Nasz acceptance policy to tylko próg + margines.
- Zmiana: dodać etykietę i próbki: URL-e, kod, liczby, losowe znaki, uszkodzone kodowanie, tekst w językach spoza setki.
- Oczekiwany efekt [spekulacja]: mniej fałszywych etykiet na śmieciach przy tej samej precyzji na zdaniach.
- Koszt: średni - nowa etykieta zmienia głowicę i acceptance policy.
- Ryzyko: klasa `zxx` przechwyci krótkie teksty niskoresursowe.
- Kryterium porażki: spadek recall o >1 pp na dowolnym języku bez wzrostu precyzji na zbiorze śmieci.

**3. Prior / logit adjustment per język (odpowiednik „traffic”).**
- Dowód: Olaverse stosuje `0,2 * log_prior_ratio` i deklaruje +2,2 pp web-weighted oraz +6,6 pp na 1-5 słów. Dowód jest słaby: metryka „web-weighted” waży ten sam test częstością języka, więc model z priorem jest faworyzowany. Nasze `en`/`es` cierpią właśnie na zaniżoną pewność (pamięć projektu: en pokrycie 49,4% przy raw 84,3%).
- Zmiana: post-hoc offset per etykieta, estymowany na held-out, z shrinkage; najpierw tylko dla `en`.
- Oczekiwany efekt [spekulacja]: +5-10 pp pokrycia `en` przy tej samej precyzji.
- Koszt: niski (bez retreningu).
- Ryzyko: overfit do FLORES; pogorszenie niskoresursowych.
- Kryterium porażki: brak poprawy pokrycia na niezależnym zbiorze (CommonLID) albo >1 pp spadku precyzji na innym języku.

**4. Embedding skryptu i „byte-in-character” w tej samej tabeli (jak MillID).**
- Dowód: MillID ma to przy 2,9M parametrów i 4096 kubełkach; CommonLingua używa bajtów. Ale **żadna z tych kart nie ma ablacji** skryptu ani byte-in-character - wiadomo tylko, że model działa.
- Zmiana: dołożyć kilka cech (skrypt znaku, pozycja bajtu) do sumy embeddingów.
- Oczekiwany efekt [spekulacja]: 0 do +1 pp; największy sens dla pism wielobajtowych i mixed-script.
- Koszt: średni (zmiana ekstrakcji cech w inference i treningu).
- Ryzyko: rozmycie średniej przez dodatkowe cechy; trzeba retrenować i przeliczyć acceptance.
- Kryterium porażki: <0,2 pp na FLORES i ≤20 znakach.

**5. Attentive pooling zamiast mean.**
- Dowód: Dihya używa attentive poolingu; SBERT pokazuje, że mean jest mocny; dla LID nie ma opublikowanej ablacji poolingu (to luka z raportu 03).
- Zmiana: mała warstwa scoringu pozycji.
- Oczekiwany efekt [spekulacja]: nieznany, 0 do +0,5 pp.
- Koszt: niski w PyTorch, średni w numpy (nowa operacja w forward/backward).
- Ryzyko: overfit; wolniejsza inferencja.
- Kryterium porażki: <0,1 pp przy 2 seedach.

**Czego nie robić na podstawie tych dowodów:** splotowego stemu i attention jako rdzenia (koszt: cała zmiana architektury i inferencji numpy; CommonLingua przy 2,35M ma 44 teksty/s na CPU, a jej oficjalny macro F1 0,5726 jest poniżej GlotLID); byte-level zamiast n-gramów znakowych (nasze n-gramy już operują na znakach UTF-8; byte-level nie jest źródłem przewagi CommonLingua, bo ta przewaga nie istnieje w harnessie); rozszerzania do 608 języków (poza zakresem).

**Najmniejsza zmiana do przetestowania najpierw:** truncation augmentation. To jeden parametr w loaderze, zero zmian w architekturze i inferencji, a ma trzy niezależne źródła inspiracji (MillID, GlotLID v4, LiteLID) i bezpośrednio adresuje naszą zmierzoną słabość na ≤20 znakach.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (macro F1 CommonLingua).** Karta: 0,7879. Oficjalny harness `commonlid-results`: 0,5726. Papier dla GlotLID: 60,4, harness: 0,6037 - papier i harness się zgadzają, karta nie. Karta użyła GlotLID v3 (nie v4), własnego „equivalence-class collapsing” i prawdopodobnie innego podziału. Nie porównuję tych liczb.
- **SPRZECZNOŚĆ (rozmiar CommonLID).** Karta: 376k akapitów, „200+ languages”. Papier i harness: 373 230 linii, 109 odmian (78 klas ≥100 linii). Metadata HF potwierdzają 109 języków.
- **SPRZECZNOŚĆ (licencja CommonLID).** Papier mówi „open, permissive license”; metadata HF: `license: other`, `license_name: common-crawl-tou`, dostęp gated. Przed użyciem trzeba przeczytać warunki.
- **SPRZECZNOŚĆ (parametry CommonLingua).** Karta 2,35M, blog „2-million”, tabela „2M”. To zaokrąglenia, ale która liczba jest prawdziwa - nie wiem.
- **SPRZECZNOŚĆ (Olaverse 0,954 vs 0,960).** lid-lite 0,954 web-weighted, lid-neural 0,960. Benchmarki pokazują tylko 0,858/0,672 dla lite i nie powtarzają 0,954. Różne metryki, ten sam język opisu.
- **LUKA (priors).** Nie znalazłem źródła częstości w `priors.json`; „share of web text” nie jest zdefiniowany. Bez tego nie można uznać traffic accuracy za niezależny dowód.
- **LUKA (ablacje).** Brak ablacji conv vs attention dla CommonLingua, skryptu/byte-in-character dla MillID, poolingu dla Dihya i Tongue. Wszystkie te elementy są opisywane, ale nie zmierzone osobno.
- **LUKA (351 vs 334).** Dataset CommonLingua-Train ma 351 wartości kolumny `lang`, a model 334 etykiety. Nie wiem, co jest mapowane, a co odrzucone.
- **LUKA (oceny niezależne).** CommonLingua, Olaverse, MillID, Dihya i Tongue są kartami modeli (MillID i Dihya mają jawne raporty per język, ale nie są recenzowane). Tylko CommonLID jest niezależnym benchmarkiem; jedyny niezależny wynik CommonLingua, jaki znalazłem, to harness.

## 5. Źródła

1. PleIAs. *CommonLingua* (model card). 2026. https://huggingface.co/PleIAs/CommonLingua
2. PleIAs. *CommonLingua* (blog). 2026-04-28. https://pleias.ai/blog/blogcommonlingua
3. PleIAs. *CommonLingua-Train* (dataset card). 2026. https://huggingface.co/datasets/PleIAs/CommonLingua-Train
4. Ortiz Suarez, P., Burchell, L., Arnett, C. i in. *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data*. arXiv 2601.18026v2, 2026. https://arxiv.org/abs/2601.18026
5. Common Crawl Foundation. *commonlid-eval* (kod i README). 2026. https://github.com/commoncrawl/commonlid-eval
6. Common Crawl Foundation. *commonlid-results* (summary.json dla `commonlid/commonlingua` i `commonlid/GlotLID`). 2026. https://huggingface.co/datasets/commoncrawl/commonlid-results
7. Common Crawl Foundation. *CommonLID* (metadata datasetu). 2026. https://huggingface.co/datasets/commoncrawl/CommonLID
8. Olaverse. *lid-lite-608* (model card). 2026. https://huggingface.co/olaverse/lid-lite-608
9. Olaverse. *lid-neural-608* (model card). 2026. https://huggingface.co/olaverse/lid-neural-608
10. Olaverse. *Benchmarks*. 2026. https://olaverse-labs.github.io/olaverse/benchmarks
11. Olaverse. *Language identification* (docs API). 2026. https://docs.olaverselab.com/api/language-id
12. Baobab Tech. *MillID tiny v1.5* (model card). 2026. https://huggingface.co/baobabtech/millid-tiny-v1.5
13. AƔBALU. *Dihya-5M* (model card). 2026. https://huggingface.co/agbalu/Dihya-5M
14. Desert Ant Labs. *Tongue* (model card). 2026. https://huggingface.co/desert-ant-labs/tongue
15. Polyglot Tagger. *language-identification* (model card). 2026. https://huggingface.co/polyglot-tagger/language-identification
16. Polyglot Tagger. *multilabel-language-identification* (model card). 2026. https://huggingface.co/polyglot-tagger/multilabel-language-identification
17. cis-lmu. *GlotLID* (model card). 2026. https://huggingface.co/cis-lmu/glotlid
18. Facebook Research. *fastText: Language identification*. https://fasttext.cc/docs/en/language-identification.html
