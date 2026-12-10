# W3-4: Matryca wykonalności zewnętrznych benchmarków LID

Sprawdziłem karty danych na Hugging Face, README repozytoriów, warunki licencji i opisy w paperach. Pokrycie liczę na naszych 100 kodach z `data/languages.json`: język uznaję za pokryty, gdy zbiór ma jego kod ISO 639-3 albo udokumentowany wariant makrojęzyka (ar → `arb`/`arz`/`arq`, fa → `pes`, ku → `kmr`/`ckb`, ms → `zsm`, sw → `swh`, zh → `cmn`, ne → `npi`, nb → `nob`/`nor`, tl → `fil`, he → `heb`). To założenie, nie oficjalna polityka projektu. Nie uruchamiałem modelu na tych zbiorach — to analiza wykonalności, nie pomiar.

## 1) Matryca

| Zbiór | Licencja i warunki | Rozmiar i format | Wspólne języki (z 100) | Metryki | Werdykt |
|---|---|---|---|---|---|
| **CommonLID** | Common Crawl Terms of Use; HF `commoncrawl/CommonLID`, gated (auto). Karta wprost: evaluation only, nie trenować, nie re-hostować tam, gdzie web crawler to złapie | 373 230 ręcznie anotowanych linii web (HF: „350 000+”), 109 odmian, 78 z ≥100 liniami, śr. 215,5 znaku; JSONL per język (strona projektu mówi CSV) | **56/100** (44 braki; m.in. be, da, hu, nb, ro, sv, sk, sq) | macro-F1 (wszystkie języki i „covered”); liczby publikowane dla 8 systemów | **MUST.** Jedyny szeroki, ręcznie anotowany web. Decyzja: czy model nadaje się do filtracji crawlów i kalibracji progów. Koszt: jeden przebieg 373 tys. linii; ryzyko: gated, szum webu |
| **DIVERS-Bench / SMOL** | SMOL: CC BY 4.0 (`google/smol`). Repo DIVERS-Bench bez licencji; paper CC BY 4.0 | SMOL w DIVERS: 111 języków / 49 tys. linii; cały SMOL na HF: 847 813 wierszy, 239 tagów językowych. Zdania równoległe, wiele domen | **≤48/100** (górna granica z pełnej listy HF; DIVERS używa podzbioru) | macro-F1 per zbiór | **HIGH.** Najlepszy szeroki „domain shift” poza webem. Decyzja: odporność na domenę. Koszt: trzeba samemu złożyć harness; ryzyko: wersja SMOL (111 vs 115 vs 221) |
| **DIVERS-Bench / TweetLID** | Warunki oryginału: „research purposes”; repo DIVERS bez licencji | 6 języków (es, pt, ca, gl, eu, en) + 4 klasy niejęzykowe; 14 992 train / 19 993 test tweetów; DIVERS raportuje 8 etykiet / 17 tys. | **6/100** | accuracy / macro-F1; w DIVERS — F1 per model | **MID.** Tylko półwysep Iberyjski + angielski, ale dobry stress na skróty i emotikony. Decyzja: czy warto, jeśli produkt nie widzi tweetów |
| **DIVERS-CS** | Każdy podzbiór ma licencję źródła (od CC BY-SA do „research only”); scalony pakiet bez zadeklarowanej licencji | 10 par językowych z Tabeli 3; suma własna: 84 196 train / 22 514 test. Etykieta: para języków na zdanie | **11/100** (en, de, hi, zh, ta, ml, ar, eu, es, id, tr) | Full Match / Partial Match (top-2) | **WAIT.** Najlepszy test code-switchingu, ale nie znalazłem wydanych danych (repo ma tylko README). Decyzja: dopiero gdy code-switching będzie celem |
| **SLIDE** | HF `ltg/slide`: MIT; GitHub `ltgoslo/slide`: Apache-2.0 (sprzeczność) | HF: 307 185 wierszy (trening srebrny + eval); ręcznie anotowane splity wg paperu: 61 406 / 6 433 / 6 950. JSONL, etykieta wieloetykietowa | **3/100** (da, nb, sv; nn nie mamy) | exact-match, loose accuracy, F1 per język | **HIGH tylko dla Skandynawii.** Najlepszy test par kuzynów da/nb/sv i wieloetykietowości. Decyzja: które pary akceptujemy jako mylące. Koszt: mały; ryzyko: sprzeczna licencja |
| **CHALIS** | CC BY-NC 4.0 (`michal-tichy/CHALIS`). Non-commercial | 12,1 MB JSON; 8 zarejestrowanych sekcji = suma własna 23 894 teksty (single 2 894; cyrillic-to-english 6 000; cyrillic-to-czech 1 500; arabic 1 500; diacritics 4 500; homoglyphs 4 500; antspeak 1 500; leetspeak 1 500) + joint bez jednej etykiety | **12/100** (w tym pary cs/sk, es/ca, pt/gl, da/nb + ru, kk, vi) | F1 na single, rozkład predykcji na joint, F1 per sekcja szumu | **HIGH jako diagnostyka.** Celuje dokładnie w pary kuzynów i szum ortograficzny. Decyzja: gdzie model myli sąsiadów. Ryzyko: NC i małe sekcje |
| **Bhasha-Abhijnaanam** (native + romanized) | CC0 1.0 dla pakowania; karta zastrzega, że teksty źródłowe (FLORES-200, Dakshina) mają własne warunki | 22 języki indic: suma własna z tabeli karty 78 422 zdań native i 51 311 romanized. Pola: `native sentence`, `romanized sentence`, `language`, `script` | **14/100** (as, bn, gu, hi, kn, ml, mr, ne, or, pa, sd, ta, te, ur) | accuracy / macro-F1 osobno native i romanized | **HIGH dla Indii i romanizacji.** To jedyny duży, otwarty test pisma łacińskiego dla hindi, bengalskiego itd. Decyzja: czy romanizacja jest w zakresie produktu |
| **MASSIVE** | CC BY 4.0 (`AmazonScience/massive`) | 1.1: 52 locale = 51 unikalnych języków × 19 521 wypowiedzi = 1 015 092 (arytmetyka własna). TSV/JSON per język, krótkie wypowiedzi asystenta | **51/100** | accuracy / macro-F1 na poziomie wypowiedzi | **HIGH dla krótkich tekstów.** Najbliżej realnej wiadomości użytkownika. Decyzja: jakość dla krótkich wejść. Ryzyko: locale ≠ język wypowiedzi, domena asystenta, brak standardowego leaderboardu LID |
| **WiLI-2018** | ODbL 1.0 (Zenodo 841984) | 235 języków × 1000 akapitów = 235 000; zip 62,4 MB, po rozpakowaniu ok. 135 MB; 175 000 train / 60 000 test (arytmetyka); `labels.csv` z ISO 639-3 | **100/100** | accuracy / macro-F1 (235 klas) | **HIGH jako sanity, LOW jako headline.** Jedyne pełne pokrycie naszej setki, ale Wikipedia + ryzyko kontaminacji. Decyzja: które języki w ogóle działają. ODbL: redystrybucja bazy wymaga ODbL |
| **UDHR-LID** | CC0 1.0 (`cis-lmu/udhr-lid`) | 29 211 wierszy CSV (7,4 MB); kolumny `id, sentence, iso639-3, iso15924, language`; 452 wpisy językowe / ok. 441 unikalnych | **90/100**; brak m.in. as, az, et, lv, ps, sd, sq | macro-F1; GlotLID opublikował 0,882 | **MID–HIGH.** Szerokie pokrycie skryptów i języków, ale tekst prawny i wysokie ryzyko kontaminacji (UDHR bywa w treningu). Decyzja: pokrycie egzotycznych skryptów, nie jakość produktu |
| **LinCE** (LID) | Brak zadeklarowanej licencji na HF; dane z 11 korpusów, w tym tweetów, więc obowiązują warunki źródeł | `lid_spaeng` 21 030 / 3 332 / 8 289; `lid_hineng` 4 823 / 744 / 1 854; `lid_msaea` 8 464 / 1 116 / 1 663; `lid_nepeng` 8 451 / 1 332 / 3 228; suma 64 326 wierszy | **5/100** (en, es, hi, ne, ar) | token-level accuracy / F1 (etykiety `lang1`, `lang2`, `other`) | **LOW, chyba że code-switching wejdzie do celu.** Koszt: mały; ryzyko: licencja niejasna, etykiety tokenowe nie porównują się z naszą zdaniową pewnością |
| **GLUECoS** (LID) | Kod: MIT. Dane LID: FIRE 2013 LID i EMNLP 2014 LID — własne warunki źródeł | en-es: 14 413 zdań (10 259 / 1 140 / 3 014); en-hi: 3 537 zdań (2 631 / 500 / 406); token-level | **3/100** (en, es, hi) | token-level accuracy / F1 | **LOW.** Przydatne tylko do diagnozy mieszanych zdań. Decyzja: czy model ma kiedykolwiek zwracać wiele języków |
| **cs-lid-eval** (2026, „inne nowsze”) | HF `cis-lmu/cs-lid-eval`: licencja „other”, **gated**; każdy podzbiór zachowuje licencję źródła | Kolekcja korpusów code-switchingu w jednym schemacie: zdanie + `token_langs` (ISO 639-3 + ISO 15924), m.in. LinCE, CodeMixBench, ILP4LID, MixLID | Pary: hin-eng, npi-eng, spa-eng, arb-arz, fry-nld i inne | (1) detekcja CS, (2) zbiór języków zdania, (3) word-level LID | **WAIT.** Rozwiązuje problem wielu licencji przez gate, ale to nadal tylko code-switching. Decyzja: używać zamiast osobnych LinCE/GLUECoS, gdy CS będzie celem |

Jak czytać kolumnę „wspólne”: 100 oznacza, że każdy z naszych kodów ma odpowiednik w kodach zbioru; to nie znaczy, że zbiór ma 100 klas. Przy zbiorach szerszych od naszego (WiLI 235, UDHR 441, CommonLID 109) trzeba zdecydować, co model ma zrobić z językami spoza naszej setki: odrzucić jako `und`, policzyć tylko na przecięciu („covered subset”) czy oceniać open-set.

**Koszt.** Wszystkie zbiory to wyłącznie inference na CPU i przygotowanie etykiet — żaden nie wymaga GPU ani treningu. Wolumeny: MASSIVE ~1 mln krótkich wypowiedzi, CommonLID 373 tys. linii, WiLI 235 tys. akapitów (ok. 135 MB tekstu), reszta od kilku do ~130 tys. linii. Realny koszt to mapping etykiet (ISO 639-3 + skrypt) i analiza błędów, nie compute.

**Porównywalność z publikowanymi liczbami.** Mają ją: CommonLID (macro-F1), DIVERS-Bench (SMOL, TweetLID, DIVERS-CS), SLIDE (exact/loose), CHALIS (F1 per sekcja), Bhasha-Abhijnaanam, UDHR-LID (GlotLID) oraz LinCE/GLUECoS (token F1). MASSIVE nie ma standardowego leaderboardu LID. WiLI ma liczby w wielu pracach, ale bez oficjalnego leaderboardu — porównywać można tylko przy tej samej 235-klasowej konfiguracji.

## 2) Wnioski i rekomendowana kolejność

**Co naprawdę wynika z matrycy:**

1. **Nie ma jednego benchmarku, który zastąpi resztę.** Najbliżej całości są WiLI (100/100) i UDHR (90/100), ale oba są tekstem długim, formalnym i podatnym na kontaminację. Najbardziej realny jest CommonLID (web), ale pokrywa 56 języków. Dopiero zestaw: CommonLID + MASSIVE + WiLI/UDHR daje obraz „web, krótkie, szerokie”.
2. **Krótkie wejścia są słabo reprezentowane.** CommonLID ma średnio 215,5 znaku, WiLI i UDHR to akapity. MASSIVE (51/100) jest jedynym dużym, legalnym zbiorem krótkich wypowiedzi w naszym zakresie. Bez niego każde twierdzenie o „krótkich wiadomościach” opiera się na prefiksach FLORES, a to inny rozkład.
3. **Code-switching to osobny produkt, nie metryka.** LinCE, GLUECoS, DIVERS-CS i cs-lid-eval mierzą tokeny lub zbiory języków, a nasz model jest single-label. Full Match będzie bliski zeru z definicji. Warto je odpalić tylko po decyzji, że model ma zwracać wiele etykiet.
4. **Licencje różnicują zbiory bardziej niż rozmiar.** CC0 (UDHR, Bhasha), CC BY 4.0 (SMOL, MASSIVE) i Common Crawl ToU są bezpieczne do ewaluacji. CHALIS jest NC, LinCE/GLUECoS/DIVERS-CS mają warunki źródeł, a SLIDE ma sprzeczne deklaracje (MIT vs Apache-2.0). To wpływa na to, które wyniki można publikować, a które trzymać wewnętrznie.
5. **Harness już istnieje.** `commoncrawl/commonlid-eval` (Apache-2.0) ma wspólny schemat `(index, text, language_iso639_3)` i loadery do CommonLID, UDHR, SMOL i sekcji CHALIS. Nie obejmuje WiLI, MASSIVE, SLIDE, DIVERS, LinCE ani GLUECoS, ale dla nich wystarczą cienkie loadery do tego samego schematu.

**Rekomendowana kolejność (od najwyższej wartości do najniższej):**

1. **CommonLID** — jedyny szeroki, ręcznie anotowany web. Decyzja: „czy model nadaje się do filtracji prawdziwego webu i kalibracji progu abstencji”. Zawsze raportować macro-F1 na wszystkich liniach i na przecięciu 56 języków, plus podział na długość. To najlepszy zbiór do oceny kalibracji; progi stroić na innym zbiorze, bo CommonLID jest evaluation-only.
2. **MASSIVE** (i równolegle SMOL z DIVERS-Bench) — krótkie wypowiedzi i różnorodne domeny. Decyzja: „czy jakość dla ≤20 znaków wystarcza produktowi”. MASSIVE ma 51 języków, a SMOL pokrywa głównie inne, niżej zasobowe języki, więc razem dają szerszy obraz.
3. **WiLI-2018** — pełne 100/100, tani test „czy któryś język w ogóle nie działa”. Decyzja: lista języków do naprawy, nie ranking modelu. Wynik traktować jako regresję wewnętrzną; ODbL (obowiązki przy redystrybucji) i pochodzenie z Wikipedii (ryzyko kontaminacji) sprawiają, że to nie jest niezależny dowód.
4. **UDHR-LID** — 90/100 z ISO 15924, czyli szybka kontrola skryptów (tibetański, amharski, syngaleski itd.). Decyzja: czy problem to język, czy pismo. Kontaminację raportować jawnie.
5. **CHALIS + SLIDE** — diagnostyka par kuzynów i szumu. Decyzja: „które pary uznajemy za akceptowalnie mylące” (cs/sk, es/ca, pt/gl, da/nb; dla SLIDE da/nb/sv). CHALIS daje też twarde przypadki transliteracji, których nie da się naprawić samym progiem.
6. **Bhasha-Abhijnaanam** — jeśli romanizowane wejścia są w zakresie. Decyzja: „czy model ma rozpoznawać hindi/bengalski zapisane łacinką”. To inna decyzja produktowa niż reszta, bo prawdopodobnie wymaga osobnego treningu lub augmentacji.
7. **DIVERS-Bench SMOL/TweetLID** jako stress domenowy po ustaleniu powyższych; TweetLID tylko jako test szumu.
8. **LinCE / GLUECoS / DIVERS-CS / cs-lid-eval** dopiero po decyzji o multi-label. Do tego czasu to koszt bez decyzji.

**Czego nie używać jako headline:** WiLI i UDHR bez adnotacji o kontaminacji; MASSIVE jako „SOTA LID” (to nie benchmark LID); DIVERS-CS, dopóki nie potwierdzimy, że dane są publiczne.

## 3) Luki („do potwierdzenia”)

- **DIVERS-CS:** repo `McGill-NLP/DIVERS-Bench` ma tylko README; nie znalazłem wydania danych na HF. Czy DIVERS-CS jest w ogóle publicznie dostępny i na jakiej licencji?
- **LinCE:** HF nie deklaruje licencji. Dane pochodzą z 11 korpusów (w tym tweetów) i obowiązują warunki każdego źródła. Czy wolno je redystrybuować i używać komercyjnie?
- **GLUECoS:** MIT dotyczy kodu. FIRE 2013 LID i EMNLP 2014 LID mają własne warunki; dokładne etykiety tokenów w scalonych danych (poza `en`/`hi`/`es`/`other`) trzeba sprawdzić w plikach.
- **TweetLID:** „research purposes” w oryginale. Nie potwierdziłem, czy użycie komercyjne jest dozwolone.
- **SLIDE:** HF `ltg/slide` = MIT, GitHub `ltgoslo/slide` = Apache-2.0. Która deklaracja jest wiążąca dla danych, a która dla kodu?
- **Bhasha-Abhijnaanam:** CC0 dotyczy „manually collected data” i pakowania; FLORES-200 (CC BY-SA 4.0) i Dakshina mają własne warunki. Czy nasza ewaluacja może używać całego zbioru?
- **SMOL:** karta mówi 221 języków, metadane HF 239 kodów, DIVERS używa 111 (a paper mówi 115). Którą wersję i które konfiguracje (`smolsent` vs `smoldoc`) oceniamy?
- **MASSIVE:** karta opisuje 51 języków, tabela w wersji 1.1 ma 52 locale. Czy wersja ma znaczenie dla wyników? Etykieta locale nie znaczy, że cała wypowiedź jest w tym języku (nazwy własne, anglicyzmy).
- **UDHR-LID:** metadane mają duplikaty i kody podejrzane o literówki (452 wpisy, ok. 441 unikalnych; np. `orh`, `wu`). Mapowanie kodów trzeba oczyścić i sprawdzić ręcznie przed ewaluacją.
- **WiLI-2018:** 235 etykiet, ale tylko 231 unikalnych kodów ISO 639-3; trzy etykiety nie mają kodu (`be-tarask`, `roa-tara`, `zh-yue`). Czy je wykluczamy, czy mapujemy ręcznie?
- **CommonLID:** gated (auto); schemat pól JSONL i dokładny podział na splity trzeba potwierdzić po uzyskaniu dostępu. Różnica „350 tys.+” (HF) vs 373 230 (blog) wynika prawdopodobnie z wersji.
- **cs-lid-eval:** gated, licencja „other”, podzbiory mają różne warunki. Czy mamy dostęp do wszystkich par, których potrzebujemy?
- **CHALIS:** CC BY-NC 4.0. Czy użycie w komercyjnym produkcie ograniczamy do wewnętrznej diagnostyki? To pytanie prawne, nie techniczne.
- **Nasze mapowanie makrojęzyków** (ar → arb/arz, zh → cmn, ms → zsm itd.) to założenie przyjęte na potrzeby tej matrycy. Warto je zatwierdzić raz i zapisać w repo, bo od niego zależą wszystkie liczby „wspólne”.

## 4) Źródła

1. CommonLID: https://huggingface.co/datasets/commoncrawl/CommonLID
2. CommonLID, strona projektu: https://commonlid.org
3. CommonLID, paper: https://arxiv.org/abs/2601.18026
4. CommonLID, blog Common Crawl: https://commoncrawl.org/blog/commonlid-re-evaluating-state-of-the-art-language-identification-performance-on-web-data
5. commonlid-eval (harness, Apache-2.0): https://github.com/commoncrawl/commonlid-eval
6. DIVERS-Bench, repo: https://github.com/McGill-NLP/DIVERS-Bench
7. DIVERS-Bench, paper: https://arxiv.org/abs/2509.17768
8. SMOL: https://huggingface.co/datasets/google/smol
9. SLIDE: https://huggingface.co/datasets/ltg/slide
10. SLIDE, repo: https://github.com/ltgoslo/slide
11. SLIDE, paper: https://arxiv.org/abs/2502.06692
12. SLIDE, ACL Anthology: https://aclanthology.org/2025.resourceful-1.33/
13. CHALIS: https://huggingface.co/datasets/michal-tichy/CHALIS
14. CHALIS, paper (WaC-13): https://aclanthology.org/2026.wac-1.1/
15. CHALIS, arXiv: https://arxiv.org/abs/2606.06088
16. Bhasha-Abhijnaanam: https://huggingface.co/datasets/ai4bharat/Bhasha-Abhijnaanam
17. Bhasha-Abhijnaanam, paper: https://arxiv.org/abs/2305.15814
18. MASSIVE: https://huggingface.co/datasets/AmazonScience/massive
19. MASSIVE, paper: https://aclanthology.org/2023.acl-long.235/
20. WiLI-2018, Zenodo (ODbL): https://zenodo.org/records/841984
21. WiLI-2018, paper: https://arxiv.org/abs/1801.07779
22. UDHR-LID: https://huggingface.co/datasets/cis-lmu/udhr-lid
23. LinCE: https://huggingface.co/datasets/lince-benchmark/lince
24. LinCE, paper: https://aclanthology.org/2020.lrec-1.223
25. GLUECoS, repo: https://github.com/microsoft/GLUECoS
26. GLUECoS, paper: https://aclanthology.org/2020.acl-main.329
27. GLUECoS, arXiv (tabele rozmiarów): https://arxiv.org/abs/2004.12376
28. cs-lid-eval: https://huggingface.co/datasets/cis-lmu/cs-lid-eval
