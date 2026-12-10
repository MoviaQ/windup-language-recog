# W2-1: Dokładny protokół augmentacji długości dla krótkich tekstów LID

Data: 2026-12-09. Zakres: co dokładnie robiono w opublikowanych protokołach treningu LID z krótkimi tekstami, jakie były zakresy długości, czy cięcie respektowało granice słów, jaka część oryginałów zostawała, jak wyglądała normalizacja i izolowane słowa, oraz jak to oddziałuje z kalibracją i długimi tekstami.

Oznaczenia: **[Zm]** = liczba zmierzona w źródle, **[Dek]** = deklaracja autorów bez opublikowanych liczb, **[Ob]** = obliczenie własne z podanych parametrów, **[Spek]** = hipoteza, nie pomiar.

## 1. Wnioski

1. **Jeden produkcyjny protokół jest w pełni udokumentowany: GlotLID v4.** „Each line is cut to a random span of 5 to 40 characters with probability 0.15 and normalized (lowercased, without punctuation and digits) with probability 0.15” [S1]. To 15% linii na epokę, losowo na nowo w każdej epoce, z zachowaniem etykiety [S3].
2. **Cięcie jest losowym fragmentem, nie prefiksem ani sufiksem.** Domyślnie w jednostkach znakowych, z opcją słowną `-cropUnit word`; granica słowa nie jest udokumentowana [S1, S4].
3. **LiteLID dokłada izolowane słowa do wszystkich zdań, nie zastępuje ich.** Do 1 mln słów na etykietę, tokenizacja po spacjach, słowa występujące ponad 1000 razy odrzucane z 50% szansą [S6]. Efekt: +0,14 pp F1 na odcinkach 6–10 znaków, bez wpływu na dłuższe [S6, Zm].
4. **U nas izolowane słowa dały największy zmierzony efekt na krótkim tekście.** 14,3 mln wierszy słownych (min. 3 znaki, udział 1,0) podniosło trafność ≤20 znaków o **+2,28 pp** (p = 3e-206) względem identycznej kontroli, bez zmiany powyżej 100 znaków (−0,01 pp, p = 0,69) [S26, Zm].
5. **Protokół prefiksowy istnieje i jest starszy.** Duvenhage i in. (2017) brali 15/30/50/100/200 znaków od początku zdania plus znaki do końca słowa; na 15 znakach uzyskali 95,2% (31% redukcji błędu) [S14, Zm]. Nie znalazłem żadnego bezpośredniego porównania prefiks vs losowy fragment vs sufiks.
6. **Wszystkie działające przepisy zostawiają większość oryginałów.** GlotLID tnie 15% linii, LiteLID zostawia wszystkie zdania, a model trenowany tylko na słowach (LiteLID-v1) był gorszy od mieszanki zdań i słów (v2) [S1, S6].
7. **Syntetyczne krótkie dane w domenie działają lepiej niż sama większa ich liczba.** Dla zapytań: 50% danych syntetycznych dało 94,89 na QID-21 i 96,12 na KB-21, wobec 89,77/94,29 bez nich; dodatkowe dane out-of-domain prawie nic nie zmieniły (90,89/94,52) [S15, Zm].
8. **Normalizacja jako augmentacja nie ma opublikowanej ablacji.** GlotLID v4 to jedyny opisany przypadek (p = 0,15) [S1]. Bliskie dowody: usunięcie interpunkcji podniosło trafność o 0,42 pp w jednym eksperymencie [S18, Zm], a normalizacja regex w SLIDE dała ~0 [S17, Zm].
9. **Wyników negatywnych jest więcej niż pozytywnych.** Wzbogacenie trigramami, szumny zebrany tekst, zamiana nazw własnych, tłumaczone snippety i dokładanie tekstu dla języków już obecnych w korpusie nie pomogły [S6, S18, S17, S16, S11].
10. **Długość nadal dominuje nad wszystkim, co testowano.** Vatanen i in.: 62,8% średnio na najkrótszych próbkach (5/7/9 znaków) vs 77,8% na wszystkich długościach 5–21 [S12, Zm]; u nas ≤20 znaków 93,30% vs pełne zdania 99,34% [S26, Zm]; benchmark webowy CommonLID w ogóle wycina linie poniżej 10 znaków [S24].

## 2. Szczegóły

### 2.1 GlotLID v4 i fastText-turbo: losowy span + normalizacja

Model v4: 2060 etykiet, dim 96, 2 mln kubełków, n-gramy znakowe 2–5, `wordNgrams 1`, 2 epoki, lr 0,8, `minCount 20000`, korpus podpróbkowany z p^0,3 [S1]. Dokładny protokół krótkich tekstów:

- **Cięcie:** losowy span 5–40 znaków, p = 0,15 na linię [S1].
- **Normalizacja:** lowercase, usunięcie interpunkcji i cyfr, p = 0,15 na linię [S1].
- **Semantyka flag** w fastText-turbo: `-cropProb P -cropMin A -cropMax B -cropUnit char|word` („with probability P, train on a random span of A to B characters or words of the line”) oraz `-normProb P` („train on the line lowercased and without punctuation and digits, like the CommonLID input cleaner”) [S4].
- **Powtórzenia:** „Both are drawn again for each line in each epoch, and the label is kept. They are not saved in the model… With both at 0, training is byte-identical to fastText” [S3].

Czego dokumentacja **nie** mówi: czy cięcie char respektuje granice słów; co dzieje się z linią krótszą niż 40 znaków; czy normalizacja jest stosowana przed czy po cięciu; jaka jest dokładna definicja „punctuation and digits” (Unicode? ASCII?). Tego nie da się rozstrzygnąć ze źródeł.

Z podanych prawdopodobieństw wynika [Ob]: przy niezależnych losowaniach na epokę 72,25% linii pozostaje niezmienione (0,85·0,85), 12,75% jest tylko cięte, 12,75% tylko normalizowane, a 2,25% podlega obu operacjom. Przy dwóch epokach co najmniej raz cięta jest około 27,75% linii (1 − 0,85²). To arytmetyka, nie pomiar.

Autorzy deklarują, że v4 jest „markedly better on short text and calibrated” [S1, Dek]. **Nie ma opublikowanych wyników w przedziałach długości ani ECE**; `languages-v4.md` podaje tylko F1/precision/recall/FPR per etykieta na held-out z tego samego korpusu [S1]. Nie wiadomo więc, ile z tego zysku pochodzi z cięcia, ile z normalizacji, a ile z innych zmian v4 (czyszczenie etykiet, scalenia, nowe dane).

### 2.2 LiteLID (wewnątrz arXiv 2609.05099): izolowane słowa

LiteLID to 125 etykiet łacińskich, GlotLID-C jako korpus, fastText: lr 0,8, 1 epoka, dim 256, 2 mln kubełków, n-gramy 2–5 [S6, Appendix D]. Protokół augmentacji:

- zdania dzielone na unigramy po białych znakach;
- **do 1 mln running words na etykietę** (dla języków, gdzie korpus jest mniejszy, wszystkie dostępne);
- słowa występujące **ponad 1000 razy** na język: odrzucane z 50% szansą (ograniczenie rozkładu Zipfa);
- hindi i nepali w GlotLID-C transliterowane do łaciny;
- wzbogacenie trigramami: „there were no clear benefits” [S6];
- v2 = wszystkie zdania + do 1 mln słów na etykietę; v1 (tylko słowa) był gorszy niż v2 [S6].

Zmierzony efekt: LiteLID-v2 bije GlotLID o **0,14 pp F1 na 6–10 znakach**, bez różnicy na dłuższych [S6, Zm]. Średnia pewność złotej etykiety na poziomie słowa wzrosła z 0,31 (GlotLID) do 0,50 (LiteLID-v2) przy 0,98/0,96 na poziomie zdania [S6, Zm].

Nie ma minimalnej długości słowa ani podanej proporcji słów do zdań w tokenach (zależy od korpusu). Nasz przepis to jeden losowy wyraz na zdanie, min. 3 znaki, udział 1,0: 14,3 mln wierszy słownych obok 14,9 mln wierszy zdań [S26]. To inna konstrukcja: u nas słowo jest osobnym wierszem treningowym, u nich dokładany jest zbiór tokenów.

### 2.3 fastText lid.176 i CLD3: brak udokumentowanej augmentacji

fastText lid.176 (176 języków, 126 MB lub 917 kB) był trenowany na Wikipedii, Tatoeba i SETimes; dokumentacja nie opisuje żadnego cięcia, oversamplingu ani normalizacji treningu [S7]. CLD3 (107 języków) to hashowane n-gramy znakowe z ułamkami wystąpień, średnia embeddingów, ReLU i softmax; publiczne repo zawiera tylko inferencję i nie dokumentuje danych ani protokołu treningu [S8].

To ważne dla interpretacji: „standard” w LID to po prostu pełne zdania z korpusu. Zarówno losowy span (GlotLID v4), jak i dodawanie słów (LiteLID) są świadomymi odstępstwami, a nie domyślną praktyką.

### 2.4 Prefiks vs losowy fragment vs sufiks; granica słowa

Zestawienie udokumentowanych protokołów:

| Praca | Jak cięto | Zakres | Granica słowa | Oryginał |
|---|---|---|---|---|
| GlotLID v4 [S1] | losowy span | 5–40 zn. | nieokreślona | 85% linii bez cięcia na epokę (72,25% bez żadnej zmiany) |
| Duvenhage 2017 [S14] | prefiks od startu zdania | 15/30/50/100/200 zn. | tak, dociągane do końca słowa | osobne zbiory krótkich |
| Apple 2019 [S9] | sekwencje od początku słowa | do 50 zn. treningu; 10 zn. (łacina) / 5 (hanzi) testu | start tak | brak informacji |
| Toftrup 2021 [S10] | jak Apple | 50 zn. treningu, 10 zn. testu | start tak | brak informacji |
| Vatanen 2010 (test) [S12] | losowo | 5–21 zn. | **nie** | n/d |
| HeLI 2017 (test) [S23] | od początku słowa | 5–150 zn. | start tak, koniec dowolny | n/d |
| LiteLID [S6] | zdania + tokeny słów | tokeny | tokenizacja po spacjach | zdania zostają |
| Nasz v23 [S26] | losowe 4–16 słów | 30% wierszy; 16–60 zn. dla pism bez spacji | tak (słowa) | 70% pełnych + 30% cropów + wiersze słowne |

Najważniejsze źródła szczegółowe:

- **Apple (2019):** „we constrain every training sequence so it begins at the beginning of a word, since user-generated short strings rarely start at an arbitrary location. We didn’t gain any additional accuracy beyond the first 50 characters” [S9, Zm]. Dla łaciny wejście ograniczono do 10 znaków, dla hanzi do 5 [S9].
- **Toftrup i in. (2021):** przycięcie do 50 znaków od początku słowa, usunięcie znaków specjalnych, test na 10 znakach. Na OpenSubtitles: bi-LSTM 91,37% acc@1, dotrenowany fastText 84,13%, pretrained fastText 67,73%, langid.py 53,47% [S10, Zm].
- **Duvenhage, Ntini, Ramonyai (2017):** krótkie zdania tworzone przez wybór 200/100/50/30/15 znaków od początku długich zdań „plus any characters required to not split a word” [S14]. Na 15 znakach: rodzina językowa 99,2%, język 93,0%, po dodaniu leksykonu 95,2% (31% redukcji błędu). Baseline miał 0,1% błędu na 100 znakach i 7,0% na 15 [S14, Zm].
- **Vatanen i in. (2010):** testowe próbki 5–21 znaków wybierane losowo „regardless of the word boundaries” [S12]. Wynik najlepszego modelu: 62,8% średnio na krótkich (5/7/9 zn.) vs 77,8% na wszystkich długościach 5–21 [S12, Zm].
- **HeLI (Jauhiainen i in. 2017):** próbki testowe zaczynają się na początku słowa, ale mogą skończyć w środku; 19 rozmiarów 5–150 znaków, po 1000 na język i rozmiar; F1 99,5 już przy 60 znakach [S23, Zm].

**Synteza:** prefiks od początku słowa jest najlepiej udokumentowaną konstrukcją treningową (Apple, Toftrup, Duvenhage), a losowy fragment z dowolnego miejsca – konstrukcją ewaluacyjną lub treningową nowej generacji (Vatanen do testu, GlotLID v4 do treningu). **Nie ma ani jednej pracy, która porównałaby te warianty przy tym samym budżecie danych.** Sufiks: zero znalezionych zastosowań w LID.

### 2.5 Normalizacja jako augmentacja

Udokumentowane warianty:

- GlotLID v4: lowercase + usunięcie interpunkcji i cyfr, p = 0,15 [S1].
- CommonLID (ewaluacja): usunięcie skrajnych spacji, lowercase, usunięcie nie-słownych znaków i cyfr, scalenie spacji [S24].
- Benton i in. (2025): usunięcie interpunkcji dało 81,50% trafności wobec 81,08% z interpunkcją (n-gramy 1–3) [S18, Zm].
- SLIDE (2025): normalizacja URL/e-mail/liczb do symboli: 96,2 → 96,2 exact-match; augmentacja interpunkcyjna + regex razem 96,4; zamiana nazw własnych 95,5 (gorzej niż 96,2 bazowe) [S17, Zm].

Nie ma ablacji, która pokazałaby, że normalizacja 15% linii pomaga w LID. Wszystkie liczby powyżej dotyczą innych zmiennych (preprocessing, nie augmentacja) albo są deklaracją. Ryzyko [Spek]: lowercase i usunięcie cyfr/interpunkcji niszczy sygnały czasem specyficzne dla języka (interpunkcja, wielkość liter, cyfry zapisane słownie), ale przybliża model do realnego wejścia webowego, które CommonLID właśnie tak normalizuje [S24]. To do rozstrzygnięcia eksperymentem, nie argumentem.

### 2.6 Syntetyczne mieszanie i proporcje

- **CMX (Zhang i in. 2018):** 2 mln syntetycznych przykładów w 100 językach. Dla każdego: jednostajnie losowana para języków, jednostajnie intra-mix lub inter-mix, frazy losowane z korpusu monolingwalnego i konkatenowane lub mieszane; krótsza fraza w inter-mix ma 1–2 tokeny, maksymalna długość przykładu to 8 tokenów [S13]. To nie jest cięcie długości, ale najbliższy udokumentowany protokół „krótkiego syntetycznego kontekstu”. CMX miał 0,28 mln parametrów i pobił EquiLID 93,4% vs 73,9% średnio; przewaga była większa na krótkich: 4,6% na ≤30 znakach vs 1,9% na ≤150 [S13, Zm].
- **Query LID (Ren i in. 2022):** 42 mln zdań out-of-domain (średnio 72,27 znaku) i 42 mln syntetycznych zapytań in-domain ze średnią 18,32 znaku; zbiory testowe QID-21 (15,53 znaku) i KB-21 (34,90) [S15]. Ablacja udziału syntetyki: 20% → 92,02/94,91; 50% → 94,89/96,12; 80% → 95,30/96,79; baseline 89,77/94,29. Dodatkowe dane OOD zamiast syntetyki: 90,89/94,52; korpus równoległy użyty do tłumaczenia: 90,93/94,38 [S15, Zm].
- **Raslan 2025 (Bednaříková, Rychlý):** 13 zbiorów z trzech strategii wstawiania snippetów (losowe, równoległe, tłumaczone). Brak jednoznacznego zwycięzcy: najlepsza średnia 0,9597 (parallel-l), najgorsza 0,9501 (translated-s); różnice między wariantami były minimalne [S16, Zm].
- **Pahari i Shimada (2023):** operacje znakowe (swap, substitute, delete, insert) z stopniowym fine-tuningiem. Przy 25% danych XLM-R na hindi-angielskim: 75,48 → 86,3 F1 (+10,82); mBERT hindi +2,24; nepali +1,41 (mBERT) i +1,26 (XLM-R) [S19, Zm].

Wspólny wzorzec: **dodawanie krótkich, ale w domenie i z prawdziwym słownictwem** daje więcej niż dokładanie długich danych z innej domeny albo agresywna syntetyka. Efekt jest największy, gdy danych jest mało (25% w Pahari, 50% syntetyki w Query LID był lepszy od 20%, ale 80% już tylko trochę lepszy).

### 2.7 Interakcje: długie teksty, kalibracja, wagi klas

**Długie teksty.** U nas augmentacja słowami nie zmieniła >100 znaków (−0,01 pp, p = 0,69) ani 51–100 (+0,02, p = 0,28), a dała +2,28 pp na ≤20 [S26, Zm]. LiteLID raportuje „no impact on longer ones” (wykres F1 od długości) [S6]. GlotLID v4 deklaruje poprawę krótkich i lepszą kalibrację, ale nie publikuje liczb dla długich [S1, Dek]. Baldwin i Lui pokazują, że Fµ rośnie pseudo-logarytmicznie z długością, ale dłuższe dokumenty mogą być gorsze, gdy są „zanieczyszczone” drugim językiem lub tabelami liczb [S22, Zm] – więc „>100 znaków” nie jest automatycznie łatwiejsze. Sama zmiana domeny kosztuje więcej niż długość w obrębie czystego tekstu: GlotLID traci ponad 30 F1 między FLORES a SMOL i ponad 20 między FLORES a TweetLID [S25, Zm].

**Kalibracja.** GlotLID v4: „probabilities better calibrated” [S1, Dek], bez ECE. SLIDE ostrzega, że confidence scores są niewiarygodne i nie ma jednego progu, który konsekwentnie poprawia wyniki [S17]. U nas po dopasowaniu polityki akceptacji kandydat v23 na ≤20 znakach ma pokrycie 81,64% przy precyzji 99,66% (v22: 77,01 / 99,50), a pełne zdania 96,70 / 99,99 (v22: 96,57 / 99,995) [S26, Zm]. To jedyny zmierzony dowód w tym przeglądzie, że augmentacja krótkich tekstów poprawia nie tylko surową trafność, ale i użyteczne pokrycie przy tej samej precyzji.

**Wagi klas.** GlotLID i OpenLID stosują próbkowanie języków p^0,3 [S5, S20], nie wagi klas. Nie znalazłem pracy, która mierzyłaby interakcję między augmentacją długości a wagami klas lub próbkowaniem języków. Hipoteza [Spek]: jeśli języki różnią się średnią długością linii (np. CJK vs łacina), p^0,3 zmienia też rozkład długości w treningu – to trzeba by raportować jako kontrolę, nie zakładać z góry.

**Length-aware batchowanie.** Nie znalazłem żadnego źródła LID, które by to testowało. Dla naszego enkodera (worek n-gramów + średnia) nie ma paddingu sekwencji, więc batchowanie po długości może zmienić tylko skład batcha i szum gradientu, nie obliczenia [Ob].

### 2.8 Negatywne wyniki (zbiorczo)

- LiteLID: wzbogacenie trigramami – „no clear benefits”; model tylko na słowach gorszy od zdań + słów [S6].
- Siivola i in.: dołożenie tekstu dla języków już częstych w korpusie „didn’t seem to increase the performance” [S11, Zm].
- SLIDE: zamiana nazw własnych (NER) pogorszyła exact-match (96,2 → 95,5); augmentacja interpunkcyjna + regex dały łącznie +0,2 pp [S17, Zm].
- Benton i in.: szumny MADLAD-400 obniżył F1 z 81,4 do 80,3 (czysty 80,7), gdy GlotCC + Dakshina dały 90,5 [S18, Zm].
- Raslan 2025: strategia „tłumaczona” (najbardziej przypominająca realny code-switching) wypadła najgorzej średnio [S16, Zm].
- Query LID: dodatkowe dane OOD i korpus równoległy prawie nic nie dały; cały zysk szedł z syntetyki in-domain [S15, Zm].
- Pahari i Shimada: największy zysk przy 25% danych (z czterech testowanych rozmiarów); autorzy wprost piszą, że augmentacja jest skuteczna, gdy danych jest mało [S19, Zm].
- Vatanen i in.: pruning istotnie pogarsza krótkie próbki już przy najmniejszym testowanym cięciu – krótki tekst jest bardziej wrażliwy na kompresję modelu [S12, Zm].
- GlotLID 2023 odrzuca 35% najkrótszych zdań UDHR jako „junk” – bardzo krótkie linie często nie niosą języka [S5, Zm].

## 3. Konkretna matryca eksperymentów dla naszego projektu

Baseline: v23 [S26] – 30% cropów 4–16 słów, wiersze słowne share 1,0 min. 3 znaki, 131 072 × 64, n-gramy 1–5 + słowa, `ticket_v2`. Każda komórka zmienia **dokładnie jedną** rzecz względem v23. Wszystkie runy: 6 epok max, patience 2, epoka wybierana na FLORES dev macro-F1, walidacja nigdy nie augmentowana.

| # | Jedna zmienna | Warianty | Oczekiwany efekt | Kryterium porażki | Seedy |
|---|---|---|---|---|---|
| C1 | Pozycja cięcia | losowy span (v23) vs **prefiks od początku zdania, dociągnięty do granicy słowa**, ten sam udział 30% i te same 4–16 słów | +0,5–1,5 pp na ≤20, jeśli prefiks jest lepszy | < +0,5 pp na ≤20 albo > 0,2 pp straty na >100 | 1; drugi seed, jeśli różnica 0,3–1 pp |
| C2 | Udział wierszy słownych | 1,0 (v23) vs **0,5** | przy 0,5 utrzyma się większość zysku przy połowie kosztu | 0,5 gorsze o > 0,3 pp na ≤20 → wracamy do 1,0; różnica ≤ 0,3 pp → wybieramy 0,5 | 2 |
| C3 | Normalizacja jako augmentacja | v23 vs **v23 + lowercase/bez interpunkcji i cyfr, p = 0,15** | +0,3–0,8 pp na ≤20, lepsze dopasowanie do webu | < +0,3 pp na ≤20, > 0,2 pp straty na >100 albo ECE gorsze o > 0,01 | 2 |
| C4 | Intensywność krótkich danych | 30% cropów (v23) vs **15%** | 15% prawie tak samo dobre → tańszy trening; 30% lepsze, jeśli efekt jest nieliniowy | różnica < 0,2 pp → wybieramy 15%; 15% gorsze o > 0,3 pp → zostaje 30% | 2 |
| C5 | Cap częstości słów | słowo losowe jednostajnie (v23) vs **słowa > 1000 wystąpień odrzucane z 50%** (LiteLID) [S6] | mniejszy wpływ słów funkcyjnych, +0,2–0,5 pp na ≤20 | < +0,2 pp przy 2 seedach | 2 |

**Wspólne metryki (obowiązkowe dla każdej komórki):**

- Przedziały: ≤5, 6–10, 11–20, 21–50, 51–100, >100 znaków; dla każdego accuracy i macro-F1, liczba przykładów.
- Po dopasowaniu polityki akceptacji: pokrycie i precyzja odpowiedzi w każdym przedziale (nie tylko surowa trafność) oraz ECE.
- Zbiory: FLORES devtest (100 kodów), public test (`test_short.csv`), oraz co najmniej jeden realny krótki zbiór (MASSIVE lub podzbiór CommonLID zmapowany do naszych kodów; FLORES ≤20 to prefiks zdania, nie wiadomość [S26]).
- Testy: paired bootstrap i McNemar na zdaniach; raportować przedziały ufności, nie tylko p.
- Guard: każda komórka, która pogorszy >100 znaków o > 0,2 pp, jest odrzucana niezależnie od zysku na krótkich.

Wszystkie „oczekiwane efekty” w tabeli są ekstrapolacją z liczb w sekcji 1–2, czyli spekulacją, a nie pomiarem.

**Reguły prowadzenia:** najpierw C1 i C4 (ten sam budżet danych, najtańsze), potem C3 (nowa transformacja), C2 i C5 (koszt/efekt). Nie łączyć dwóch zmiennych w jednym runie. Jeśli żadna komórka nie pobije v23 na ≤20 o ≥ 0,5 pp, zatrzymujemy serię i wracamy do danych/domeny, a nie do kolejnych wariantów augmentacji. Koszt: w Exp F epoka trwała ~17 min na 12-rdzeniowym M2 Pro; jeden run to 1,5–2 h, a 5 komórek × 2 seedy ≈ 10 runów ≈ 15–20 h plus ewaluacja [S26].

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (GlotLID o krótkich tekstach).** README FAQ: „This model is primarily trained on longer sentences, avoid using it on very short sentences” [S2]. Karta v4: trenowany na losowych krótkich spanach, „markedly better on short text” [S1]. Oba mogą być prawdziwe (jest lepszy, ale nadal najsłabszy na bardzo krótkich), ale bez liczb w przedziałach długości nie da się tego rozstrzygnąć.
- **SPRZECZNOŚĆ (kalibracja).** Autorzy v4 deklarują lepszą kalibrację [S1], SLIDE twierdzi, że confidence w LID jest niewiarygodne i nie ma działającego progu [S17]. Brak ECE dla GlotLID v4 uniemożliwia porównanie.
- **SPRZECZNOŚĆ (liczba etykiet v4).** Karta HF: 2060 etykiet = 1902 kody ISO + serie zxx/und [S2]. `languages-v4.md`: 2060 = 1900 kodów ISO + zxx/und [S1]. Różnica 2 to prawdopodobnie błąd liczenia; nie wpływa na wnioski.
- **SPRZECZNOŚĆ („LiteLID” vs arXiv 2609.05099).** Praca pod tym numerem ma tytuł *Improving Language Identification for Code-Switched Utterances with Integer Linear Programming* (Radoła, Crego, Yvon) [S6]. „LiteLID” to nazwa backbone’u trenowanego w jej Dodatku D, nie osobny artykuł. Nasze dokumenty i raport Wave 1 nazywają to „LiteLID”; przy cytowaniu trzeba podać właściwy tytuł pracy.
- **SPRZECZNOŚĆ (100 vs 1000 znaków).** van der Goot: „Having access to 100 characters performs on-par for 1,000 characters for most setups”, a 1000 wypowiedzi po 100 znaków daje bardzo wysoki wynik [S21]. Vatanen i Baldwin pokazują silną zależność od długości w zakresie 5–21 znaków i na dokumentach. To różne reżimy (100 znaków wystarcza przy 1000 instancji na język; im krócej, tym trudniej) – nie sprzeczność, ale różne zakresy.
- **LUKA: brak porównania prefiks / losowy span / sufiks** przy tym samym budżecie w LID. Jedyny protokół prefiksowy (Duvenhage) i jedyny losowy (GlotLID v4) nie były zestawione.
- **LUKA: brak ablacji granicy słowa.** GlotLID nie mówi, czy tnie w środku słowa; fastText-turbo ma `-cropUnit word`, ale nie ma wyniku.
- **LUKA: brak porównania oversampling vs augmentacja vs length-aware batching** oraz interakcji z wagami klas/upsamplingiem języków.
- **LUKA: brak wyników GlotLID v4 w przedziałach długości i brak ECE.**
- **LUKA: brak benchmarku webowego dla 1–9 znaków** – CommonLID odrzuca linie < 10 znaków jako niemające sensownego LID [S24].
- **LUKA: tylko jedno źródło dla normalizacji jako augmentacji** (GlotLID v4), bez ablacji.

## 5. Źródła

1. [S1] cisnlp (2026). *GlotLID v4 – languages-v4.md* (repo README language notes). https://github.com/cisnlp/GlotLID/blob/main/languages-v4.md
2. [S2] cis-lmu (2026). *GlotLID – model card (Hugging Face)*. https://huggingface.co/cis-lmu/glotlid
3. [S3] CommonGlot (2026-10-18, upd. 2026-11-05). *fastText-turbo: Fast Inference for fastText* (blog). https://commonglot.github.io/blog/fasttext-turbo.html
4. [S4] CommonGlot (2026, dostęp 2026-12-09). *fastText-turbo – docs/options.md*. https://github.com/CommonGlot/fastText-turbo/blob/main/docs/options.md
5. [S5] Kargaran A.H., Imani A., Yvon F., Schütze H. (2023). *GlotLID: Language Identification for Low-Resource Languages.* Findings of EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410/
6. [S6] Radoła J., Crego J.M., Yvon F. (2026). *Improving Language Identification for Code-Switched Utterances with Integer Linear Programming.* Findings of EMNLP 2026, arXiv 2609.05099 (Appendix D: LiteLID). https://arxiv.org/abs/2609.05099
7. [S7] Facebook Research (b.d., dostęp 2026-12-09). *fastText – Language identification* (docs). https://github.com/facebookresearch/fastText/blob/main/docs/language-identification.md
8. [S8] Google (2016–2023). *Compact Language Detector v3 (CLD3)* (README). https://github.com/google/cld3
9. [S9] Apple Machine Learning Research (2019). *Language Identification from Very Short Strings*. https://machinelearning.apple.com/research/language-identification-from-very-short-strings
10. [S10] Toftrup M., Sørensen S.A., Ciosici M.R., Assent I. (2021). *A reproduction of Apple’s bi-directional LSTM models for language identification in short strings.* EACL 2021 SRW, arXiv 2102.06282. https://arxiv.org/abs/2102.06282
11. [S11] Siivola V., Pellom B., Sills M. (2011). *Language Identification for Text Chats.* Interspeech 2011. https://www.isca-archive.org/interspeech_2011/siivola11_interspeech.pdf
12. [S12] Vatanen T., Väyrynen J.J., Virpioja S. (2010). *Language Identification of Short Text Segments with N-gram Models.* LREC 2010. https://aclanthology.org/L10-1193/
13. [S13] Zhang Y., Riesa J., Gillick D., Bakalov A., Baldridge J., Weiss D. (2018). *A Fast, Compact, Accurate Model for Language Identification of Codemixed Text.* EMNLP 2018. https://aclanthology.org/D18-1030/
14. [S14] Duvenhage B., Ntini M., Ramonyai P. (2017). *Improved Text Language Identification for the South African Languages.* PRASA-RobMech 2017, arXiv 1711.00247. https://arxiv.org/abs/1711.00247
15. [S15] Ren X., Yang B., Liu D., Zhang H., Lv X., Yao L., Xie J. (2022). *Effective Approaches to Neural Query Language Identification.* Computational Linguistics 48(4):887–906. https://aclanthology.org/2022.cl-4.14/
16. [S16] Bednaříková E., Rychlý P. (2025). *Evaluating Training Data Construction Strategies for Token-Level Language Identification.* RASLAN 2025. https://nlp.fi.muni.cz/raslan/2025/paper13.pdf
17. [S17] Fedorova M. i in. (2025). *Multi-label Scandinavian Language Identification (SLIDE).* arXiv 2502.06692. https://arxiv.org/abs/2502.06692
18. [S18] Benton A., Gutkin A., Kirov C., Roark B. (2025). *Improving Informally Romanized Language Identification.* EMNLP 2025. https://aclanthology.org/2025.emnlp-main.117/
19. [S19] Pahari N., Shimada K. (2023). *Character-level Data Augmentation on Code Mixed Sentences for Low-Resource Settings.* ANLP 2023. https://anlp.jp/proceedings/annual_meeting/2023/pdf_dir/P1-6.pdf
20. [S20] Burchell L., Birch A., Bogoychev N., Heafield K. (2023). *An Open Dataset and Model for Language Identification (OpenLID).* ACL 2023 Short. https://aclanthology.org/2023.acl-short.75/
21. [S21] van der Goot R. (2025). *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891/
22. [S22] Baldwin T., Lui M. (2010). *Language Identification: The Long and the Short of the Matter.* NAACL 2010. https://aclanthology.org/N10-1027/
23. [S23] Jauhiainen T., Lindén K., Jauhiainen H. (2017). *Evaluation of language identification methods using 285 languages.* NoDaLiDa 2017. https://aclanthology.org/W17-0221/
24. [S24] Ortiz Suarez P. i in. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data.* ACL 2026, arXiv 2601.18026. https://arxiv.org/abs/2601.18026
25. [S25] Ojo J., Kamel Z., Adelani D.I. (2025). *DIVERS-Bench: Evaluating Language Identification Across Domain Shifts and Code-Switching.* arXiv 2509.17768. https://arxiv.org/abs/2509.17768
26. [S26] Dokumentacja lokalna projektu: `docs/experiments.md` (Exp F: isolated-word training rows; Exp F calibrated candidate), `docs/training.md` (`--word-row-share`, multidomain crops), `docs/model-card.md` (v23, augmentation, FLORES slices). Wind-Up Language Recognition, 2026.

Uwaga o źródłach: [S1–S25] sprawdzone w oryginalnych dokumentach (pełny tekst lub cytowany fragment); nie korzystałem z omówień innych autorów. [S25] użyte tylko do zdania o spadku F1 między domenami (zweryfikowane w tekście pracy: „losing over 30 F1 points on SMOL and 20 F1 points on TweetLID”). [S26] to nasze własne pomiary, nie literatura.
