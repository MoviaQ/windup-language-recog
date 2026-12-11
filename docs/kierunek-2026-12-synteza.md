# Dokąd dalej? Synteza całego researchu i plan na następne kroki

Data: 2026-12-11. **Korekta właściciela (2026-12-11):** to projekt open source /
portfolio, nie produkt do sprzedaży. Tor E („design partner") czytaj jako:
udowodnić wartość na publicznych benchmarkach i działającym demo, nie szukać
klienta. Zadania do odhaczania: [kanban.md](kanban.md).

Czytałem: folder `research/2026-12-improvement/`
(10 dokumentów syntez + 24 raporty źródłowe), `docs/experiments.md`
(Eksperymenty A–O), `docs/en-es-status.md`, `docs/roadmap-200-languages.md`
i wyniki zapisane w `reports/` (m.in. E3.6).

Potem zrobiłem forum: 5 niezależnych subagentów-specjalistów, każdy na innym
modelu (trzy darmowe, dwa tanie), każdy przeczytał swój wycinek researchu
i zagłosował 1–5 na 7 możliwych kierunków. Ich głosy są w sekcji 3.

---

## 1. Werdykt w jednym zdaniu

**Nie budujemy nowego modelu. Najpierw naprawiamy miarkę i drzwi do produktu
(kierunek A), równolegle szukamy jednego prawdziwego klienta z danymi
(kierunek E), a angielski/hiszpański poprawiamy tanio, bez treningu
(kierunek C). Resztę odkładamy albo wyrzucamy.**

Dlaczego: model jest dobry. Problem jest taki, że nie mamy dowodu, że działa
na prawdziwych zgłoszeniach, a nasze własne miarki są za słabe, żeby odróżnić
poprawę od losowego szumu.

---

## 2. Co mamy dziś — liczby, które już znamy

| Co | Wynik | Co to znaczy po ludzku |
|---|---|---|
| Wydany model v23 (100 języków) na FLORES, całe zdania | 99,34% | Na czystych, przetłumaczonych zdaniach jest prawie bezbłędny |
| v23 na tekstach ≤20 znaków (prefiksy zdań) | 93,30% | Krótki tekst to słaby punkt, ale to nadal „uczesane" zdania, nie prawdziwe wiadomości |
| v23 na prawdziwym webie (CommonLID, 350 tys. linii) | 95,65% surowo; z polityką `und`: odpowiada na 86,39% przy 99,64% precyzji | Gdzie umie nazwać język, zwykle ma rację. Ale porównanie z „60% GlotLID" z literatury jest **nieuczciwe** — to inne miarki |
| v23 angielski na webie | 84,34% surowo; odpowiada tylko na 49,4% | Największa dziura produktowa. Długie zdania są OK (96,3% powyżej 100 znaków), krótkie fragmenty leżą |
| v23 hiszpański na webie | 90,37% surowo; odpowiada na 68,9% | Podobnie: długie OK (98,3%), krótkie słabe |
| Model 185 języków na FLORES (185 etykiet) | 95,80% / macro-F1 95,23 vs GlotLID 95,97% / 95,14 | **Remis** z najlepszym darmowym konkurentem, a nasz model ma 8,8 MB zamiast 747 MB |
| Model 185 na starych 100 językach | 99,01–99,13% (v23: 99,34%) | Dodanie 85 języków kosztuje ok. 0,2–0,3 punktu na starej setce |
| Eksperyment E3.6 (nowe dane en/es + równe wagi klas) na webie | 95,82% ogółem; `en` 88,21%; `es` 91,58% | Najlepszy wynik na webie z dotychczasowych. Ale na FLORES traci: 99,21% vs 99,34% u v23 |

Czego na pewno **nie** robimy dalej (już zmierzone, odrzucone):

- destylacja od nauczyciela GlotLID — gorzej wszędzie (−0,19 punktu),
- strata kontrastowa (SCL) — gorzej (−0,12 punktu),
- osobne kubełki hashów dla słów — gorzej (−0,06 punktu) i +25% modelu,
- 262 tys. kubełków — zysk na krótkim tekście (+0,22), strata na długim i na malajskim (−3,55 punktu na webie).

---

## 3. Głosowanie forum (5 specjalistów, 7 kierunków)

Kierunki: **A** = higiena pomiaru + naprawa API, potem krótki tekst ·
**B** = rozszerzenie do 185 języków · **C** = ratowanie angielskiego/hiszpańskiego ·
**D** = kompresja PQ / większa tabela · **E** = produkt: routing zgłoszeń
on-prem + prawdziwy zbiór ticketów + design partner · **F** = nowa architektura
(byte-level) · **G** = rebuild korpusu na czystych licencjach.

| Specjalista (model) | A | B | C | D | E | F | G | TOP1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dane i licencje (SubQ Savant, darmowy) | 5 | 2 | 4 | 2 | 4 | 1 | 3 | A |
| Architektura (Beam, darmowy) | 5 | 2 | 4 | 2 | 3 | 1 | 2 | A |
| Ewaluacja i kalibracja (Iceman, darmowy) | 5 | 2 | 4 | 2 | 4 | 1 | 3 | A |
| Produkt i API (Hy4 Flash, tani) | 5 | 2 | 3 | 1 | 4 | 1 | 2 | A, strategicznie E |
| Red team / sceptyk (DeepSeek Flash, tani) | 4 | 1 | 2 | 1 | 5 | 1 | 2 | E |
| **Suma (max 25)** | **24** | **9** | **17** | **8** | **20** | **5** | **12** | |

### Co zgodnie mówią wszyscy

1. **Model nie jest problemem.** Nasza architektura to ta sama rodzina, co
   wygrywające systemy (CLD3, fastText, GlotLID). Zmiana architektury (F)
   dostała od każdego głosującego 1/5 — nikt nie widzi dowodu, że to pomoże,
   a koszt to przepisanie wszystkiego. (Plotka o „byte-level bije wszystkich",
   CommonLingua 0,79, okazała się błędna po sprawdzeniu: w uczciwym teście
   CommonLingua ma 0,57 i przegrywa z GlotLID.)
2. **Miarka przed treningiem.** Różnice rzędu 0,1–0,3 punktu są mniejsze niż
   losowy rozrzut między treningami (0,10–0,39 punktu). Bez zamrożonego
   zbioru testowego, przedziału ufności i „minimalnej wykrywalnej różnicy"
   (MDE) każdy kolejny eksperyment to zgadywanie. Przy 84 ticketach
   niepewność to ±6,4 punktu — czyli nasze obecne „dowody produktowe" nic
   nie dowodzą.
3. **185 języków to już zrobiony remis, nie przewaga.** Model 185 osiągnął
   dokładnie tyle, ile obiecywał: remis z GlotLID w 8,8 MB. Ale na 183
   językach osiągalnych dla obu systemów wciąż przegrywa (o ok. 0,8 punktu),
   a „więcej języków" samo w sobie nie sprzedaje produktu.
4. **Krótki tekst to największa dźwignia jakości** — ale mierzona dziś na
   prefiksach FLORES, czyli na ładnych zdaniach. Prawdziwe krótkie
   wiadomości (nazwy, linki, urwane zdania) to zupełnie inna liga i nikt
   ich u nas nie zmierzył.
5. **Największe ryzyko nie jest techniczne.** Darmowe alternatywy pokrywają
   75–2060 języków. Nasz jedyny wyróżnik: mały (8,3 MB), prywatny, działa
   offline, zwraca jawne „nie wiem" z powodem. To ma sens tylko dla kogoś,
   kto **nie może** wysłać tekstu do chmury. Takiego klienta jeszcze nie mamy.

---

## 4. Wybrany kierunek — trzy tory naraz

### Tor 1 (najpierw, 1–2 tygodnie): A — napraw miarkę i drzwi

To jest warunek wstępny wszystkiego innego. Bez tego nie da się uczciwie
ocenić żadnego innego kierunku.

1. **Zamrozić zbiór devtest** — decyzje tylko na dev, devtest czytamy raz
   na wydanie. (Koszt: zero kodu.)
2. **Polski raport z webu:** CommonLID z pełnymi metrykami, przedziałami
   ufności i macierzą pomyłek — dziś mamy jedną liczbę, której nie da się
   porównać z literaturą.
3. **Kontrakt etykiet** (plik, który mówi, co dokładnie znaczy każdy kod,
   np. że `bs`+`hr` raportujemy też razem jako grupę) + raporty „strict"
   (osobno) i „grouped" (razem).
4. **Skrypt liczący MDE** — każde przyszłe twierdzenie „model lepszy o X"
   musi najpierw przejść przez pytanie „czy X w ogóle da się wykryć przy
   tej liczbie przykładów?".
5. **Audyt pewności modelu (AUGRC):** sprawdzić, na podstawie już zapisanych
   wyników, czy nasze „nie wiem" (`und`) naprawdę wybiera trafniejsze
   odpowiedzi. Zero treningu.
6. **Naprawić API** (to konkretny, zmierzony bug): `predict_many` dziś
   wywala się na pustym tekście i gubi wyniki z paczki. Dodajemy: wynik
   dla każdego wejścia, listę top-k kandydatów, powód odmowy
   (`und_reason`), komendę CLI z trybem strumieniowym i instalację przez
   `pip`.
7. **Poprawić sprzeczne zdania w dokumentacji** (karta modelu mówi
   „test nic nie wybrał", a dokument o ewaluacji mówi co innego).

Kryterium sukcesu: po tym etapie każdy następny trening ma uczciwą miarę
i z góry zapisaną regułę „kiedy to odrzucamy".

### Tor 2 (równolegle, od razu): E — znajdź dowód, że produkt ma sens

Red team dał temu 5/5 i jest to jedyny kierunek, który może projekt
uratować albo uczciwie zamknąć. Szukamy **jednego** design partnera
(zespół helpdesku/supportu, który nie może wysyłać zgłoszeń do chmury)
i prosimy go o pięć rzeczy na piśmie:

1. 300–500 prawdziwych, zanonimizowanych zgłoszeń z językiem (dwóch
   anotatorów) i zgodę na użycie ich do oceny modelu;
2. potwierdzenie, że tekst **nie może** opuścić jego serwerów (to wymóg,
   nie życzenie);
3. prawdziwy rozkład języków z jego zgłoszeń i potwierdzenie, że
   potrzebuje **ponad 20 języków** (jeśli <20 języków pokrywa 95% ruchu,
   wąska setka nie ma uzasadnienia);
4. akceptację naszej granulacji tam, gdzie nie umiemy rozdzielić
   (`bs`/`hr`, dialekty arabskie jako `ar`, `yue` jako pisany chiński);
5. opis, do czego trafia wynik (kolejka, SLA) i pilotaż z datą.

**Test rozstrzygający:** na tych zgłoszeniach nasz model musi pobić
darmowy baseline (GlotLID ograniczony do jego języków / fastText) mniejszą
liczbą błędnych routowań — nie na FLORES.

**Warunek porażki (przyznajemy się z góry):** jeśli po 4–6 tygodniach nie
ma partnera albo partner nie spełnia warunków 2–3, projekt zostaje dobrym
ćwiczeniem inżynierskim i **nie dokładamy kolejnych treningów**. Mówimy to
wprost, zamiast optymalizować metrykę bez odbiorcy.

### Tor 3 (szybki, wewnątrz toru 1): C — angielski i hiszpański bez treningu

To Twój priorytet i da się go ruszyć za darmo, bez treningu:

- **Progi pewności osobno dla en i es**, dopasowane na zbiorze walidacyjnym
  (nie na CommonLID). Efekt zmierzony na webie: angielski odpowiada na
  70,4% zamiast 49,4% (przy precyzji 97,3% zamiast 98,3%); hiszpański na
  85,7% zamiast 68,9% (przy 96,7% zamiast 98,0%). To jest wymiana —
  odpowiadamy częściej, ale rzadziej mamy stuprocentową pewność.
  Decyzja, czy ta wymiana jest OK, należy do Ciebie (sekcja 5).
- **Kandydat E3.6** (nowe dane en/es + równe wagi) jest na webie najlepszy
  (en 88,21%, es 91,58%), ale na FLORES lekko traci. Zanim cokolwiek
  wydamy: drugi seed + kalibracja + uczciwy raport z toru 1. Dopiero
  wtedy decyzja.

---

## 5. Decyzje tylko dla Ciebie (Maciej)

Forum nie może ich podjąć za Ciebie:

1. **Czy zgadzasz się na wymianę przy en/es?** Odpowiadać na 70–86%
   tekstów przy ~97% precyzji, zamiast na 49–69% przy ~98%? (To zmienia
   tylko ustawienia, nie model.)
2. **Licencje danych:** korpus v23 zawiera dane MT560/JW300, które
   jw.org zakazuje wykorzystywać komercyjnie. Zostają, wypadają
   (rebuild), czy robimy opinię prawną przed pierwszą sprzedażą?
3. **Czy wagi modelu mogą mieć licencję share-alike (CC BY-SA)?**
   To wpływa na to, kto może ich użyć.
4. **`bs`/`hr`:** trzymamy dwie osobne etykiety (model prawie zawsze
   odmawia odpowiedzi: pokrycie 1–6%), czy raportujemy je jako jedną
   grupę `hbs`? Literatura: grupę rozpoznaje się w 98%, osobno w 37–54%.
5. **Czy wolno użyć prawdziwych zgłoszeń klientów do oceny** (anonimizacja,
   umowa o powierzenie danych)? Bez tego tor 2 nie ruszy.

---

## 6. Czego celowo NIE robimy (i dlaczego)

| Kierunek | Werdykt forum | Dlaczego |
|---|---|---|
| F — nowa architektura byte-level | **Wyrzucamy** (5/25) | Jedyny „dowód" okazał się błędny (CommonLingua po korekcie przegrywa). Koszt: przepisanie runtime'u. Zysk: nieudowodniony |
| B — 185 języków jako główny cel | Odkładamy (9/25) | Już osiągnięty remis z GlotLID. Nie rozszerzać dalej, dopóki tor 2 nie powie, czy klient w ogóle chce 185 języków |
| D — kompresja PQ / większa tabela | Zamrażamy (8/25) | Każdy dotychczasowy test pojemności był płaski lub ujemny. Wraca tylko, jeśli sweep rozmiarów z 2 seedami pokaże zysk |
| G — rebuild na czystych licencjach | Osobna decyzja (12/25) | Ważne przed sprzedażą, ale drogie i nie poprawia jakości od razu. Najpierw opinia prawna (pytanie 2 wyżej) |
| Więcej danych bez czyszczenia | Nie | Eksperyment D pokazał, że sufit to domena danych, nie ich ilość; E3.5 pokazał, że dokładanie danych en/es pomaga jednemu językowi i szkodzi reszcie |
| Trening na CommonLID | Nie | Licencja: tylko do oceny |

---

## 7. Plan tydzień po tygodniu

| Kiedy | Co | Efekt / kryterium |
|---|---|---|
| Tydzień 1 | Tor 1, punkty 1–4 (zamrożenie devtest, raport CommonLID, kontrakt etykiet, skrypt MDE) + start rozmów toru 2 | Uczciwa miarka; lista kandydatów na design partnera |
| Tydzień 2 | Tor 1, punkty 5–7 (audyt AUGRC, naprawa `predict_many` + top-k + powód `und` + CLI + pip) + decyzje z sekcji 5 | API, które integrator może bezpiecznie podłączyć |
| Tygodnie 3–4 | Tor 3: progi en/es na walidacji (jeśli zgodzisz się na wymianę) + drugi seed E3.6 | Decyzja „wydajemy E3.6 czy nie" na uczciwych liczbach |
| Tygodnie 3–6 | Tor 2: zbiór 300–500 prawdziwych zgłoszeń, test przeciw darmowemu baseline'owi | **Dowód albo uczciwe zamknięcie kierunku** |

Dopiero po tych czterech tygodniach ma sens następny trening (kolejność
z dokumentów 02/08: augmentacja obcięciami jako pierwsza komórka, bo trzy
niezależne źródła ją wspierają i jeden nasz pomiar już dał +2,28 punktu).

---

## 8. Co extraordinary znaczy w tym projekcie

Nie „jeszcze większy model". Extraordinary = jedyny mały, offline'owy
klasyfikator języka, który **udowodnił na prawdziwych zgłoszeniach**, że
routinguje lepiej niż darmowe alternatywy — i który mówi „nie wiem" z
powodem, zamiast zgadywać. 8,3 MB, instalacja przez `pip`, zero sieci,
zero kluczy API. To jest pozycja, której GlotLID (747 MB), fastText
(zawsze zwraca etykietę, nawet dla pustego tekstu) i chmury (wysyłasz im
treść) nie zajmą. Ale dziś to jest deklaracja, nie dowód — i właśnie
dlatego tory 1–2 są przed kolejnymi treningami.

---

## 9. Nie sprawdzone / ograniczenia tej syntezy

- Forum głosowało na podstawie dokumentów; żaden subagent nie trenował
  modelu ani nie uruchamiał nowego pomiaru. Liczby „oczekiwanych efektów"
  w researchu są ekstrapolacją z literatury.
- Wynik E3.6 pochodzi z plików w `reports/e36/` (jeden seed, brak
  kalibracji) — to kandydat, nie dowód.
- Porównań „nasze 95,65% vs publikowane 60,4%" nie da się uczciwie złożyć
  w jedną liczbę — różne zbiory, różne miarki. Tor 1 to naprawia.
- Shell w tym środowisku jest zepsuty (`commandDirs is not a function`),
  więc nie uruchamiałem testów ani komend git; wszystkie liczby pochodzą
  z plików w repo.

## Źródła (główne dokumenty w repo)

- `research/2026-12-improvement/00-podsumowanie-wykonawcze.md` — 10 wniosków
- `research/2026-12-improvement/08-plan-dzialania.md` — etapy E-0…E-6
- `research/2026-12-improvement/09-ryzyka-i-sprzecznosci.md` — red team
- `research/2026-12-improvement/10-nowe-ustalenia-2026-12-10.md` — korekta CommonLingua, LIMIT, klasa szumu
- `docs/experiments.md` — Eksperymenty A–O (wszystkie liczby powyżej)
- `docs/en-es-status.md` — stan angielskiego i hiszpańskiego
