# M0: data inventory for the 200-language model

Result of milestone M0 from the [200-language roadmap](roadmap-200-languages.md).
Reproduce with:

```bash
.venv/bin/python tools/inventory_languages.py --out reports/m0
```

The script reads the FLORES-200 file list, removes the 100 languages the bundled
model already covers and the script/variant files that are not separate labels,
then probes four sources: OpenLID-v3 file sizes, MADLAD-400 clean shards,
Wikipedia configs and Tatoeba exports. It writes `reports/m0/language_inventory.csv`
and a summary. **No training data is downloaded.**

## What the inventory found

| Number | Meaning |
|---:|---|
| 196 | distinct languages in FLORES-200 (204 files, some languages have two scripts) |
| 100 | covered by the current model |
| 92 | remaining candidates after removing variants of existing labels |
| **88** | candidates with at least one training source outside FLORES |
| 4 | candidates with **no** training source at all |
| **192** | clean total: 100 current + 88 trainable candidates + 4 OpenLID-v3 extras |

So "200 languages from FLORES-200" is not reachable as stated. FLORES-200
contributes 188 trainable languages under our one-label-per-language rule; four
more exist in OpenLID-v3 outside FLORES. The last eight would have to come from
other sources, and they are mostly European minority languages.

## The four FLORES languages with no training data

`acq` (Ta'izzi-Adeni Arabic), `aeb` (Tunisian Arabic), `ars` (Najdi Arabic) and
`tzm` (Central Atlas Tamazight).

FLORES is filtered out of training, so these four cannot be trained from the
current sources. They need CommonVoice, GlotLID-C or another corpus before they
can become labels; until then they should be dropped rather than shipped as
labels that never learn anything.

## The four OpenLID-v3 extras

Genuine languages in OpenLID-v3 that FLORES-200 does not have, with their
OpenLID-v3 file size:

| Code | Language | OpenLID-v3 size |
|---|---|---:|
| `frp` | Arpitan (Franco-Provençal) | 0.5 MB |
| `ktu` | Kituba | 6.3 MB |
| `lat` | Latin | 6.6 MB |
| `zgh` | Standard Moroccan Tamazight | 0.7 MB |

The other OpenLID-v3 codes outside FLORES (`ara`, `cmn`, `ekk`, `fas`, `fil`,
`gug`) are aliases or varieties of labels we already have, and `zxx` is not a
language.

## Best-covered candidates

Ranked by number of independent sources, then bytes. Full table in
`reports/m0/language_inventory.csv`.

| Code | Language | Sources | OpenLID + MADLAD + Tatoeba |
|---|---|---|---:|
| `war` | Waray | 4 | 1.3 GB |
| `vec` | Venetian | 4 | 0.68 GB |
| `ceb` | Cebuano | 4 | 0.63 GB |
| `pap` | Papiamento | 4 | 0.58 GB |
| `ilo` | Iloko | 4 | 0.12 GB |
| `mai` | Maithili | 4 | 0.08 GB |
| `pag` | Pangasinan | 4 | 0.04 GB |
| `min` | Minangkabau | 4 | 0.03 GB |
| `ltg` | Latgalian | 4 | 0.02 GB |
| `ban` | Balinese | 4 | 0.01 GB |

Fifty-seven candidates have three or more sources, seventeen have two, fourteen
have one (mostly OpenLID only), and the four above have none.

## Reaching 200: the last eight

Eight more languages outside FLORES are available with Wikipedia and usually
Tatoeba; a few also have MADLAD:

| Code | Language | Wikipedia | Tatoeba | MADLAD |
|---|---|:--:|:--:|---:|
| `fy` | West Frisian | ✓ | – | 1.5 GB |
| `gsw` | Swiss German | – | ✓ | 14.6 GB |
| `stq` | Saterland Frisian | ✓ | ✓ | 88 MB |
| `rm` | Romansh | ✓ | – | 176 MB |
| `bar` | Bavarian | ✓ | ✓ | – |
| `nds` | Low German | ✓ | ✓ | – |
| `sco` | Scots | ✓ | ✓ | – |
| `hsb` | Upper Sorbian | ✓ | ✓ | – |
| `csb` | Kashubian | ✓ | ✓ | – |
| `zea` | Zeelandic | ✓ | ✓ | – |
| `frr` | North Frisian | ✓ | ✓ | – |
| `nap` | Neapolitan | ✓ | ✓ | – |
| `pms` | Piedmontese | ✓ | ✓ | – |
| `ext` | Extremaduran | ✓ | ✓ | – |
| `mwl` | Mirandese | ✓ | ✓ | – |
| `als` | Alemannic | ✓ | – | – |
| `li` | Limburgish | ✓ | – | – |
| `an` | Aragonese | ✓ | – | – |

## Decision

Three coherent targets:

- **192 languages**: all FLORES-trainable languages plus the four OpenLID-v3
  extras. Every label has at least one training source.
- **200 languages**: 192 plus eight of the table above. This adds mostly European
  minority languages, which broadens coverage but is unlikely to matter for
  support tickets.
- **188 languages**: FLORES only, no OpenLID-v3 extras.

**Decision (2026-12-05): build 188.** The four OpenLID-v3 extras and the ten
minority languages are deferred; every label in the 188 set has a FLORES training
source and the comparison with GlotLID restricted to the same 188 is clean.

Three labels need a source code that differs from the label: `bho` (Bhojpuri)
uses Wikipedia `bh`, `yue` (Cantonese) uses `zh-yue`, and `nb` (Norwegian
Bokmål) keeps `no`. The map in `data/flores188_map.json` stores these decisions
per label, and `prepare_multidomain_data.py` prefers them over its hardcoded 100
label table. `acm`, `ajp` and `apc` stayed in the declared set during M1 although only
Tatoeba supplied 41–165 rows; they were merged into `ar` on 2026-12-07, so the
shipped set is 185 (`data/languages-185.json`).

## Risks confirmed by the inventory

- **Four FLORES languages cannot be trained.** Drop or source them explicitly.
- **Fourteen candidates have one source**, mostly OpenLID-v3. They will behave like
  single-domain labels; expect cross-domain failures.
- **Tail size.** Some OpenLID-v3 files are under 1 MB (`frp` 0.5 MB, `zgh` 0.7 MB).
  At 20k rows per language, these labels are capped by the source, not by us.
- **Licensing.** Extending the corpus with OpenLID-v3 data for new languages is
  the same per-tag decision already recorded for the current 100; it needs an
  explicit note in `THIRD_PARTY_NOTICES.md` before M1.
