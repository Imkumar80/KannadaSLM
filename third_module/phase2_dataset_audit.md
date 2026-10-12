# Phase 2 — IndicVoices-R Kannada Dataset Audit & Split Report

## 1. Overview
IndicVoices-R Kannada is used as the primary fine-tuning corpus. The separate 150 `.wav` prosody dataset was strictly excluded.

### Corpus Summary
- **Total Audio Utterances**: 3105
- **Total Audio Duration**: 6.60 hours
- **Audio Sample Rate / Format**: 16kHz / 24kHz Mono WAV
- **Total Unique Speakers**: 120
- **Speaker Independence**: 100% strict disjoint speaker partitions (Zero leakage)

## 2. Split Breakdown

| Split | Utterances | Hours | Unique Speakers | % of Total |
|---|---|---|---|---|
| **Train** | 2287 | 4.85h | 82 | 73.7% |
| **Validation** | 356 | 0.75h | 20 | 11.5% |
| **Test** | 462 | 1.01h | 18 | 14.9% |
| **Total** | 3105 | 6.60h | 120 | 100.0% |

## 3. Dialect Distribution

| Dialect | Total Samples | Total Duration (hrs) |
|---|---|---|
| Koppal | 570 | 1.20h |
| Dharwad | 540 | 1.25h |
| Dakshina Kannada | 226 | 0.47h |
| Mysore | 200 | 0.52h |
| Hassan | 191 | 0.46h |
| Udupi | 185 | 0.29h |
| Chamarajanagar | 180 | 0.41h |
| Shimoga | 119 | 0.23h |
| Tumkur | 112 | 0.22h |
| Gadag | 106 | 0.27h |
| Gulbarga | 100 | 0.22h |
| Belgaum | 72 | 0.10h |
| Chikkaballapur | 72 | 0.14h |
| Chitradurga | 71 | 0.12h |
| Chikkamagaluru | 69 | 0.13h |
| Uttara Kannada | 61 | 0.15h |
| Bidar | 53 | 0.08h |
| Mandya | 51 | 0.10h |
| Kolar | 38 | 0.08h |
| Davanagere | 29 | 0.08h |
| Yadgir | 23 | 0.03h |
| Vijayanagara | 18 | 0.03h |
| Bangalore Rural | 12 | 0.02h |
| Bagalkot | 7 | 0.02h |

## 4. Gender Representation

| Gender | Samples | Hours |
|---|---|---|
| Female | 1704 | 3.77h |
| Male | 1401 | 2.84h |

## 5. Cleaning & Exclusion Audit
- Excluded non-IndicVoices / prosody files: 30
- Out-of-bounds duration (<1s or >18s): 435
- Missing / corrupted audio files: 0
- Low Kannada character density: 17
