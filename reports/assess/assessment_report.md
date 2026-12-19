# Dataset Assessment Report — LJSpeech-1.1

- **Generated (UTC):** `2026-12-19T09:47:37.249558+00:00`
- **Language:** `en-US`
- **License:** `Public Domain`
- **Personal prototype / not client work:** `True`

## 1. Corpus Overview & Audio Integrity

| Metric | Value |
| --- | --- |
| Metadata entries | 13,100 |
| Assessed audio files | 13,100 |
| Missing / unreadable files | 0 / 0 |
| Total duration | 23.92 h (86,117.1 s) |
| Sample rates (Hz) | `{'22050': 13100}` |
| Channels | `{'1': 13100}` |
| Subtypes | `{'PCM_16': 13100}` |

## 2. Duration & Acoustic Quality Distributions

| Metric | min | p5 | median | mean | p95 | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duration (s) | 1.11 | 2.677 | 6.764 | 6.574 | 9.725 | 10.096 |
| RMS Loudness (dBFS) | -29.883 | -25.66 | -23.708 | -23.69 | -21.605 | -17.655 |
| LUFS (ITU-R BS.1770) | -30.358 | -25.247 | -23.259 | -23.23 | -21.122 | -17.769 |
| Silence ratio (<-40 dBFS) | 0.048 | 0.146 | 0.233 | 0.233 | 0.321 | 0.561 |
| Noise floor est. (dBFS) | -77.349 | -63.325 | -52.606 | -53.031 | -43.338 | -32.52 |
| SNR estimate (dB) | 14.858 | 24.058 | 33.159 | 33.619 | 44.064 | 58.298 |
| Spectral centroid (Hz) | 1201.625 | 2083.108 | 3409.87 | 3409.999 | 4746.336 | 6509.007 |

- **Clipping:** `10` utterances have peak >= threshold; `0` utterances have >0.5% clipped samples (max clip ratio: `3.7e-05`).
- **Duration outliers:** `0` shorter than `1.0s`, `0` longer than `12.0s`.

## 3. Transcript & Unicode Audit

| Metric | Value |
| --- | --- |
| Total / empty transcripts | 13,100 / 0 |
| Unique characters | 75 |
| Non-NFC Unicode lines | 0 |
| Control characters lines | 0 |
| Smart/special punctuation lines | 4 |
| Lines containing digits | 0 |
| Unknown/off-script char types | 0 |
| Duplicate normalized groups / extra utts | 10 / 26 |

- **Character set:** ` !"'(),-.:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyzàâèéêü’“”`
- **Unknown characters:** None detected.

## 4. Speaker Consistency

- **Unique speaker IDs (metadata):** `1` (`{'single_speaker': 13100}`)
- **Spectral centroid mean ± std (Hz):** `3410.0 ± 804.7` (CV = `0.236` — proxy for timbral consistency; note single-speaker corpora still vary with vowel/fricative content).
- **RMS loudness std (dB):** `1.244`

## 5. Audio–Text Alignment (ASR Round-Trip)

- **Model:** `faster-whisper (tiny.en, cpu/int8)`
- **Sampled utterances:** `100`
- **Mean / Median CER:** `0.0488` / `0.0`
- **Mean / Median WER:** `0.0734` / `0.0`
- **Utterances with WER > 0.25:** `9`

Top mismatches (audit manually — may include proper nouns or number spelling):

- `LJ048-0206` (WER=0.5): ref=`As the motorcade approached Elm Street` | asr=`as the motorcade approach down the street.`
- `LJ002-0250` (WER=0.375): ref=`Their conduct too was orderly on the whole.` | asr=`Their conduct too was orderly arm-a-hole.`
- `LJ036-0065` (WER=0.375): ref=`Oswald lived at ten twenty-six North Beckley.` | asr=`Oswald lived at 1026 North Beckley.`
- `LJ002-0225` (WER=0.35): ref=`The rentals of rooms and fees went to the warden, whose income was two thousand three hundred seventy-two pounds.` | asr=`The rentals of rooms and fees went to the warden, whose income was £2,372.`
- `LJ018-0378` (WER=0.333): ref=`In Newgate the 'Lennie' mutineers were extremely well behaved.` | asr=`In Newgate, the Lenny Mutant Nears were extremely well behaved.`

## 6. Recording Gaps & Recommendations

1. Inspect 26 duplicate normalized transcripts for potential memorization/leakage across train/eval splits.
2. Audit ASR round-trip mismatches (9 / 100 sampled had WER > 0.25; often proper nouns, archaic spellings, or text/audio drift).
3. Recording gaps typical of read audiobook corpora: minimal conversational prosody, questions/exclamations, modern numbers/currency/dates, URLs/acronyms, and modern loanwords. Include these explicitly in the evaluation listening sheet.
