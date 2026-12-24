# Wake word aligners

Where the wake word ends, for `src/hassmic/wakealign.c` (issues #72, #79). `<word>-<locale>.wa` is one wake word in
one spoken language: its pronunciations as a graph of phones, and which Gaussian mixtures (GMMs) of its acoustic model
those phones use. The GMMs are in `<acoustic model>.was` (`german_mfa.was`, `english_mfa.was`, ...), once for every
word of that model, cut out of one of the Montreal Forced Aligner's acoustic models. `main.c` `align_resolve` picks a
word file by wake word and the language spoken; en-CA, en-AU and fr-CA use en-US's, en-GB's and fr-FR's (the same
models and dictionary). They ship next to hassmic in every bundle (`scripts/bundle.sh`): 2.5 MB, and `wordend.wae` 0.7 MB.

`wordend.wae` is something else: a small neural network that finds the end of the wake word in a spectrogram. It's one
file for every wake word in English, German, French and Spanish (`src/hassmic/wordend.c`; `tools/wakealign/wordend.py` has
the format and the same thing in numpy). In those languages the aligner only runs if the network's answer is nowhere near.
How it was made and tested: [`docs/wake-word-network.md`](../docs/wake-word-network.md). **It has a different licence, see
below.**

Made by `tools/wakealign/build.sh wakealign [ID ...]` (MFA 3.4.3 from conda-forge; how in the script's header).

## Licence of the aligners (`.wa`, `.was`)

Derived from the [Montreal Forced Aligner's pretrained models](https://mfa-models.readthedocs.io) by Michael
McAuliffe et al., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These files are under the
same licence (not the project's MIT licence).

Used:

| Locales | Acoustic model | Dictionary | G2P model |
|---|---|---|---|
| de-DE | german_mfa 3.0.0 | german_mfa | german_mfa |
| en-US (en-CA) | english_mfa 3.1.0 | english_us_mfa | english_us_mfa |
| en-GB (en-AU) | english_mfa 3.1.0 | english_uk_mfa | english_uk_mfa |
| en-IN | english_mfa 3.1.0 | english_india_mfa | english_india_mfa |
| fr-FR (fr-CA) | french_mfa 3.0.0 | french_mfa | french_mfa |
| es-ES | spanish_mfa 3.2.0 | spanish_spain_mfa | spanish_spain_mfa |
| es-MX | spanish_mfa 3.2.0 | spanish_latin_america_mfa | spanish_latin_america_mfa |
| ja-JP | japanese_mfa 3.0 | japanese_mfa | japanese_katakana_mfa |

`alexa-en-GB.wa` is made with en-US's dictionary and G2P model (so it is byte for byte `alexa-en-US.wa`): with
english_uk_mfa's "a l ɛ ɡ z", without the last vowel, the word's end came early for British and Australian voices
(PR #312, `tools/wakealign/build.sh` `models`).

`okay_nabu`, `hey_jarvis` and `hey_mycroft` (microWakeWord's) are in en-US and de-DE; the firmware's own "alexa" uses
`alexa-en-US.wa`.

Changes made: only the Gaussian mixtures, decision tree leaves, transitions and LDA the wake words' phones (in their
contexts), silence and `spn` need are kept; each mixture is cut to its 16 heaviest Gaussians (weights renormalised),
means and variances stored as float16, once per acoustic model; the pronunciations (up to three from the dictionary,
else the G2P model's two best) are stored as phone sequences.

## Licence of the network (`.wae`)

`wordend.wae` is **for non-commercial use only**: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
That's not the project's MIT licence and not the aligners' CC BY 4.0. Some of the speech it was trained on
is non-commercial, and one set is share-alike, so it has the strictest of those licences. There are no recordings in the
file. What it was trained on:

| Speech | Licence |
|---|---|
| this project's corpus (`testdata/corpus`), its English clips | CC BY-NC 4.0 |
| University of Rochester Smart Speaker Command Dataset (DiPassio et al., WASPAA 2023), 7 people | CC BY 4.0 |
| [SLURP](https://github.com/pswietojanski/slurp) (Bastianelli et al., EMNLP 2020), 144 clips | audio CC BY-NC 4.0 |
| [Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE), German and French, 107 clips | CC BY-NC-SA 4.0 |
| made with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), English | model Apache 2.0 |
| made with [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice), German, French and Spanish, voices designed from a description | weights CC BY-NC |
| made with [Piper](https://huggingface.co/rhasspy/piper-voices), German, French and Spanish | voices MIT as a collection, some with terms of their own |

Rooms and noises: [OpenSLR 28](https://www.openslr.org/28/) (Apache 2.0). The words' times came from the Montreal Forced
Aligner's models (CC BY 4.0, above).
