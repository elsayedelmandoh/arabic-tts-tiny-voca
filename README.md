# egyptian-tts-tiny-voca

Egyptian Arabic and MSA text to speech that runs on the CPU: no GPU, and no
internet at speech time. It wraps [`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching)
(4.54M parameters, Apache-2.0) and runs its ONNX graph through ONNX Runtime, so a
sentence like `اجتماع الـ team سيكون غدا على Zoom` - Arabic with English words
inside it - comes out as 24 kHz speech in a male and a female voice, about 18 MB
of weights.


## Try it in the browser
**[egyptian-tts-tiny-voca on Hugging Face Spaces](https://huggingface.co/spaces/elsayedelmandoh/egyptian-tts-tiny-voca)** -
type a sentence and hear it, nothing to install. It runs this same ONNX graph on
a free CPU Space and loads the weights from
[`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching)
at startup.

Arabic with English words inside it, male voice:

![The Space with the sentence اجتماع الـ team سيكون غدا على Zoom, and the generated audio](https://github.com/user-attachments/assets/ea0d5d73-8244-4827-82da-f1a273b4803a)

Egyptian Arabic with English words, female voice:

![The Space reading an Egyptian Arabic sentence with the words model and English in it](https://github.com/user-attachments/assets/5c831972-0968-416a-b2ba-812e5aab229a)

## Table of Contents
* [Overview](#overview)
* [Try it in the browser](#try-it-in-the-browser)
* [Key Features](#key-features)
* [How it works](#how-it-works)
* [Results](#results)
  - [Evaluation](#evaluation)
  - [Quality](#quality)
  - [Screenshots](#screenshots)
  - [Samples](#samples)
* [Limits](#limits)
* [Setup](#setup)
  - [0. Prerequisites](#0-prerequisites)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Create the Environment](#2-create-the-environment)
  - [3. Environment Variables](#3-environment-variables)
  - [4. Usage](#4-usage)
* [Project Structure](#project-structure)
* [Contributing](#contributing)
* [Credits](#credits)
* [Licence](#licence)
* [Author](#author)


## Overview
* **Problem:** Arabic text to speech usually means a GPU, a PyTorch stack and a
  service round trip, and small Arabic models that read English words inside an
  Arabic sentence are rare. The model's own ONNX path still imports PyTorch.
* **Goal:** the two voices of `tiny-voca-arabic-code-switching` on one CPU core,
  offline after the first download, from a web page, a command line or Python.
* **Solution:** the ONNX graph driven by the model's own text front end, imported
  without PyTorch, with the text split into sentences so audio starts before the
  paragraph is finished.
* **Results:** 5.5x to 15x real time for a new sentence on one virtual core, and
  33x to 41x for the graph alone. The front end, not the model, is the
  bottleneck. Details in [Results](#results).
* **Status:** runs end to end on CPU today. The six sample clips are linked from
  [Samples](#samples); they are the WAV files in `docs/results/`.


## Key Features
* **CPU only, offline after the first run:** ONNX Runtime, no `import torch`, and
  about 23 MB of model files fetched once from Hugging Face.
* **Code-switching:** English words inside an Arabic sentence are read in the
  same sentence, through the model's dizione front end.
* **Two voices at 24 kHz:** `arcs_male` and `arcs_female`, 4.54M parameters,
  about 18 MB of weights.
* **Three entry points:** a local web page with a JSON API in the standard
  library only, `python -m src.tiny_voca_tts`, and `TinyVocaONNX` in Python.
* **Timing on every call:** audio seconds, realtime factor and time to first
  audio are returned with the audio.
* **A cache for repeated phrases:** `TINY_VOCA_DIACRITIZED` holds
  pre-diacritized text and skips CATT entirely.


## How it works
1. **Front end, without PyTorch:** `src/tiny_voca_tts/frontend.py` registers a stub
   `tiny_voca` module whose `__path__` points at the downloaded source, so only
   the model's text front end is imported. Numbers become Arabic words, Arabic
   runs go through CATT diacritization and MSA rules, and English runs go through
   dizione (CMUdict plus a small G2P).
2. **Sentence by sentence:** `src/tiny_voca_tts/engine.py` splits the text into
   sentences, phonemizes and synthesizes each one on its own, and concatenates
   the audio, the same way the reference `speak_text` does it. That is why the
   first audio of the four-sentence paragraph arrives in 0.27 s.
3. **ONNX Runtime:** the phoneme ids go through `onnx/model.onnx` and 24 kHz
   audio comes out, with the timings of the call alongside it.

**Why this shape:** the model card's ONNX snippet imports the `tiny_voca` package,
whose `__init__` pulls in PyTorch, so the stub module is what keeps the install
small and the graph runnable on a CPU-only box.

**Parameters:** `voice` (`arcs_male` or `arcs_female`), `speed`, `threads` (1 by
default) and the `TINY_VOCA_DIACRITIZED` cache; they live in
`src/tiny_voca_tts/engine.py` and are exposed by `src/tiny_voca_tts/cli.py`.


## Results

One thread of one virtual CPU: Intel Xeon Platinum 8375C at 2.90 GHz, 1 core
visible, 1 GB of RAM, ONNX Runtime 1.23.2, Python 3.10, `arcs_male`, speed 1.0.
Median of 5 runs per text. Model and front end load in **0.42 s** (that includes
building the CATT diacritizer).

| text | chars | audio | new text | RTF | same text again | RTF | graph only | RTF |
|---|---|---|---|---|---|---|---|---|
| MSA | 94 | 7.69 s | 0.95 s | 8.1x | 0.20 s | 38.9x | 0.197 s | 39.1x |
| code-switching | 93 | 6.96 s | 0.74 s | 9.4x | 0.21 s | 33.2x | 0.208 s | 33.4x |
| support reply | 89 | 6.50 s | 0.44 s | 14.8x | 0.18 s | 36.8x | 0.175 s | 37.1x |
| Egyptian | 68 | 5.86 s | 1.07 s | 5.5x | 0.16 s | 36.9x | 0.158 s | 37.1x |
| paragraph (4 sentences) | 290 | 26.52 s | 2.63 s | 10.1x | 0.79 s | 33.4x | 0.789 s | 33.6x |

"RTF" is audio seconds per second of work, so higher is faster. "New text" is the
number that matters in use: the diacritizer cache is empty and the call pays the
full front end. "Same text again" repeats the sentence with the cache warm, and
"graph only" is the ONNX speech model alone. Time to first audio for the
four-sentence paragraph is 0.27 s, because the text is read sentence by sentence.

### Evaluation

The table above is the evaluation: realtime factor per text, on the hardware and
versions named with it, median of 5 runs. The raw run behind it is committed at
[`benchmarks/results.json`](benchmarks/results.json): the CPU, the ONNX Runtime
and Python versions, and every median per text, so the numbers can be checked
without re-running anything. Reproduce them with:

```bash
python src/scripts/benchmark.py
```

**On the model author's ">90x real time on one CPU thread" claim: I could not
reproduce it.** The speech graph alone runs at 33x to 41x here, and a new sentence
end to end runs at 5.5x to 15x. That is a factor of 2.5 below the claim. Two
likely reasons: this box has one shared virtual core rather than a desktop core,
and the claim is about the graph, not about the front end, which is most of the
wall time. On a normal desktop CPU with four cores the number would be higher;
I did not measure one.

The front end, not the model, is the bottleneck: the CATT diacritizer takes 0.2 s
to 0.35 s per phrase, and that is 70-80% of the time for a new sentence. If you
need to serve the same phrases repeatedly, the model's front end accepts a
pre-diacritized cache file (`TINY_VOCA_DIACRITIZED`, JSONL of `{"p": ..., "d": ...}`),
which skips CATT entirely.

### Quality

Intelligibility is checked by round trip. Every sample was transcribed back with
a speech recogniser, and the transcript sits beside the text that produced it in
the [Samples](#samples) table. The transcripts come back as the same words,
including the English ones written in Arabic script (`team` as التيم, `meeting`
as الميتينغ). No word error rate was computed and no reference corpus was used,
so read this as a check that the audio is speech in the right words, not as a
scored benchmark. The one clear miss: in sample 06 the female voice reads `إزيك`
as `اسمع`.

### Screenshots

![the web page after generating audio](docs/app.png)
*Caption: the local page after generating the code-switching sentence: voice and speed controls, the player, and the timing of that call (6.96 s of audio, generated in 1.12 s).*

### Samples

GitHub does not render inline audio or video in a README, so every clip below is
a link that opens the file, not a player. Each one is the same 24 kHz PCM `.wav`
in `docs/results/`, generated by this code from
`oddadmix/tiny-voca-arabic-code-switching` on the machine described above. Each
was also transcribed back with a speech recogniser as a check that it is
intelligible speech and not noise; the transcript is in the table at the end.

**01 - plain MSA, no English - male voice**

* text: مرحبا بكم في نشرة الأخبار. يشهد الطقس اليوم ارتفاعا في درجات الحرارة، مع رياح خفيفة في المساء.
* shows: plain MSA, no English
* clip: [docs/results/01_msa_male.wav](docs/results/01_msa_male.wav)

**02 - MSA with English words inside the sentence - male voice**

* text: اجتماع الـ team سيكون غدا الساعة العاشرة على Zoom، فلا تنس مراجعة الـ slides قبل الـ meeting.
* shows: MSA with English words in the sentence
* clip: [docs/results/02_code_switch_male.wav](docs/results/02_code_switch_male.wav)

**03 - Egyptian dialect written as spoken, read with MSA rules - male voice**

* text: إزيك يا صاحبي، أنا رايح الشغل دلوقتي وهكلمك أول ما أوصل إن شاء الله.
* shows: Egyptian dialect, written as spoken
* clip: [docs/results/03_egyptian_male.wav](docs/results/03_egyptian_male.wav)

**04 - the same code-switching sentence in the female voice**

* text: اجتماع الـ team سيكون غدا الساعة العاشرة على Zoom، فلا تنس مراجعة الـ slides قبل الـ meeting.
* shows: the second voice
* clip: [docs/results/04_code_switch_female.wav](docs/results/04_code_switch_female.wav)

**05 - the same MSA sentence in the female voice**

* text: مرحبا بكم في نشرة الأخبار. يشهد الطقس اليوم ارتفاعا في درجات الحرارة، مع رياح خفيفة في المساء.
* shows: the second voice
* clip: [docs/results/05_msa_female.wav](docs/results/05_msa_female.wav)

**06 - the same dialect sentence in the female voice**

* text: إزيك يا صاحبي، أنا رايح الشغل دلوقتي وهكلمك أول ما أوصل إن شاء الله.
* shows: the second voice
* clip: [docs/results/06_egyptian_female.wav](docs/results/06_egyptian_female.wav)

| file | voice | text | what it shows | transcript |
|---|---|---|---|---|
| [01_msa_male.wav](docs/results/01_msa_male.wav) | male | مرحبا بكم في نشرة الأخبار. يشهد الطقس اليوم ارتفاعا في درجات الحرارة، مع رياح خفيفة في المساء. | plain MSA, no English | مرحباً بكم في نشرة الأخبار. يشهد الطقس اليوم ارتفاعاً في درجات الحرارة، مع رياح خفيفة في المساء. |
| [02_code_switch_male.wav](docs/results/02_code_switch_male.wav) | male | اجتماع الـ team سيكون غدا الساعة العاشرة على Zoom، فلا تنس مراجعة الـ slides قبل الـ meeting. | MSA with English words in the sentence | اجتماع التيم سيكون غدا الساعة العاشرة على زوم، فلا تنسى مراجعة السلايدز قبل الميتينغ. |
| [03_egyptian_male.wav](docs/results/03_egyptian_male.wav) | male | إزيك يا صاحبي، أنا رايح الشغل دلوقتي وهكلمك أول ما أوصل إن شاء الله. | Egyptian dialect, written as spoken | إزيك يا صاحبي؟ أنا رايح الشغل دلوقتي وهكلمك أول ما أوصل إن شاء الله. |
| [04_code_switch_female.wav](docs/results/04_code_switch_female.wav) | female | same as 02 | the second voice | اجتماع التيم سيكون غدا الساعة العاشرة على زوم، فلا تنسى مراجعة السلايدز قبل الميتينج. |
| [05_msa_female.wav](docs/results/05_msa_female.wav) | female | same as 01 | the second voice | مرحباً بكم في نشرة الأخبار. يشهد الطقس اليوم ارتفاعاً في درجات الحرارة، مع رياح خفيفة في المساء. |
| [06_egyptian_female.wav](docs/results/06_egyptian_female.wav) | female | same as 03 | the second voice | اسمع يا صاحبي، أنا رايح الشغل دلوقتي وهكلمك أول ما أوصل إن شاء الله. |

Two things the samples show about the model, and neither is a bug in this code:

- **English words are spoken with an Arabic accent.** "team" comes out as التيم and
  "meeting" as الميتينغ, which is what the model card says it does. The recogniser
  writes them back in Arabic script, so it hears them the same way.
- **The Egyptian sentence is read with MSA rules.** The model was trained on MSA, so
  the words are right but the vowels and stress are not Egyptian, and the female
  voice misread `إزيك` as `اسمع` in 06. Treat the dialect sample as the model's
  limit, not as a dedicated Egyptian voice model.

`docs/results/manifest.json` holds the exact text, voice and timings for each file.

## Limits

From the model card, confirmed while building this:

- **Egyptian text is read with MSA vowels:** there is no dedicated Egyptian voice
  model yet. See sample 03.
- **English is spoken with an Arabic accent**, and long all-English sentences are
  outside what it was trained on.
- **Diacritization is a guess.** CATT sometimes picks the wrong reading of an
  unvowelled word. Adding the vowel marks yourself fixes it, and that is the
  cheapest quality win.
- **Both voices are synthetic**, and pauses run about 15% longer than the training
  recordings (up to 28% for the male voice on the model's validation set).
- One sentence per model call, 512 phonemes and 3000 frames (about 32 s of audio)
  at most; this code splits longer text automatically.
- Numbers are read in Arabic words except inside English names (`iPhone 15`, `5G`).


## Setup

### 0. Prerequisites
Before running this project, ensure you have the following installed:
* [Git](https://git-scm.com/)
* Python 3.10 or newer, with `pip`
* A CPU; no GPU is used. About 1 GB of RAM was enough for the measurements below.
* No API keys. The model files download on the first run.

### 1. Clone the Repository
```bash
git clone https://github.com/elsayedelmandoh/egyptian-tts-tiny-voca
cd egyptian-tts-tiny-voca
```

### 2. Create the Environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Variables
None are required. The first run downloads about 23 MB of model files from
Hugging Face into `models/tiny-voca-arabic-code-switching/`; after that it works
offline. The one optional variable is `TINY_VOCA_DIACRITIZED`, a JSONL file of
pre-diacritized phrases (`{"p": ..., "d": ...}`) that skips the CATT
diacritizer.

### 4. Usage

Web page:

```bash
python src/app.py                  # then open http://127.0.0.1:8000
```

Command line:

```bash
python -m src.tiny_voca_tts --text "اجتماع الـ team سيكون غدا على Zoom." --out out.wav
python -m src.tiny_voca_tts --text-file script.txt --out script.wav --voice arcs_female --speed 1.1 --json
```

On the command line there are two more knobs on top of voice and speed:
`--pitch-shift` adds to the log F0 of every frame (`0.058` is about a semitone
up, a negative number goes down) and `--pitch-range` scales how far the pitch
moves around it (`1.0` is what the model predicts, `0.8` flattens it). Both
default to off, so every sample and every number in this README was made with
neither.

Python:

```python
from src.tiny_voca_tts import TinyVocaONNX

engine = TinyVocaONNX()                       # threads=1 by default
result = engine.synthesize("أهلا بك! تم تأكيد الـ order.", voice="arcs_male")
print(result.audio_seconds, result.realtime_factor, result.first_audio_seconds)
```

`result.audio` is a float32 numpy array at `result.sample_rate`. Write it with
`soundfile.write(path, result.audio, result.sample_rate)`.


## Project Structure

```
src/app.py                     web page and JSON API, standard library only
src/web/index.html             the page
src/tiny_voca_tts/engine.py    ONNX session, sentence splitting, timing
src/tiny_voca_tts/frontend.py  the torch-free front end import
src/tiny_voca_tts/assets.py    downloads the model files
src/tiny_voca_tts/cli.py       python -m src.tiny_voca_tts
src/scripts/benchmark.py       the table above
src/scripts/make_samples.py    regenerates docs/results/
benchmarks/results.json        the raw numbers behind the table
tests/                         pytest tests that need no model download
docs/results/                  the sample WAV files and manifest.json
```


## Contributing

Contributions are welcome. Fork the repository, create a branch for your change
(`git checkout -b feature/my-new-feature`), commit with a clear message, push to
your fork and open a pull request.


## Credits

The speech model, its training data and the author's demo are Ahmed Wasfy's
(oddadmix), Apache-2.0:

- model: https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching
- dataset: https://huggingface.co/datasets/oddadmix/tiny-voca-arabic-code-switching-dataset
- demo space: https://huggingface.co/spaces/oddadmix/tiny-voca-arabic-code-switching
- author: Ahmed Wasfy (oddadmix), post: https://ae.linkedin.com/posts/ahmedwasfy_arabicai-tts-speechsynthesis-activity-7534248754854506496-fdWi


## Licence

This repo's code is MIT. The model, its ONNX graph and its front end are
Apache-2.0 by Ahmed Wasfy; see [NOTICE](NOTICE) for the full list of credits.


## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
