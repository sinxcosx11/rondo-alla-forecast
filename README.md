# Rondo alla Forecast

**Google's time-series forecasting model tries to play Bach and Mozart.**

*by [sinxcosx11](https://github.com/sinxcosx11) and [Claude](https://claude.ai)*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sinxcosx11/rondo-alla-forecast/blob/main/rondo_alla_forecast.ipynb)

What happens when you give a famous melody to a **time-series forecasting model** and ask it to play the rest?

[TimesFM 3.0](https://github.com/google-research/timesfm) is Google's foundation model for forecasting: give it the past of any series and it predicts the future, zero-shot. A melody is a series too (one pitch per 16th note). So here it gets the first part of Bach and Mozart pieces and "composes" the continuation. Mostly it fails in funny ways. Once, it gets surprisingly close. Turn the sound on and press play: Mozart plays the Rondo alla Turca refrain three times, then TimesFM hears it twice and plays the third time itself.

https://github.com/user-attachments/assets/44de5286-3d81-41bd-8ad5-4ccd3e0f6fe5

## Listen first

**After 64 bars, Mozart brings the opening theme back. TimesFM doesn't remember it**, and its forecast melts into a slow chromatic staircase. The piano-roll trick fixes the wrong notes but still picks the wrong section:

https://github.com/user-attachments/assets/85f1dea1-6573-4770-a2de-49f4c65dc930

**Bach**: the C-major Prelude keeps its arpeggio but loses its harmony, and the Minuet in G gets stuck on a single note:

https://github.com/user-attachments/assets/0265691f-553b-47c7-a034-8638fbf88650

The individual clips are in [`audio/`](audio). Each starts with a few bars of the original, then the model takes over at the given second:

| clip | what to listen for | TimesFM from |
|---|---|---|
| [`mozart_refrain_x3_original`](audio/mozart_refrain_x3_original.mp3) / [`…_timesfm_pianoroll`](audio/mozart_refrain_x3_timesfm_pianoroll.mp3) | Rondo alla Turca refrain heard twice, TimesFM plays the third time. Hard to tell apart in places. | 15.2 s |
| [`mozart_theme_return_original`](audio/mozart_theme_return_original.mp3) / [`…_timesfm_chromatic`](audio/mozart_theme_return_timesfm_chromatic.mp3) | After 64 bars Mozart brings the theme back. TimesFM climbs a slow chromatic staircase over Mozart's real left hand. | 3.8 s |
| [`…_timesfm_pianoroll`](audio/mozart_theme_return_timesfm_pianoroll.mp3) | Same moment with the piano-roll trick: no wrong notes any more, but it plays the refrain instead of the theme. | 3.8 s |
| [`bach_prelude_original`](audio/bach_prelude_original.mp3) / [`…_timesfm`](audio/bach_prelude_timesfm.mp3) | C-major Prelude: the arpeggio shape survives, the harmony drifts chromatically. | 7.3 s |
| [`minuet_timesfm_stuck_on_A4`](audio/minuet_timesfm_stuck_on_A4.mp3) | Minuet in G: the given half ends on a long A4, and TimesFM keeps holding A4 for eight bars. | 6.0 s |
| [`minuet_AA_original`](audio/minuet_AA_original.mp3) / [`…_timesfm`](audio/minuet_AA_timesfm.mp3) | The first phrase played twice: TimesFM tries a third go, like humming it from memory, slightly off. | 6.0 s |

## Results

Score = % of grid steps (16th or 8th notes) where TimesFM plays the same pitch as the composer.

**Bach**, first half given, second half composed:

| piece | same pitch | distinct pitches TimesFM used |
|---|---|---|
| Prelude in C, BWV 846 | 12 % | 11 |
| Minuet in G, BWV Anh. 114 (Petzold) | 12 % | 1 (stuck on A4) |
| *Wachet auf*, BWV 140.7, soprano | 13 % | 3 |
| Minuet, first phrase given twice | 56 % vs. the phrase it heard (40 % vs. what actually follows) | 13 |

**Mozart, Rondo alla Turca** (K. 331/iii):

| experiment | one number per step | two hands | piano roll | repeat last bar | perfect memory* |
|---|---|---|---|---|---|
| 8 bars given → bars 9–16 | 0 % | 22 % | 9 % | 25 % | 39 % |
| 64 bars given → theme comes back (65–88) | 7 % | 8 % | 8 % | 9 % | **99 %** |
| 88 bars given → refrain comes back (89–96) | 14 % | 17 % | **47 %** | 33 % | 53 % |
| 104 bars given → coda | 7 % | 7 % | 23 % | 41 % | 54 % |
| refrain given twice in a row → third time | 53 % | | **83 %** | | |
| bars 1–56 given (refrain heard once, 24 bars ago) → 57–64 | 25 % | | 23 % | | |

\* best possible score from copying some earlier stretch of the piece: an upper bound for "remembering".

![Rondo alla Turca refrain: heard twice, TimesFM plays it a third time](figures/refrain_x3.png)

![Theme return: one number per step vs piano roll](figures/theme_return.png)

## What's going on

* **Pitch is treated as a quantity, not a category.** TimesFM forecasts a distribution and we take the median. When the next note could be A or C, the median lands in between, so rounded to semitones it becomes a chromatic slide. For the model, A4 → Bb4 is a tiny error. For the ear it is a wrong note.
* **No long-range copying.** Music is built on repeats. Copying from 64 bars back would get the theme return 99 % right, while TimesFM gets 7 %. It continues a pattern only when the repetition is *immediately* before it.
* **The piano-roll trick** feeds the melody as one 0/1 channel per pitch: 22 channels, and TimesFM 3.0 takes up to 32 variates at once. At each step we play the strongest channel. Each channel is then a rhythm, which a time-series model handles well: the chromatic mush disappears and the refrain test jumps from 53 % to 83 %. The model still cannot tell which section of the form comes next.

A model with memory for repeats is the right tool for composing, for example a symbolic music transformer or a text LLM reading ABC notation. This repo shows what a pure forecaster does with music.

## Run it

Click **Open in Colab** above and pick a GPU runtime. Or run it locally with Python ≥ 3.10:

```bash
pip install "timesfm[torch]==3.0.2" music21
jupyter notebook rondo_alla_forecast.ipynb
```

The notebook downloads the TimesFM 3.0 weights (~1.3 GB) from Hugging Face, reproduces every number above, writes the audio to `outputs/` and redraws `figures/`. In Colab it fetches the MIDI file from this repo by itself. On a Colab GPU it takes a few minutes. On CPU it is slower. `ffmpeg` is optional: without it the clips are saved as `.wav`. Set `SHOW_AUDIO = True` to get players inside the notebook.

```
rondo_alla_forecast.ipynb   the whole experiment
audio/                   the listening samples above
data/                    Rondo alla Turca MIDI (public domain)
figures/                 piano-roll plots
```

## Authors

* **[sinxcosx11](https://github.com/sinxcosx11)**: idea and direction. Picked the pieces, brought the Mozart score, suggested starting from the refrain, and did the listening.
* **[Claude](https://claude.ai)** (Anthropic, Claude Opus 5.5): wrote the code, ran the experiments in Colab, made the figures and videos, and wrote this README.

## Credits

* **TimesFM 3.0** by Google Research: [code](https://github.com/google-research/timesfm) under Apache-2.0. The 3.0 [weights](https://huggingface.co/google/timesfm-3.0-pytorch) are under a separate non-commercial license. They are not included here, and the notebook downloads them.
* **Rondo alla Turca MIDI**: [Mutopia Project](https://www.ibiblio.org/mutopia/cgibin/piece-info.cgi?id=108), typeset by Rune Zedeler, public domain.
* **Bach scores**: the [music21](https://github.com/cuthbertLab/music21) corpus. The Minuet in G was typed in by hand.
* Audio comes from a small additive synth in the notebook, with no samples or soundfonts.

The code in this repository is under the [MIT License](LICENSE).
