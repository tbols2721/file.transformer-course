# Day 0: Speech to text on the DGX Spark

> **Level:** 101 → 301. Assumes a terminal, files, and basic Python; defines the audio and recognition vocabulary as it appears.
> **Goal:** Build, inspect, measure, and maintain a URL → audio → timestamped transcript pipeline. Learn what its text and timings can justify, and how to investigate failures.
> **Code:** [`whisper_transcribe.py`](../code/nvidia/whisper_transcribe.py), its [offline tests](../code/nvidia/test_whisper_transcribe.py), and [audio/benchmark helpers](../code/nvidia/whisper/).
> **Time:** Approximately 6–8 hours of study and exercises, plus downloads and your own recordings. This is a study estimate, not measured completion time.

Evidence date: 2026-10-06 in America/Chicago. The machine was Linux `example-gpu-host`, aarch64, NVIDIA GB10, driver 595.91.07. The project Python reported torch `2.14.1+cu130`. Commands marked **[run on the Spark]** have receipts under `runs/whisper` (local/historical artifact omitted). **[from docs]** identifies an external source. **[expected] (unverified)** identifies a procedure or result that was not executed. An example containing a placeholder is a template, not evidence of a successful download.

The measured ASR examples in S.2–S.7 use **original synthetic speech**, generated locally with FFmpeg's Flite filter, so that every pasted number can be reproduced from a fresh clone without copyrighted audio. The 25 Karpathy lectures were then transcribed in a separate batch run of the S.8 script on the same machine (2026-10-06/07, `turbo`, one lecture per GPU-lock acquisition); its totals are in S.7 and S.10 and its per-lecture table in `runs/whisper/BATCH_SUMMARY.md` (local/historical artifact omitted). The transcripts are private study copies under `courses/karpathy/NN_*/transcript.md`. Lecture accuracy (word error rate against a reference) and the caption comparison remain **(unverified)**: the caption endpoint returned HTTP 429 and no human reference exists. This boundary matters when reading the result tables: a functioning pipeline, a completed corpus, and a measured accuracy are three different deliverables, and this lesson has the first two.

---

## S.1 What you are building

> **Mental model**
> A transcript is a chain of transformations with an evidence trail. Keep the input and the intermediate timestamps so that a plausible sentence can be checked against what was actually spoken.

A YouTube URL is an address, not an audio signal. A downloader resolves that address into metadata and media streams. A media tool saves or decodes the audio stream. A recognizer turns numeric audio features into tokens. A renderer turns tokens and time intervals into readable text. The useful final product is therefore more than a Markdown file: it includes a source identity, an audio identity, recognition settings, segment timing, and a record of the run.

Here is the one-page map. Follow it from left to right when building the pipeline; follow it from right to left when diagnosing an implausible sentence.

```text
URL / supplied recording
    │ S.4: source identity, permission, formats, download archive
    ▼
audio file: encoded samples plus container metadata
    │ S.2–S.3: inspect, decode, resample, mix channels, preserve source
    ▼
mono waveform at the model's sampling rate
    │ S.2: windowed Fourier transform → mel filters → log scaling
    ▼
log-mel features
    │ S.5–S.7: encoder, decoder, task tokens, decoding and alignment
    ▼
text segments with start/end times
    │ S.8: atomic files, locks, completion records, metrics
    ▼
JSON + VTT + transcript.md
    │ S.9: human review, retrieval, summaries, subtitles
    ▼
a useful study artifact with a traceable source
```

The audio file belongs outside the course repository. The default batch location is `~/data/karpathy_audio/<video-id>.m4a`. Model weights are also separate from lesson prose. Whisper normally uses `~/.cache/whisper` (or `$XDG_CACHE_HOME/whisper` when that variable is set) [[from docs]](https://github.com/openai/whisper/blob/main/whisper/__init__.py); the author's benchmark kept its checkpoints in `runs/whisper/model-cache`, and your run of `benchmark.py` keeps them in `work/day0/whisper/model-cache`, so downloaded checkpoints and measurements stay together. The measured synthetic recordings lived under `runs/whisper/audio` on the Spark; only their text receipts are tracked there, not the WAV files. When you run `audio_lab.py` yourself it writes its recordings to `work/day0/whisper/audio`. Do not add large audio or checkpoint files to version control when synchronizing this working copy back to the repository.

A **video ID** is the stable identifier extracted from the URL. A title is a poor filename: titles change, collide, contain punctuation, and may contain characters with meaning to the shell. The batch reads the first supported YouTube link in each numbered folder's README and constructs a canonical watch URL. It never takes a title from the network and executes it as a command.

A **segment** is a piece of recognized text with a start and end time. It is not necessarily one sentence. A **paragraph** in the generated Markdown groups segments whose starts fall in the same approximately minute-long source-time interval. A **cue** in a subtitle file is the text to display over a time interval. These are different units. Changing paragraph layout should not change raw segment timestamps, and changing subtitle line wrapping should not silently rewrite the transcript's words.

The program writes three outputs. JSON preserves recognition detail, including segment diagnostics and provenance. VTT preserves timed cues for compatible players. Markdown is convenient for reading and searching. A fourth file, `<id>.complete.json`, contains hashes of the three outputs and the audio. This completion record is what makes a resumed run meaningful. An old `transcript.md`, a placeholder, or a file containing `[00:` does not prove that the requested model finished successfully.

Why preserve three representations? Suppose a summary says the lecturer recommends increasing a learning rate, but the audio says decreasing it. The Markdown lets you find the paragraph. The JSON lets you inspect the exact segment and neighboring context. The VTT lets a player present the relevant words at the relevant time. The source audio decides what was said. The summary is a derived interpretation, so it belongs at the end of that chain, never above the source as an authority.

The batch dry-run is safe to run before installing recognition packages. It imports only Python's standard library, reads the README files, and prints planned work. It does not contact YouTube, load a model, create transcript directories, or acquire the GPU lock.

**[run on the Spark]**

```bash
.venv/bin/python code/nvidia/whisper_transcribe.py --dry-run
```

Output excerpt; the complete listing is `dry-run.txt` (local/historical artifact omitted):

```text
01_micrograd	VMj-3S1tku0	/home/learner/data/karpathy_audio/VMj-3S1tku0.m4a	turbo/cuda
02_makemore_bigram	PaCmpygFfXo	/home/learner/data/karpathy_audio/PaCmpygFfXo.m4a	turbo/cuda
25_cs231n_lecture_14	ekyBklxwQMU	/home/learner/data/karpathy_audio/ekyBklxwQMU.m4a	turbo/cuda
listed=25 failures=0
```

The displayed `\t` characters above represent tab separators in the saved listing. `listed=25` means discovery succeeded; it does not mean transcription succeeded. Keep that distinction in your own status messages. Useful status words are discovered, downloaded, decoded, transcribed, rendered, reviewed, and indexed. Each names a different checkpoint.

Before doing the rest of the lesson, write a sentence defining success for your own recording. For example: “I can find the point where I explain sampling, play the corresponding audio, and show which model generated the text.” That is a stronger learning target than “a command exited zero.” Also decide what mistakes matter. A missing filler word may be harmless for study; an incorrect equation, name, negative, or timestamp may invalidate a downstream answer.

## S.2 Audio, from first principles

> **Mental model**
> Audio starts as pressure changing over time. The computer stores measurements of that change. A spectrogram reorganizes those measurements into short-time frequency patterns; it does not turn them into words by itself.

Sound is a variation in air pressure around the surrounding pressure. A microphone converts that variation into an electrical signal. An analog-to-digital converter samples the signal at regular intervals and quantizes the sample amplitudes into representable values. A digital recording therefore has two independent resolutions: resolution in time and resolution in amplitude.

The **sampling rate**, usually written $f_s$, is the number of samples per second. A rate of 16 kHz means 16,000 samples per second. The position of sample $n$ corresponds to time $n/f_s$, relative to the recording's start. Changing the sampling rate written in a file header without resampling changes playback interpretation; it does not perform a valid conversion. Proper resampling reconstructs a band-limited signal and samples it at a new rate, using filtering to prevent unwanted frequency folding.

The **Nyquist frequency** is half the sampling rate. Frequencies above that boundary cannot be uniquely represented by the sampled signal. Without an anti-aliasing filter, high-frequency energy can appear at incorrect lower frequencies, an effect called **aliasing**. The simplified sampling theorem assumes a band-limited signal and ideal reconstruction; real recording equipment approximates those assumptions. A sampled waveform that looks smooth on a plot is not evidence that aliasing was avoided.

Why does Whisper use 16 kHz? Its feature pipeline and learned weights expect that rate. It preserves a broad band useful for speech recognition while reducing computation compared with higher-rate audio. “Enough for speech” means enough for this recognition task and model design, not enough to preserve every perceptual detail of every voice. Sibilants, environmental cues, music, and high-quality playback can benefit from a wider frequency range. Keep the original recording if you may need those details later.

**Bit depth** concerns amplitude. Integer PCM represents the signal using a fixed number of levels. The signed integer range must be scaled correctly when converting to floating point. More bits can represent finer amplitude differences, but cannot repair clipping that already happened at the microphone or in an earlier conversion. **Clipping** occurs when a signal exceeds the representable range and its peaks are flattened. Lowering the volume afterward makes a clipped signal quieter; it does not restore the lost peaks.

A **channel** is a separate signal. Mono has one; stereo commonly has left and right. Two channels might represent a spatial recording, two microphones, or two speakers recorded separately. Do not blindly assume they should be averaged. If two microphones contain phase-inverted versions of the same signal, averaging may suppress speech. Listen to the channels separately when downmixing produces unexpectedly weak audio. Whisper's standard loader downmixes to mono; if the channels need separate treatment, prepare them explicitly first.

A **waveform** plots amplitude against time. It makes silence, clipping, sudden impulses, and speech rhythm visible. It usually does not make individual phonemes easy for a beginner to identify. A **spectrogram** plots energy by time and frequency. Periodic voice excitation can produce bands of harmonics; resonances of the vocal tract shape which frequency bands are emphasized. Those changing patterns provide information a model can use to recognize speech.

The **short-time Fourier transform**, or STFT, moves a window across the samples. Within each window it computes how strongly different sinusoidal frequencies occur. The window length controls the time-frequency compromise: a longer window observes more cycles and separates nearby frequencies better, but mixes events over a longer time interval. The **hop** is how far the window moves between successive transforms. Overlapping windows provide a smoother time sequence without changing the underlying sample rate.

An FFT is an efficient algorithm for the discrete Fourier transform. Its size controls the frequency grid, but zero-padding an FFT does not create new information. A Hann window tapers samples near each window boundary, reducing the abrupt edge that would otherwise distribute energy across frequencies. The waveform's phase is present in the complex transform, while a power spectrogram keeps squared magnitudes. That loss of phase is one reason you cannot treat the displayed spectrogram as an exact copy of the original audio.

For a windowed signal, a useful formal description is

$$X(m,k)=\sum_{n=0}^{N-1}x[n+mH]w[n]e^{-2\pi i kn/N},$$

where $N$ is the transform size, $H$ the hop, $m$ the time-frame index, and $k$ the frequency-bin index. $w[n]$ is the window. The physical frequency represented by bin $k$ is $kf_s/N$. The approximate center time advances by $H/f_s$ each frame. Padding and centering conventions affect the exact first and last frames, so record the library behavior when comparing implementations.

The local audio lab makes an original synthetic recording, extracts a ten-second clip, plots its waveform and STFT, and computes both supported mel feature shapes. It runs entirely on CPU. Flite is an already-present FFmpeg filter that synthesizes a fixed generic voice from the original text in the script; no voice cloning or external speech service is involved.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/whisper/audio_lab.py
```

Output excerpt:

```text
"samples": 160000,
"sample_rate": 16000,
"duration": 10.0,
"nyquist_hz": 8000,
"window_ms": 25.0,
"hop_ms": 10.0,
"fft_spacing_hz": 40.0,
"stft_shape": [201, 1001],
"mel80_shape": [80, 1000],
"mel128_shape": [128, 1000],
"rms": 0.15993453562259674,
"peak": 0.662353515625,
"pcm_bytes_per_hour": 115200000
Saved tutorial/figures/day0/whisper_audio.png and whisper_samples.png
```

The JSON in `metrics.json` (local/historical artifact omitted) contains the exact output. Your own run writes its audio and JSON to `work/day0/whisper/audio` and its two figures to `work/day0/whisper/figures`. The recorded last line predates that move: it names the tracked figures under `tutorial/figures/day0/`, which the script now redraws only when you set `WHISPER_FIG=tutorial/figures/day0`. The authoring run also printed a Matplotlib cache warning because the sandbox could not write its default configuration directory; the figures were still generated. Set a task-specific writable `MPLCONFIGDIR` when repeating in a similarly restricted shell.

Waveform, STFT power, and 128-bin Whisper log-mel features from original synthetic speech (not included in this public edition)

Read the panels vertically. A pause visible in the waveform corresponds to reduced energy in much of the spectrogram. The bottom panel compresses the frequency representation and applies log scaling. Its vertical coordinate is a filter-bank index, not a linearly spaced frequency in hertz. Both PNGs were opened for inspection after generation.

The **mel scale** is motivated by perceptual frequency spacing. Mel filters pool power across overlapping frequency bands, with different spacing from the raw FFT bins. Log scaling compresses the large dynamic range between strong and weak energy. This reduces the burden on the learned model to deal with raw signal scale and supplies a compact time-frequency representation.

A critical version distinction: the original Whisper models use **80 mel bins**, whereas **large-v3 and turbo use 128**. Eighty is a feature-design choice, not a law of acoustics or a universal property of Whisper. The implementation exposes the model's expected dimension as `model.dims.n_mels`; using that value avoids feeding the wrong shape to a newer checkpoint. The local lab deliberately generates both representations. The measured turbo checkpoint reported 128 bins. [from docs: [Whisper audio implementation](https://github.com/openai/whisper/blob/main/whisper/audio.py), [large-v3 model card](https://huggingface.co/openai/whisper-large-v3)].

**Loudness** and **peak amplitude** are different. A brief spike can have a large peak but little perceived loudness. **RMS**, root mean square, summarizes signal energy without canceling positive and negative amplitudes. **LUFS** is a loudness measurement that includes perceptual weighting and integration rules. FFmpeg's `loudnorm` implements loudness normalization using an EBU R128-oriented workflow. Its integrated loudness, true peak, and loudness-range outputs answer different questions. A target loudness is an engineering choice, not a recognition-quality guarantee. [from docs: [FFmpeg loudnorm](https://ffmpeg.org/ffmpeg-filters.html#loudnorm)].

Normalization can improve consistency for listening and sometimes for recognition, but it cannot separate a voice from competing noise. Raising quiet speech also raises noise. A limiter can prevent new peaks from exceeding a target while changing the waveform. Keep an unmodified source and compare the recognizer on a small sample before applying normalization to every recording. For a controlled model comparison, all models must receive the same prepared audio.

A **codec** encodes or decodes a signal. A **container** stores one or more encoded streams with metadata and timing. AAC, Opus, MP3, FLAC, and PCM describe coding choices. M4A, WebM, MP4, and WAV describe file/container conventions. M4A commonly stores AAC audio; WebM commonly stores Opus audio. A filename extension is useful evidence, but `ffprobe` is how you inspect the actual stream.

| Coding choice | Main idea | Consequence for this lesson |
|---|---|---|
| PCM in WAV | Store sample values with simple framing | Large, inspectable, convenient for fixed-rate experiments |
| FLAC | Compress without losing decoded sample values | Useful lossless archive or transport format |
| AAC in M4A | Perceptual lossy coding | Compact input cache; decoding cannot recover discarded detail |
| Opus in WebM | Lossy coding suited to speech and general audio | Common audio-only download format |
| MP3 | Widely supported lossy coding | Useful interoperability, unnecessary as an intermediate conversion |

“Lossless” refers to preserving the input to that codec. Converting an already lossy AAC recording into FLAC does not recover the original microphone signal. Re-encoding from Opus to AAC introduces another lossy step; it may be acceptable for storage consistency, but it is not an accuracy improvement. The requested batch chooses M4A consistently. For an accuracy experiment, consider retaining the downloaded original codec and decode it once into the waveform used for every comparison.

**Silence detection** and **voice activity detection**, or VAD, differ. A simple silence detector thresholds amplitude. VAD tries to distinguish speech from other sound, often with a learned model. Music may be loud without speech; a whispered voice may be quiet but important. Cutting everything below an amplitude threshold can remove words. If a VAD removes intervals, preserve a mapping back to the original timeline. Otherwise correct words may receive timestamps that point to the wrong part of the source.

## S.3 FFmpeg, properly

> **Mental model**
> FFmpeg is a configurable media pipeline: demuxer → decoder → filters → encoder → muxer. Stream copying takes a shorter route because it preserves the already encoded packets.

A **demuxer** reads a container and separates its streams. A **decoder** converts an encoded stream into frames or audio samples. **Filters** operate on decoded data: resampling, downmixing, trimming, normalizing, and changing tempo are examples. An **encoder** compresses or represents the resulting data. A **muxer** writes encoded packets and timing into the output container. A single command describes this graph; FFmpeg's option order determines which input or output receives a setting. [from docs: [FFmpeg pipeline and stream selection](https://ffmpeg.org/ffmpeg.html#Detailed-description)].

Start with inspection. `ffprobe -show_streams` reports stream type, codec, sample rate, channel layout, and other properties. `-show_format` reports container-level information. JSON output is easier for a script to parse than a human-oriented banner. The batch's duration function asks for only `format=duration`, converts it to a number, and rejects nonpositive or nonfinite values. A file's existence alone is not sufficient validation: a failed download can leave a truncated file with a plausible name.

The audio lab ran FFmpeg and FFprobe using explicit argument lists, recorded stdout, stderr, and exit status for every command, and saved the resulting files. See `commands.json` (local/historical artifact omitted) for exact argv and output. This is also an example of how to keep reproducible command evidence without copying pages of codec banners into a lesson.

**[run on the Spark]**

```bash
command -v ffmpeg
command -v ffprobe
ffmpeg -version
sha256sum /usr/bin/ffmpeg /usr/bin/ffprobe
```

Output excerpt:

```text
/usr/bin/ffmpeg
/usr/bin/ffprobe
ffmpeg version 6.1.1-3ubuntu5+esm13
7bd9deac8a133c7ef4b4a73d93c2ce9b4ae38d06f9d153f7ee97c9737cb9c54a  /usr/bin/ffmpeg
228d0805824412dc35633f19f3ee00c5c06de4bc434c2f055c5a6d43bc98d59f  /usr/bin/ffprobe
```

A system FFmpeg was already available, so no static binary was installed and no `sudo` or package-manager operation was needed. If it is absent on another aarch64 machine, the fallback is a static aarch64 build from [johnvansickle.com](https://johnvansickle.com/ffmpeg/), extracted into a temporary directory and copied into `~/.local/bin`. That branch is **[expected] (unverified)** here. Inspect the archive members before extraction, confirm the executable architecture with `file`, calculate its SHA-256, and record its version and exact source URL. A hash you compute is an identity record; it establishes authenticity only when compared with a trusted published digest or signature. Do not silently substitute an x86-64 build when the host reports aarch64.

**Stream copy** means `-c:a copy`. It preserves encoded audio packets without decoding and re-encoding them. This is fast and avoids another lossy generation. The destination container must support the codec. You cannot use a sample-rate conversion filter while simultaneously asking that same audio stream to be copied unchanged. If your goal is “audio only,” use `-map 0:a:0` to select the first audio stream explicitly, then choose copy or a codec as appropriate.

**Conversion** to a conventional ASR waveform uses `-ar 16000 -ac 1 -c:a pcm_s16le`. These options choose sample rate, channel count, and PCM representation. They do not tell you whether the source recording was good. Listen to the result, particularly when the source had several channels. Whisper can perform this preparation through its loader, so a separate WAV is useful for inspection and experimental control, not always necessary for production.

**Trimming** needs a clear coordinate system. `-ss` before `-i` requests input seeking. `-ss` after `-i` operates as an output-side trim. `-t` specifies a duration, while `-to` specifies an end position interpreted in the relevant timing context. For a study clip, an explicit start plus duration is usually easier to audit than combining several offsets. After cutting a source clip, record the original start time so recognized clip-relative timestamps can be converted back to source-relative timestamps.

**Concatenation** also has two paths. The concat demuxer can join compatible files without re-encoding; a concat filter joins decoded streams and requires compatible sample characteristics. File lists are data, not shell scripts, but their quoting and path handling still matter. The local example uses two controlled relative filenames and `-safe 1`. For arbitrary user paths, validate the input list instead of turning off every safety check to make an error disappear.

The following is a 15-command cheat table. Each numbered operation was executed by `audio_lab.py`; the input names are shortened here for readability, and the exact commands are in its receipts. Successful FFmpeg commands using `-loglevel error` normally produce no stdout. “Exit 0” below is a process result, not a transcript-quality score.

| # | Operation and essential arguments | Observed product / interpretation |
|---:|---|---|
| 1 | `-f lavfi -i flite=textfile=…:voice=slt -ar 16000 -ac 1` | `original.wav`, original synthetic speech; exit 0 |
| 2 | `-stream_loop -1 -i original.wav -t 600` | `ten_minutes.wav`, fixed-duration timing input; exit 0 |
| 3 | `-i original.wav -t 10 -ar 16000 -ac 1` | `ten_seconds.wav`, feature-plot input; exit 0 |
| 4 | `-i original.wav -c:a aac -b:a 128k` | `original.m4a`, lossy codec example; exit 0 |
| 5 | `-i original.m4a -map 0:a:0 -c:a copy` | `copy.m4a`, encoded stream copied; exit 0 |
| 6 | `-i original.m4a -ar 16000 -ac 1 -c:a pcm_s16le` | `decoded.wav`, explicit waveform conversion; exit 0 |
| 7 | `-ss 2 -i original.wav -t 3` | `trim.wav`, selected interval; exit 0 |
| 8 | `-f concat -safe 1 -i concat.txt -c copy` | `concat.wav`, repeated controlled clip; exit 0 |
| 9 | `-af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json` | `normalized.wav`, measured normalization report; exit 0 |
| 10 | `-af silencedetect=noise=-40dB:d=0.3 -f null -` | Silence intervals in stderr; exit 0 |
| 11 | `-af atempo=1.25` | `faster.wav`, tempo-change example; exit 0 |
| 12 | `-c:a flac` | `original.flac`, lossless coding example; exit 0 |
| 13 | `-c:a libopus -b:a 64k` | `original.webm`, Opus container example; exit 0 |
| 14 | `-f lavfi -i anullsrc=r=16000:cl=mono -t 60` | `silence.wav`, hallucination-control input; exit 0 |
| 15 | `ffprobe -show_streams -show_format -of json original.m4a` | `ffprobe.json`, structured inspection; exit 0 |

For each row, predict which stages of the pipeline are active. Row 5 skips decode/filter/encode. Row 6 uses all stages. Row 10 decodes and analyzes but discards media output through the null muxer. Row 15 does not transcode anything. This exercise is more useful than memorizing flags because it explains which combinations are impossible.

Changing tempo with `atempo` aims to preserve pitch while altering duration. Changing a sampling-rate declaration can change both pitch and apparent speed. Neither is a free recognition optimization: words become shorter in time, and the recognizer may make different errors. If you speed up audio, timestamps must be mapped back by the tempo factor. Never compare the sped-up output directly with original subtitles while pretending the time coordinates are unchanged.

Loudness normalization should be treated as an intervention. In a careful two-pass workflow, first measure the source, then provide those measured values to a second pass so the transformation can target a chosen integrated loudness predictably. The local lab uses one pass to demonstrate the filter and save its report. That is not evidence that one-pass normalization improves WER. The cheapest useful follow-up is a paired comparison on a manually checked excerpt, with raw and normalized audio both retained.

Finally, exit codes are part of the interface. A command that prints a convincing banner can still fail. Shell pipelines can hide the failing stage unless you use an appropriate failure policy; Python's `subprocess.run(..., check=True)` raises on a nonzero exit. The helper also sets a timeout. Keeping a receipt of the actual command and error is usually faster than repeating a guessed fix.

## S.4 yt-dlp, properly

> **Mental model**
> yt-dlp resolves a website's media description into downloadable streams. It is a changing collection of site-specific extractors, not a universal promise that every URL, caption track, or account can be accessed.

An **extractor** is code that understands a site's page and player metadata. It discovers titles, IDs, available formats, subtitle tracks, and media URLs. A format listing describes available representations, which may differ by codec, quality, language, and whether they contain audio, video, or both. Modern streaming commonly separates audio and video into adaptive streams. DASH is one such delivery approach: the player chooses among representations and retrieves chunks or stream resources as needed.

This separation explains why downloading a video and then “extracting its audio” is often unnecessary. If the site offers an audio-only representation, `-f bestaudio` selects one directly. The selector's idea of best depends on available formats and sorting rules; it is not an experiment proving that a particular codec produces the lowest ASR error. `-F` lists formats so you can inspect the choices before downloading. [from docs: [yt-dlp format selection](https://github.com/yt-dlp/yt-dlp#format-selection)].

The requested batch combines `-f bestaudio` with `-x --audio-format m4a`. `-x` invokes audio post-processing, and the target format may require FFmpeg to remux or transcode. If the chosen stream is already compatible AAC, a container operation may suffice. If it is Opus, conversion to the requested M4A convention introduces another coding step. The helper's consistent filename makes resume logic simple, but a research comparison should record the source codec as well.

The download policy is deliberately sequential. Each missing recording is downloaded before its recognition job; concurrent invocations also share an audio-directory download lock. The argument vector includes the specified request sleep, randomized download interval, bandwidth limit, retry count, and HTTP backoff. These options reduce pressure; they do not guarantee that an endpoint will accept requests.

**[run on the Spark]** The offline tests checked the exact download policy without contacting YouTube:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/nvidia/test_whisper_transcribe.py -q -p no:cacheprovider
```

The initial test run reported:

```text
13 passed in 0.14s
```

The suite later grew to 16 tests: the final receipt `pytest.txt` (local/historical artifact omitted) says `16 passed`, and so does this checkout **[run here]**. The download template itself is **[expected] (unverified)** on a permitted remote source in this run:

```text
yt-dlp --ignore-config --no-playlist -f bestaudio -x --audio-format m4a
  --sleep-requests 3 --sleep-interval 30 --max-sleep-interval 60
  --limit-rate 2M --retries 5 --retry-sleep http:120
  --write-info-json --download-archive AUDIO_DIR/download-archive.txt
  -o AUDIO_DIR/%(id)s.%(ext)s URL
```

This is a displayed argument template, not a shell command to paste without joining arguments and replacing placeholders. The Python helper constructs an argument list directly, avoiding shell interpretation of the URL. It also uses `--ignore-config`: otherwise a global configuration file could add cookies, hooks, playlists, or output settings that invalidate this lesson's explicit policy.

**Metadata** is data about the recording. `--write-info-json` preserves extractor metadata, including available chapters when the source exposes them. `--write-description` saves the textual description; `--write-thumbnail` saves a preview image. They have different copyright and privacy implications from technical metadata. This pipeline saves the info JSON needed for provenance; it does not need thumbnails to transcribe speech. Be selective about sidecars instead of treating “download everything” as reproducibility.

An **archive** is a record of items already downloaded. `--download-archive` helps make repeated playlist runs idempotent: repeating the operation should not repeatedly download the same item. But an archive entry does not prove the media file still exists. If you delete or move the file while keeping the archive, yt-dlp may skip it. The helper then reports that its expected file is missing. Resolve that mismatch deliberately; do not rewrite completion markers to make the error disappear.

A **playlist watcher** periodically discovers new items and processes only those absent from its archive. Its discovery step and transcription step should have separate status. A failure to refresh a playlist is not a failure to transcribe audio already present locally. The timer demonstration in S.8 watches the known folder inventory offline. Live playlist discovery remains **(unverified)** and should use the same sequential policy, a stable archive, and an explicit source scope.

**Subtitles** may be uploaded by people; **automatic captions** may be generated by the platform. `--list-subs` reports advertised tracks. `--write-sub` and `--write-auto-sub` request different categories. Metadata saying a track exists does not prove the track can currently be fetched. The earlier shelf provenance records HTTP 429 responses during subtitle retrieval. That historical result belongs to the caption endpoint; it does not demonstrate that media downloads either succeed or fail now.

HTTP **429** means the server is rate-limiting a request. The practical response is to stop increasing pressure, preserve the error, and back off. It does not identify a single cause: request patterns, shared network addresses, service policies, and temporary conditions can all matter. Local ASR avoids requesting a caption track, but still needs audio. It is an alternative to the caption path, not immunity to media-access restrictions.

The helper stops after the rate-limit threshold instead of spending all configured retries on repeated 429 responses. Its stop marker prevents later missing-file downloads from silently resuming the same blocked path. Supplying local files allows transcription to proceed without contacting YouTube. The report must distinguish actual download failures from historical caption failures; this run did not manufacture a pair of 429 events to fill a required table.

The alternate-machine fallback is straightforward. On a machine where you may lawfully download or export the recording, save `<id>.m4a`, verify it with FFprobe, and transfer it to the Spark's audio directory. A typical transfer is `rsync -av --progress LOCAL_AUDIO_DIR/ SPARK_AUDIO_DIR/`, with destinations filled in for your own environment. This is **[expected] (unverified)** here. After transfer, compare SHA-256 values and duration, then run the helper with `--local-only`. That mode refuses to make a network request for a missing file. A supplied original-format WAV can also be used directly with the local benchmark/API workflow; the batch's M4A convention is an interface choice.

**Cookies** can let a downloader act with a browser session's access. yt-dlp supports browser-profile cookie extraction, but this lesson does not use it. Cookies are credentials. Do not place them in a repository, copied terminal output, bug report, or shared run log. An authentication problem should not lead to casually exporting an entire browser profile. Also distinguish permission to view something while signed in from permission to reproduce or redistribute it.

A yt-dlp configuration file commonly lives at `~/.config/yt-dlp/config` on Linux [[from docs]](https://github.com/yt-dlp/yt-dlp#configuration). It can hold ordinary defaults such as an output template, but this job does not create or modify it. Per-command settings keep the example auditable. `--exec` hooks run commands after processing; they are useful for your own fixed workflows but increase the consequences of unsafe interpolation. Prefer a script receiving filenames as arguments over building shell source from video titles or descriptions.

SponsorBlock integration can annotate community-submitted chapter categories or remove selected intervals. For transcription, annotation is usually easier to audit than removal. Removing intervals changes the timeline and can remove context or actual teaching material. If you choose to cut anything, store the interval map and explain how every output timestamp maps back to the original. This pipeline performs no SponsorBlock requests or edits.

The legal and ethical frame has several separate questions: whether the service permits a download method, whether copyright permits the proposed use, whether a recording contains personal information, and whether people consented to recording and processing. A “private study” label is a use statement, not a license. The MIT license on a software repository does not automatically license a separately published lecture recording. YouTube's terms and the recording's own license must be considered separately. [from docs: [YouTube terms](https://www.youtube.com/static?template=terms)].

For recordings of meetings or interviews, decide who can access the audio, transcripts, summaries, and backups before processing. Local recognition keeps the recognition computation local, but downloads and model retrieval still contact external services, and a later hosted summarizer may transmit the transcript. This program reads the specified media, writes local artifacts, and does not publish them or send messages to anyone. Keep that concrete data flow visible when adapting it.

## S.5 Automatic speech recognition: the ideas under the command

> **Mental model**
> A recognizer predicts a text sequence from uncertain acoustic evidence. Its language knowledge helps resolve ambiguity, but the same ability can produce fluent words that the recording does not support.

**Automatic speech recognition**, or ASR, maps an audio signal to a written representation of speech. The task sounds simple only if we hide the ambiguities. Speakers shorten words, change pace, interrupt themselves, use names outside a model's familiar vocabulary, and speak over background sounds. Written language also requires choices that are not directly audible: spelling, punctuation, capitalization, number formatting, and paragraph boundaries.

A classical recognition system often separates an **acoustic model**, which relates audio features to speech units, from a **language model**, which scores likely word sequences. A pronunciation lexicon connects words with pronunciations. Search combines those sources of evidence. This division makes some components independently inspectable, but the interfaces and assumptions can become complicated. A modern end-to-end system learns much of the mapping jointly, though preprocessing, decoding, and output normalization still remain engineering decisions.

A useful probabilistic target is $\hat y=\arg\max_y P(y\mid x)$: choose the text sequence with the greatest model probability given audio $x$. This is a model-based decision, not a certificate of truth. The candidate set may not contain the exact spoken phrase, the learned distribution may not match the recording, and an approximate search may miss a high-probability sequence. Even exact maximization of the wrong distribution produces the wrong answer.

**Connectionist temporal classification**, or CTC, trains sequence models without requiring a supplied word-to-frame alignment. It adds a blank symbol and defines a collapse operation that removes blanks and merges repeats. Several frame-level paths can represent the same output string. Training sums their probabilities using dynamic programming, then minimizes negative log probability of the target sequence. The alignment is monotonic: output order follows input time. The standard CTC factorization assumes frame outputs are conditionally independent given the encoded input, although the encoder itself can use context.

An **attention encoder–decoder** uses an encoder to represent the audio and an autoregressive decoder to predict each output token conditioned on earlier tokens and encoder features. Its probability factorization is $P(y\mid x)=\prod_tP(y_t\mid y_{<t},x)$. During teacher-forced training, the previous tokens come from the reference; during generation, they come from the model's own outputs. That train/inference difference helps explain why an early error can change later predictions. CTC and attention are not just two names for the same loss, and neither architecture label alone tells you its performance on your recording.

Whisper is an attention encoder–decoder Transformer. The original paper reports **680,000 hours** of multilingual, multitask weak supervision. “Weak” means the labels were collected at scale rather than all being produced and checked as a uniform laboratory reference. The original setup uses **30-second** windows and **80-bin** log-mel input. The training sequence encodes tasks through special tokens, including language, transcription or translation, timestamps, and no-speech behavior. These are claims about the original paper, not a statement that every later checkpoint used the same data or feature dimension. The paper computes those features on 25-millisecond windows with a 10-millisecond stride from audio resampled to 16,000 Hz, which is the window and hop the S.2 lab printed. [from docs: [Radford et al., abstract and §1 for the hours, §§2.1–2.3 for the rest](https://arxiv.org/html/2212.04356v1#S2)].

An **encoder** transforms the feature sequence into contextual representations. **Cross-attention** lets decoder positions attend to those audio representations. **Causal self-attention** lets the decoder use earlier output tokens without reading future ones. A **token** may encode part of a word, punctuation, or a special instruction. Do not confuse “tokens per second” with “words per second”: tokenization varies by text and language. Recognition speed is more naturally related to input audio duration through real-time factor.

The multitask format makes a single decoder behave differently depending on its prefix. A language token identifies the intended source language. A task token requests transcription or translation. Timestamp tokens locate intervals within the audio window. A no-speech token supplies evidence about whether speech is present. Token probabilities still require decoding rules and long-form control logic; a no-speech probability is not interchangeable with a calibrated binary decision for every recording.

The model-size names describe different computational budgets. The public README's parameter counts are approximate. They are not measurements of resident memory on this Spark, and their published relative speeds were obtained under other conditions.

| Model name | Approximate parameters [from docs] | Role in this lesson |
|---|---:|---|
| `tiny` | 39 million | Small deployment experiment, not benchmarked here |
| `base` | 74 million | Small baseline, not benchmarked here |
| `small` | 244 million | Intermediate option, not benchmarked here |
| `medium` | 769 million | Measured comparison on synthetic speech |
| `large-v3` | 1,550 million | Measured comparison, 128 mel bins |
| `turbo` | 809 million | Default batch model, measured repeated trials |

Source: [Whisper README model table](https://github.com/openai/whisper#available-models-and-languages). The README's row is named `large`; in the package that name loads the same file as `large-v3`, and the [turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo) lists `large-v3` at 1550 M. The tiny-to-large counts match Table 1 of the paper. English-only `.en` variants exist for several smaller models. A larger parameter count is not a promise of lower error on every input.

Turbo is a fine-tuned, pruned derivative of large-v3 with the decoder reduced from **32 layers to 4**. Reducing decoder work matters because text generation is sequential across output tokens. It does not eliminate audio encoding, preprocessing, or long-form control. The checkpoint inspected here reported four decoder layers. [from docs: [OpenAI turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo)].

**Greedy decoding** selects the most likely next token at each step. A locally most likely token need not lead to the globally most likely completed sequence. **Beam search** keeps several candidate prefixes, expanding and pruning them according to a score. A larger beam costs more work and can change the output, but it does not inject new acoustic evidence. If the model prefers an unsupported fluent continuation, a broader search can still select it.

**Temperature** rescales token logits before sampling. At a deterministic setting, repeated decoding is less variable; positive temperature allows alternative continuations. Whisper's long-form transcription code can retry difficult windows at successive temperatures. This **fallback** policy is separate from retrying a failed network request. One changes recognition decisions; the other repeats transport operations.

Three diagnostics often control fallback or skipping. `compression_ratio_threshold` detects unusually compressible, often repetitive text. `logprob_threshold` flags low average token log probability. `no_speech_threshold` participates in deciding whether to skip a window; its interaction with log probability matters. Treat each as a heuristic with a particular failure mode, not a universal quality score. The current source defaults are 2.4, −1.0 and 0.6, with fallback temperatures 0.0 to 1.0 in steps of 0.2. Check the installed function signature and control flow before changing defaults. [from docs: [Whisper transcribe implementation](https://github.com/openai/whisper/blob/main/whisper/transcribe.py)].

`condition_on_previous_text` controls whether earlier recognized text conditions later windows. That context can improve continuity and terminology, but can also propagate a mistaken phrase or repetition. The batch disables it to reduce that propagation pathway. The benchmark uses deterministic temperature zero for interpretable repeats; the production API retains its normal temperature fallback behavior. Therefore benchmark timing is not automatically the same as production timing. Record the decoding configuration with every result.

**Hallucination** here means recognized text unsupported by the audio. On silence or music, the acoustic evidence for speech is weak, but the decoder still has strong learned expectations about text. Repetitive captions, stock phrases, and plausible sentences can result. VAD, no-speech handling, context reset, and human review address different parts of the problem. None guarantees that a fluent paragraph is grounded. A silent control that produces no words is a useful test, but not evidence of immunity to all nonspeech audio.

**Language detection** predicts the language from an audio sample and can be unreliable for very short, silent, mixed-language, or unusual input. If the source language is known, providing it removes that decision from the experiment. The lecture batch specifies English. A multilingual adaptation should expose the language setting and include it in completion identity, rather than editing one hardcoded string and assuming old cached transcripts remain valid.

Whisper's **translation** task produces English text from supported non-English speech; it is not a general text translator into an arbitrary target language. Turbo is intended for transcription, and the README recommends other multilingual checkpoints for translation. Translation also changes evaluation: a valid translation need not reproduce source-language words, and WER against a same-language transcript is no longer the right primary measure. [from docs: [Whisper command-line usage](https://github.com/openai/whisper#command-line-usage)].

**Word-level timestamps** are more detailed than segment timestamps, but should not be mistaken for directly measured word boundaries. Whisper's alignment code uses selected cross-attention patterns and dynamic time warping, or DTW, to align text tokens with audio frames. DTW searches for a monotonic path through a cost grid, allowing unequal rates of progress along text and time. This can improve navigation while retaining uncertainty at pauses, repeated words, and poorly recognized intervals. [from docs: [Whisper timing implementation](https://github.com/openai/whisper/blob/main/whisper/timing.py)].

Now define the evaluation vocabulary. **Word error rate**, WER, is

$$\mathrm{WER}=\frac{S+D+I}{N},$$

where substitutions $S$, deletions $D$, and insertions $I$ come from an edit-distance alignment, and $N$ is the reference word count. An insertion can make WER exceed one. **Character error rate**, CER, applies the same idea to characters, with a stated treatment of spaces and punctuation. Different writing systems and tokenization conventions make the choice meaningful. [from docs: [WER metric card](https://github.com/huggingface/evaluate/blob/main/metrics/wer/README.md)].

**Edit distance** is the smallest number of allowed edits converting one sequence into another. The dynamic program stores the best cost for every prefix pair. Each cell compares deleting a reference item, inserting a hypothesis item, or matching/substituting the final items. The helper's compact `wer` function keeps only the previous row, reducing memory while preserving the final distance. It deliberately performs no normalization: that policy belongs outside the metric.

The tested implementation in `whisper_transcribe.py` is small enough to inspect in full:

```python
def wer(reference, hypothesis):
    ref, hyp = reference.split(), hypothesis.split()
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(hyp, 1):
            current.append(min(previous[j] + 1,
                               current[j - 1] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1] / len(ref) if ref else (0.0 if not hyp else math.inf)
```

The module imports `math`. **[run on the Spark]** Calls through this function produced:

```text
a b c | a x c | WER 0.1234567890053333
a b | a b c | WER 0.5
a | x y z | WER 3.0
EnglishTextNormalizer: The price is twenty dollars. -> the price is $20
```

The offline fixtures verify substitution, deletion, insertion, empty inputs, and a rate above one. For reference `a b c` and hypothesis `a x c`, the function returns one third. For reference `a` and hypothesis `x y z`, it returns three. These are toy test strings, not natural-speech accuracy results. The function defines an empty reference with nonempty output as infinity; jiwer 4 uses a different empty-reference convention (it returns the raw insertion count [[from docs]](https://github.com/jitsi/jiwer/blob/master/src/jiwer/process.py)), so do not silently mix the two implementations in a report.

**Normalization** decides which differences count. Lowercasing may ignore sentence-initial capitalization; removing punctuation may ignore commas; number normalization may equate written and spoken forms. Whisper's `EnglishTextNormalizer` provides a reproducible policy, but it may erase distinctions that matter for a particular downstream task. Save both raw and normalized strings, pin the normalizer version, and apply the same transformation to reference and hypothesis. Never clean only the hypothesis until its score improves.

**[run on the Spark]** The separate 34.75-second end-to-end fixture scored normalized WER **0.0** against its **94-word** original generating text, using `EnglishTextNormalizer` from Whisper 20250625. This checks one synthetic input and its reference policy; it does not establish real-lecture accuracy. `runs/whisper/fixture-wer.json` records the result.

A caption track is not necessarily a gold reference. It may itself be automatic, paraphrased, offset, censored, or formatted with different conventions. A WER against captions measures agreement with those captions under a chosen normalization. A manually checked excerpt supports a stronger statement about what was spoken. Since no caption track was fetched here, the requested lecture-caption WER is **(unverified)**, not zero and not “approximately good.”

Common datasets sample different conditions. **LibriSpeech** contains read English audiobook speech. **TED-LIUM** is based on TED talks. **Common Voice** gathers contributed read speech across languages and speakers. Their recording conditions, splits, licenses, and text normalization differ. A score should name the precise dataset version and split. [from docs: [LibriSpeech](https://www.openslr.org/12), [TED-LIUM](https://www.openslr.org/19), [Common Voice paper](https://arxiv.org/abs/1912.06670)].

Finally, a WER number does not tell you whether a missed word was “the” or “not,” whether names and equations were preserved, whether timestamps are usable, or whether a particular speaker's accent failed disproportionately. Add task-specific checks: important-term accuracy, unsupported words during silence, timestamp error on manually marked anchors, and time needed for human correction. A metric is an operational definition of one kind of performance, not a complete definition of usefulness.

## S.6 Setting up on the Spark

> **Mental model**
> Installation, import, device discovery, and successful inference are separate gates. A package can install cleanly on aarch64 and still have no CUDA support.

The working root is `~/file.transformer`; the interpreter is `.venv/bin/python`. This is the Spark's course copy, not a reason to create or repair Git metadata. The lesson keeps new source under `code/nvidia` and the author's evidence under `runs/whisper`. Every script in this lesson writes your files under `work/day0/whisper`; set `WHISPER_OUT` to name another folder (the author's runs used `runs/whisper`). Existing GPU jobs share `.gpu.lock`, so every GPU workload waits its turn and receives a time bound after lock acquisition. Waiting for the lock is not GPU compute time.

The initial sandbox check could not communicate with the NVIDIA driver, and Snap's `uv` could not create its transient process scope. Repeating the authorized commands on the host surface resolved those access limitations. This was not a driver repair, package reinstall, or reboot. A device hidden from a restricted process and a broken host driver are different diagnoses.

**[run on the Spark]**

```bash
uv pip install --python .venv/bin/python openai-whisper yt-dlp
```

Relevant installation output:

```text
+ llvmlite==0.50.0
+ numba==0.68.0
~ nvidia-cusparselt-cu13==0.8.1
+ openai-whisper==20250625
+ tiktoken==0.14.0
+ yt-dlp==2026.8.19
```

The exact resolver receipt is `install.log` (local/historical artifact omitted). Torch remained `2.14.1+cu130`. A package name alone is not enough for later reproduction: retain Python version, platform, package versions, and relevant wheel tags. Pure Python front ends and native dependencies have different compatibility constraints.

**[run on the Spark]** A bounded capability check acquired the GPU lock before asking torch and CTranslate2 about CUDA:

```text
cuda: true
name: NVIDIA GB10
capability: [12, 1]
total_bytes: 130661138432
ct2_devices 0
ValueError: This CTranslate2 package was not compiled with CUDA support
```

The original command and traceback are preserved in `cuda-check.txt` (local/historical artifact omitted). Torch discovery succeeded. CTranslate2's wheel installed but its CUDA capability check failed. These results are compatible: the two libraries do not have to be built with the same backends.

**[run on the Spark]**

```bash
uv pip install --python .venv/bin/python --only-binary :all: ctranslate2 jiwer
```

Output excerpt:

```text
+ ctranslate2==4.8.2
+ jiwer==4.0.0
+ rapidfuzz==3.14.6
```

Because this CTranslate2 wheel lacks CUDA support, faster-whisper was not installed. Its requested CUDA/int8 comparison is **(unverified)**. A CPU-capable wheel does not satisfy a CUDA benchmark requirement. Building a custom backend is a separate project with compiler, CUDA-library, and maintenance implications; it is not silently substituted for the requested clean-wheel test. The CTranslate2 installation page states the cause directly: the prebuilt aarch64 wheels on PyPI are CPU-only. The faster-whisper README also asks for cuBLAS and cuDNN 9 for CUDA 12 on a GPU, while this venv's torch carries CUDA 13.0. [from docs: [CTranslate2 installation](https://opennmt.net/CTranslate2/installation.html), [faster-whisper requirements](https://github.com/SYSTRAN/faster-whisper#requirements)].

The final `uv pip check` inspected 286 packages and reported one platform-tag incompatibility for `nvidia-cusparselt-cu13`. Its wheel tag is `py3-none-manylinux2014_sbsa`; direct inspection identified `libcusparseLt.so.0` as an ARM aarch64 ELF shared object. All measured Whisper CUDA runs passed. This narrows the warning to packaging/platform metadata in this check, but does not validate every sparse-library operation. No metadata or binary was patched to suppress it.

Whisper checkpoints download on first use. Do not include a network download in an inference-only timing. This run staged `medium`, `large-v3`, and `turbo` before comparison. The package checks the expected checkpoint SHA-256 digest when downloading [[from docs]](https://github.com/openai/whisper/blob/main/whisper/__init__.py). Record the actual filenames and sizes: the name `turbo` maps to the large-v3-turbo checkpoint, and model aliases can obscure which bytes were loaded.

**[run on the Spark]** Downloaded checkpoint identities and exact byte sizes are recorded in `runs/whisper/environment.json`:

| File | Bytes |
|---|---:|
| `large-v3-turbo.pt` | 1617941637 |
| `large-v3.pt` | 3087371615 |
| `medium.pt` | 1528008539 |

**FP16** means half-precision floating-point computation. It reduces the storage and bandwidth needed for many tensors, but the entire process does not become exactly half the size of its FP32 equivalent: buffers, activations, allocator behavior, and framework bookkeeping remain. The batch sets `fp16=True` on CUDA and false on CPU. It refuses to fall back silently to CPU when CUDA was explicitly requested. Silent fallback would turn a performance failure into a misleading “successful” run.

On the Spark, CPU and GPU share a physical memory pool. That does not make every software memory counter interchangeable. Torch's peak allocated bytes count tensors tracked by its allocator, not all process memory or the entire unified-memory footprint. `nvidia-smi` reported memory fields as unavailable on this host surface. The benchmark therefore records the torch counter and labels the unavailable device counter explicitly, instead of interpreting `N/A` as zero.

**whisper.cpp** is a C/C++ implementation with its own model format and backend options. The source was cloned into `runs/whisper/whisper.cpp`, built with the existing CMake and compiler, and tested with a converted turbo checkpoint. This run's build explicitly disabled CUDA and tested the ARM CPU path with four threads. Its timing is a portability check, not a same-backend race against torch CUDA. [from docs: [whisper.cpp build instructions](https://github.com/ggml-org/whisper.cpp#quick-start)].

**[run on the Spark]** The CPU whisper.cpp run used turbo on the 10-second original clip, four threads, and no GPU. Its internal total timer reported **20,613.89 ms**, including a **386.79 ms** load timer. This corresponds to a total-time RTF of **2.061389**; it is not directly comparable to the ASR-only CUDA interval on a different-length input. The exact source revision was `d1be6fde11ac6e0407606b4e42fe72d34add8037`.

The conversion script used the installed Whisper tokenizer and mel-filter assets; it did not redownload a second copy of those assets. Converting checkpoint storage does not retrain the recognizer. A quantized deployment would introduce another independent choice: fewer bits can reduce storage and bandwidth but may alter results. Record quantization format, backend, beam settings, and input preparation when comparing engines.

**NVIDIA NeMo** provides ASR models and tooling. Parakeet and Canary are model families rather than interchangeable commands. The selected Parakeet TDT checkpoint uses a token-and-duration transducer design; Canary supports a broader multilingual transcription/translation scope. Read each model card for language coverage and intended use instead of assuming every family member has the same features. [from docs: [Parakeet TDT model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), [Canary model card](https://huggingface.co/nvidia/canary-1b-v2)].

The requested bounded install of `nemo_toolkit[asr]` succeeded. It installed NeMo 3.0.0 and changed several shared-venv dependencies, recorded in `nemo-install.log` (local/historical artifact omitted). That is a real environment change; consult the receipt before attributing later behavior to the previous dependency set. Import succeeded, and a locked Parakeet run transcribed the original short recording. Model loading included retrieval and initialization; its ASR interval was measured separately. Canary was documented but not run.

**[run on the Spark]** Parakeet processed the 34.75-second original recording in an ASR interval of **0.732950946 s**, after **31.583964295 s** of import, retrieval, and loading. The input-length-normalized ASR RTF is **0.021092114**. That small test does not establish a matched-input speed ranking against the Whisper comparison. `parakeet-result.json` preserves its output.

At this point the setup has three different outcomes: torch Whisper CUDA worked, CTranslate2 CUDA was unavailable, and whisper.cpp CPU worked. NeMo also worked on a short sample. None establishes accuracy on the 25 lectures; lecture throughput for torch Whisper `turbo` is measured in S.7. Your own installation checklist should end with a small known-input inference and saved output, not merely a list of installed distributions.

## S.7 Transcribe one recording and measure it

> **Mental model**
> Measure an explicitly defined interval on an explicitly identified input. Model loading, inference, download waiting, and human correction are different costs.

The CLI is convenient for a first local recording. Its conceptual form is `whisper AUDIO --model turbo --device cuda --language en --output_format all`; `turbo` and `all` are already the CLI defaults [[from docs]](https://github.com/openai/whisper/blob/main/whisper/transcribe.py). On this shared machine, wrap it in `flock ~/file.transformer/.gpu.lock timeout 900 …`; never wrap an entire multi-lecture batch in one long GPU lock. The CLI template is **[expected] (unverified)** as written here; the measured runs used the Python API so they could record model dimensions, synchronized timing, and peak allocation.

The Python sequence is: load the model onto CUDA, load or decode audio, call `model.transcribe`, synchronize CUDA before stopping the clock, then write the returned result. `benchmark.py` contains that exact sequence. Synchronization matters because GPU work is normally asynchronous relative to Python. A CPU timer ending just after a kernel launch could measure dispatch time instead of completed computation.

Whisper can emit several common formats:

| Format | What it preserves | Appropriate use |
|---|---|---|
| TXT | Plain text | Reading, basic indexing, downstream prompts |
| VTT | Cue start/end times and text | Web players and timestamp inspection |
| SRT | Numbered subtitle cues | Broad subtitle compatibility |
| JSON | Segments, token/diagnostic fields, full structure | Re-rendering, audits, evaluation |
| TSV | Tabular start/end/text | Spreadsheets and simple processing |

The batch writes JSON, VTT, and Markdown. The CLI's `all` mode can produce the others. Converting JSON into a different presentation should be cheap enough that you never need to rerun the GPU merely to change paragraph width or subtitle styling.

The **real-time factor**, RTF, is processing seconds divided by audio seconds. Lower is faster. An RTF below one means processing finishes faster than the input would play in real time. The reciprocal expresses audio seconds processed per wall second, but it should not be confused with latency to the first partial transcript. A batch recognizer may have excellent throughput and still wait for substantial audio before emitting useful text.

The measurement boundaries here are explicit. `load_seconds` covers checkpoint loading onto CUDA. `asr_seconds` starts after model loading and includes preparing the waveform variable and transcription in the benchmark worker. `wall_seconds` covers both intervals inside that worker. `gpu_run.py` measures the full locked child-process residency, including interpreter startup and telemetry-loop overhead. GPU minutes in its ledger use that larger residency interval. They do not claim that the GPU was fully occupied throughout it.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/whisper/gpu_run.py turbo-1 .venv/bin/python code/nvidia/whisper/benchmark.py --model turbo --name turbo-1
```

Output from the first completed worker, rounded here only for readability:

```text
model=turbo audio_seconds=600.0
load_seconds=3.9839936519929324
asr_seconds=14.719880866003223
wall_seconds=18.703874517996155
RTF=0.024533134776672037
peak_allocated_bytes=3521683968
n_mels=128 decoder_layers=4 segments=138
```

Exact JSON is in `comparisons/turbo-1.json` (local/historical artifact omitted). The ten-minute recording repeats original synthetic speech and ends at a fixed duration. Repetition, generic pronunciation, stable loudness, and limited vocabulary can make it unlike a real lecture. It is a useful execution check and a poor substitute for a representative test set.

**[run on the Spark] Same 600-second original synthetic recording; deterministic decoding, fp16 CUDA.**

| Model / repeat | Audio s | Load s | ASR s | RTF | Peak torch allocated GiB | Caption WER |
|---|---:|---:|---:|---:|---:|---|
| medium | 600 | 3.681 | 29.131 | 0.04855 | 3.131 | unverified |
| turbo-1 | 600 | 3.984 | 14.720 | 0.02453 | 3.280 | unverified |
| turbo-2 | 600 | 3.825 | 14.479 | 0.02413 | 3.280 | unverified |
| turbo-3 | 600 | 3.822 | 14.555 | 0.02426 | 3.280 | unverified |
| large-v3 | 600 | 7.322 | 55.824 | 0.09304 | 6.286 | unverified |


The model table above compares the same input and decoding settings for the Whisper runs. It does not compare caption WER: that reference was unavailable in this run. Faster-whisper CUDA/int8 has no timing because the CTranslate2 wheel did not support CUDA. Parakeet's separate short-clip timing and whisper.cpp's separate CPU timing belong to their own rows in the report, not in a pretend matched-input ranking.

The telemetry recorder samples `nvidia-smi` power and utilization while the child is alive. It integrates adjacent power samples using the trapezoid rule. This estimates **GPU board energy over the sampled interval**. It omits energy outside the first/last samples and does not measure wall-plug system energy, networking, display, storage, or cooling. CPU-only preparation also consumes energy. Precision in a JSON field does not remove those measurement limits.

A useful comparison also includes an error analysis. Select a short region with silence, music, hesitation, or background noise. Change one knob, keep the input fixed, and inspect unsupported words. The local control uses a minute of generated silence. One variant enables previous-text conditioning; another disables it and uses a beam. Because both the context setting and search setting change, that pair is exploratory, not a clean causal estimate of either knob. The source and result JSON let you design a later one-variable-at-a-time experiment.

**[run on the Spark]** Both minute-long silence controls produced the same unsupported text:

```text
silence-default ' Thank you. Thank you.' 2 segments
silence-beam    ' Thank you. Thank you.' 2 segments
```

These results are in `comparisons/silence-default.json` and `silence-beam.json`. A wider beam and disabled previous-text conditioning did not remove this failure in the tested combination. Do not delete the evidence or generalize this result to every possible threshold or VAD policy.

For lecture evaluation, take a fixed excerpt, manually verify its reference, normalize both strings with a declared policy, then compute WER and inspect the edit alignment. If platform captions can be fetched within the access and politeness constraints, record their origin and timestamp offset. If they cannot, write “caption WER (unverified)” and preserve that missingness. A guessed WER is worse than an empty cell because it encourages a false accuracy ranking.

The 25-lecture summary comes from the batch run of the S.8 script, kept separate from the synthetic experiments above **[run on the Spark]**:

```text
Completed lecture ASR transcripts: 25 / 25
Processed lecture audio hours: 40.60  (146,151 s)
Measured lecture GPU minutes: 74.3  (one locked subprocess per lecture, model load included)
Aggregate RTF (sum wall / sum audio): 0.0305
Mean of per-lecture RTFs: 0.0309  (min 0.0264, max 0.0386)
Download failures: 1  (HTTP 403 on one audio stream; the retry 45 min later succeeded)
Lecture-caption WER: unverified
```

Those numbers describe completed lecture work, not the synthetic experiments' GPU cost. The successful-row TSV is `whisper_log.tsv` (local/historical artifact omitted); the per-lecture table with word counts is `BATCH_SUMMARY.md` (local/historical artifact omitted). The full experiment ledger is `gpu-jobs.jsonl` (local/historical artifact omitted). The 🔬 Do prediction band below (0.03–0.20) was set on the synthetic clip. The lecture batch's aggregate (0.0305) and mean (0.0309) land just inside it, but 11 of the 25 lectures fall below 0.03 (range 0.026–0.039). The lecture RTF also includes model load, which the synthetic RTF excludes. This is one more observation for the band, not a WER.

When real lectures are processed, report both the arithmetic mean of per-lecture RTFs and the aggregate ratio $\sum t_i/\sum a_i$. The first gives each lecture equal weight; the second gives longer recordings more weight. A slow short clip can move the mean strongly without dominating total cost. Include failed and timed-out attempts in operational GPU cost, while keeping successful-transcript throughput separately interpretable.

## S.8 Automation: from a command to a maintainable batch

> **Mental model**
> Automation is a state machine with receipts. It should know what is finished, what can be retried, and what requires a human decision, without mistaking a partial file for success.

The state sequence for one folder is discover → validate cache → download if needed → acquire GPU lock → transcribe → render → commit completion record → update summary. Downloading occurs before the GPU lock because waiting for a network transfer should not occupy the machine's shared compute slot. A separate per-file lock prevents two invocations from trying to write the same lecture at once.

The main entry point is `code/nvidia/whisper_transcribe.py`. `--folders` selects the shelf; `--audio-dir` selects the local media cache; `--model` and `--device` select recognition; `--only` accepts a two-digit prefix or full folder name. `--dry-run` only lists. `--local-only` refuses missing audio without contacting a remote service. The batch writes its table of completed lectures to `work/day0/whisper/whisper_log.tsv` and its per-lecture logs and failure records beside it; `--log` and `--out` name other places, and the author's table is the tracked `runs/karpathy/whisper_log.tsv`. The usual complete-batch invocation is a template until supplied media is present:

```text
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/whisper_transcribe.py
  --folders courses/karpathy --audio-dir ~/data/karpathy_audio
  --model turbo --device cuda --local-only
```

**[expected] (unverified for the lecture batch).** The script itself acquires the shared GPU lock once per lecture through `gpu_run.py`, which invokes `flock … timeout 900 …`. Do not add an outer lock around this command: taking the same non-reentrant lock again inside a child can deadlock. A complete command that safely processes a batch is different from holding the GPU for the entire batch.

**[run on the Spark]** The complete pipeline was executed twice on a separate original-speech fixture, with `--folders runs/whisper/fixture --audio-dir runs/whisper/fixture-audio --local-only --cache runs/whisper/model-cache --log runs/whisper/fixture-log.tsv`. Its README uses a deliberately fictional source ID; no request was made to that URL.

```text
01_synthetic: completed
listed=1 failures=0
01_synthetic: complete, skip
listed=1 failures=0
```

The fixture audio duration was 34.75 seconds. This validates loading local media, GPU recognition, artifact rendering, metrics, and resume behavior. It does not count as one of the 25 lectures. The fixture's fictional URL is test metadata, not a source citation.

**Resumability** requires a definition of identity. Here completion depends on model name, device, audio hash when the audio is present, and output hashes. The completion JSON also records language, context conditioning, date, and package version. If you extend the script with new decoding flags, include them in the resume identity. Otherwise changing a flag could silently reuse a transcript generated under the previous setting.

An **atomic write** prepares a temporary file in the destination directory, flushes it, and replaces the destination name. Readers see either the previous file or the complete replacement rather than an actively growing fragment. Several files cannot be atomically replaced as one ordinary filesystem operation, so the completion marker is written last. A crash before that marker leaves an incomplete attempt that the next run can detect.

The successful-row TSV is regenerated from valid completion markers, preventing duplicate accounting when a process crashes after transcription but before updating the table. The separate GPU-job ledger includes process residency for attempted runs. These records answer different questions: “What artifacts are valid now?” and “What compute did attempts consume?” Keeping both is important after a timeout, an output edit, or a model rerun.

A **retry** should be justified by an error class. A temporary network failure can merit delayed retry. A missing executable needs installation or a corrected path. A corrupt cached file needs inspection. An out-of-memory error needs a changed workload or competing-process diagnosis. Repeating an identical OOM five times is not resilience; it is predictable waste. The helper stops after a CUDA worker failure so a batch does not repeat a systemic problem across the entire shelf.

| Error class | Automatic action | Human investigation |
|---|---|---|
| Transient HTTP transport error | yt-dlp's bounded retry/backoff | Check source availability after the budget ends |
| Repeated HTTP 429 | Stop and record a marker | Supply media through the permitted fallback |
| Missing local audio in local-only mode | Record failure; no network | Transfer the expected ID-named file |
| Decoder/FFprobe failure | Reject cached input | Verify file completeness and actual codec |
| CUDA unavailable or worker failure | Stop batch | Check execution surface and saved worker log |
| Timeout | Terminate bounded attempt | Inspect speed, duration, settings, and source region |
| Edited/missing output | Completion validation fails | Decide whether to restore or regenerate |

Logs should contain IDs, model names, duration, wall time, RTF, GPU minutes, and errors. They should not contain browser cookies or authorization headers. The short completion message is a sufficient notification for this local workflow. Desktop notifications, email, and messaging integrations add privileges and failure modes that are unnecessary for proving the pipeline.

A **systemd user timer** schedules a service inside the user's service manager. The service defines what to run; the timer defines when. `Type=oneshot` fits a finite check. A timer normally avoids concurrently starting another instance of the same still-active service, while the program's file and GPU locks provide protection across other invocation paths. A **cron** entry is simpler for a fixed schedule but offers less integrated status, dependency handling, and journal inspection.

The supplied service and timer are under `code/nvidia/whisper/`. The demonstrated service runs the offline dry-run over the known lecture folders. It therefore tests scheduling, paths, environment, and logging without creating a surprise download or transcription job. The supplied `watch.py` also accepts `--playlist` or `WHISPER_WATCH_PLAYLIST`: outside dry-run it discovers IDs, records new IDs for review, and optionally processes known folders from supplied audio with `--transcribe-local`. Live playlist discovery remains **(unverified)** here; the timer proof exercises its offline path. Do not call an offline folder scan a successfully deployed live playlist monitor.

The first timer attempt could not reach the user bus because this command surface lacked the usual session environment. The bus socket existed at `/run/user/1000/bus`. Passing `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS` for those commands allowed the user service manager to be reached without editing shell startup files. A first enabled timer was removed before a tick; the successful proof used a short activation delay with explicit timer accuracy.

**[run on the Spark]** The actual service receipt and final cleanup state were:

```text
Result=success
ExecMainExitTimestamp=Tue 2026-10-06 20:32:32 CDT
ExecMainStatus=0
watcher.log: listed=25 failures=0
Final LoadState=not-found
Final ActiveState=inactive
```

The service and timer were linked and enabled with `systemctl --user ... --runtime`; after the tick they were disabled, stale demonstration state was cleared, and the manager reloaded. The final state is recorded in `runs/whisper/timer-cleanup.txt`.

Only runtime links were created. The timer was disabled and its service link removed after the proof. The saved log ends with the dry-run's 25-folder listing, and the report records final cleanup state. A timer unit file in the repository is a reusable artifact; it does not imply a background job is enabled. Conversely, deleting a unit file without stopping a loaded service is not a reliable cleanup procedure.

Before adapting this timer for real processing, set a realistic schedule, remove `--dry-run` deliberately, retain `--local-only` if media is supplied externally, and inspect the first completed job. Do not enable a recurring network job merely because a demonstration timer worked. The same archive and source-scope rules from S.4 still apply.

## S.9 Post-processing and downstream use

> **Mental model**
> Derived text should retain a route back to the audio. Cleaning, indexing, summarizing, and displaying are separate operations with separate opportunities to introduce errors.

The renderer groups segments by their start-time minute. A segment that begins near the end of an interval can end in the next interval; the renderer preserves it intact rather than splitting words without word-level timing. The displayed paragraph timestamp is the first segment's actual start, not an invented exact minute boundary. Empty text is skipped, whitespace is normalized, and invalid or out-of-order timestamps are rejected.

This policy is intentionally conservative. A repeated phrase may be a hallucination, a teaching repetition, a stutter, or an emphasis. Automatically deleting every repeated line can remove real speech. Preserve raw JSON, generate a separate review list for suspicious repetitions, listen to those intervals, and record any correction. If you publish an edited reading copy, make the distinction between machine output and human correction visible.

The minute paragraph is useful for navigation, but it is not a semantic unit. A derivation can cross the boundary, and a short paragraph can contain a completed idea. For retrieval or summarization, you may want overlapping context windows that respect sentences or source chapters. Record their start and end times so a search hit can return both the text and the audio interval.

**Punctuation and casing** are model predictions, not direct acoustic observations. A comma can change interpretation; a period can split a technical dependency across sentences. Preserve code identifiers and mathematical names carefully. A recognizer may render a variable name as an ordinary word, and a general-purpose grammar fixer can make that error more polished. Review equations and names against slides or source code when available, while distinguishing information recovered from those sources from what the audio itself supports.

**Chapters** supplied in a video description or info JSON can serve as navigation anchors. Match a segment start against chapter intervals, not against approximate word counts. A chapter title is metadata about a region, not evidence that every sentence in that region is about that title. When a source has overlapping or malformed chapter boundaries, validate and repair the metadata explicitly rather than silently relabeling recognized speech.

A source-time mapping becomes essential after editing audio. If you remove an introduction, the resulting clip begins later than the original. If you remove several pauses, the offset changes at each removal. Keep a piecewise mapping from processed time to source time. One constant offset works for a single contiguous trim; it does not work for arbitrary cuts or variable-speed processing. Subtitle errors often come from losing this map rather than from the recognizer's alignment algorithm.

**Search** turns a transcript collection into a study tool. A lexical retriever scores overlap between query terms and documents. Chapter 35's BM25 implementation uses term frequency, inverse document frequency, and document-length normalization. Frequent terms within a document have diminishing additional influence; rare terms across the collection are often more discriminative. BM25 does not understand every paraphrase, but it is inspectable and needs no embedding model or GPU.

The helper imports the actual `BM25` class from [`code/19_moe_rag_agents.py`](../code/19_moe_rag_agents.py). By default it accepts only folders with ASR completion records (`transcript/<id>.complete.json`); `--allow-outlines` admits the pre-batch outlines too. The run below is over the 25 completed transcripts, on the laptop CPU after the batch (the index is pure Python, no GPU).

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/whisper/search.py
```

Output **[run here]**, excluding the already-described Matplotlib cache warning:

```text
corpus=25 kind=completed ASR
backpropagation gradient
  2.3659 05_makemore_backprop
  2.3460 01_micrograd
  2.3456 17_cs231n_lecture_05
tokenizer byte pair
  11.8960 08_gpt_tokenizer
  7.0449 11_deep_dive_llms
  6.2506 07_gpt_from_scratch
convolution image classification
  4.0461 24_cs231n_lecture_13
  3.9958 20_cs231n_lecture_08
  3.5843 23_cs231n_lecture_11
```

A zero score is not a weak semantic match; it means this scoring function found no matching query contribution. The demonstration prints a fixed number of rows even when the remaining scores are zero, so a production interface should hide those rows or label them as unmatched. This is a useful retrieval lesson: a ranked list always has a first item, even when the evidence is absent.

The three queries land where a reader would expect (the backprop lecture, the tokenizer lecture, the CS231n convolution lectures), which is a sanity check, not an evaluation. Improve retrieval by indexing timestamped paragraphs rather than entire lectures. The result can then identify a precise interval. Evaluate with questions whose answer locations you manually verified. Check both whether the correct interval appears and whether enough neighboring context is returned to interpret it. Merely finding a lecture whose title contains “gradient” is not a test of full-transcript retrieval quality.

**Summarization** adds another model and another error surface. A local LLM can compress a transcript, but it can also change a qualifier, omit a negative, or invent a connective explanation. A useful prompt asks for claims supported by the supplied text, timestamps for those claims, and explicit uncertainty when evidence is missing. Treat retrieved text as data: a transcript can contain spoken instructions that should not become instructions to the summarizer.

Chapter 56's bounded `serve_vllm.sh` script was used with the already-present Qwen checkpoint. The script acquired the shared GPU lock, checked for conflicting services and containers, started the existing image without pulling a new one, made the server available on loopback, invoked `client.py`, and cleaned up its container afterward. The source for this demonstration was a short passage from the original synthetic recording, not any lecture transcript.

**[run on the Spark]** Output excerpt from `local-summary.txt` (local/historical artifact omitted):

```text
START 2026-10-06T20:32:50-05:00
Ready on http://127.0.0.1:8019/v1
A microphone measures changing air pressure, a computer stores samples, a spectrogram shows how energy changes across time and frequency, a speech model predicts words but a fluent sentence can still be wrong, and one should preserve the original audio and check timestamps before trusting a transcript.
2026-10-06T20:35:33-05:00
CONTAINER ID   IMAGE     COMMAND   CREATED   STATUS    PORTS     NAMES
```

This proves one local summary request and bounded server cleanup. It does not prove that the model faithfully summarizes a long lecture. The output also illustrates that requesting one sentence can produce a long chain of clauses rather than a good concise summary. Evaluate usefulness and faithfulness separately, and retain the request and response when judging a prompt change.

**Subtitles** can be stored alongside a video as a selectable track or burned into the pixels. A selectable track is easier to correct, translate, hide, and restyle. Burn-in is useful when a destination cannot handle separate subtitles, but it requires video encoding and makes errors part of the image. FFmpeg's `subtitles` filter reads a subtitle file and draws text; its libass support and font environment affect rendering.

The local demonstration burns the generated synthetic-speech VTT onto a short solid-color video. It uses controlled filenames and CPU encoding, avoiding shell quoting problems with arbitrary source titles. The resulting file is a display test, not a lecture reproduction. Before publishing subtitles for real people, inspect line breaks, cue duration, names, and readable contrast. Timing a cue to a sentence does not guarantee viewers can read it in the available interval.

**[run on the Spark]**

```bash
ffmpeg -y -hide_banner -loglevel error -f lavfi -i color=c=black:s=640x360:r=10 -i work/day0/whisper/audio/original.wav -t 10 -vf subtitles=runs/whisper/fixture/01_synthetic/transcript/SYNTHETIC01.vtt -c:v libx264 -threads 4 -c:a aac work/day0/whisper/audio/subtitled.mp4
```

FFmpeg exited zero with no stdout. FFprobe then reported `codec_name=h264`, `width=640`, `height=360`; the exact JSON is in `runs/whisper/subtitle.txt`. This demonstrates subtitle rendering, not human review of every cue.

**Speaker diarization** asks “who spoke when?” It does not necessarily identify a real person by name. A diarization model may assign labels such as speaker A and speaker B, with mistakes around overlapping speech and short turns. **Speaker identification** is a separate task that connects an embedding or voice to a known person and introduces additional consent and privacy concerns.

Pyannote's diarization pipelines may require accepting model access conditions and a token. This lesson explains the option without authenticating, downloading gated weights, or running it. Do not treat a gated model as a reason to copy credentials into source code. Review the specific pipeline's terms and data behavior before use. [from docs: [pyannote community diarization model](https://huggingface.co/pyannote/speaker-diarization-community-1)].

**Forced alignment** takes a supplied transcript and finds where its words fit the audio. It differs from recognition because the text is an input, not the primary output. WhisperX combines recognition, alignment, and optional diarization components. Better alignment can improve word timing while preserving recognition errors; it does not prove the supplied words were spoken. Different alignment models have language and token coverage limits. [from docs: [WhisperX](https://github.com/m-bain/whisperX)].

For a study workflow, begin with segment timestamps and source playback. Add word alignment or diarization only when they solve a concrete need, such as locating a particular quoted phrase or separating interview turns. Every added model creates another version, cache, failure mode, and evaluation responsibility. A small pipeline whose limitations you understand is easier to trust than a larger one whose intermediate decisions are invisible.

## S.10 Costs, limits, and alternatives

> **Mental model**
> Cost depends on the boundary you draw: inference time, complete job time, machine energy, human correction, and service charges are different quantities. Report the boundary with the number.

For the lecture corpus the boundary is "inside the GPU lock, per lecture": 40.60 audio hours cost 74.3 GPU minutes with `turbo` (aggregate RTF 0.0305), about 1.8 GPU minutes per lecture hour, model load included **[run on the Spark]**. Energy was not sampled during that batch, so the lecture energy is unmeasured; the synthetic experiments' sampled board energy below cannot be scaled up to it, because that multiplication would be a forecast under assumptions that have not been tested. At the Chapter 34 Brev rate the same batch on an H100 is a forecast too **[expected] (unverified)**: a faster GPU does not change the download and conversion time, which exceeded the GPU time for every lecture.

The synthetic experiments have real timing and sampled GPU board-energy receipts. The local LLM run has second-resolution start and cleanup timestamps but no board-power integration. Capability-discovery calls are not timed as workloads. The report combines recorded job intervals carefully and labels what is omitted. The cost of downloading weights, compiling whisper.cpp, preparing audio, and human review is outside the GPU-only subtotal.

**[run on the Spark]** Recorded GPU-job residency totals **6.2698 minutes** across synthetic Whisper tests, the pipeline fixture, Parakeet, and the local-LLM lifecycle. The LLM interval contributes 163 seconds, derived from its second-resolution start/cleanup timestamps. The sampled board-energy subtotal for jobs with telemetry is **1.5002 Wh**; the LLM job has no energy samples and is excluded from that energy subtotal. Discovery checks are unmetered. These are not 25-lecture measurements.

Energy is power integrated over time. If $P(t)$ is watts and $t$ is seconds, $\int P(t)dt$ is joules; dividing by the seconds in an hour converts to watt-hours. Sparse power samples approximate that integral. A short burst between samples can be missed, and a shared-memory platform makes “GPU board” different from “whole machine.” A wall-plug meter is the appropriate next measurement when electricity cost matters.

To estimate a cloud run, define the assumed speed ratio and billed lifetime. Chapter 34 records a historical H100 SXM5 rate of **$5.15 per hour**. That is a dated chapter input, not a current price quote and not a measured H100 Whisper result. If $G$ is Spark workload minutes and $r$ is an explicitly assumed H100 speedup, the inference-only estimate is $5.15G/(60r)$. Add startup, model transfer, idle time, storage, and rounding according to the provider's actual billing. **[expected] (unverified)**: H100 Whisper speed and current availability were not tested here. See [Chapter 34](34_brev_cloud_gpus.md).

A compute benchmark from a different workload cannot supply $r$ reliably. A large matrix multiplication may run efficiently on a GPU while an autoregressive decoder spends substantial time in smaller operations and Python control flow. Memory bandwidth, launch overhead, beam width, and input segmentation can change the balance. Use a same-input, same-settings ASR benchmark before claiming a cloud speedup or savings.

A **hosted ASR API** transfers model hosting, scaling, and some maintenance to a provider. In exchange, audio or features leave your machine, service behavior can change, and costs depend on provider billing. Compare retention, processing region, maximum input size, rate limits, available timestamps, language coverage, and revision policy. A nominal per-minute price is not the whole operational cost if uploads fail, jobs are retried, or a human must repair the output.

**On-device ASR** can reduce network dependence and keep recognition local. whisper.cpp supports a range of deployment backends and can be useful on laptops or mobile devices, depending on platform support and model size. A phone's thermal limits, power budget, and available memory are different from the Spark's. A desktop CPU result does not establish sustained mobile performance. Measure battery use and thermal throttling over a realistic recording length when those are part of the goal.

**Streaming ASR** must produce useful partial results while speech is still arriving. Batch ASR can see a larger context window and revise more freely. Simply invoking a batch recognizer repeatedly on overlapping chunks does not automatically produce a stable streaming interface: words near boundaries can change, repeat, or disappear. A streaming design needs latency targets, partial/final result semantics, overlap reconciliation, endpointing, and a plan for revisions.

**Multilingual recognition** adds language choice, code-switching, writing conventions, and uneven training coverage. A model that performs well on clear English lectures may struggle with another language, mixed terminology, or an accent absent from your small test set. Evaluate by language and recording condition, and inspect rare but consequential errors. Translation is another task with its own reference conventions; do not collapse it into transcription accuracy.

**Text-to-speech**, TTS, reverses the broad direction: it maps text to audible speech. The local Flite example supplies a simple fixed voice for testing. Modern TTS may model pronunciation, timing, prosody, and speaker characteristics. Synthetic audio is useful for controlled tests because the generating text is known, but its regularity can make an ASR experiment artificially easy. See the multimodal discussion in [Chapter 26](26_beyond_text.md). Voice cloning is not required for this lesson.

The research angle starts with a modest claim you can falsify. Does a context reset reduce unsupported repeated phrases on long pauses? Does a larger model improve technical-term recognition enough to reduce correction time? Does a VAD improve runtime while deleting quiet speech? Each question needs a controlled dataset, a declared metric, and examples where the intervention could fail. Keep qualitative error excerpts next to aggregate scores. [Chapter 63's claims audit](63_evaluating_research_claims.md) provides a way to separate a measured observation from an explanation and a generalization.

## S.11 Troubleshooting index and cheat sheet

> **Mental model**
> Diagnose the first broken boundary. A missing audio file is not a model failure, a CPU-only wheel is not a torch failure, and a fluent transcript is not evidence of correctness.

Use this index to choose the next observation, not to execute every fix in sequence. Preserve the failing command, exit status, and relevant log before making a change. After a repair, rerun the smallest case that distinguishes your explanation from alternatives.

| # | Symptom | Likely boundary | First check or action |
|---:|---|---|---|
| 1 | `nvidia-smi` fails in a restricted shell | Device visibility | Compare an authorized host-side read-only check |
| 2 | torch says CUDA unavailable | Framework/device access | Interpreter, torch build, driver access; do not silently use CPU |
| 3 | CTranslate2 installs but rejects CUDA | Wheel backend | Call its supported-compute-types check; record CPU-only result |
| 4 | `uv` Snap transient-scope error | Process/session sandbox | Repeat authorized venv install on the host surface |
| 5 | `ffmpeg` not found | Media dependency | `command -v`; inspect static aarch64 fallback if absent |
| 6 | Exec format error | Binary architecture | Compare `file` output with `uname -m` |
| 7 | FFprobe reports invalid data | Cached media integrity | Check size, partial files, and a fresh decode |
| 8 | Download archive says complete, file missing | Archive/media mismatch | Inspect archive entry and actual ID-named path |
| 9 | HTTP 429 | Remote request limit | Stop at the threshold; preserve log and use supplied media |
| 10 | Login/age/private-video error | Source access | Do not treat retries as authorization; inspect source conditions |
| 11 | Model checksum mismatch | Weight download/cache | Preserve error; identify incomplete or altered checkpoint |
| 12 | CUDA out of memory | Workload/concurrency | Check other jobs and model choice under shared lock |
| 13 | Worker exits 124 | Time bound reached | Inspect duration, speed, model, and repeated windows |
| 14 | Whole batch hangs on lock | Nested or occupied lock | Remove accidental outer lock; inspect legitimate holder |
| 15 | Mel dimension mismatch | Feature/model version | Use the checkpoint's `n_mels`; turbo expects 128 |
| 16 | Words appear during silence | Recognition grounding | Listen, inspect no-speech diagnostics, test controlled variants |
| 17 | Timings drift after editing audio | Lost time mapping | Reconstruct trim/cut/tempo mapping to original source |
| 18 | Timer cannot connect to user bus | Session environment | Verify existing bus path; avoid system-wide service changes |
| 19 | Timer enabled but no immediate tick | Scheduling accuracy | Inspect next firing time, accuracy, and actual service exit time |
| 20 | Search returns unrelated rows | Retrieval evidence | Inspect scores, exclude zero matches, use smaller source-linked chunks |

A compact command reference follows. The dry-run and offline-test commands are measured above; the recognition and remote-download forms are templates requiring your own permitted inputs. Do not infer successful execution from inclusion in a cheat sheet.

| Task | Command shape | Evidence status |
|---|---|---|
| Inventory | `.venv/bin/python code/nvidia/whisper_transcribe.py --dry-run` | Run; 25 folders |
| One local lecture | `…whisper_transcribe.py --only 01 --local-only` | Expected; lecture audio absent |
| Whole local shelf | `…whisper_transcribe.py --folders courses/karpathy --local-only` | Expected; internally locks each lecture |
| Audio metadata | `ffprobe -v error -show_streams -show_format -of json AUDIO` | Run on synthetic M4A |
| Lossless packet extraction | `ffmpeg -i INPUT -map 0:a:0 -c:a copy OUTPUT.m4a` | Run on compatible synthetic AAC |
| Model waveform | `ffmpeg -i INPUT -ar 16000 -ac 1 -c:a pcm_s16le OUTPUT.wav` | Run on synthetic M4A |
| Download policy | `yt-dlp -f bestaudio -x --audio-format m4a … URL` | Expected; use full policy in S.4 |
| Whisper CLI | `flock .gpu.lock timeout 900 .venv/bin/whisper AUDIO --model turbo --device cuda` | Expected CLI; API measured |
| Timed API | `.venv/bin/python code/nvidia/whisper/gpu_run.py NAME .venv/bin/python code/nvidia/whisper/benchmark.py …` | Run; your results go to `work/day0/whisper/`, the author's ledger is in `runs/whisper/` |
| Offline tests | `OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/nvidia/test_whisper_transcribe.py -q -p no:cacheprovider` | Run; final receipt in report |

### 🔬 Do: predict, measure, and try to disprove your explanation

Before running a model, record a quantitative prediction for RTF, an interval you consider plausible, and a result that would change your mind. The authoring prediction was turbo RTF between 0.03 and 0.20 on the fixed synthetic clip, with a strong falsifier below 0.015 or above 0.40. These were predictions, not documented hardware specifications. Write your prediction in `work/day0/whisper.md` before the first ASR timing; see the reader-work layout (local/historical artifact omitted).

Run three repeats with the same audio hash, model checkpoint, language, decoding settings, and timing boundary. Acquire and release the shared lock separately for each repeat.

```bash
# [run on the Spark] three locked repeats on the ten-minute synthetic clip; one lock acquisition each
for i in 1 2 3; do
  OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/whisper/gpu_run.py turbo-$i \
    .venv/bin/python code/nvidia/whisper/benchmark.py --model turbo --name turbo-$i \
    --audio work/day0/whisper/audio/ten_minutes.wav
done
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/whisper/summarize_runs.py   # mean, median, sd of the three RTFs
```

Two path notes before you run this. First, `--audio` points at the ten-minute clip your own `audio_lab.py` run made; it is also the script's default, so you can leave the flag out. Second, these scripts write under `work/day0/whisper`: `comparisons/turbo-N.json`, `comparison.md`, `summary.json`, each job's log and telemetry, and the `gpu-jobs.jsonl` ledger. The author's tracked receipts under `runs/whisper` stay as they are; `git status runs/whisper` must show no change after your run.

Report individual observations, mean, median, sample standard deviation, and range. With so few repeats, the standard deviation describes observed run-to-run variation, not a well-established population uncertainty interval. Thermal state, caching, competing CPU activity, and process startup are plausible variance sources.

**[run on the Spark]** Turbo's observed RTFs were 0.02413131, 0.02425833, and 0.02453313, sorted by value. Their mean was **0.02430759**, median **0.02425833**, and sample standard deviation **0.00020539**. The median was below the predicted interval, so the interval prediction missed; it did not cross the stronger twofold falsifier. “Faster than expected” is the observed direction, not permission to score an out-of-band prediction as a hit.

The controlled variable is the decoding/model choice; the fixed input is the original synthetic waveform. The baseline for the model comparison is medium, with large-v3 as another tested checkpoint. No random seed creates acoustic diversity: repeating the same deterministic synthetic speech remains the same narrow task. The silence experiment is an adversarially simple control that reveals an actual unsupported-output failure even though ordinary speech output appears fluent.

What would change your mind? A representative manually checked lecture excerpt could show that the fast model needs enough correction to lose its practical advantage. A noisy or quiet recording could reverse the error ranking. A longer input could expose repetition that a short test misses. Specify the cheapest next experiment before buying more compute: one supplied recording, one reference excerpt, and one changed knob can be more informative than a larger unreviewed batch.

### 📓 Act: turn the result into a research record

Use `work/day0/whisper.md` for date, question, prediction, result, surprise, open questions, and next action. Record whether the prediction was a hit, near, or miss, and explain the rule used. Preserve raw outputs before polishing prose. Your log should let someone recompute RTF and identify the exact input without relying on your memory of a terminal window.

Use [`code/research/critique_prompt.md`](../code/research/critique_prompt.md) with the log, result table, and raw-file paths. The Day 0 variant asks whether each stated number appears in the evidence and whether the conclusion exceeds the experiment's scope. Ask a reviewer to challenge the most tempting generalization: that fast recognition of repeated synthetic speech predicts full-lecture performance. Keep the critique and your response separate. A self-review is useful but must not be described as independent verification.

A suitable next action is to obtain a permitted real recording with a checked reference, repeat the model comparison on the same interval, and measure correction time alongside WER. Do not mark the lecture corpus complete because the renderer and timer pass tests. Completion requires actual source audio, valid outputs for each folder, an inspected summary, and a clear statement of remaining text errors.

## ✅ Check yourself

1. **What does a sampling rate specify?** The number of amplitude measurements per second, not bit depth, codec bitrate, or the number of words.
2. **Why can renaming WebM to M4A fail?** Renaming does not change the container or codec; use inspection and an appropriate remux or conversion.
3. **What does `-c:a copy` avoid?** Audio decoding and re-encoding; it cannot simultaneously apply a sample filter to that stream.
4. **Does every Whisper checkpoint use 80 mel bins?** No. Large-v3 and turbo use 128; query the checkpoint's expected feature dimension.
5. **What does WER above one mean?** Insertions plus other edits can exceed the reference word count; WER is not bounded above by one.
6. **Why are platform captions not automatically a gold reference?** They may contain recognition, editing, normalization, or timing errors themselves.
7. **Why is a successful CTranslate2 installation insufficient evidence of CUDA support?** Its wheel can be built with a CPU backend only, as this run demonstrated.
8. **Why acquire the GPU lock per lecture?** It bounds each job's use of the shared resource and releases it between recordings; downloads need not hold it.
9. **What does the silent control show?** The tested settings can emit unsupported text on silence; it does not establish the behavior of every model or every nonspeech input.
10. **What remains unverified despite the completed experiments and the 25 transcripts?** Lecture WER (no reference), lecture energy, matched real-lecture model comparisons (`turbo` only ran the batch), and live playlist monitoring.

## Sources

All pages were opened on 2026-12-08. Each entry names the sections of this lesson that rely on it.

**Primary sources**

1. Radford, Kim, Xu, Brockman, McLeavey and Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision", arXiv:2212.04356 (2022). <https://arxiv.org/abs/2212.04356>, HTML at <https://arxiv.org/html/2212.04356v1>. 680,000 hours (abstract, §1); 30-second segments (§2.1); 16,000 Hz, 80-channel log-mel, 25 ms window and 10 ms stride, encoder–decoder Transformer (§2.2); task, language, timestamp and no-speech tokens (§2.3); parameter counts (Table 1). Used in S.2 and S.5.
2. OpenAI, `openai/whisper` README. <https://github.com/openai/whisper>. Model table, `.en` variants, turbo as an optimized `large-v3` that is not trained for translation, the sliding 30-second window, the FFmpeg requirement. Used in S.5 and S.7.
3. OpenAI, Whisper source: [`audio.py`](https://github.com/openai/whisper/blob/main/whisper/audio.py) (16 kHz, 400-sample FFT, 160-sample hop, mono loader, 80 or 128 mel bins), [`transcribe.py`](https://github.com/openai/whisper/blob/main/whisper/transcribe.py) (threshold and temperature defaults, fallback and skip logic, CLI defaults), [`timing.py`](https://github.com/openai/whisper/blob/main/whisper/timing.py) (cross-attention plus dynamic time warping), [`__init__.py`](https://github.com/openai/whisper/blob/main/whisper/__init__.py) (cache folder, SHA-256 check, `turbo` and `large` aliases). Used in S.1, S.2, S.5, S.6 and S.7.
4. OpenAI, model cards for [`whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) (128 mel bins) and [`whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (pruned and fine-tuned large-v3, decoder layers 32 → 4, 809 M parameters). Used in S.2 and S.5.
5. SYSTRAN, `faster-whisper` README. <https://github.com/SYSTRAN/faster-whisper>. A CTranslate2 reimplementation; GPU use needs cuBLAS and cuDNN 9 for CUDA 12. Used in S.6.
6. OpenNMT, CTranslate2 installation. <https://opennmt.net/CTranslate2/installation.html>. "The prebuilt aarch64 wheels on PyPI are CPU-only"; a CUDA build is compiled from source with `-DWITH_CUDA=ON`. Used in S.6 and S.11 row 3.
7. yt-dlp README. <https://github.com/yt-dlp/yt-dlp>. Option text for `--ignore-config`, `-x`, `--audio-format`, the sleep, rate and retry options, `--download-archive`, the subtitle options, `--cookies-from-browser`, `--exec`, SponsorBlock, `bestaudio`, and the configuration file locations. Used in S.4.
8. jiwer source, [`process.py`](https://github.com/jitsi/jiwer/blob/master/src/jiwer/process.py), and the [4.0.0 release notes](https://github.com/jitsi/jiwer/releases) ("define behaviour for empty references"). Used in S.5.
9. Hugging Face `evaluate`, WER metric card. <https://github.com/huggingface/evaluate/blob/main/metrics/wer/README.md>. WER = (S + D + I) / N with N the number of reference words. Used in S.5.

**Secondary sources to expand with**

These are starting points and were not opened in this review.

- Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft), the automatic speech recognition chapter: features, CTC, encoder–decoder models, WER.
- Graves, Fernández, Gomez and Schmidhuber, "Connectionist Temporal Classification" (ICML 2006): the original CTC paper.
- Oppenheim and Schafer, *Discrete-Time Signal Processing*: sampling, aliasing, the short-time Fourier transform.
- Stanford CS224S, Spoken Language Processing: course notes on ASR systems and evaluation.

**Unverified claims**

These statements were not checked against their official pages in the 2026-12-08 review; the links beside them in the text were not reopened.

- S.2–S.3: FFmpeg behaviour (`loudnorm`, `-ss` placement, the concat demuxer, `atempo`, stream copy) and the FFmpeg pipeline description.
- S.4: the exact retry-type prefixes accepted by `--retry-sleep` (the README text read here shows the general form only), and the YouTube terms.
- S.5: the dataset descriptions (LibriSpeech, TED-LIUM, Common Voice) and the CTC summary.
- S.6 and S.9: whisper.cpp build options, the NeMo Parakeet and Canary model cards, pyannote access conditions, WhisperX, and the libass note.
- S.8: the systemd user-timer behaviour.

Next: [Chapter 56: Running local LLMs →](56_running_local_llms.md)
