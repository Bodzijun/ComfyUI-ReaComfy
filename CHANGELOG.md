# Changelog

All notable changes to ReaComfy are documented here.

## [0.6.10] - 2026-12-10

### Fixed

- `REAPER Chords → ABC` and `REAPER Chords → ABC Merge` dropped seventh chords and others YuE2 knows (`Am7`, `Bm7b5`, `C7sus4`, `Cm6`, `Cdim7`, `Cm(maj7)`) and turned `Cmaj7` into `C7`, a different chord. Chord names are now mapped onto the fifteen qualities YuE2's own scores use; extensions go to the nearest one (`Fmaj9` → `Fmaj7`, `G9` → `G7`, `Cadd9` → `C`).

### Changed

- Region names become the section names YuE2's scores use (`% verse`, `% pre-chorus`, `% interlude` ...) instead of `% verse 2` or `% guitar solo`.
- The YuE2 song template's note and the README say how to run Ruach Studio's YuE2-RS-FTW-4.6B with pytraveler's pack (YuE2 Options → checkpoint), its recommended settings and its style order.

## [0.6.9] - 2026-12-09

### Added

- REAPER Text Input and REAPER MIDI → YuE2 Score keep the text they received from REAPER (style, lyrics, chords, score) inside the workflow that ComfyUI saves with every result (issue #15). It shows on the node as "received from REAPER" after a run, and again when a saved FLAC or PNG is dropped back on ComfyUI, so a song can be traced back to what made it.

### Fixed

- YuE2 scores edited by hand (issue #13): `REAPER Score Output` no longer refuses a score whose header has a title (`T: Song name`), stray spaces (`L: 1/16`, `T: `), Windows line ends, blank lines or extra fields such as `C:`. The header is put back the way YuE2 reads it before the MIDI export, and the title names the imported take. The same clean-up runs on `score_abc` in REAPER MIDI → YuE2 Score, REAPER Chords → ABC Merge and REAPER Song Layout. The saved `.abc` file keeps your text as written.
- Result manifests (score, MIDI, text, video, audio) record when they were made, so the REAPER imports can take the newest one and say when it was made (ReaComfy 0.5.11).
- `REAPER Song Layout`: a song YuE2 remembers with a title in its score (`T: ...`) no longer stops with "This score cannot be read note by note: Expected native X:1 and blank T: header"; the remembered score is cleaned up the same way.
- Arrangement parts: more instruments are recognised in the style line (crash, ride, toms, timpani, lute, oud, fiddle, recorder, kalimba and others), so they become tracks instead of landing in the general `Style:` text.

## [0.6.8] - 2026-12-08

### Removed

- `REAPER Mova TTS` (added in 0.6.7). After testing it the quality was not worth its setup (a gated codec, a Hugging Face token and a 4 GB private environment). Its folder `ComfyUI/models/mova_tts/` can be deleted. For Ukrainian speech use `REAPER ZONOS3 TTS`.

## [0.6.7] - 2026-12-08

### Added

- `REAPER Mova TTS (Ukrainian, Voice Clone)`: Ukrainian text-to-speech with [mova-tts](https://github.com/MykhailoMS/mova-tts) (Apache-2.0). Four ready voices (tetiana, lada, mykyta, oleksa) or a voice cloned from 5–12 s of the selected REAPER item plus its exact words; numbers, Latin words and stress handled automatically (`за+мок` to set a stress yourself). Installs itself in `ComfyUI/models/mova_tts/` on first use (own Python 3.12, prebuilt llama.cpp, CUDA or CPU). The NeuCodec audio codec is a gated Hugging Face repo: accept its terms once and paste a read token into `hf_token`.

### Fixed

- `REAPER MIDI → YuE2 Score` reads polyphonic parts (a piano with chords and held notes) again. YuE2 keeps one note at a time per line (the top note of a chord, a note cut where the next starts), but its reduction could leave a lower held note starting under an earlier one, and the score stopped with "Vocal notes overlap at subbeats ... once quantized" (issue #8). The node now uses a reduction with the same rules that never overlaps; on parts YuE2 already read it gives the same line.

## [0.6.6] - 2026-12-07

### Added

- `REAPER Song Layout` brings the arrangement back too: the song's YuE2 style line is split into instrument parts and a general part (genre, mood, voice, tempo), written as `arrangement` in the layout. REAPER (ReaComfy 0.5.7) builds an `Arrangement` folder from it in the format **Send arrangement plan** reads, so the style line goes back to YuE2 as it came. New `style` input for songs YuE2 does not remember.
- `REAPER Song Layout`: `split_vocals` (off by default) also writes a vocal and a backing stem made with YuE2's own voice separator.
- `REAPER Text Input` (`arrangement`): the Arrangement folder's own `Style` item is added after `prefix_text`.
- `REAPER Song Layout`: a chord progression written into the style line ('em cmaj7 em cmaj7') is kept apart from the genre and mood (`arrangement.chords`) instead of filling the Style item.
- `REAPER Song Layout` runs on every queue (so `latest` follows new songs), takes a song of the same length only when its kept sound matches the audio (or it is the only one of that length), and says which song it used and its first lyric line. The layout carries a `created` time.
- `REAPER Song Layout`: new `song` input. Empty finds the song by the audio, and when the exact fingerprint misses (a FLAC saved another way, an MP3, a resampled file) by length among the songs YuE2 remembers; `latest` takes the song YuE2 made last; a key from YuE2's Saved songs window takes that song. With no audio joined it uses the sound YuE2 keeps beside the song. Clearer errors: how many songs YuE2 remembers, and songs sung without a score (cot off).

## [0.6.5] - 2026-12-07

### Added

- `REAPER Song Layout (YuE2 song → REAPER)`: brings a finished YuE2 song back into REAPER laid out like the song template. From the song's audio it recalls the score and lyrics YuE2 sang it from, measures where bar 1 falls in the audio and how fast the song really goes, and writes the sections, one timed entry per sung lyric line, the syllable under every vocal note, the chords, the meter and the tempo. REAPER builds regions, a `Lyrics` track, a `Chords` track, MIDI parts and the audio from it (ReaComfy scripts 0.5.6, **Import song layout**). Score and lyrics can also be given by hand.
- `example_workflows/reaper_yue2_song_to_reaper.json`.

## [0.6.4] - 2026-12-06

### Fixed

- YuE2 sang part names ("guitar, soft pad") instead of the lyrics. `REAPER Text Input` with field `arrangement` now returns one style line (your prefix, then the instruments) without `[Verse]`-style section headers, which YuE2 read as lyrics. The raw per-section plan is still available as `arrangement_sections`.
- `REAPER Chords → ABC` places REAPER chords on the bars where they sound (new `chords_timed` field), understands REAPER chord names such as `EbM`, and puts chords on multi-bar rests too.
- `REAPER Score Output` / `REAPER MIDI → YuE2 Score` find the YuE2-ComfyUI pack in any custom node folder. Without it the error now names the pack that is needed (pytraveler/YuE2-ComfyUI) instead of "No module named yue2_comfy"; ComfyUI-FL-YuE2 is a different pack.
- `REAPER MIDI → YuE2 Score` re-runs on every new REAPER export instead of reusing a cached score.

### Changed

- `REAPER MIDI → YuE2 Score`: `without_sections` defaults on, so YuE2 lays the lyrics along your melody (with section names in the score it sings the score as it is and ignores the melody phrases). With no MIDI in the REAPER export it outputs an empty score instead of failing.
- `REAPER Chords → ABC` works with or without a MIDI score: no melody means YuE2 writes the vocal line (or, with `without_melody` = chord-only, a chord-only score for an instrumental); no chords passes the score through.
- `REAPER Chords → ABC (Chord-only)` accepts timed chords: one chord per bar at the project tempo, sections starting at the REAPER regions.

### Added

- `example_workflows/reaper_yue2_song.json`: one YuE2 song graph for every case. What you export from REAPER decides the scenario (lyrics + chords, MIDI melody, MIDI only, free, instrumental); a bypassed group turns reference audio into a cover.
- `REAPER Pick Text (first non-empty)` node.

## [0.6.3] - 2026-11-27

### Changed

- `REAPER Audio Inpaint / De-Click Repair` rebuilt. The old version barely changed anything: its repair faded the correction in and out across the damaged region, so even at full strength most of a click stayed. Now:
  - Detection works on the whitened signal (short-term AR plus a 3-tap pitch predictor, forward and backward) and asks each candidate to stand out from the strongest events of the surrounding 40 ms, so pitch pulses, sibilants, drum hits and synth edges are not mistaken for clicks.
  - Damaged regions are rebuilt with least-squares AR interpolation (LSAR) with an order that grows with the gap and pitch taps when the context is periodic, so voiced speech keeps its harmonics across the gap. Filled gaps keep a little of the surrounding noise texture instead of going hollow.
  - Mouth/saliva noise is replaced only above 2 kHz; the voice below stays untouched. Digital dropouts (flat or zero runs) up to 50 ms are found and rebuilt in `auto` and `inpaint` mode.
  - No low-frequency thumps at the repair edges: clicks and mouth noise replace only the band above 120 Hz / 2 kHz (hum, rumble, DC offset and the body of the voice stay original), and the low band of a dropout is rebuilt separately at 1 kHz so hum and rumble continue through the gap.
  - `strength` now scales the removal linearly (1.0 = defect fully replaced; default raised from 0.75 to 1.0).
  - New optional `output` = `removed` returns only what was taken out, for checking.
  - The info output counts clicks, mouth noises and dropouts separately.
  On 30 s of speech with added clicks, mouth noise and dropouts the damage drops by about 12 dB (clicks), 9 dB (audible mouth noise) and 13 dB (dropouts); the old version changed them by 0 dB. Untouched audio stays within -44 dB of the original.

## [0.6.2] - 2026-11-27

### Changed

- Voice Isolator and Audio Inpaint also install a missing `inworld-voice-isolation` / `scipy` on first use instead of asking for pip.
- README and node descriptions no longer tell users to run `pip install clearvoice`: ClearVoice installs itself on first use (since 0.6.1). The generic "install modules with pip" section is replaced by a note on what installs itself.

## [0.6.1] - 2026-11-27

### Fixed

- ZONOS3 Speech Edit re-synthesized the whole clip: ZONOS3 decodes every frame through its codec, so even the untouched words came back with a slightly different timbre and intonation. The node now keeps the original recording outside the regenerated words (crossfaded, level-matched, codec delay compensated); `keep_original_audio` turns this off. The regenerated regions are printed to the ComfyUI console.
- ClearVoice and LavaSR no longer need a terminal: they install themselves on first use, without their pinned numpy/torch versions (LavaSR from GitHub archives, no git needed).

## [0.6.0] - 2026-11-26

### Fixed

- ZONOS3 on Windows: voice cloning failed with "No module named 'fcntl'". The worker now provides harmless stand-ins for ZONOS3's Unix-only imports, and an updated worker replaces the copy from an earlier install automatically.
- ZONOS3 workflows saved with backend "server" (or "reference" without paths) failed with "Cannot reach the ZONOS3 server". The node now falls back to the automatic install when that backend is not set up.

### Added

- `REAPER ZONOS3 Speech Edit (Fix a Slip of the Tongue)`: regenerates only the changed words of recorded speech in the speaker's voice (ZONOS3-Mini speech-edit LoRA). The words to fix come from the original vs corrected text (FuseAlign word timings) or from an edit region in seconds; FuseAlign and the adapter install themselves on the first edit. Example workflow `reaper_zonos3_speech_edit.json`.
- `REAPER Nemotron RE-USE (Universal Speech Enhancement)`: NVIDIA's commercial-use RE-USE model (OpenMDW-1.1) for noise, reverb, clipping, codec and bandwidth damage at 8–48 kHz, with `speech` and `removed` outputs, optional bandwidth extension and chunked processing. Runs with `mamba-ssm` on Linux + CUDA or a built-in PyTorch Mamba scan everywhere else.
- `REAPER ZONOS3 TTS (Voice Clone + Emotion/Accent)`: Zyphra ZONOS3-Mini text-to-speech (43 languages incl. Ukrainian) with voice cloning from a REAPER item and steering controls for emotion, pace, projection, mood, accent, texture and room. By default ReaComfy installs ZONOS3 into its own Python 3.12 environment on first use and keeps it loaded in a background worker (no terminal, no server to launch); an external ZONOS3 server or venv can still be used.
- Missing Python modules for the new nodes are installed automatically into ComfyUI's environment; model code and weights download on first use. Missing or broken modules are reinstalled (with an upgrade on the second try) and checked before the node continues.
- Example workflows `reaper_nemotron_reuse.json` and `reaper_zonos3_tts.json`.

## [0.5.3] - 2026-11-26

### Fixed

- Removed the optional `restoration` extra (`clearvoice`) from the package metadata. ComfyUI-Manager tried to install it and failed; ClearVoice stays an optional manual install (see README).
- `scipy` (used by Audio Inpaint and Room Match) is now a regular requirement.

## [0.5.2] - 2026-11-26

### Changed

- Added the REAPER forum thread (https://forum.cockos.com/showthread.php?t=311369) to the README and package links.

## [0.5.1] - 2026-11-26

### Changed

- Reformatted `nodes.py` (one statement per line) to pass the Comfy Registry code checks. No behaviour changes.

## [0.5.0] - 2026-11-26

### Added

- `REAPER Voice Isolator (Inworld)` ComfyUI node: separates the foreground voice from noise, music and background with Inworld Voice Isolator (Apache-2.0, 48 kHz). Offline and streaming (realtime) models, strength blend, per-channel or mono processing, `voice` and `background` outputs.
- `voice_isolator_api.json` workflow preset with a strength macro in the launcher.
- The ComfyUI nodes are packaged as a standalone custom-node repository (`ComfyUI-ReaComfy`) with `pyproject.toml` for the Comfy Registry, `requirements.txt`, LICENSE and tests.

### Changed

- Cross-platform paths: all REAPER scripts now join paths with `/`, which REAPER and Lua accept on Windows, macOS and Linux. The user cache falls back to `HOME` when `USERPROFILE` is not set, and absolute POSIX paths are recognised.
- The default bridge Python is `python3` on macOS/Linux and `python` on Windows.
- Video export runs FFmpeg directly on macOS/Linux (PowerShell only on Windows) and looks for FFmpeg in REAPER `UserPlugins` and common Homebrew/system locations.
- The Python bridge looks for FFmpeg in the REAPER resource folder on all three platforms.
- Removed the machine-specific `G:\pinokio` path from the node documentation.
### Included from the former Unreleased section

- Added optional **Choose cached result when importing** mode. It lists recent cached ComfyUI audio files with timestamps, allowing a specific iteration (or several selected files) to be imported without pulling in results from later runs.
- Replaced the text-based cached-result selector in the ReaImGui launcher with a checkbox table, including multi-selection for stem imports.
- Track imports now use only the configured track name; output labels remain on takes, and a new track with the same base name is created when the destination position is occupied.
- Fixed reuse of multiple same-named output tracks: each selected result now searches all free tracks in the group before creating another one.
- Added `REAPER Dynamic Voice Match`, a voice-focused time-varying EQ match with voice gating, temporal smoothing, and limited correction for interview/lavalier recordings.
- Added `REAPER Dynamic Voice Leveler`, an offline voice-dynamics stabilizer with gating, attack/release smoothing, correction limits, and peak safety.
- Added `REAPER Reference Input` for separate target/reference audio workflows; the Send reference action now preserves the target path and writes `reference_path`.
- Added optional `REAPER Output` resampling. It is disabled by default; when enabled, choose 44100, 48000, or 96000 Hz.
- Fixed ComfyUI execution caching for `REAPER Input` and `REAPER Reference Input`: changing the REAPER manifest now invalidates the cached audio result.
- Moved Send reference audio into the main Direct ComfyUI Bridge and moved Import Video Output next to the other import controls.
- The main audio bridge button now reflects the selected input mode: direct source transfer or temporary Glue export.
- Added **Selected track** as a return destination and improved source-position fallback when a stale bridge status manifest lacks the original item position.
- Additional host-specific setup guidance and broader platform testing.

## [0.4.4] - 2026-10-18

### Fixed

- Guarded text import against corrupted edit-cursor values and out-of-range subtitle timestamps that could freeze REAPER.

## [0.4.3] - 2026-10-18

### Fixed

- Text importer now verifies created REAPER objects, selects imported items, and moves the edit cursor to the imported range for immediate visibility.

## [0.4.2] - 2026-10-18

### Fixed

- Fixed invalid Lua path escaping in `ReaComfy - Import Text Output.lua`, which prevented the script from loading.

## [0.4.1] - 2026-10-16

### Fixed

- Added a compatibility shim for ClearVoice with librosa 0.11+, restoring the removed `librosa.util.normalize` API without downgrading ComfyUI dependencies.

## [0.4.0] - 2026-10-15

### Added

- `REAPER Text Output` for exporting SRT/VTT/plain text from ComfyUI.
- REAPER import as note items, project regions, or markers.
- Importer button in the main launcher bridge block.
- Clear separation between text output import and audio result import.
- Multi-output audio import support for stem workflows.

## [0.3.0] - 2026-09-20

First public release after three development iterations.

### Added

- ReaComfy workflow launcher with resizable ReaImGui interface and persistent setup.
- API workflow presets with refresh support, macro controls, additional workflow folders, and editable ComfyUI host URL.
- Audio bridge for original-source and glue workflows, WAV/FLAC output, 48 kHz conversion, source-position return, lanes, tracks, and multi-output imports.
- Direct `REAPER Input` and `REAPER Output` nodes for editable ComfyUI pipelines.
- Video source transfer and FFmpeg export from a REAPER time selection or cutscene item.
- Configurable video and cutscene track names.
- `REAPER Video Input` outputs for path, native ComfyUI video, Woosh video, PrismAudio images, and FPS, with optional frame-duration limiting.
- Frame-duration limiting is opt-in; full-duration frame extraction is now the default for compatibility with existing video pipelines.
- Added `REAPER EQ Match`, a reference-based STFT/iSTFT correction node for controlling excessive spectral emphasis in cloned voices.
- Fixed multi-output node exchange: all `REAPER Output` files from one job are now imported, while stale files from previous jobs are ignored through per-job manifests.
- Video output import back to the REAPER timeline.
- YuE2 source export for lyrics, regions, MIDI, chords, arrangement plans, and reference audio.
- Multi-track MIDI export, section markers, chord-only ABC generation, score output, MIDI output, and score import.
- Cache cleanup and project-local cache manifests.
- Cross-platform path resolution and user configuration without personal workflow paths in the release package.
- Node descriptions and README documentation for inputs, outputs, workflow contracts, and custom presets.

### Fixed

- Windows path handling for spaces, Unicode, parentheses, and nested project folders.
- Stale manifest/result selection and cache collisions between consecutive jobs.
- Long chord and arrangement items spanning multiple REAPER regions.
- Return placement and timing for source-position imports.
