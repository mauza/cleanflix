"""Profanity detection accuracy: token matching, subtitle/Whisper pairing, and the re-decode pass."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from cleanflix.config import Settings
from cleanflix.detect import audio
from cleanflix.detect.audio import SrtCue, TimedWord
from cleanflix.media_io import MediaProbe
from cleanflix.models import ProfanityCategory
from cleanflix.profanity import ProfanityMatcher


def _terms(text: str, matcher: ProfanityMatcher | None = None) -> list[tuple[str, ProfanityCategory]]:
    m = matcher or ProfanityMatcher()
    return [(x.matched_term, x.category) for x in m.match_tokens(text.split())]


def test_matcher_catches_possessives_compounds_and_dash_joined_words() -> None:
    f, s = ProfanityCategory.F_WORD, ProfanityCategory.S_WORD
    assert _terms("for fuck's sake") == [("fuck", f)]
    assert [c for _, c in _terms("fucked-up fuck—no fuck...no fuckface unfuckingbelievable")] == [f] * 5
    assert [c for _, c in _terms("shitheads bullshitting shitstorm shit's")] == [s] * 4
    assert _terms("son-of-a-bitch")[0][0] == "son of a bitch"


def test_matcher_avoids_curly_apostrophe_and_substring_false_positives() -> None:
    assert _terms("he’ll shiitake cocktail Hancock classic He's...hit!") == []


def test_dash_joined_words_take_the_most_severe_category() -> None:
    assert [c for _, c in _terms("Shit—fuck!")] == [ProfanityCategory.F_WORD]


def test_matcher_keeps_f_word_inside_blasphemy_and_honors_allow_list() -> None:
    cats = [c for _, c in _terms("Jesus fucking Christ")]
    assert ProfanityCategory.F_WORD in cats and ProfanityCategory.BLASPHEMY in cats
    assert _terms("fuckface", ProfanityMatcher(custom_allow_words=["fuck"])) == []


def test_scrub_masks_punctuated_phrases_and_stem_compounds() -> None:
    m = ProfanityMatcher()
    out = m.scrub_text("Oh, my God! You fuckface.", {ProfanityCategory.BLASPHEMY, ProfanityCategory.F_WORD})
    assert "God" not in out and "fuckface" not in out


def test_scrub_honors_allow_list_and_stem_exceptions() -> None:
    m = ProfanityMatcher(custom_allow_words=["bullshit"])
    text = "That's bullshit, pass the shitake."
    assert m.scrub_text(text, {ProfanityCategory.S_WORD}) == text


def test_srt_hits_ignore_sdh_sound_effects_and_speaker_labels() -> None:
    cues = [
        SrtCue(1.0, 3.0, "[gun cocks]"),
        SrtCue(4.0, 6.0, "DICK: Hello there."),
        SrtCue(6.0, 7.0, "- JOE: Hello. - DICK: Hi."),
        SrtCue(7.0, 9.0, "Shit!"),
    ]
    hits = audio.hits_from_srt_cues(cues, ProfanityMatcher())
    assert [h.matched_term for h in hits] == ["shit"]


def _probe() -> MediaProbe:
    return MediaProbe(
        path="x.mkv",
        duration_sec=60.0,
        size_bytes=1,
        video_codec="h264",
        width=1,
        height=1,
        fps=24.0,
        pix_fmt="",
    )


def test_repeated_swears_whisper_heard_once_each_get_a_mute_with_real_timing(
    monkeypatch, tmp_path: Path
) -> None:
    """Subtitles say it three times, Whisper's VAD pass hears one; the re-decode pass times the other two."""
    cue = SrtCue(10.0, 12.0, "Fuck! Fuck! Fuck!")
    monkeypatch.setattr(audio, "extract_subtitle_cues", lambda *a, **k: [cue])
    monkeypatch.setattr(audio, "extract_speech_wav", lambda *a, **k: None)
    redecode_windows: list = []

    def fake_whisper(wav, settings, progress_cb=None, clip_windows=None):
        if clip_windows is None:
            return [TimedWord("Fuck!", 10.1, 10.4)], "fake"
        redecode_windows.extend(clip_windows)
        return [
            TimedWord("Fuck!", 10.1, 10.4),
            TimedWord("Fuck!", 10.8, 11.1),
            TimedWord("Fuck!", 11.5, 11.8),
        ], "f"

    monkeypatch.setattr(audio, "transcribe_words", fake_whisper)
    hits, _, _ = audio.detect_audio_profanity(
        tmp_path / "x.mkv", _probe(), tmp_path, Settings(vlm_enabled=False), "m", generate_clips=False
    )

    assert redecode_windows
    assert sorted((h.start_sec, h.end_sec) for h in hits) == [(10.1, 10.4), (10.8, 11.1), (11.5, 11.8)]
    assert all(h.source == "both" for h in hits)


def test_inflection_mismatch_between_subtitle_and_whisper_is_one_hit(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        audio, "extract_subtitle_cues", lambda *a, **k: [SrtCue(5.0, 7.0, "You fuckin' idiot")]
    )
    monkeypatch.setattr(audio, "extract_speech_wav", lambda *a, **k: None)
    monkeypatch.setattr(
        audio,
        "transcribe_words",
        lambda *a, **k: (
            [TimedWord("You", 5.0, 5.2), TimedWord("fucking", 5.3, 5.7), TimedWord("idiot", 5.8, 6.2)],
            "f",
        ),
    )
    hits, _, _ = audio.detect_audio_profanity(
        tmp_path / "x.mkv", _probe(), tmp_path, Settings(vlm_enabled=False), "m", generate_clips=False
    )
    assert [(h.start_sec, h.source) for h in hits] == [(5.3, "both")]


def _run(monkeypatch, tmp_path, cues, full_words, redecode_words):
    monkeypatch.setattr(audio, "extract_subtitle_cues", lambda *a, **k: cues)
    monkeypatch.setattr(audio, "extract_speech_wav", lambda *a, **k: None)
    monkeypatch.setattr(
        audio,
        "transcribe_words",
        lambda wav, settings, progress_cb=None, clip_windows=None: (
            redecode_words if clip_windows else full_words,
            "f",
        ),
    )
    hits, _, _ = audio.detect_audio_profanity(
        tmp_path / "x.mkv", _probe(), tmp_path, Settings(vlm_enabled=False), "m", generate_clips=False
    )
    return sorted(hits, key=lambda h: h.start_sec)


def test_unheard_earlier_swear_is_not_stolen_by_a_later_heard_one(monkeypatch, tmp_path: Path) -> None:
    heard = [TimedWord("Fuck!", 12.0, 12.4)]
    hits = _run(monkeypatch, tmp_path, [SrtCue(10.0, 13.0, "Fuck! Wait. Fuck!")], heard, heard)
    assert len(hits) == 2 and hits[0].start_sec < 11.0 and hits[1].start_sec == 12.0


def test_different_words_of_one_category_do_not_pair(monkeypatch, tmp_path: Path) -> None:
    hits = _run(monkeypatch, tmp_path, [SrtCue(10.0, 10.5, "Jesus!")], [TimedWord("Goddamn", 12.0, 12.4)], [])
    assert sorted(h.matched_term for h in hits) == ["goddamn", "jesus"]


def test_phrases_never_span_silence_or_separate_redecode_clips(monkeypatch, tmp_path: Path) -> None:
    words = [TimedWord("Jesus.", 10.0, 10.3), TimedWord("Christ", 100.0, 100.3)]
    hits = _run(monkeypatch, tmp_path, [], words, [])
    assert all(h.end_sec - h.start_sec < 1.0 for h in hits) and len(hits) == 2


def test_hyphenated_lexicon_words_keep_their_category() -> None:
    assert _terms("god-damn blow-job") == [
        ("goddamn", ProfanityCategory.BLASPHEMY),
        ("blowjob", ProfanityCategory.SEXUAL_LANGUAGE),
    ]


def test_spelling_variants_of_one_swear_pair_without_a_duplicate_mute(monkeypatch, tmp_path: Path) -> None:
    hits = _run(
        monkeypatch, tmp_path, [SrtCue(5.0, 6.0, "God damn it")], [TimedWord("Goddamn", 5.2, 5.6)], []
    )
    assert [(h.start_sec, h.source) for h in hits] == [(5.2, "both")]


def test_a_partial_whisper_hit_does_not_stand_in_for_a_longer_subtitle_phrase(
    monkeypatch, tmp_path: Path
) -> None:
    """Whisper heard "Jesus" but not "Christ": the subtitle phrase must still be re-decoded, not paired away."""
    redecode = [TimedWord("Jesus", 10.0, 10.4), TimedWord("Christ!", 10.5, 11.0)]
    hits = _run(
        monkeypatch,
        tmp_path,
        [SrtCue(10.0, 11.2, "Jesus Christ!")],
        [TimedWord("Jesus", 10.0, 10.4)],
        redecode,
    )
    assert max(h.end_sec for h in hits) >= 11.0


def test_speaker_labels_never_swallow_dialogue() -> None:
    hits = audio.hits_from_srt_cues(
        [SrtCue(1.0, 3.0, "JOE: FUCK. DICK: Hi. MR. SMITH: Hello.")], ProfanityMatcher()
    )
    assert [h.matched_term for h in hits] == ["fuck"]


def test_a_different_swear_of_the_same_category_does_not_pair(monkeypatch, tmp_path: Path) -> None:
    """Subtitle "Bullshit!" at 10 s is not Whisper's "Shit!" at 12 s; both get muted."""
    hits = _run(
        monkeypatch, tmp_path, [SrtCue(10.0, 10.5, "Bullshit!")], [TimedWord("Shit!", 12.0, 12.4)], []
    )
    assert sorted(h.matched_term for h in hits) == ["bullshit", "shit"]


def test_dialogue_dash_lines_keep_the_swear_between_speaker_labels() -> None:
    hits = audio.hits_from_srt_cues([SrtCue(1.0, 3.0, "- JOE: FUCK - DICK: Hi.")], ProfanityMatcher())
    assert [h.matched_term for h in hits] == ["fuck"]


def test_all_caps_word_before_a_speaker_label_is_not_mistaken_for_a_title() -> None:
    hits = audio.hits_from_srt_cues([SrtCue(1.0, 3.0, "OH, MY GOD. DICK: HELLO.")], ProfanityMatcher())
    assert [h.matched_term for h in hits] == ["oh my god"]


def test_compounds_do_not_pair_with_their_root(monkeypatch, tmp_path: Path) -> None:
    hits = _run(monkeypatch, tmp_path, [SrtCue(10.0, 10.5, "Shitbox!")], [TimedWord("Shit!", 12.0, 12.4)], [])
    assert sorted(h.matched_term for h in hits) == ["shit", "shitbox"]


def test_speaker_label_on_the_next_line_does_not_swallow_the_line_above() -> None:
    cues = audio.parse_srt_text("1\n00:00:01,000 --> 00:00:03,000\nJOE: FUCK\nDICK: Hey.\n")
    assert [h.matched_term for h in audio.hits_from_srt_cues(cues, ProfanityMatcher())] == ["fuck"]


def test_hyphenated_compounds_do_not_pair_with_their_root(monkeypatch, tmp_path: Path) -> None:
    hits = _run(
        monkeypatch, tmp_path, [SrtCue(10.0, 10.5, "Shit-box!")], [TimedWord("Shit!", 12.0, 12.4)], []
    )
    assert sorted(h.matched_term for h in hits) == ["shit", "shitbox"]


def test_tag_only_line_leaves_no_blank_line_inside_a_cue() -> None:
    cues = audio.parse_srt_text("1\n00:00:01,000 --> 00:00:03,000\nHello\n{\\an8}\nthere\n")
    assert cues[0].text == "Hello\nthere"


def test_drawn_out_phrase_with_pauses_is_still_one_hit(monkeypatch, tmp_path: Path) -> None:
    """Deadpool (2016) at 1616 s: "Oh, my God." spans 2.5 s of Whisper word timing."""
    words = [
        TimedWord("Oh,", 1615.56, 1615.9),
        TimedWord("my", 1617.6, 1617.8),
        TimedWord("God.", 1617.8, 1618.08),
    ]
    hits = _run(monkeypatch, tmp_path, [], words, [])
    assert [(h.matched_term, h.start_sec, h.end_sec) for h in hits] == [("oh my god", 1615.56, 1618.08)]


def test_british_spellings_are_caught_and_pair_with_american_subtitles(monkeypatch, tmp_path: Path) -> None:
    sexual, mild = ProfanityCategory.SEXUAL_LANGUAGE, ProfanityCategory.MILD
    assert _terms("arse arsehole wankers bellend dildos") == [
        ("arse", mild),
        ("arsehole", mild),
        ("wankers", sexual),
        ("bellend", sexual),
        ("dildos", sexual),
    ]
    assert _terms("you bell end") == [("bell end", sexual)]
    hits = _run(
        monkeypatch,
        tmp_path,
        [SrtCue(5.0, 7.0, "You fucking asshole")],
        [TimedWord("arsehole", 5.6, 6.1)],
        [],
    )
    assert [(h.start_sec, h.source) for h in hits if h.category == mild] == [(5.6, "both")]


def test_romanized_japanese_verb_endings_are_not_the_s_word() -> None:
    m = ProfanityMatcher()
    assert _terms("wakarimashita itasimashite hajimemashite") == []
    assert [c for _, c in _terms("shite bullshitter")] == [ProfanityCategory.S_WORD] * 2
    assert m.scrub_text("Wakarimashita, shite.", {ProfanityCategory.S_WORD}) == "Wakarimashita, s****."


def test_cohere_transcribes_by_default_and_whisper_takes_over_when_it_cannot(
    monkeypatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def fake_cohere(wav, settings, progress_cb=None, clip_windows=None):
        calls.append("cohere")
        if settings.stt_model == "cohere-nano":
            return [TimedWord("Shit", 1.0, 1.2)], "cohere", []
        raise RuntimeError("not enough free VRAM")

    def fake_whisper(wav, settings, progress_cb=None, clip_windows=None):
        calls.append("whisper")
        return [TimedWord("Shit", 1.0, 1.3)], "whisper"

    monkeypatch.setattr(audio, "transcribe_words_cohere", fake_cohere)
    monkeypatch.setattr(audio, "transcribe_words_whisper", fake_whisper)
    assert audio.transcribe_words(tmp_path / "x.wav", Settings())[1] == "cohere"
    assert audio.transcribe_words(tmp_path / "x.wav", Settings(stt_model="cohere"))[1] == "whisper"
    assert audio.transcribe_words(tmp_path / "x.wav", Settings(stt_model="whisper"))[1] == "whisper"
    assert calls == ["cohere", "cohere", "whisper", "whisper"]


def test_whisper_redecodes_chunks_cohere_did_not_transcribe_as_english(monkeypatch, tmp_path: Path) -> None:
    # Bullet Train 5866-5892 s: an accented English monologue came back as "Jesus luźvot dwa jonimanie"
    def fake_cohere(wav, settings, progress_cb=None, clip_windows=None):
        return [TimedWord("Shit.", 1.0, 1.2), TimedWord("Jesus", 20.0, 20.4)], "cohere", [(10.0, 40.0)]

    def fake_whisper(wav, settings, progress_cb=None, clip_windows=None):
        assert clip_windows == [(10.0, 40.0)]
        return [TimedWord("I", 12.0, 12.1), TimedWord("built", 12.1, 12.4)], "whisper"

    monkeypatch.setattr(audio, "transcribe_words_cohere", fake_cohere)
    monkeypatch.setattr(audio, "transcribe_words_whisper", fake_whisper)
    words, version = audio.transcribe_words(tmp_path / "x.wav", Settings())
    assert [w.word for w in words] == ["Shit.", "I", "built"]
    assert version == "cohere"


def test_speech_wav_reads_back_what_ffmpeg_wrote(tmp_path: Path) -> None:
    wav = tmp_path / "speech.wav"
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2"]
    subprocess.run(["ffmpeg", "-v", "error", *tone, "-c:a", "pcm_s16le", str(wav)], check=True)
    samples = audio.read_speech_wav(wav)
    assert samples.dtype == "float32" and len(samples) == 32000
    assert 0.1 < abs(samples).max() <= 1.0


def test_whisper_redecodes_each_window_as_its_own_slice(monkeypatch, tmp_path: Path) -> None:
    # clip_timestamps over a whole film built features for all of it and the pod was OOM-killed
    import types
    import wave

    import faster_whisper

    wav_path = tmp_path / "film.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000 * 60)
    sources: list = []

    class FakeWhisper:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, source, **kwargs):
            sources.append((source, kwargs))
            word = types.SimpleNamespace(word=" Shit", start=0.5, end=0.8, probability=0.9)
            seg = types.SimpleNamespace(words=[word], end=1.0)
            return iter([seg]), types.SimpleNamespace(duration=len(source) / 16000)

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisper)
    monkeypatch.setattr(audio, "_preload_venv_cuda_libs", lambda: None)
    monkeypatch.setattr(audio, "select_inference_device", lambda *a, **k: "cpu")
    words, _ = audio.transcribe_words_whisper(wav_path, Settings(), clip_windows=[(10.0, 15.0), (40.0, 42.0)])
    assert [len(s) for s, _ in sources] == [5 * 16000, 2 * 16000]
    assert all("clip_timestamps" not in kw and kw["vad_filter"] is False for _, kw in sources)
    assert [(w.start_sec, w.end_sec) for w in words] == [(10.5, 10.8), (40.5, 40.8)]


def test_non_english_letters_mark_a_chunk_for_redecode() -> None:
    assert audio._NON_ENGLISH_RE.search("Jesus luźvot dwa jonimanie")
    assert audio._NON_ENGLISH_RE.search("昨夜、この動物園より")
    assert not audio._NON_ENGLISH_RE.search("It’s “fine” — honestly… Fuck.")


def test_cohere_windows_never_exceed_its_30_s_input() -> None:
    assert audio._split_windows([(0.0, 70.0), (100.0, 110.0)]) == [
        (0.0, 30.0),
        (30.0, 60.0),
        (60.0, 70.0),
        (100.0, 110.0),
    ]


def test_failed_transcription_fails_the_scan_instead_of_passing_the_film_as_clean(
    monkeypatch, tmp_path: Path
) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(audio, "extract_subtitle_cues", lambda *a, **k: [])
    monkeypatch.setattr(audio, "extract_speech_wav", lambda *a, **k: None)
    monkeypatch.setattr(audio, "transcribe_words", broken)
    with pytest.raises(RuntimeError, match="out of memory"):
        audio.detect_audio_profanity(
            tmp_path / "x.mkv", _probe(), tmp_path, Settings(vlm_enabled=False), "m", generate_clips=False
        )


def test_word_only_the_subtitles_have_gets_a_wide_mute(monkeypatch, tmp_path: Path) -> None:
    # Its place inside the line is a guess that missed the real word entirely 30% of the time
    hits = _run(monkeypatch, tmp_path, [SrtCue(10.0, 14.0, "Well now that is some shit right there")], [], [])
    assert [(h.start_sec, h.end_sec) for h in hits] == [(11.5, 14.0)]
