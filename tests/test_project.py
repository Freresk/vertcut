"""Тесты модели проекта и операций монтажа (без Qt и без медиафайлов)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vertcut.project import (
    AudioClip,
    Caption,
    CaptionWord,
    Project,
    SubtitleStyle,
    VideoClip,
    add_audio,
    add_video,
    apply_ai_cuts,
    can_join_with_previous,
    delete_clip,
    duplicate_clip,
    join_with_previous,
    load_project,
    reorder_clip,
    save_project,
    set_captions,
    split_at,
    split_clip,
    trim_clip,
)


def words(*items):
    out = []
    t = 0.0
    for i, text in enumerate(items):
        out.append(CaptionWord(start=t, end=t + 0.5, text=text))
        t += 0.5
    return out


def cap(start, end, text, *ws):
    return Caption(start=start, end=end, text=text, words=list(ws))


def make_project():
    p = Project(name="Тест")
    v1 = add_video(p, "C:/media/a.mp4", 10.0, "Первое")
    v2 = add_video(p, "C:/media/b.mp4", 5.0, "Второе")
    a1 = add_audio(p, "C:/media/voice.wav", 8.0, kind="voice", title="Голос")
    a1.captions = [
        cap(0.0, 1.5, "привет мир", CaptionWord(0.0, 0.5, "привет"), CaptionWord(0.6, 1.0, "мир")),
        cap(1.6, 3.0, "это тест", CaptionWord(1.6, 1.95, "это"), CaptionWord(2.05, 2.8, "тест")),
    ]
    return p, v1, v2, a1


def test_durations_and_append():
    p, v1, v2, a1 = make_project()
    assert p.video_duration == pytest.approx(15.0)
    assert p.audio_duration == pytest.approx(8.0)
    assert p.duration == pytest.approx(15.0)
    assert p.start_of(v2.id) == pytest.approx(10.0)
    assert p.start_of(a1.id) == 0.0
    v3 = add_video(p, "C:/media/c.mp4", 4.0)
    assert p.video_duration == pytest.approx(19.0)
    assert p.start_of(v3.id) == pytest.approx(15.0)


def test_too_short_media_rejected():
    p = Project()
    with pytest.raises(ValueError):
        add_video(p, "x.mp4", 0.1)
    with pytest.raises(ValueError):
        add_audio(p, "x.wav", 0.1)


def test_split_video_at_timeline_time_and_undo_join():
    p, v1, v2, a1 = make_project()
    right_id = split_clip(p, v1.id, 4.0)
    assert right_id
    assert len(p.video_clips) == 3
    left, right, second = p.video_clips
    assert (left.in_point, left.out_point) == pytest.approx((0.0, 4.0))
    assert (right.in_point, right.out_point) == pytest.approx((4.0, 10.0))
    assert p.video_duration == pytest.approx(15.0)
    assert can_join_with_previous(p, right.id)
    assert join_with_previous(p, right.id)
    assert len(p.video_clips) == 2
    assert p.video_clips[0].out_point == pytest.approx(10.0)
    assert p.video_duration == pytest.approx(15.0)


def test_split_near_edge_returns_none():
    p, v1, *_ = make_project()
    assert split_clip(p, v1.id, 0.05) is None
    assert split_clip(p, v1.id, 9.95) is None
    assert len(p.video_clips) == 2


def test_split_audio_keeps_captions_and_per_clip_switches():
    p, _, _, a1 = make_project()
    right_id = split_clip(p, a1.id, 2.0)
    assert right_id
    left, right = p.audio_clips
    assert left.duration == pytest.approx(2.0)
    assert right.duration == pytest.approx(6.0)
    assert len(left.captions) == len(right.captions) == 2
    # У каждой части свой переключатель.
    right.captions_enabled = False
    items = p.timeline_captions()
    assert [i["clip_id"] for i in items] == [left.id, left.id]
    assert all(i["start"] < 2.0 for i in items)
    # После склейки обратно субтитры снова доступны, фразы не дублируются.
    assert join_with_previous(p, right.id)
    assert p.audio_clips[0].captions_enabled is True
    assert len(p.audio_clips[0].captions) == 2
    assert len(p.timeline_captions()) == 2


def test_trim_changes_duration_and_clamps():
    p, v1, *_ = make_project()
    assert trim_clip(p, v1.id, in_point=2.0, out_point=7.0) == pytest.approx((2.0, 7.0))
    # Свободный таймлайн: обрезка V1 не сдвигает следующие клипы V1, правый край остаётся на месте.
    assert p.start_of(v1.id) == pytest.approx(2.0)
    assert p.video_duration == pytest.approx(15.0)
    with pytest.raises(ValueError):
        trim_clip(p, v1.id, in_point=6.95, out_point=7.0)
    # Границы за пределами исходника обрезаются безопасно.
    assert trim_clip(p, v1.id, in_point=-5.0, out_point=50.0) == pytest.approx((0.0, 10.0))


def test_split_at_cursor_splits_both_tracks():
    p, _v1, _v2, a1 = make_project()
    created = split_at(p, 3.0)
    assert len(created) == 2  # видео и аудио под курсором
    assert len(p.video_clips) == 3
    assert len(p.audio_clips) == 2
    assert p.video_duration == pytest.approx(15.0)
    assert p.audio_duration == pytest.approx(8.0)


def test_split_selected_clip_only():
    p, v1, _v2, a1 = make_project()
    created = split_at(p, 3.0, clip_id=v1.id)
    assert len(created) == 1
    assert len(p.video_clips) == 3
    assert len(p.audio_clips) == 1


def test_delete_duplicate_reorder():
    p, v1, v2, a1 = make_project()
    assert delete_clip(p, v2.id)
    assert p.video_duration == pytest.approx(10.0)
    dup_id = duplicate_clip(p, v1.id)
    assert dup_id and len(p.video_clips) == 2
    assert p.video_clips[1].id == dup_id
    assert p.video_clips[1].path == v1.path
    assert reorder_clip(p, dup_id, -1)
    assert p.video_clips[0].id == dup_id
    assert not reorder_clip(p, dup_id, -1)
    assert not delete_clip(p, "no-such-id")


def test_join_requires_same_source_and_contiguous():
    p = Project()
    a = add_video(p, "a.mp4", 5.0, "a")
    b = add_video(p, "b.mp4", 5.0, "b")
    assert not can_join_with_previous(p, a.id)
    assert not can_join_with_previous(p, b.id)
    assert not join_with_previous(p, b.id)
    # После разрезания части одного файла склеиваются.
    right = split_clip(p, a.id, 2.0)
    assert right and can_join_with_previous(p, right)
    assert not can_join_with_previous(p, b.id)


def test_caption_mapping_after_audio_trim_split_and_toggle():
    p, v1, _v2, a1 = make_project()
    # 0..1.5 "привет мир"; 1.6..3.0 "это тест"
    assert len(p.timeline_captions()) == 2
    item = p.timeline_captions()[0]
    assert item["start"] == pytest.approx(0.0)
    assert item["end"] == pytest.approx(1.5)
    assert [w["text"] for w in item["words"]] == ["привет", "мир"]
    # Обрезка головы: в таймлайн попадает только хвост второй фразы.
    trim_clip(p, a1.id, in_point=2.0, out_point=3.0)
    items = p.timeline_captions()
    assert len(items) == 1
    assert items[0]["start"] == pytest.approx(0.0)
    assert items[0]["end"] == pytest.approx(1.0)
    assert [w["text"] for w in items[0]["words"]] == ["тест"]
    # Глобальное выключение скрывает всё.
    p.subtitles_enabled = False
    assert p.timeline_captions() == []
    p.subtitles_enabled = True
    # Выключение конкретного клипа.
    a1.captions_enabled = False
    assert p.timeline_captions() == []
    a1.captions_enabled = True
    assert len(p.timeline_captions()) == 1


def test_active_caption_highlights_only_during_word_interval():
    p, _v1, _v2, a1 = make_project()
    state = p.active_caption(0.1)
    assert state and state["active_word"] == 0
    state = p.active_caption(0.7)
    assert state and state["active_word"] == 1
    # Пауза между словами: фраза видна, активного слова нет.
    a1.captions[0].words[0].end = 0.2
    a1.captions[0].words[1].start = 0.4
    state = p.active_caption(0.3)
    assert state and state["active_word"] == -1
    assert p.active_caption(1.55) is None


def test_second_audio_clip_offset_and_per_clip_captions():
    p, _v1, _v2, a1 = make_project()
    a2 = add_audio(p, "C:/media/music.mp3", 3.0, kind="music", title="Музыка")
    a2.captions = [cap(0.0, 1.0, "lala", *words("la", "la"))]
    a2.captions_enabled = False
    assert len(p.timeline_captions()) == 2  # субтитры музыки выключены по умолчанию
    a2.captions_enabled = True
    items = p.timeline_captions()
    assert len(items) == 3
    assert items[-1]["start"] == pytest.approx(8.0)
    assert items[-1]["end"] == pytest.approx(9.0)


def test_ai_cuts_replace_after_and_merging():
    p, v1, v2, _ = make_project()
    ids = apply_ai_cuts(p, v1.id, [(1.0, 4.0), (3.5, 6.0), (8.0, 20.0)], mode="replace")
    assert len(ids) == 2  # пересекающиеся диапазоны 1–4 и 3.5–6 объединены
    assert len(p.video_clips) == 3
    assert p.video_clips[0].in_point == pytest.approx(1.0)
    assert p.video_clips[0].out_point == pytest.approx(6.0)
    assert p.video_clips[1].out_point == pytest.approx(10.0)
    assert p.video_clips[2].id == v2.id
    assert p.video_duration == pytest.approx(6.0 - 1.0 + 10.0 - 8.0 + 5.0)
    # Режим after вставляет сразу после выбранного, не удаляя его.
    v2_before = p.video_clips[2]
    ids2 = apply_ai_cuts(p, v2_before.id, [{"start": 0.0, "end": 2.0}], mode="after")
    assert len(ids2) == 1
    assert p.video_clips[2].id == v2_before.id
    assert p.video_clips[3].id == ids2[0]


def test_ai_cuts_invalid_ranges_raise():
    p, v1, *_ = make_project()
    with pytest.raises(ValueError):
        apply_ai_cuts(p, v1.id, [(2.0, 2.1)])
    with pytest.raises(ValueError):
        apply_ai_cuts(p, "nope", [(0.0, 2.0)])
    with pytest.raises(ValueError):
        apply_ai_cuts(p, v1.id, [])  # пустой список


def test_style_limits_and_serialization():
    st = SubtitleStyle.from_dict({"font_size": 5, "position_x": 2.0, "position_y": -1, "max_words": 99, "uppercase": False})
    assert st.font_size == 36
    assert st.position_x == pytest.approx(0.97)
    assert st.position_y == pytest.approx(0.03)
    assert st.max_words == 8
    assert st.uppercase is False
    assert st.to_dict()["position_x"] == pytest.approx(0.97)


def test_ai_cuts_after_inserts_before_following_clips_and_preserves_overlay_fields():
    p = Project()
    first = add_video(p, "a.mp4", 6.0, "Первый")
    following = add_video(p, "b.mp4", 4.0, "Следующий")
    overlay = add_video(
        p, "overlay.mp4", 2.0, "Поверх", track=1, start=1.0,
        scale=0.5, x=0.7, y=0.3, mute_source_audio=True,
    )
    ids = apply_ai_cuts(p, first.id, [(0.0, 2.0)], mode="after")
    assert len(ids) == 1
    base = p.video_lanes()[0][1]
    assert [c.id for c in base] == [first.id, ids[0], following.id]
    assert p.start_of(ids[0]) == pytest.approx(6.0)
    assert p.start_of(following.id) == pytest.approx(8.0)
    assert overlay.start == pytest.approx(1.0)
    # Нарезка наложенного клипа сохраняет его дорожку, размер и положение.
    ids2 = apply_ai_cuts(p, overlay.id, [(0.0, 0.5), (1.0, 1.5)], mode="replace")
    lane2 = p.video_lanes()[1][1]
    assert [c.id for c in lane2] == ids2
    assert all(c.track == 1 and c.scale == pytest.approx(0.5) and c.x == pytest.approx(0.7) for c in lane2)
    assert lane2[0].start == pytest.approx(1.0) and lane2[1].start == pytest.approx(1.5)


def test_save_load_roundtrip(tmp_path: Path):
    p, v1, v2, a1 = make_project()
    p.name = "Крутой ролик"
    p.subtitles_enabled = False
    p.subtitle_style.position_x = 0.31
    p.subtitle_style.position_y = 0.25
    p.subtitle_style.highlight_color = "#00FFAA"
    out = tmp_path / "my_project"
    save_project(p, out)  # расширение .vcut добавится само
    saved = tmp_path / "my_project.vcut"
    assert saved.exists()
    assert p.path == str(saved)
    raw = json.loads(saved.read_text(encoding="utf-8"))
    assert raw["format"] == "vertcut-project"
    assert raw["version"] == 4
    loaded = load_project(saved)
    assert loaded.name == p.name
    assert loaded.subtitles_enabled is False
    assert loaded.subtitle_style.position_x == pytest.approx(0.31)
    assert loaded.subtitle_style.highlight_color == "#00FFAA"
    assert [c.id for c in loaded.video_clips] == [c.id for c in p.video_clips]
    assert [c.path for c in loaded.audio_clips] == [c.path for c in p.audio_clips]
    assert loaded.audio_clips[0].captions[1].words[1].text == "тест"
    assert loaded.path == str(saved)
    assert loaded.to_dict() == p.to_dict()


def test_load_corrupt_or_foreign_rejected(tmp_path: Path):
    f = tmp_path / "bad.vcut"
    f.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_project(f)
    f.write_text(json.dumps({"format": "something-else"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_project(f)
    f.write_text(json.dumps({"format": "vertcut-project", "version": 999}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_project(f)
    with pytest.raises(ValueError):
        load_project(tmp_path / "missing.vcut")


def test_load_recovers_sibling_source(tmp_path: Path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"fake")
    proj_path = tmp_path / "p.vcut"
    p = Project()
    add_video(p, str(tmp_path / "other" / "clip.mp4"), 5.0)
    save_project(p, proj_path)
    loaded = load_project(proj_path)
    assert loaded.video_clips[0].path == str(src)


def test_snapshot_and_clone_are_independent():
    p, v1, *_ = make_project()
    snap = p.snapshot()
    clone = p.clone()
    clone.video_clips[0].out_point = 3.0
    clone.audio_clips[0].captions.clear()
    clone.subtitle_style.position_x = 0.1
    assert p.to_dict() != clone.to_dict()
    assert Project.from_dict(json.loads(snap)).to_dict() == p.to_dict()


def test_set_captions_only_audio():
    p, v1, _v2, a1 = make_project()
    new = [cap(0.5, 1.0, "новое", *words("новое"))]
    assert set_captions(p, a1.id, new)
    assert p.audio_clips[0].captions[0].text == "новое"
    assert not set_captions(p, v1.id, new)
    assert not set_captions(p, "missing", new)


def test_audio_kind_default_caption_switch():
    p = Project()
    music = add_audio(p, "m.mp3", 5.0, kind="music")
    voice = add_audio(p, "v.wav", 5.0, kind="voice")
    assert music.captions_enabled is False
    assert voice.captions_enabled is True
    explicit = add_audio(p, "v2.wav", 4.0, kind="voice", captions_enabled=False)
    assert explicit.captions_enabled is False
