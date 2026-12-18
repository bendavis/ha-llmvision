"""Clip storage: keeping analyzed videos with timeline events.

Uses real ffmpeg (skipped when unavailable) and real SQLite.
"""

import asyncio
import datetime
import os
import shutil
import subprocess
import time
import uuid
from unittest.mock import Mock, patch

import aiosqlite
import pytest

from custom_components.llmvision import timeline as timeline_module
from custom_components.llmvision.media_handlers import MediaProcessor
from custom_components.llmvision.timeline import Timeline
from homeassistant.util import dt as dt_util

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="needs ffmpeg and ffprobe",
)

OLD_SCHEMA = """
    CREATE TABLE events (
        uid TEXT PRIMARY KEY, title TEXT, start TEXT, end TEXT, description TEXT,
        key_frame TEXT, camera_name TEXT, category TEXT, label TEXT
    )
"""


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args], check=True)


def _codecs(path: str) -> list[str]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.split()


@pytest.fixture(scope="module")
def camera_clip(tmp_path_factory):
    """A camera-style clip: H.264 video with G.711 audio, which MP4 cannot hold."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    path = tmp_path_factory.mktemp("src") / "doorbell.mkv"
    _run_ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264", "-g", "15", "-pix_fmt", "yuv420p",
        "-c:a", "pcm_mulaw", "-ar", "8000", "-shortest", str(path),
    )
    return str(path)


@pytest.fixture
def clips_dir(tmp_path, monkeypatch):
    path = tmp_path / "clips"
    monkeypatch.setattr("custom_components.llmvision.media_handlers.CLIP_PATH", str(path))
    return path


@pytest.fixture
def executor_hass():
    """Mock hass whose executor helpers really run the function."""
    hass = Mock()

    async def run(_executor, func, *args):
        return func(*args)

    async def add_job(func, *args):
        return func(*args)

    hass.loop = Mock()
    hass.loop.run_in_executor = run
    hass.async_add_executor_job = add_job
    return hass


@pytest.fixture
def make_timeline(tmp_path, monkeypatch, executor_hass):
    """Timeline on a real SQLite file; init tasks are not scheduled, as in production races."""
    config = tmp_path / "config"
    config.mkdir()
    snapshots = tmp_path / "snapshots"
    clips = tmp_path / "timeline_clips"
    snapshots.mkdir()
    clips.mkdir()

    real_makedirs = os.makedirs

    def safe_makedirs(path, exist_ok=False):
        if str(path).startswith("/media/llmvision"):
            return
        return real_makedirs(path, exist_ok=exist_ok)

    monkeypatch.setattr("custom_components.llmvision.timeline.os.makedirs", safe_makedirs)

    def _build(retention=7):
        hass = executor_hass
        hass.data = {}
        hass.config = Mock()
        hass.config.path = lambda *parts: str(config.joinpath(*parts))
        hass.async_create_task = lambda coro: coro.close()
        entry = Mock()
        entry.entry_id = "settings"
        entry.data = {"provider": "Settings", "retention_time": retention}
        entry.options = {}
        tl = Timeline(hass, entry)
        tl._migrating = False
        tl._media_path = str(snapshots)
        tl._clip_path = str(clips)
        return tl

    _build.clips = clips
    _build.db_path = str(config / "llmvision" / "events.db")
    return _build


def _make_clip(directory, name=None, age_seconds=0) -> str:
    path = os.path.join(str(directory), name or f"{uuid.uuid4().hex[:8]}.mp4")
    with open(path, "wb") as f:
        f.write(b"\x00" * 2048)
    if age_seconds:
        old = time.time() - age_seconds
        os.utime(path, (old, old))
    return path


# ---------------------------------------------------------------------------
# Schema: the video column appears in place on an existing v4 database
# ---------------------------------------------------------------------------


class TestVideoColumn:
    async def test_old_database_gains_column_and_keeps_rows(self, make_timeline):
        db_path = make_timeline.db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        start = dt_util.as_local(dt_util.utcnow()).isoformat()
        old_row = ("old-1", "Person at door", start, start, "A courier",
                   "/media/llmvision/snapshots/abc-1.jpg", "camera.doorbell",
                   "person", "person")
        async with aiosqlite.connect(db_path) as db:
            await db.execute(OLD_SCHEMA)
            await db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", old_row)
            await db.execute("PRAGMA user_version = 4")
            await db.commit()

        tl = make_timeline()
        # First query happens before any init/migrate task has run
        clip = _make_clip(make_timeline.clips)
        uid = await tl.create_event(
            start=dt_util.now(), end=dt_util.now(), title="Bird", description="",
            key_frame="", camera_name="", label="", video=clip,
        )
        assert uid

        events = {e["uid"]: e for e in await tl.get_events_json(limit=None)}
        assert events[uid]["video"] == clip
        old = events["old-1"]
        assert old["video"] == ""
        assert (old["title"], old["description"], old["key_frame"], old["camera_name"]) == (
            "Person at door", "A courier", "/media/llmvision/snapshots/abc-1.jpg",
            "camera.doorbell",
        )
        async with aiosqlite.connect(db_path) as db:
            async with db.execute("PRAGMA user_version") as cur:
                assert (await cur.fetchone())[0] == 4  # legacy migrations not re-entered

    async def test_concurrent_instances_add_column_once(self, make_timeline):
        tl1, tl2 = make_timeline(), make_timeline()
        timeline_module._VIDEO_COLUMN_READY.discard(tl1._db_path)
        await asyncio.gather(tl1._ensure_video_column(), tl2._ensure_video_column())
        async with aiosqlite.connect(tl1._db_path) as db:
            async with db.execute("PRAGMA table_info(events)") as cur:
                cols = [r[1] for r in await cur.fetchall()]
        assert cols.count("video") == 1

    async def test_column_already_present_is_tolerated(self, make_timeline):
        tl = make_timeline()
        await tl._ensure_video_column()
        timeline_module._VIDEO_COLUMN_READY.discard(tl._db_path)
        await tl._ensure_video_column()  # no error on a second pass
        assert tl._db_path in timeline_module._VIDEO_COLUMN_READY


# ---------------------------------------------------------------------------
# Timeline behaviour with clips
# ---------------------------------------------------------------------------


class TestTimelineClips:
    async def _event(self, tl, clip):
        return await tl.create_event(
            start=dt_util.now(), end=dt_util.now(), title="Visitor", description="",
            key_frame="", camera_name="camera.doorbell", label="person", video=clip,
        )

    async def test_clip_outside_clips_dir_is_dropped(self, make_timeline, tmp_path):
        tl = make_timeline()
        uid = await self._event(tl, str(tmp_path / "elsewhere.mp4"))
        assert (await tl.get_event(uid))["video"] == ""
        assert tl.is_valid_clip(f"{tl._clip_path}/../secrets.yaml") is False

    async def test_update_without_video_keeps_clip(self, make_timeline):
        tl = make_timeline()
        clip = _make_clip(make_timeline.clips)
        uid = await self._event(tl, clip)
        ev = await tl.get_event(uid)
        await tl.update_event(uid=uid, start=dt_util.now(), end=dt_util.now(),
                              title="Edited", description="", key_frame="",
                              camera_name="", label="person")
        assert (await tl.get_event(uid))["video"] == clip
        await tl.update_event(uid=uid, start=dt_util.now(), end=dt_util.now(),
                              title="Edited", description="", key_frame="",
                              camera_name="", label="person", video="")
        assert (await tl.get_event(uid))["video"] == ""
        assert ev["title"] == "Visitor"

    async def test_delete_event_removes_clip(self, make_timeline):
        tl = make_timeline()
        clip = _make_clip(make_timeline.clips)
        uid = await self._event(tl, clip)
        await tl.delete_event(uid)
        assert not os.path.exists(clip)

    async def test_cleanup_removes_only_old_orphans(self, make_timeline):
        tl = make_timeline()
        linked = _make_clip(make_timeline.clips, age_seconds=3600)
        await self._event(tl, linked)
        orphan_old = _make_clip(make_timeline.clips, age_seconds=3600)
        orphan_new = _make_clip(make_timeline.clips)  # analysis may still be running
        await tl._cleanup()
        assert os.path.exists(linked)
        assert not os.path.exists(orphan_old)
        assert os.path.exists(orphan_new)

    async def test_cleanup_skipped_when_events_fail_to_load(self, make_timeline):
        tl = make_timeline()
        clip = _make_clip(make_timeline.clips, age_seconds=3600)
        await self._event(tl, clip)

        async def broken_load():
            tl.events = []
            tl._events_loaded = False

        tl.load_events = broken_load
        await tl._cleanup()
        assert os.path.exists(clip)

    async def test_retention_purge_then_cleanup_deletes_clip(self, make_timeline):
        tl = make_timeline(retention=1)
        clip = _make_clip(make_timeline.clips, age_seconds=3 * 86400)
        long_ago = dt_util.now() - datetime.timedelta(days=3)
        await tl.create_event(start=long_ago, end=long_ago, title="Old", description="",
                              key_frame="", camera_name="", label="", video=clip)
        await tl.load_events()  # purges expired rows
        await tl._cleanup()
        assert not os.path.exists(clip)
        assert await tl.get_events_json(limit=None) == []


# ---------------------------------------------------------------------------
# Storing clips with real ffmpeg
# ---------------------------------------------------------------------------


@needs_ffmpeg
class TestStoreClip:
    async def test_camera_audio_is_converted_and_faststart(
        self, executor_hass, clips_dir, camera_clip
    ):
        with patch("custom_components.llmvision.media_handlers.async_get_clientsession"):
            processor = MediaProcessor(executor_hass, Mock())
        stored = await processor._store_clip(camera_clip)
        assert stored.startswith(str(clips_dir)) and stored.endswith(".mp4")
        assert _codecs(stored) == ["h264", "aac"]
        data = open(stored, "rb").read()
        assert 0 < data.find(b"moov") < data.find(b"mdat")
        assert not [f for f in os.listdir(clips_dir) if f.endswith(".part")]

    async def test_unreadable_input_returns_empty(self, executor_hass, clips_dir, tmp_path):
        bad = tmp_path / "not-a-video.mp4"
        bad.write_bytes(b"this is not video" * 100)
        with patch("custom_components.llmvision.media_handlers.async_get_clientsession"):
            processor = MediaProcessor(executor_hass, Mock())
        assert await processor._store_clip(str(bad)) == ""
        assert os.listdir(clips_dir) == []

    async def test_add_video_keeps_clip_and_frames(
        self, executor_hass, clips_dir, camera_clip
    ):
        client = Mock()
        with patch("custom_components.llmvision.media_handlers.async_get_clientsession"):
            processor = MediaProcessor(executor_hass, client)
        await processor.add_video(
            video_path=camera_clip, base_url="http://ha", max_frames=3,
            target_width=320, store_clip=True,
        )
        assert client.add_frame.call_count >= 1
        assert processor.video and os.path.exists(processor.video)

    async def test_failed_clip_store_does_not_fail_analysis(
        self, executor_hass, tmp_path, camera_clip, monkeypatch
    ):
        blocker = tmp_path / "file-not-dir"
        blocker.write_text("x")
        monkeypatch.setattr(
            "custom_components.llmvision.media_handlers.CLIP_PATH", str(blocker / "clips")
        )
        client = Mock()
        with patch("custom_components.llmvision.media_handlers.async_get_clientsession"):
            processor = MediaProcessor(executor_hass, client)
        await processor.add_video(
            video_path=camera_clip, base_url="http://ha", max_frames=3,
            target_width=320, store_clip=True,
        )
        assert client.add_frame.call_count >= 1
        assert processor.video == ""

    async def test_store_then_event_then_expiry(
        self, executor_hass, clips_dir, camera_clip, make_timeline
    ):
        """Full path: keep the clip, link it to an event, expire the event, clip is gone."""
        with patch("custom_components.llmvision.media_handlers.async_get_clientsession"):
            processor = MediaProcessor(executor_hass, Mock())
        stored = await processor._store_clip(camera_clip)

        tl = make_timeline(retention=1)
        tl._clip_path = str(clips_dir)
        long_ago = dt_util.now() - datetime.timedelta(days=3)
        uid = await tl.create_event(start=long_ago, end=long_ago, title="Courier",
                                    description="", key_frame="", camera_name="",
                                    label="", video=stored)
        assert uid
        old = time.time() - 3 * 86400
        os.utime(stored, (old, old))
        await tl.load_events()
        await tl._cleanup()
        assert not os.path.exists(stored)


class TestSaveClip:
    """create_event's path: fetch or locate the clip, then keep it."""

    def _processor(self, hass):
        with patch("custom_components.llmvision.media_handlers.async_get_clientsession"):
            return MediaProcessor(hass, None)

    async def test_http_source_is_fetched_and_stored(
        self, executor_hass, clips_dir, camera_clip
    ):
        processor = self._processor(executor_hass)
        fetched = []

        async def fake_fetch(url, target_file=None, **_):
            fetched.append(target_file)
            shutil.copyfile(camera_clip, target_file)

        processor._fetch = fake_fetch
        with patch("custom_components.llmvision.media_handlers.get_url", return_value="http://ha"):
            stored = await processor.save_clip("http://frigate/api/review/r1/clip.mp4")
        assert stored and stored.startswith(str(clips_dir))
        assert processor.video == stored
        assert _codecs(stored) == ["h264", "aac"]
        assert fetched and not os.path.exists(fetched[0])  # temp file removed

    async def test_missing_local_file_returns_empty(self, executor_hass, clips_dir, tmp_path):
        processor = self._processor(executor_hass)
        with patch("custom_components.llmvision.media_handlers.get_url", return_value="http://ha"):
            assert await processor.save_clip(str(tmp_path / "nope.mp4")) == ""
        assert not clips_dir.exists() or os.listdir(clips_dir) == []

    async def test_fetch_failure_returns_empty_and_cleans_up(self, executor_hass, clips_dir):
        processor = self._processor(executor_hass)
        temp = []

        async def failing_fetch(url, target_file=None, **_):
            temp.append(target_file)
            raise ConnectionError("boom")

        processor._fetch = failing_fetch
        with patch("custom_components.llmvision.media_handlers.get_url", return_value="http://ha"):
            assert await processor.save_clip("https://frigate/clip.mp4") == ""
        assert temp and not os.path.exists(temp[0])


class TestAddVideoFrames:
    async def test_http_source_with_store_clip(self, executor_hass, clips_dir, camera_clip):
        """The live path: a downloaded temp file feeds both frames and the stored clip."""
        client = Mock()
        with patch("custom_components.llmvision.media_handlers.async_get_clientsession"):
            processor = MediaProcessor(executor_hass, client)
        temp = []

        async def fake_fetch(url, target_file=None, **_):
            temp.append(target_file)
            shutil.copyfile(camera_clip, target_file)

        processor._fetch = fake_fetch
        await processor.add_video(
            video_path="http://frigate/api/review/r1/clip.mp4", base_url="http://ha",
            max_frames=3, target_width=320, store_clip=True,
        )
        assert client.add_frame.call_count >= 1
        assert processor.video.startswith(str(clips_dir))
        assert os.path.exists(processor.video)
        assert temp and not os.path.exists(temp[0])
