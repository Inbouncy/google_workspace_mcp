"""Regression tests for the per-process Drive download slot.

The worker thread owns the slot and the temp file until it exits, so a caller
that times out or is cancelled can never free capacity or delete a file the
worker is still writing. Synchronization uses threading.Event gates and a fake
clock; wall-clock waits below are only safety nets against hangs.
"""

import asyncio
import logging
import pathlib
import tempfile
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import gdrive.drive_helpers as dh

HANG_GUARD_S = 10  # never asserted on; only stops a broken test from hanging


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(dh, "_download_slots", None)
    monkeypatch.setattr(dh, "MAX_CONCURRENT_DOWNLOADS", 1)
    monkeypatch.setattr(dh, "DOWNLOAD_QUEUE_TIMEOUT_S", 300.0)
    monkeypatch.setattr(dh, "DOWNLOAD_MAX_SECONDS", 900.0)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def _service():
    service = Mock()
    service.files().get_media.return_value = "req"
    return service


def _temp_files(tmp_dir: Path):
    return sorted(p for p in tmp_dir.iterdir() if p.name.startswith("wsmcp_dl_"))


def _scripted(script):
    """Fake MediaIoBaseDownload whose next_chunk runs script(fh, call_no) -> done."""

    class Scripted:
        instances = []

        def __init__(self, fh, request, chunksize=None):
            self.fh = fh
            self.calls = 0
            type(self).instances.append(self)

        def next_chunk(self):
            self.calls += 1
            return None, script(self.fh, self.calls)

    return Scripted


def _one_chunk(fh, n):
    fh.write(b"ok")
    return True


async def _assert_slots_free():
    slots = dh._get_download_slots()
    # Taking every slot proves none leaked; the worker frees its slot through
    # call_soon_threadsafe, so this also waits for that release to land.
    for _ in range(dh.MAX_CONCURRENT_DOWNLOADS):
        await asyncio.wait_for(slots.acquire(), HANG_GUARD_S)
    assert slots.locked()
    for _ in range(dh.MAX_CONCURRENT_DOWNLOADS):
        slots.release()
    assert slots._value == dh.MAX_CONCURRENT_DOWNLOADS


async def _drain_callbacks(n=5):
    for _ in range(n):
        await asyncio.sleep(0)


@pytest.fixture
def exit_signal(monkeypatch):
    """Event set right after a worker hands its slot back (i.e. as it exits)."""
    exited = threading.Event()
    original = dh._release_slot_threadsafe

    def wrapped(loop, slots):
        original(loop, slots)
        exited.set()

    monkeypatch.setattr(dh, "_release_slot_threadsafe", wrapped)
    return exited


# 1. Worker outlives the old drain deadline; caller cancelled twice.
@pytest.mark.asyncio
async def test_worker_keeps_slot_and_file_until_it_exits_after_double_cancel(isolated):
    entered, release = threading.Event(), threading.Event()

    def script(fh, n):
        fh.write(b"chunk")
        if n == 1:
            entered.set()
            release.wait(HANG_GUARD_S)  # blocked "in flight", past any drain deadline
            return False
        return True

    Fake = _scripted(script)
    with patch("gdrive.drive_helpers.MediaIoBaseDownload", Fake):
        first = asyncio.create_task(dh._download_file_to_temp(_service(), "f1"))
        assert await asyncio.to_thread(entered.wait, HANG_GUARD_S)

        first.cancel()
        await asyncio.sleep(0)
        first.cancel()  # repeated cancellation
        with pytest.raises(asyncio.CancelledError):
            await first
        # The caller returned while the worker is still blocked in next_chunk.
        assert not release.is_set()

        # Worker still owns both: the file exists and the slot is taken.
        temp_file = Path(Fake.instances[0].fh.name)
        assert temp_file.exists()
        assert dh._get_download_slots().locked()

        Fake2 = _scripted(_one_chunk)
        with patch("gdrive.drive_helpers.MediaIoBaseDownload", Fake2):
            second = asyncio.create_task(dh._download_file_to_temp(_service(), "f2"))
            done, _ = await asyncio.wait({second}, timeout=0.2)
            assert not done and Fake2.instances == []  # queued behind the worker

            release.set()  # worker returns from the chunk, sees abandon, exits
            path2 = await asyncio.wait_for(second, HANG_GUARD_S)

    assert path2.read_bytes() == b"ok"
    path2.unlink()
    assert not temp_file.exists()
    assert Fake.instances[0].calls == 1  # stopped before another chunk
    await _assert_slots_free()
    assert _temp_files(isolated) == []


# 2. Worker succeeds, then the caller is cancelled before it resumes.
@pytest.mark.asyncio
async def test_success_then_cancel_handoff_deletes_orphaned_file(isolated, exit_signal):
    entered, release = threading.Event(), threading.Event()

    def script(fh, n):
        fh.write(b"done")
        entered.set()
        release.wait(HANG_GUARD_S)
        return True

    with patch("gdrive.drive_helpers.MediaIoBaseDownload", _scripted(script)):
        task = asyncio.create_task(dh._download_file_to_temp(_service(), "f1"))
        assert await asyncio.to_thread(entered.wait, HANG_GUARD_S)
        release.set()
        # Block the loop until the worker has fully exited with success, so its
        # result is queued but the caller has not resumed yet.
        assert exit_signal.wait(HANG_GUARD_S)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    await _drain_callbacks()
    assert _temp_files(isolated) == []
    await _assert_slots_free()


# 3. The abandoned-result callback swallows and logs filesystem errors.
@pytest.mark.asyncio
async def test_abandoned_result_callback_handles_unlink_error(
    isolated, exit_signal, caplog, monkeypatch
):
    loop = asyncio.get_running_loop()
    loop_errors = []
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))
    entered, release = threading.Event(), threading.Event()

    def script(fh, n):
        entered.set()
        release.wait(HANG_GUARD_S)
        return True

    real_unlink = pathlib.Path.unlink

    def failing_unlink(self, missing_ok=False):
        if self.name.startswith("wsmcp_dl_"):
            raise PermissionError("read-only filesystem")
        return real_unlink(self, missing_ok=missing_ok)

    caplog.set_level(logging.WARNING, logger="gdrive.drive_helpers")
    try:
        with patch("gdrive.drive_helpers.MediaIoBaseDownload", _scripted(script)):
            task = asyncio.create_task(dh._download_file_to_temp(_service(), "f1"))
            assert await asyncio.to_thread(entered.wait, HANG_GUARD_S)
            release.set()
            assert exit_signal.wait(HANG_GUARD_S)
            monkeypatch.setattr(pathlib.Path, "unlink", failing_unlink)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await _drain_callbacks()
    finally:
        monkeypatch.setattr(pathlib.Path, "unlink", real_unlink)
        loop.set_exception_handler(None)

    assert loop_errors == []
    assert "failed to remove abandoned download" in caplog.text
    for leftover in _temp_files(isolated):
        leftover.unlink()
    await _assert_slots_free()


# 4. Cleanup failure in the worker: original error wins, slot is released,
#    and a later download still runs.
@pytest.mark.asyncio
async def test_worker_cleanup_failure_keeps_original_error_and_frees_slot(
    isolated, caplog, monkeypatch
):
    def script(fh, n):
        raise RuntimeError("network died")

    real_unlink = pathlib.Path.unlink

    def failing_unlink(self, missing_ok=False):
        if self.name.startswith("wsmcp_dl_"):
            raise PermissionError("read-only filesystem")
        return real_unlink(self, missing_ok=missing_ok)

    caplog.set_level(logging.WARNING, logger="gdrive.drive_helpers")
    monkeypatch.setattr(pathlib.Path, "unlink", failing_unlink)
    try:
        with patch("gdrive.drive_helpers.MediaIoBaseDownload", _scripted(script)):
            with pytest.raises(RuntimeError, match="network died"):
                await dh._download_file_to_temp(_service(), "f1")
    finally:
        monkeypatch.setattr(pathlib.Path, "unlink", real_unlink)

    assert "failed to remove temp file" in caplog.text
    for leftover in _temp_files(isolated):
        leftover.unlink()

    with patch("gdrive.drive_helpers.MediaIoBaseDownload", _scripted(_one_chunk)):
        path = await asyncio.wait_for(
            dh._download_file_to_temp(_service(), "f2"), HANG_GUARD_S
        )
    assert path.read_bytes() == b"ok"
    path.unlink()
    await _assert_slots_free()


# 5. Total deadline is enforced after the final chunk, before success.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final_chunk_ends_at, expect_error",
    [(10.0, False), (10.5, True)],
    ids=["final-chunk-at-deadline-succeeds", "final-chunk-past-deadline-fails"],
)
async def test_deadline_checked_after_final_chunk(
    isolated, monkeypatch, final_chunk_ends_at, expect_error
):
    clock = {"now": 0.0}
    monkeypatch.setattr(dh, "_monotonic", lambda: clock["now"])
    monkeypatch.setattr(dh, "DOWNLOAD_MAX_SECONDS", 10.0)

    def script(fh, n):
        fh.write(b"x")
        if n == 1:
            clock["now"] = 5.0
            return False
        clock["now"] = final_chunk_ends_at
        return True  # the final chunk

    Fake = _scripted(script)
    with patch("gdrive.drive_helpers.MediaIoBaseDownload", Fake):
        if expect_error:
            with pytest.raises(dh.DownloadDeadlineExceeded):
                await dh._download_file_to_temp(_service(), "f1")
        else:
            path = await dh._download_file_to_temp(_service(), "f1")
            assert path.read_bytes() == b"xx"
            path.unlink()

    assert Fake.instances[0].calls == 2
    assert _temp_files(isolated) == []
    await _assert_slots_free()


# 6. Queue timeout: clear error, no file, no leaked slot.
@pytest.mark.asyncio
async def test_queue_timeout_leaves_nothing_behind(isolated, monkeypatch):
    monkeypatch.setattr(dh, "DOWNLOAD_QUEUE_TIMEOUT_S", 0.05)
    slots = dh._get_download_slots()
    await slots.acquire()  # another download holds the only slot
    Fake = _scripted(_one_chunk)
    try:
        with patch("gdrive.drive_helpers.MediaIoBaseDownload", Fake):
            with pytest.raises(dh.DownloadQueueTimeout):
                await dh._download_file_to_temp(_service(), "f1")
    finally:
        slots.release()
    await _drain_callbacks()
    assert Fake.instances == []
    assert _temp_files(isolated) == []
    await _assert_slots_free()


# 7. Cancelled while queued.
@pytest.mark.asyncio
async def test_cancel_while_queued_leaves_nothing_behind(isolated):
    slots = dh._get_download_slots()
    await slots.acquire()
    Fake = _scripted(_one_chunk)
    with patch("gdrive.drive_helpers.MediaIoBaseDownload", Fake):
        task = asyncio.create_task(dh._download_file_to_temp(_service(), "f1"))
        await _drain_callbacks()
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    slots.release()
    await _drain_callbacks()
    assert Fake.instances == []
    assert _temp_files(isolated) == []
    await _assert_slots_free()


# 8. Cancellation exactly at the slot-acquisition handoff (Python 3.11 runtime).
@pytest.mark.asyncio
@pytest.mark.parametrize("ticks_between_grant_and_cancel", [0, 1, 2, 3, 5, 8])
async def test_cancel_at_slot_handoff_never_leaks(
    isolated, ticks_between_grant_and_cancel
):
    slots = dh._get_download_slots()
    await slots.acquire()
    Fake = _scripted(_one_chunk)
    with patch("gdrive.drive_helpers.MediaIoBaseDownload", Fake):
        task = asyncio.create_task(dh._download_file_to_temp(_service(), "f1"))
        await _drain_callbacks()
        assert not task.done()
        slots.release()  # grant the slot to the queued download...
        for _ in range(ticks_between_grant_and_cancel):
            await asyncio.sleep(0)
        task.cancel()  # ...and cancel it around the handoff
        try:
            path = await task
        except asyncio.CancelledError:
            path = None
        if path is not None:  # finished before the cancel landed
            path.unlink()
        await _assert_slots_free()  # waits for any worker to exit
        await _drain_callbacks()
    if ticks_between_grant_and_cancel == 0:
        assert Fake.instances == []  # cancelled before any work started
    assert _temp_files(isolated) == []


# 9. Mid-download failure.
@pytest.mark.asyncio
async def test_mid_download_failure_cleans_up(isolated):
    def script(fh, n):
        fh.write(b"part")
        if n == 2:
            raise RuntimeError("connection reset")
        return False

    with patch("gdrive.drive_helpers.MediaIoBaseDownload", _scripted(script)):
        with pytest.raises(RuntimeError, match="connection reset"):
            await dh._download_file_to_temp(_service(), "f1")
    assert _temp_files(isolated) == []
    await _assert_slots_free()


# 10. Concurrent requests never exceed the limit and all finish.
@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_concurrent_requests_respect_limit(isolated, monkeypatch, limit):
    monkeypatch.setattr(dh, "MAX_CONCURRENT_DOWNLOADS", limit)
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class Tracking:
        def __init__(self, fh, request, chunksize=None):
            self.fh = fh
            self.calls = 0
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])

        def next_chunk(self):
            self.calls += 1
            self.fh.write(b"c")
            threading.Event().wait(0.01)  # widen any overlap window
            if self.calls == 2:
                with lock:
                    state["active"] -= 1
                return None, True
            return None, False

    with patch("gdrive.drive_helpers.MediaIoBaseDownload", Tracking):
        paths = await asyncio.wait_for(
            asyncio.gather(
                *(dh._download_file_to_temp(_service(), f"f{i}") for i in range(5))
            ),
            HANG_GUARD_S,
        )
    assert len(paths) == 5
    assert all(p.read_bytes() == b"cc" for p in paths)
    for p in paths:
        p.unlink()
    assert state["peak"] <= limit
    assert state["peak"] >= 1
    await _assert_slots_free()
