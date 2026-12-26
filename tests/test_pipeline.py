"""The Disband flow with a mocked client. No network, no credits."""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import httpx2
import pytest

import disband
import separate

NOW = datetime.now(timezone.utc)
SID = "sep_test123"


def base(**extra):
    return {"id": SID, "name": "song.mp3", "created_at": NOW.isoformat(),
            "expires_at": (NOW + timedelta(hours=1)).isoformat(), **extra}


def queued(**kw):
    return disband.Queued.model_validate(base(status="queued", charge=60, position=2, **kw))


def processing():
    return disband.Processing.model_validate(base(status="processing", charge=60))


def ready(silent=("instrumental.piano",), missing=()):
    stems = {}
    for stem in separate.STEMS:
        if stem in missing:
            continue
        stems[stem] = {"silent": True} if stem in silent else {
            "wav": {"url": f"https://files.example/{stem}.wav", "bytes": 4}}
    return disband.Ready.model_validate(base(status="ready", charge=60, duration=180.5, stems=stems))


def failed(problem_type="bad-audio"):
    return disband.Failed.model_validate(
        base(status="failed", charge=0, problem={"type": problem_type, "detail": "could not decode"}))


def problem(cls, status, ptype):
    return cls(status, disband.Problem(type=ptype, title=ptype, status=status, request_id="req_1"))


@pytest.fixture
def song(tmp_path, monkeypatch):
    path = tmp_path / "song.mp3"
    path.write_bytes(b"fake audio")
    info = {"path": str(path), "filename": "song.mp3", "size_bytes": 10, "format": "MP3",
            "codec": "mp3", "container": "mp3", "duration_seconds": 180.4, "channels": 2}
    monkeypatch.setattr(separate, "validate_audio", lambda p: dict(info))
    return path


@pytest.fixture
def client():
    c = MagicMock(spec=disband.Disband)
    c.separations = MagicMock()
    c.separations.create.return_value = queued()
    c.separations.watch.side_effect = lambda sid, timeout=None: iter([queued(), processing(), ready()])
    c.separations.list.return_value = iter([])
    c.download.side_effect = lambda file, to: open(to, "wb").write(b"RIFF")
    return c


def run(song, client, tmp_path, **kw):
    return separate.separate_audio(song, client=client, output_root=tmp_path / "outputs", **kw)


def out(tmp_path):
    return tmp_path / "outputs" / "song"


def test_full_run(song, client, tmp_path):
    meta = run(song, client, tmp_path)

    _, kwargs = client.separations.create.call_args
    assert kwargs["stems"] == separate.STEMS
    assert kwargs["formats"] == "wav"
    assert client.separations.create.call_count == 1

    assert sorted(p.name for p in out(tmp_path).glob("*.wav")) == [
        "bass.wav", "drums.wav", "guitar.wav", "other.wav", "vocals.wav"]
    saved = json.loads((out(tmp_path) / "metadata.json").read_text())
    assert saved["separation_id"] == SID
    assert saved["original_filename"] == "song.mp3"
    assert saved["duration_seconds"] == 180.5
    assert saved["credits_consumed"] == 60
    assert saved["status"] == "ready"
    assert saved["silent_stems"] == ["instrumental.piano"]
    assert "instrumental.piano" not in saved["available_stems"]
    assert len(saved["available_stems"]) == 5
    for key in ("processing_latency_seconds", "download_latency_seconds", "total_latency_seconds"):
        assert isinstance(saved[key], (int, float))
    assert meta["files"]["instrumental.guitar"] == "guitar.wav"
    assert json.loads((out(tmp_path) / "job.json").read_text())["status"] == "ready"


def test_rerun_resumes_without_paying_again(song, client, tmp_path):
    run(song, client, tmp_path)
    client.download.reset_mock()
    run(song, client, tmp_path)
    assert client.separations.create.call_count == 1
    client.download.assert_not_called()  # complete files are skipped


def test_resume_by_id(song, client, tmp_path):
    run(song, client, tmp_path, separation_id="sep_other")
    client.separations.create.assert_not_called()
    client.separations.watch.assert_called_with("sep_other", timeout=separate.DEFAULT_WAIT_TIMEOUT)


def test_new_flag_submits_again(song, client, tmp_path):
    run(song, client, tmp_path)
    run(song, client, tmp_path, new=True)
    assert client.separations.create.call_count == 2


def test_failed_separation(song, client, tmp_path):
    client.separations.watch.side_effect = lambda sid, timeout=None: iter([queued(), failed()])
    with pytest.raises(separate.SeparationError, match="bad-audio"):
        run(song, client, tmp_path)
    meta = json.loads((out(tmp_path) / "metadata.json").read_text())
    assert meta["status"] == "failed" and meta["error"]["type"] == "bad-audio"
    # A rerun does not pay again unless asked to.
    with pytest.raises(separate.SeparationError, match="--new"):
        run(song, client, tmp_path)
    assert client.separations.create.call_count == 1


def test_wait_timeout_keeps_job(song, client, tmp_path):
    def watch(sid, timeout=None):
        yield queued()
        raise disband.WaitTimeoutError(queued())
    client.separations.watch.side_effect = watch
    with pytest.raises(separate.SeparationError, match="resume"):
        run(song, client, tmp_path, timeout=5)
    job = json.loads((out(tmp_path) / "job.json").read_text())
    assert job["separation_id"] == SID

    client.separations.watch.side_effect = lambda sid, timeout=None: iter([ready()])
    run(song, client, tmp_path)
    assert client.separations.create.call_count == 1


def test_out_of_credits_charges_nothing_and_leaves_no_job(song, client, tmp_path):
    client.separations.create.side_effect = problem(disband.OutOfCreditsError, 402, "out-of-credits")
    with pytest.raises(disband.OutOfCreditsError):
        run(song, client, tmp_path)
    assert not (out(tmp_path) / "job.json").exists()
    assert "Not enough credits" in separate._explain(client.separations.create.side_effect)


def test_rate_limit_is_reported(song, client, tmp_path):
    error = problem(disband.BusyError, 429, "busy")
    client.separations.create.side_effect = error
    with pytest.raises(disband.BusyError):
        run(song, client, tmp_path)
    assert "Rate limited" in separate._explain(error)
    assert client.separations.create.call_count == 1  # never retried by our code


def test_auth_error(song, client, tmp_path):
    client.separations.create.side_effect = problem(disband.AuthenticationError, 401, "unauthenticated")
    with pytest.raises(disband.AuthenticationError):
        run(song, client, tmp_path)


def test_network_error_on_submit_finds_existing_job(song, client, tmp_path):
    client.separations.create.side_effect = disband.NetworkError("connection reset")
    client.separations.list.return_value = iter([queued()])
    meta = run(song, client, tmp_path)
    assert meta["separation_id"] == SID
    assert client.separations.create.call_count == 1


def test_network_error_on_submit_is_not_blindly_retried(song, client, tmp_path):
    client.separations.create.side_effect = disband.RequestTimeoutError("timed out")
    with pytest.raises(separate.SeparationError, match="no clear answer"):
        run(song, client, tmp_path)
    assert client.separations.create.call_count == 1
    assert json.loads((out(tmp_path) / "job.json").read_text())["status"] == "submit_unknown"

    # The rerun checks Disband first, finds the job, and does not submit again.
    client.separations.list.return_value = iter([queued()])
    run(song, client, tmp_path)
    assert client.separations.create.call_count == 1


def test_server_error_on_submit_is_not_retried(song, client, tmp_path):
    client.separations.create.side_effect = problem(disband.ServerError, 500, "internal")
    with pytest.raises(separate.SeparationError):
        run(song, client, tmp_path)
    assert client.separations.create.call_count == 1


def test_download_failure_then_retry(song, client, tmp_path):
    def flaky(file, to):
        if "drums" in file.url:
            raise disband.NetworkError("reset")
        open(to, "wb").write(b"RIFF")
    client.download.side_effect = flaky
    with pytest.raises(separate.SeparationError, match="instrumental.drums"):
        run(song, client, tmp_path)
    meta = json.loads((out(tmp_path) / "metadata.json").read_text())
    assert meta["status"] == "partial"
    assert "instrumental.drums" in meta["failed_stems"]

    client.download.reset_mock()
    client.download.side_effect = lambda file, to: open(to, "wb").write(b"RIFF")
    meta = run(song, client, tmp_path)
    assert meta["status"] == "ready"
    assert client.download.call_count == 1  # only the missing stem
    assert client.separations.create.call_count == 1


def test_expired_download_link(song, client, tmp_path):
    client.download.side_effect = disband.NotFoundError(404)
    with pytest.raises(separate.SeparationError, match="expired"):
        run(song, client, tmp_path)


def test_all_silent(song, client, tmp_path):
    client.separations.watch.side_effect = lambda sid, timeout=None: iter([ready(silent=separate.STEMS)])
    meta = run(song, client, tmp_path)
    assert meta["available_stems"] == [] and len(meta["silent_stems"]) == 6
    client.download.assert_not_called()


def test_missing_stem_in_result(song, client, tmp_path):
    client.separations.watch.side_effect = lambda sid, timeout=None: iter([ready(silent=(), missing=("vocals",))])
    with pytest.raises(separate.SeparationError, match="not in the result"):
        run(song, client, tmp_path)


def test_job_for_different_file_is_not_reused(song, client, tmp_path):
    run(song, client, tmp_path)
    job_path = out(tmp_path) / "job.json"
    job = json.loads(job_path.read_text())
    job["size_bytes"] = 999
    job_path.write_text(json.dumps(job))
    with pytest.raises(separate.SeparationError, match="different file"):
        run(song, client, tmp_path)


def test_get_separation_status(client):
    client.separations.get.return_value = processing()
    assert separate.get_separation_status(client, SID).status == "processing"


def test_missing_api_key(monkeypatch, tmp_path):
    monkeypatch.setattr(separate, "PROJECT_DIR", tmp_path)  # no .env here
    monkeypatch.delenv("DISBAND_KEY", raising=False)
    with pytest.raises(separate.MissingAPIKeyError, match="DISBAND_KEY"):
        separate.get_api_key()


def test_placeholder_api_key_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(separate, "PROJECT_DIR", tmp_path)
    monkeypatch.setenv("DISBAND_KEY", "your_api_key_here")
    with pytest.raises(separate.MissingAPIKeyError):
        separate.get_api_key()


def test_api_key_from_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("DISBAND_KEY=test-key-from-file\n")
    monkeypatch.setattr(separate, "PROJECT_DIR", tmp_path)
    monkeypatch.delenv("DISBAND_KEY", raising=False)
    assert separate.get_api_key() == "test-key-from-file"


def test_sdk_sends_post_and_get_to_documented_paths(tmp_path):
    """Run the real SDK against a mock transport to check the HTTP requests it makes."""
    requests = []
    ready_json = ready().model_dump_json()

    def handler(request):
        requests.append(request)
        if request.method == "POST":
            return httpx2.Response(202, content=queued().model_dump_json(),
                                   headers={"content-type": "application/json"})
        if request.url.host == "files.example":
            return httpx2.Response(200, content=b"RIFFdata")
        return httpx2.Response(200, content=ready_json, headers={"content-type": "application/json"})

    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"fake audio")
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    with disband.Disband(token="test-token", http_client=http) as sdk:
        created = separate.submit_separation(sdk, audio)
        state = separate.wait_for_separation(sdk, created.id, timeout=5)
        result = separate.download_stems(sdk, state, tmp_path / "out")

    post = requests[0]
    assert post.method == "POST" and post.url.path == "/v1/separations"
    assert post.url.params.get_list("stems") == separate.STEMS
    assert post.url.params.get_list("formats") == ["wav"]
    assert post.headers["authorization"] == "Bearer test-token"
    assert requests[1].method == "GET" and requests[1].url.path == f"/v1/separations/{SID}"
    assert len(result["files"]) == 5 and result["silent"] == ["instrumental.piano"]
