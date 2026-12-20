"""``easybite track-setup``: the licences, the login, what is fetched at which revision, and the models folder.

Nothing is downloaded: the fetching and the Hugging Face login are stand-ins. These tests need neither the video
extra nor a GPU.
"""

from __future__ import annotations

import io
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import pytest

from easybite.cli import main
from easybite.values import ConfigError
from easybite.video import backend, setup
from easybite.video.sam3d import Sam3dBackend


class StandInFetch:
    """Fetches nothing: writes each file a source lists, empty, and records what it was asked for."""

    def __init__(self):
        self.calls: list[tuple[str, str, Path]] = []

    def __call__(self, source: setup.Source, folder: Path) -> None:
        self.calls.append((source.repository, source.revision, folder))
        for name in source.files:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"")


class Answers:
    """Answers each question with the next of ``answers``, and records the questions."""

    def __init__(self, *answers: bool):
        self.answers, self.asked = list(answers), []

    def __call__(self, question: str) -> bool:
        self.asked.append(question)
        return self.answers.pop(0)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    path = tmp_path / "models"
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(path))
    return path


def test_setup_shows_each_licence_asks_once_for_each_and_fetches_every_file(folder):
    fetch, ask, out = StandInFetch(), Answers(True, True, True), io.StringIO()
    setup.run_setup("dinov3", ask=ask, out=out, fetch=fetch, logged_in=lambda: True)
    text = out.getvalue()
    licences = setup.licences("dinov3")
    assert [name for name, _ in licences] == ["SAM License", "DINOv3 License", "Apache-2.0"]
    for name, url in licences:
        assert name in text and url in text
    assert len(ask.asked) == 3 and all(name in q for (name, _), q in zip(licences, ask.asked))
    wanted = setup.sources("dinov3")
    assert [(s.repository, s.revision, folder / s.folder) for s in wanted] == fetch.calls
    assert {s.revision for s in wanted} >= {"b5c765a0d89d789985e186d396315e7590887b94",
                                           "6876159a11b4df116f30f667f8c9888617df0751",
                                           "11aaa346c7204874a1cbafe3d39a979080b2c55a"}
    Sam3dBackend("dinov3").check_ready(folder)       # accepted: no error
    assert str(folder) in text


def test_the_vith_backbone_needs_no_dinov3_code(folder):
    fetch = StandInFetch()
    setup.run_setup("vith", ask=Answers(True, True), out=io.StringIO(), fetch=fetch, logged_in=lambda: True)
    assert "facebookresearch/dinov3" not in [repository for repository, _, _ in fetch.calls]
    assert "facebook/sam-3d-body-vith" in [repository for repository, _, _ in fetch.calls]
    assert not (folder / "code" / "dinov3").exists()


@pytest.mark.parametrize("refused", [0, 1, 2])
def test_a_refused_licence_stops_setup_before_anything_is_fetched(folder, refused):
    answers = [True] * refused + [False]
    fetch = StandInFetch()
    with pytest.raises(ConfigError) as e:
        setup.run_setup("dinov3", ask=Answers(*answers), out=io.StringIO(), fetch=fetch, logged_in=lambda: True)
    name = setup.licences("dinov3")[refused][0]
    assert str(e.value) == f"The {name} was not accepted, so nothing was downloaded."
    assert fetch.calls == []


def test_setup_needs_the_hugging_face_login(folder):
    fetch = StandInFetch()
    with pytest.raises(ConfigError, match="Hugging Face") as e:
        setup.run_setup("dinov3", ask=Answers(True, True, True), out=io.StringIO(), fetch=fetch,
                        logged_in=lambda: False)
    assert "hf auth login" in str(e.value) and str(e.value).count(". ") == 0 and fetch.calls == []


def test_the_command_runs_setup(folder, monkeypatch, capsys):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: True)
    seen = []
    monkeypatch.setattr("easybite.video.setup.run_setup", lambda backbone: seen.append(backbone))
    assert main(["track-setup", "--backbone", "vith"]) == 0 and seen == ["vith"]


# --- the models folder -------------------------------------------------------------------------------------

def test_an_empty_models_folder_names_the_missing_files_and_track_setup(tmp_path):
    with pytest.raises(ConfigError) as e:
        Sam3dBackend("dinov3").check_ready(tmp_path)
    message = str(e.value)
    assert message.startswith(f"The tracker's files are missing from {tmp_path}: ")
    assert message.endswith("Run 'easybite track-setup'.")
    for name in setup.required_files("dinov3"):
        assert name in message


def test_one_missing_file_is_named_alone(tmp_path):
    for name in setup.required_files("dinov3"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "weights" / "yolox_humanart.onnx").unlink()
    with pytest.raises(ConfigError) as e:
        Sam3dBackend("dinov3").check_ready(tmp_path)
    assert f"from {tmp_path}: weights/yolox_humanart.onnx." in str(e.value)


def test_the_layout_puts_each_source_in_its_folder():
    paths = setup.layout(Path("/m"), "dinov3")
    assert paths["checkpoint"] == Path("/m/weights/sam-3d-body-dinov3/model.ckpt")
    assert paths["mhr"] == Path("/m/weights/sam-3d-body-dinov3/assets/mhr_model.pt")
    assert paths["code"] == Path("/m/code/sam-3d-body") and paths["dinov3"] == Path("/m/code/dinov3")
    assert paths["yolox"] == Path("/m/weights/yolox_humanart.onnx")
    assert setup.layout(Path("/m"), "vith")["dinov3"] is None


def test_with_the_extra_but_no_models_track_names_track_setup(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: True)
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(tmp_path / "empty"))
    assert main(["track", "clip.mp4", "--height", "170", "--out", str(tmp_path / "t.json")]) == 2
    assert "easybite track-setup" in capsys.readouterr().err


# --- unpacking what is downloaded --------------------------------------------------------------------------

def _github_archive(tmp_path: Path, files: dict[str, bytes]) -> Path:
    """A tar.gz shaped as GitHub serves a commit: every file under one top folder."""
    path = tmp_path / "archive.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"repo-0123abc/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_a_source_archive_is_unpacked_with_only_the_members_asked_for(tmp_path):
    archive = _github_archive(tmp_path, {"LICENSE": b"licence", "pkg/__init__.py": b"x = 1\n", "demo.py": b"no"})
    expected = tmp_path / "expected"
    (expected / "pkg").mkdir(parents=True)
    (expected / "LICENSE").write_bytes(b"licence")
    (expected / "pkg" / "__init__.py").write_bytes(b"x = 1\n")
    dest = tmp_path / "models" / "code" / "repo"
    setup.unpack_source(archive, dest, ("LICENSE", "pkg"), setup.source_digest(expected))
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == \
        ["LICENSE", "pkg/__init__.py"]


def test_a_source_archive_with_other_content_is_refused(tmp_path):
    archive = _github_archive(tmp_path, {"LICENSE": b"changed"})
    dest = tmp_path / "models" / "code" / "repo"
    with pytest.raises(ConfigError, match="does not match"):
        setup.unpack_source(archive, dest, None, "0" * 64)
    assert not dest.exists()


def test_the_detector_is_taken_out_of_its_archive(tmp_path):
    archive = tmp_path / "yolox.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("20230928/yolox/end2end.onnx", b"onnx bytes")
        z.writestr("20230928/yolox/deploy.json", b"{}")
    import hashlib
    target = tmp_path / "weights" / "yolox_humanart.onnx"
    setup.unpack_detector(archive, target, "end2end.onnx", hashlib.sha256(b"onnx bytes").hexdigest())
    assert target.read_bytes() == b"onnx bytes"
    with pytest.raises(ConfigError, match="does not match"):
        setup.unpack_detector(archive, tmp_path / "other.onnx", "end2end.onnx", "0" * 64)
    assert not (tmp_path / "other.onnx").exists()


# --- importing the tracker's modules -----------------------------------------------------------------------

def test_a_broken_tracker_module_is_not_mistaken_for_a_missing_extra(monkeypatch):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: True)
    monkeypatch.setitem(sys.modules, "easybite.video.sam3d", types.ModuleType("easybite.video.sam3d"))
    with pytest.raises(ImportError):
        backend.get_backend()


def test_a_broken_setup_module_is_not_mistaken_for_a_missing_extra(monkeypatch, capsys):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: True)
    monkeypatch.setitem(sys.modules, "easybite.video.setup", types.ModuleType("easybite.video.setup"))
    assert main(["track-setup"]) == 1
    err = capsys.readouterr().err
    assert "ImportError" in err and backend.NEEDS_EXTRA not in err


def test_without_the_setup_module_track_setup_needs_the_extra(monkeypatch, capsys):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: True)
    monkeypatch.setitem(sys.modules, "easybite.video.setup", None)
    assert main(["track-setup"]) == 2 and backend.NEEDS_EXTRA in capsys.readouterr().err


def test_importing_the_backend_modules_loads_no_heavy_library():
    import subprocess
    code = ("import sys, easybite.video.backend, easybite.video.commands, easybite.video.sam3d, "
            "easybite.video.setup, easybite.video.frames; "
            "heavy = ('torch', 'cv2', 'rtmlib', 'huggingface_hub', 'sam_3d_body'); "
            "print(sorted(m for m in heavy if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
