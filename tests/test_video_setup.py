"""``easybite track-setup`` and the checks on the tracker's files.

The licences, the login, what is fetched at which revision and how it is checked, the models folder, the
refused backbone, and the check of the checkpoint's weights against the tracker's code. Nothing is downloaded:
the fetching and the Hugging Face login are stand-ins. These tests need neither the video extra nor a GPU.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import io
import shutil
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import pytest

from easybite.cli import main
from easybite.values import ConfigError
from easybite.video import backend, setup
from easybite.video.sam3d import Sam3dBackend, body_model_keys, check_checkpoint_keys

VITH_REFUSED = ("The vith backbone is not supported yet: it needs a package the video extra does not install. "
                "Use dinov3.")


def stand_in_bytes(name: str) -> bytes:
    return f"stand-in {name}".encode()


class StandInFetch:
    """Fetches nothing: writes each file a source lists with ``stand_in_bytes``, and records what it was asked for.

    ``wrong`` names files written with other bytes instead.
    """

    def __init__(self, wrong: tuple[str, ...] = ()):
        self.calls: list[tuple[str, str, Path]] = []
        self.wrong = wrong

    def __call__(self, source: setup.Source, folder: Path) -> None:
        self.calls.append((source.repository, source.revision, folder))
        for name in source.files:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"wrong bytes" if name in self.wrong else stand_in_bytes(name))


class Answers:
    """Answers each question with the next of ``answers``, and records the questions."""

    def __init__(self, *answers: bool):
        self.answers, self.asked = list(answers), []

    def __call__(self, question: str) -> bool:
        self.asked.append(question)
        return self.answers.pop(0)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty models folder, and the pinned SHA-256 of each checked file changed to that of its stand-in bytes."""
    path = tmp_path / "models"
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(path))
    for key, source in setup.SOURCES.items():
        if source.sha256:
            stand_in = tuple((name, hashlib.sha256(stand_in_bytes(name)).hexdigest()) for name, _ in source.sha256)
            monkeypatch.setitem(setup.SOURCES, key, dataclasses.replace(source, sha256=stand_in))
    return path


def test_the_files_from_hugging_face_are_pinned_by_their_sha256():
    pinned = {name: sha for s in setup.sources("dinov3") for name, sha in s.sha256}
    assert set(pinned) == {"model.ckpt", "model_config.yaml", "assets/mhr_model.pt"}
    assert all(len(sha) == 64 for sha in pinned.values())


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
    # The files pinned by SHA-256 are fetched into the staging folder, the rest straight into their own.
    assert [(s.repository, s.revision, folder / (f"{setup.STAGING}/{s.folder}" if s.sha256 else s.folder))
            for s in wanted] == fetch.calls
    assert {s.revision for s in wanted} >= {"b5c765a0d89d789985e186d396315e7590887b94",
                                           "6876159a11b4df116f30f667f8c9888617df0751",
                                           "11aaa346c7204874a1cbafe3d39a979080b2c55a"}
    Sam3dBackend("dinov3").check_ready(folder)       # accepted: no error
    assert str(folder) in text


def test_each_file_is_asked_for_under_the_licence_its_source_holds_and_what_is_unconfirmed_is_said(folder):
    """I2: the body model under the SAM License, the design's Apache-2.0 belief named as unconfirmed; the detector
    under Apache-2.0 with its own flag."""
    body, detector = setup.SOURCES["body_model_dinov3"], setup.SOURCES["yolox"]
    assert body.licence == "SAM License" and detector.licence == "Apache-2.0"
    fetch, ask, out = StandInFetch(), Answers(True, True, True), io.StringIO()
    setup.run_setup("dinov3", ask=ask, out=out, fetch=fetch, logged_in=lambda: True)
    text = out.getvalue()
    sam, apache = text.index("\nSAM License: "), text.index("\nApache-2.0: ")
    body_at = text.index(f"  covers {body.what} ({body.repository})\n    {setup.BODY_MODEL_NOTE}\n")
    detector_at = text.index(f"  covers {detector.what} ({detector.repository})\n    {setup.DETECTOR_NOTE}\n")
    assert sam < body_at < text.index("\nDINOv3 License: ") < apache < detector_at
    assert setup.BODY_MODEL_NOTE.startswith("easybite's design believed the MHR body model to be under Apache-2.0; "
                                            "that is not confirmed")
    assert setup.DETECTOR_NOTE == "Apache-2.0 as its source states; not yet confirmed by easybite's owner."
    assert [q for q in ask.asked if "Apache" in q] == ["Do you accept the Apache-2.0? [y/N] "]


def test_setup_says_what_it_trusts_before_anything_else(folder):
    out = io.StringIO()
    setup.run_setup("dinov3", ask=Answers(True, True, True), out=out, fetch=StandInFetch(), logged_in=lambda: True)
    assert out.getvalue().startswith(setup.TRUST)
    assert ("'easybite track' runs the downloaded tracker code and loads a checkpoint that can contain code, with "
            "your own user's permissions, so fetch them only if you trust their source.") in out.getvalue()


WEIGHTS = Path("weights") / "sam-3d-body-dinov3"


def _source_of(name: str) -> setup.Source:
    return next(s for s in setup.sources("dinov3") if name in s.files)


def _run(fetch, ask=None) -> None:
    setup.run_setup("dinov3", ask=ask or Answers(True, True, True), out=io.StringIO(), fetch=fetch,
                    logged_in=lambda: True)


def _nothing_unverified_left(folder: Path, name: str) -> None:
    """None of the files of ``name``'s source is under its final name, no staging is left, and the folder is refused."""
    assert not any((folder / WEIGHTS / other).exists() for other in _source_of(name).files)
    assert not (folder / setup.STAGING).exists()
    with pytest.raises(ConfigError, match="easybite track-setup"):
        Sam3dBackend("dinov3").check_ready(folder)


@pytest.mark.parametrize("name", ["model.ckpt", "model_config.yaml", "assets/mhr_model.pt"])
def test_a_fetched_file_with_other_bytes_never_takes_its_final_name(folder, name):
    (folder / WEIGHTS).mkdir(parents=True)
    (folder / WEIGHTS / "model.ckpt").write_bytes(b"an unchecked copy from before")
    with pytest.raises(ConfigError) as e:
        _run(StandInFetch(wrong=(name,)))
    source = _source_of(name)
    assert str(e.value) == (f"The downloaded file {name} from {source.repository} does not match the pinned "
                            f"SHA-256, so nothing of {source.what} was kept.")
    _nothing_unverified_left(folder, name)
    _run(StandInFetch())                                 # a second, clean run
    Sam3dBackend("dinov3").check_ready(folder)


def test_every_file_that_does_not_match_is_named(folder):
    with pytest.raises(ConfigError) as e:
        _run(StandInFetch(wrong=("model.ckpt", "model_config.yaml")))
    assert "The downloaded files model.ckpt, model_config.yaml from facebook/sam-3d-body-dinov3 do not match" in \
        str(e.value)
    _nothing_unverified_left(folder, "model.ckpt")


class InterruptedFetch(StandInFetch):
    """Writes the first file of the weights, then is interrupted, as Ctrl-C during the next download would."""

    def __call__(self, source, folder):
        if source.host != "huggingface":
            return super().__call__(source, folder)
        (folder / source.files[0]).parent.mkdir(parents=True, exist_ok=True)
        (folder / source.files[0]).write_bytes(stand_in_bytes(source.files[0]))
        raise KeyboardInterrupt


def test_an_interrupted_download_leaves_nothing_under_a_final_name(folder):
    with pytest.raises(KeyboardInterrupt):
        _run(InterruptedFetch())
    _nothing_unverified_left(folder, "model.ckpt")
    _run(StandInFetch())                                 # a second, clean run
    Sam3dBackend("dinov3").check_ready(folder)


def test_a_staging_folder_left_by_a_killed_run_is_removed_at_the_next_start(folder):
    left = folder / setup.STAGING / "tmp123" / "model.ckpt"
    left.parent.mkdir(parents=True)
    left.write_bytes(b"half a download")
    with pytest.raises(ConfigError, match="not accepted"):
        _run(StandInFetch(), ask=Answers(False))
    assert not (folder / setup.STAGING).exists()


def test_files_already_in_place_and_matching_are_not_fetched_again(folder):
    _run(StandInFetch())
    again = StandInFetch()
    _run(again)
    assert "facebook/sam-3d-body-dinov3" not in [repository for repository, _, _ in again.calls]
    Sam3dBackend("dinov3").check_ready(folder)


def test_the_vith_backbone_is_refused_before_anything_else(folder):
    fetch, ask = StandInFetch(), Answers()
    with pytest.raises(ConfigError) as e:
        setup.run_setup("vith", ask=ask, out=io.StringIO(), fetch=fetch, logged_in=lambda: True)
    assert str(e.value) == VITH_REFUSED and ask.asked == [] and fetch.calls == []
    assert not any("vith" in s.repository or "vith" in s.folder for s in setup.SOURCES.values())


def test_the_vith_backbone_has_no_backend_even_without_the_extra(monkeypatch):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: False)
    with pytest.raises(ConfigError) as e:
        backend.get_backend(backbone="vith")
    assert str(e.value) == VITH_REFUSED


@pytest.mark.parametrize("command", [["track-setup", "--backbone", "vith"],
                                     ["track", "clip.mp4", "--height", "170", "--backbone", "vith", "--out", "t.json"]])
def test_the_command_line_takes_vith_and_refuses_it(monkeypatch, capsys, command):
    monkeypatch.setattr("easybite.video.backend.extra_installed", lambda: False)
    assert main(command) == 2
    assert VITH_REFUSED in capsys.readouterr().err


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
    assert main(["track-setup", "--backbone", "dinov3"]) == 0 and seen == ["dinov3"]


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
    with pytest.raises(ConfigError, match="not supported"):
        setup.layout(Path("/m"), "vith")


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


# --- the checkpoint's weights against the tracker's code -----------------------------------------------------

BODY = {"head_pose.mhr.character_torch.blend_shape.base_shape", "head_pose_hand.mhr.character_torch.skeleton.offsets"}
SET_BY_THE_CODE = {"backbone.encoder.mask_token", "head_pose.hand_pose_comps_ori", "head_pose_hand.hand_pose_comps_ori"}
CHECKPOINT = Path("/m/weights/sam-3d-body-dinov3/model.ckpt")


def test_the_body_model_s_weights_are_those_under_an_mhr_submodule():
    keys = [*BODY, "head_pose.scale_mean", "backbone.encoder.blocks.0.mhr_like.weight", "head_pose.mhr"]
    assert body_model_keys(keys) == BODY


def test_the_body_model_s_weights_and_the_three_set_by_the_code_may_be_missing():
    check_checkpoint_keys(BODY | SET_BY_THE_CODE, [], BODY, CHECKPOINT)
    check_checkpoint_keys(BODY, [], BODY, CHECKPOINT)           # the three may also be in the checkpoint


def test_another_missing_weight_is_refused_and_named():
    with pytest.raises(ConfigError) as e:
        check_checkpoint_keys(BODY | SET_BY_THE_CODE | {"decoder.layers.0.attn.qkv.weight"}, [], BODY, CHECKPOINT)
    assert str(e.value) == (f"The checkpoint {CHECKPOINT} does not fit the tracker's code (decoder.layers.0.attn.qkv."
                            f"weight is missing from it): run 'easybite track-setup' again.")


def test_a_batch_norm_counter_is_not_passed_over():
    with pytest.raises(ConfigError, match="decoder.norm.num_batches_tracked is missing from it"):
        check_checkpoint_keys(BODY | {"decoder.norm.num_batches_tracked"}, [], BODY, CHECKPOINT)


def test_a_body_model_weight_held_by_the_checkpoint_is_refused():
    # The rule is that the missing weights are exactly the body model's: one the checkpoint holds would replace
    # the value from mhr_model.pt, so it is refused.
    held = "head_pose_hand.mhr.character_torch.skeleton.offsets"
    with pytest.raises(ConfigError, match=f"{held} is in it but belongs to the body model"):
        check_checkpoint_keys(BODY - {held}, [], BODY, CHECKPOINT)


def test_an_unexpected_weight_is_refused_and_named():
    with pytest.raises(ConfigError, match="head_extra.weight is in it but not in the tracker"):
        check_checkpoint_keys(BODY, ["head_extra.weight"], BODY, CHECKPOINT)


def test_many_problems_are_counted_after_the_first_three():
    with pytest.raises(ConfigError) as e:
        check_checkpoint_keys(set(), ["a.w", "b.w", "c.w"], BODY, CHECKPOINT)
    assert ", and 2 more): run 'easybite track-setup' again." in str(e.value)


# --- the developer's tool that lays out a models folder from the spike's files (M5) -----------------------------

def _spike_tool():
    path = Path(__file__).resolve().parent.parent / "tools" / "video_models_from_spike.py"
    spec = importlib.util.spec_from_file_location("video_models_from_spike", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def spike(tmp_path, monkeypatch):
    """A stand-in spike folder and DINOv3 folder, and setup.SOURCES pinned to their files: the tool's inputs."""
    root = tmp_path / "spike"
    code = root / "sam-3d-body"
    (code / "sam_3d_body").mkdir(parents=True)
    (code / "LICENSE").write_text("licence")
    (code / "sam_3d_body" / "__init__.py").write_text("x = 1\n")
    checkpoints = code / "checkpoints" / "sam-3d-body-dinov3"
    (checkpoints / "assets").mkdir(parents=True)
    for name in ("model.ckpt", "model_config.yaml", "LICENSE", "assets/mhr_model.pt"):
        (checkpoints / name).write_text(name)
    (root / "GEM-X" / "weights").mkdir(parents=True)
    (root / "GEM-X" / "weights" / "yolox_humanart.onnx").write_text("detector")
    dinov3 = tmp_path / "dinov3"
    dinov3.mkdir()
    (dinov3 / "LICENSE.md").write_text("licence")
    (dinov3 / "hubconf.py").write_text("")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()                          # noqa: E731
    sources = dict(setup.SOURCES)
    tree = tmp_path / "tree"
    shutil.copytree(code, tree, ignore=shutil.ignore_patterns("checkpoints"))
    sources["sam3d_code"] = dataclasses.replace(sources["sam3d_code"], digest=setup.source_digest(tree))
    sources["dinov3_code"] = dataclasses.replace(sources["dinov3_code"], digest=setup.source_digest(dinov3))
    for key in ("weights_dinov3", "body_model_dinov3"):
        pinned = tuple((name, sha(checkpoints / name)) for name, _ in sources[key].sha256)
        sources[key] = dataclasses.replace(sources[key], sha256=pinned)
    sources["yolox"] = dataclasses.replace(sources["yolox"], digest=sha(root / "GEM-X" / "weights" / "yolox_humanart.onnx"))
    monkeypatch.setattr(setup, "SOURCES", sources)
    return root, dinov3, tmp_path / "out"


def _run_tool(monkeypatch, root, dinov3, out):
    monkeypatch.setattr("sys.argv", ["video_models_from_spike.py", str(root), str(out), "--dinov3", str(dinov3)])
    _spike_tool().main()


def test_the_spike_tool_lays_out_a_folder_from_matching_files(spike, monkeypatch):
    root, dinov3, out = spike
    _run_tool(monkeypatch, root, dinov3, out)
    assert setup.missing_files(out, "dinov3") == []


def test_the_spike_tool_removes_a_source_tree_that_does_not_match(spike, monkeypatch):
    root, dinov3, out = spike
    (root / "sam-3d-body" / "sam_3d_body" / "__init__.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="not the pinned source"):
        _run_tool(monkeypatch, root, dinov3, out)
    assert not (out / "code" / "sam-3d-body").exists()


@pytest.mark.parametrize("changed, made", [
    ("sam-3d-body/checkpoints/sam-3d-body-dinov3/model_config.yaml",
     ("weights/sam-3d-body-dinov3/model.ckpt", "weights/sam-3d-body-dinov3/model_config.yaml",
      "weights/sam-3d-body-dinov3/LICENSE")),
    ("GEM-X/weights/yolox_humanart.onnx", ("weights/yolox_humanart.onnx",)),
])
def test_the_spike_tool_leaves_nothing_of_a_file_that_does_not_match(spike, monkeypatch, changed, made):
    root, dinov3, out = spike
    _run_tool(monkeypatch, root, dinov3, out)                    # a first, good folder: its links are there
    (root / changed).write_text("another file")
    with pytest.raises(SystemExit, match="not the pinned file"):
        _run_tool(monkeypatch, root, dinov3, out)
    assert not any((out / name).is_symlink() or (out / name).exists() for name in made)
