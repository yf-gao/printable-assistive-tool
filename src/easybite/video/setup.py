"""``easybite track-setup``: the tracker's files, their licences, where they go, and fetching them once.

Spec 3 and 5.3. The tracker is Meta's SAM 3D Body. None of its files is
part of easybite or of its repository: ``run_setup`` shows each licence,
asks the user to accept it, checks the Hugging Face login (the weights are
gated) and fetches every file at a pinned revision into ``models_dir()``
(``backend.models_dir``: ``models`` in easybite's folder, or
``EASYBITE_MODELS_DIR``). Tracking then reads them from there and never
downloads (``sam3d.py``). ``easybite track`` runs the downloaded tracker
code and loads a checkpoint that can contain code, with your own user's
permissions, so fetch them only if you trust their source.

Only the ``dinov3`` backbone is supported in this version; ``vith`` is
refused before anything else (``backend.check_backbone``). The models
folder, for the backbone ``B``::

    code/sam-3d-body/           LICENSE and the sam_3d_body package, from the GitHub archive of
                                facebookresearch/sam-3d-body at its pinned commit
    code/dinov3/                the whole of facebookresearch/dinov3 at its pinned commit (hubconf.py at
                                the top), loaded through torch.hub from this folder
    weights/sam-3d-body-B/      model.ckpt, model_config.yaml, LICENSE and assets/mhr_model.pt, from
                                the Hugging Face repository facebook/sam-3d-body-B at its pinned revision,
                                laid out as in that repository
    weights/yolox_humanart.onnx the person detector: end2end.onnx of OpenMMLab's YOLOX-X HumanArt archive

``required_files`` lists what ``Sam3dBackend.check_ready`` looks for, and
``layout`` where each part is. Each source tree is checked against a digest
of its pinned commit (``source_digest``), the detector against its SHA-256,
before it takes its place. The files from Hugging Face are fetched into a
staging folder, ``.staging`` in the models folder, and none of them takes
its final name until ``model.ckpt``, ``model_config.yaml`` and
``assets/mhr_model.pt`` have matched their pinned SHA-256
(``Source.sha256``); the weights' ``LICENSE``, a text with no digest, moves
with them. On a mismatch, an error or an interruption the staging folder is
removed, and a staging folder left by a run that was killed is removed at
the start of the next. A source whose final files already match is not
fetched again; one whose final files do not is removed before it is
fetched. A fetch that fails leaves the sources before it in place.

``run_setup`` fetches through ``fetch`` and checks the login through
``logged_in``, two small functions that a test replaces. The real ones,
``fetch_source`` and ``hf_logged_in``, import ``huggingface_hub`` inside
themselves; nothing heavy is imported when this module is.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from easybite.values import ConfigError
from easybite.video.backend import SUPPORTED_BACKBONES, check_backbone, models_dir

SAM3D_COMMIT = "b5c765a0d89d789985e186d396315e7590887b94"
DINOV3_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
# The person detector's archive, as rtmlib and GEM-X document it, and the SHA-256 of the archive and of the file.
YOLOX_URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
             "yolox_x_8xb8-300e_humanart-a39d44ed.zip")
YOLOX_ARCHIVE_SHA256 = "1c6fccc5cd450eb563b1fe4eba13c9bdf9ea8263b6ae1cb3ada765aa4ebea2c7"
YOLOX_SHA256 = "8e9ea96a176bd48501eaaa77216e49ee30794d2f8ba80c7b9862beca4ea972da"
YOLOX_MEMBER = "end2end.onnx"
# What run_setup says before anything else.
TRUST = ("'easybite track' runs the downloaded tracker code and loads a checkpoint that can contain code, with your "
         "own user's permissions, so fetch them only if you trust their source.")

BODY_MODEL_NOTE = ("easybite's design believed the MHR body model to be under Apache-2.0; that is not confirmed, and its "
                   "repository's only licence file is the SAM License.")
DETECTOR_NOTE = "Apache-2.0 as its source states; not yet confirmed by easybite's owner."

_SAM_LICENSE = ("SAM License", f"https://github.com/facebookresearch/sam-3d-body/blob/{SAM3D_COMMIT}/LICENSE")
_DINOV3_LICENSE = ("DINOv3 License", f"https://github.com/facebookresearch/dinov3/blob/{DINOV3_COMMIT}/LICENSE.md")
_APACHE = ("Apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0")


@dataclass(frozen=True)
class Source:
    what: str                      # what it is, for the user
    host: str                      # "github" (a commit's archive), "huggingface" (files of a repository) or "url"
    repository: str                # owner/name, or the URL
    revision: str                  # the pinned commit or revision; for "url", the archive's SHA-256
    licence: str
    licence_url: str
    folder: str                    # where it goes, under the models folder
    files: tuple[str, ...]         # the files it gives, under ``folder``: what check_ready looks for
    members: tuple[str, ...] | None = None   # "github": the top-level entries kept (None: all)
    digest: str = ""               # "github": source_digest of the unpacked files; "url": the file's SHA-256
    sha256: tuple[tuple[str, str], ...] = ()   # (file, SHA-256) that run_setup checks after the fetch
    backbones: tuple[str, ...] = SUPPORTED_BACKBONES   # the backbones it is needed for
    note: str = ""                 # one sentence shown under it when its licence is asked for: what is not confirmed


# The Hugging Face repository of the weights and the body model, its pinned revision, and where it goes.
_WEIGHTS_REPOSITORY = "facebook/sam-3d-body-dinov3"
_WEIGHTS_REVISION = "11aaa346c7204874a1cbafe3d39a979080b2c55a"
_WEIGHTS_FOLDER = "weights/sam-3d-body-dinov3"

# Every download, in the order it is fetched.
SOURCES: dict[str, Source] = {
    "sam3d_code": Source("the sam_3d_body code", "github", "facebookresearch/sam-3d-body", SAM3D_COMMIT,
                         *_SAM_LICENSE, "code/sam-3d-body", ("LICENSE", "sam_3d_body/__init__.py"),
                         members=("LICENSE", "sam_3d_body"),
                         digest="8da8cc5d1adeb5347d7cb6abcc64bc5aeaa048b67dd875f4ac5f7a0f26946c7c"),
    "dinov3_code": Source("the DINOv3 backbone's code", "github", "facebookresearch/dinov3", DINOV3_COMMIT,
                          *_DINOV3_LICENSE, "code/dinov3", ("LICENSE.md", "hubconf.py"),
                          digest="0389aafef4614add2090f2907f210698df48f16d3f2b845b6002c4ebb6aea0f8"),
    # The SHA-256 of each file at the pinned revision, read from the files the owner downloaded at it.
    "weights_dinov3": Source(
        "the SAM 3D Body weights (dinov3)", "huggingface", _WEIGHTS_REPOSITORY, _WEIGHTS_REVISION, *_SAM_LICENSE,
        _WEIGHTS_FOLDER, ("model.ckpt", "model_config.yaml", "LICENSE"),
        sha256=(("model.ckpt", "b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf"),
                ("model_config.yaml", "1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d"))),
    # Its repository's only licence file is the SAM License, so it is asked for under that licence.
    "body_model_dinov3": Source(
        "the MHR body model", "huggingface", _WEIGHTS_REPOSITORY, _WEIGHTS_REVISION, *_SAM_LICENSE, _WEIGHTS_FOLDER,
        ("assets/mhr_model.pt",),
        sha256=(("assets/mhr_model.pt", "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc"),),
        note=BODY_MODEL_NOTE),
    "yolox": Source("the YOLOX-X HumanArt person detector", "url", YOLOX_URL, YOLOX_ARCHIVE_SHA256, *_APACHE,
                    "weights", ("yolox_humanart.onnx",), digest=YOLOX_SHA256, note=DETECTOR_NOTE),
}


def sources(backbone: str) -> list[Source]:
    """The downloads ``backbone`` needs, in order; ``ConfigError`` for a backbone not supported."""
    check_backbone(backbone)
    return [s for s in SOURCES.values() if backbone in s.backbones]


def licences(backbone: str) -> list[tuple[str, str]]:
    """Each licence ``backbone``'s files come under, once: (name, URL), in the order first met."""
    seen: dict[str, str] = {}
    for s in sources(backbone):
        seen.setdefault(s.licence, s.licence_url)
    return list(seen.items())


def required_files(backbone: str) -> list[str]:
    """The files the tracker needs, relative to the models folder, with / between folders."""
    return [f"{s.folder}/{name}" for s in sources(backbone) for name in s.files]


def layout(folder: Path, backbone: str) -> dict[str, Path]:
    """Where each part is in the models folder: code, dinov3, checkpoint, config, mhr, yolox."""
    check_backbone(backbone)
    weights = folder / "weights" / f"sam-3d-body-{backbone}"
    return {"code": folder / "code" / "sam-3d-body", "dinov3": folder / "code" / "dinov3",
            "checkpoint": weights / "model.ckpt", "config": weights / "model_config.yaml",
            "mhr": weights / "assets" / "mhr_model.pt", "yolox": folder / "weights" / "yolox_humanart.onnx"}


def missing_files(folder: Path, backbone: str) -> list[str]:
    """``required_files`` that are not in ``folder``."""
    return [name for name in required_files(backbone) if not (folder / name).is_file()]


def verify_models(folder: Path, backbone: str) -> None:
    """Verify every pinned source tree digest and file SHA-256 in ``folder`` before executing or loading them.

    Raises ``ConfigError`` if any file is missing or its content no longer matches the pinned digest/SHA-256.
    """
    folder = Path(folder)
    if missing := missing_files(folder, backbone):
        raise ConfigError(f"The tracker's files are missing from {folder}: {', '.join(missing)}. "
                          f"Run 'easybite track-setup'.")
    for source in sources(backbone):
        target = folder / source.folder
        if source.host == "github" and source.digest:
            if source_digest(target) != source.digest:
                raise ConfigError(f"The tracker source in {target} does not match its pinned commit: "
                                  f"run 'easybite track-setup' again.")
        elif source.host == "url" and source.digest:
            for name in source.files:
                if _file_sha256(target / name) != source.digest:
                    raise ConfigError(f"The tracker file {source.folder}/{name} does not match its pinned SHA-256: "
                                      f"run 'easybite track-setup' again.")
        for name, expected in source.sha256:
            if _file_sha256(target / name) != expected:
                raise ConfigError(f"The tracker file {source.folder}/{name} does not match its pinned SHA-256: "
                                  f"run 'easybite track-setup' again.")


# --- checking what was downloaded ----------------------------------------------------------------------------

def source_digest(root: Path) -> str:
    """SHA-256 over every file's path relative to ``root`` and its content, in path order, without ``__pycache__``."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


STAGING = ".staging"


def _verified(source: Source, folder: Path) -> bool:
    """Whether every file of ``source`` is in ``folder`` and each pinned one matches its SHA-256."""
    pinned = dict(source.sha256)
    return all((folder / name).is_file() and (name not in pinned or _file_sha256(folder / name) == pinned[name])
               for name in source.files)


def _fetch_verified(source: Source, final: Path, staging: Path, fetch: Callable[[Source, Path], None]) -> None:
    """Fetch ``source`` into a folder under ``staging``, check it, and only then move its files into ``final``.

    Whatever happens, ``staging`` is removed afterwards; on a refusal or a
    failure none of the source's files is left under its final name.
    """
    if _verified(source, final):
        return
    for name in source.files:                       # an earlier, unchecked copy is not kept
        (final / name).unlink(missing_ok=True)
    shutil.rmtree(staging, ignore_errors=True)
    work = staging / source.folder
    work.mkdir(parents=True)
    try:
        fetch(source, work)
        if absent := [name for name in source.files if not (work / name).is_file()]:
            raise ConfigError(f"Downloading {source.what} from {source.repository} gave no {', '.join(absent)}.")
        if wrong := [name for name, sha256 in source.sha256 if _file_sha256(work / name) != sha256]:
            raise ConfigError(f"The downloaded {'files' if len(wrong) > 1 else 'file'} {', '.join(wrong)} from "
                              f"{source.repository} {'do' if len(wrong) > 1 else 'does'} not match the pinned "
                              f"SHA-256, so nothing of {source.what} was kept.")
        for name in source.files:
            (final / name).parent.mkdir(parents=True, exist_ok=True)
            os.replace(work / name, final / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def unpack_source(archive: Path, dest: Path, members: tuple[str, ...] | None, digest: str) -> None:
    """Put the source tree of ``archive`` (a GitHub tar.gz: one top folder) at ``dest``, if its digest is ``digest``.

    Only the top-level entries ``members`` are kept (all when None). It is
    unpacked beside ``dest`` first, and replaces ``dest`` only once checked.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as work:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(work, filter="data")
        tops = [p for p in Path(work).iterdir()]
        if len(tops) != 1 or not tops[0].is_dir():
            raise ConfigError(f"The archive for {dest.name} does not hold one folder, so it was not used.")
        tree = Path(work) / "tree"
        tree.mkdir()
        for entry in sorted(tops[0].iterdir()):
            if members is None or entry.name in members:
                entry.rename(tree / entry.name)
        if source_digest(tree) != digest:
            raise ConfigError(f"The downloaded source for {dest.name} does not match its pinned commit, "
                              f"so it was not used.")
        if dest.exists():
            shutil.rmtree(dest)
        tree.rename(dest)


def unpack_detector(archive: Path, target: Path, member: str, sha256: str) -> None:
    """Put ``member`` (in any folder) of the zip ``archive`` at ``target``, if its SHA-256 is ``sha256``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n == member or n.endswith("/" + member)]
        if len(names) != 1:
            raise ConfigError(f"The detector's archive holds no single {member}, so it was not used.")
        with z.open(names[0]) as source, partial.open("wb") as out:
            shutil.copyfileobj(source, out)
    if _file_sha256(partial) != sha256:
        partial.unlink()
        raise ConfigError(f"The detector {target.name} does not match its pinned file, so it was not used.")
    partial.replace(target)


# --- fetching ------------------------------------------------------------------------------------------------

def _download(url: str, path: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as out:   # noqa: S310 (https only)
        shutil.copyfileobj(response, out, 1 << 20)


def _fetch_github(source: Source, folder: Path) -> None:
    if folder.is_dir() and source_digest(folder) == source.digest:
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".download-") as work:
        archive = Path(work) / "source.tar.gz"
        _download(f"https://codeload.github.com/{source.repository}/tar.gz/{source.revision}", archive)
        unpack_source(archive, folder, source.members, source.digest)


def _fetch_huggingface(source: Source, folder: Path) -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    page = f"https://huggingface.co/{source.repository}"
    for name in source.files:
        try:
            hf_hub_download(source.repository, name, revision=source.revision, local_dir=folder)
        except GatedRepoError:
            raise ConfigError(f"Your Hugging Face account has no access to {source.repository} yet: ask for it on "
                              f"{page}, then run 'easybite track-setup' again.") from None
        except RepositoryNotFoundError:
            raise ConfigError(f"Hugging Face did not let your login see {source.repository}: check the login with "
                              f"'hf auth whoami' and your access on {page}.") from None
        except HfHubHTTPError as e:
            raise ConfigError(f"Downloading {name} from {source.repository} failed: {e}") from None


def _fetch_url(source: Source, folder: Path) -> None:
    target = folder / source.files[0]
    if target.is_file() and _file_sha256(target) == source.digest:
        return
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".download-") as work:
        archive = Path(work) / "archive.zip"
        _download(source.repository, archive)
        if _file_sha256(archive) != source.revision:
            raise ConfigError(f"The archive downloaded from {source.repository} is not the pinned one, "
                              f"so it was not used.")
        unpack_detector(archive, target, YOLOX_MEMBER, source.digest)


def fetch_source(source: Source, folder: Path) -> None:
    """Download ``source`` into ``folder`` at its pinned revision; nothing when what is there already matches."""
    try:
        {"github": _fetch_github, "huggingface": _fetch_huggingface, "url": _fetch_url}[source.host](source, folder)
    except OSError as e:          # the network or the disk
        raise ConfigError(f"Downloading {source.what} from {source.repository} failed: {e}") from None


def hf_logged_in() -> bool:
    """Whether a Hugging Face token is saved on this computer (``hf auth login``); nothing is sent."""
    from huggingface_hub import get_token

    return get_token() is not None


def _ask(question: str) -> bool:
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def run_setup(backbone: str, *, ask: Callable[[str], bool] = _ask, out: TextIO = sys.stdout,
              fetch: Callable[[Source, Path], None] = fetch_source,
              logged_in: Callable[[], bool] = hf_logged_in) -> None:
    """Show and ask for each licence, check the login, and fetch ``backbone``'s files into ``models_dir()``.

    Under each licence it names what the licence covers and, where easybite
    has not confirmed a licence, says so (``Source.note``): the body model is
    asked for under the SAM License, which its repository holds, not the
    Apache-2.0 the design believed; the detector under Apache-2.0, as its
    source states, not yet confirmed.

    A backbone not supported, a licence refused or the login missing is a
    ``ConfigError`` saying which, before anything is fetched; so is a fetched
    file whose SHA-256 is not the pinned one. ``fetch(source, folder)`` puts
    the source's files in ``folder``: for a source with pinned files that is a
    staging folder (``_fetch_verified``), otherwise its final folder.
    """
    wanted = sources(backbone)
    folder = models_dir()
    shutil.rmtree(folder / STAGING, ignore_errors=True)       # left by a run that was killed
    print(TRUST, file=out)
    print("The tracker's files are not part of easybite. They come from Meta and OpenMMLab under these licences; "
          "read each one before you accept it.", file=out)
    for name, url in licences(backbone):
        print(f"\n{name}: {url}", file=out)
        for s in wanted:
            if s.licence == name:
                print(f"  covers {s.what} ({s.repository})", file=out)
                if s.note:
                    print(f"    {s.note}", file=out)
        if not ask(f"Do you accept the {name}? [y/N] "):
            raise ConfigError(f"The {name} was not accepted, so nothing was downloaded.")
    if not logged_in():
        weights = next(s.repository for s in wanted if s.host == "huggingface")
        raise ConfigError(f"You are not logged in to Hugging Face: ask for access on "
                          f"https://huggingface.co/{weights}, run 'hf auth login', then 'easybite track-setup' again.")
    for s in wanted:
        print(f"\nFetching {s.what} from {s.repository} at {s.revision}.", file=out, flush=True)
        if s.sha256:
            _fetch_verified(s, folder / s.folder, folder / STAGING, fetch)
        else:
            fetch(s, folder / s.folder)
    if missing := missing_files(folder, backbone):
        raise ConfigError(f"After the download these files are still missing from {folder}: {', '.join(missing)}.")
    print(f"\nThe tracker's files are in {folder}.", file=out)
