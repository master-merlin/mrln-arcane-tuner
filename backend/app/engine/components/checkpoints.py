"""
Checkpoint Manager — saves and loads full training state for resume.

Handles:
- Model weights via ModelSaver interface (distribution LoRA for inference)
- PEFT adapter saving/loading (save_pretrained / load_adapter)
- Optimizer, scheduler, scaler, EMA state dicts
- Training metadata (step, config, timestamp)
- Checkpoint manifest (component inventory + file sizes)
- Config override validation on resume
"""

import gc
import json
import os
import random
import re
import shutil
import stat
import time
import uuid
import zipfile

import numpy as np
import structlog
import torch
from pathlib import Path
from pydantic import BaseModel, Field
from safetensors.torch import load_file as st_load
from typing import Any

from app.engine.components.run_history import is_step
from app.engine.core import training_adapter
from app.engine.strategies.timestep_keys import noise_sampler_labels, without_off_noise_sampler
from app.engine.utils.safe_save import is_file_lock_error, retry_file_lock, safe_save_file

logger = structlog.get_logger(__name__)


# ── Pydantic Models ──────────────────────────────────────────────────────


class CheckpointState(BaseModel):
    """Result of loading a checkpoint — everything the trainer needs to resume."""

    model_config = {"arbitrary_types_allowed": True}

    global_step: int = 0
    # The loop index a resume from this checkpoint trains first (``next_step_of``).
    next_step: int = 0
    elapsed_time: float = 0.0
    config: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = 0.0
    components_loaded: list[str] = Field(default_factory=list)
    adapters_loaded: list[str] = Field(default_factory=list)
    te_cache: dict[str, dict[str, torch.Tensor]] | None = None
    cache_manifest: dict[str, list[str]] | None = None


def next_step_of(meta: dict[str, Any], folder_name: str, last_good: str | None = None) -> int:
    """The loop index a resume from this ``training_state.json`` trains first.

    A stored ``next_step`` wins. A checkpoint saved without one gets the step a resume
    from it has always started at: the one after its ``global_step``, which a periodic
    save writes after that index trained. Two cases name no trained index: a saved 0
    (a soft stop with only step 0 done, which repeats it), and a final save, whose
    ``global_step`` is the run's step count, the index after the last one trained.

    Raises ``CheckpointUnreadable`` when ``global_step`` is no step number.
    """
    step = meta.get("global_step", 0)
    if not is_step(step):
        raise CheckpointUnreadable(
            f"{folder_name}/training_state.json has global_step {step!r}, not a step number; "
            f"not resumable; last good: {last_good or 'none'}"
        )
    config = meta.get("config")
    max_steps = config.get("max_train_steps") if isinstance(config, dict) else None
    finished = folder_name == "final" or (is_step(max_steps) and step >= max_steps)
    derived = step if step == 0 or finished else step + 1
    if "next_step" not in meta:
        return derived
    stored = meta["next_step"]
    if is_step(stored) and stored >= 0:
        return stored
    logger.warning(
        "checkpoint_next_step_unreadable",
        folder=folder_name,
        stored=repr(stored),
        next_step=derived,
    )
    return derived


# ── Config Override Categories ───────────────────────────────────────────

# Safe: always allowed, no side-effects on compatibility
SAFE_OVERRIDES = {
    "learning_rate", "lr_scheduler", "lr_warmup_steps",
    "max_train_steps", "save_every_n_steps", "keep_last_checkpoints",
    "train_batch_size", "output_dir", "lora_name",
}

# Warning: allowed but the user should know
WARNING_OVERRIDES = {
    "gradient_accumulation_steps", "noise_offset", "min_snr_gamma",
    "ema", "ema_decay", "gradient_checkpointing", "offload_to_cpu",
    "mixed_precision", "save_precision",
}

# Blocked: would break checkpoint compatibility
BLOCKED_OVERRIDES = {
    "network_rank", "network_alpha",
}


# ── Config Override Logic ────────────────────────────────────────────────


def apply_overrides(
    checkpoint_config: dict[str, Any],
    current_config: dict[str, Any],
) -> dict[str, Any]:
    """
    Merge current config overrides into checkpoint config for resume.

    Safe overrides are applied silently. Warning overrides log a warning.
    Blocked overrides raise ``ValueError``.

    Args:
        checkpoint_config: The config saved in the checkpoint.
        current_config: The config the user is resuming with.

    Returns:
        Merged config (checkpoint base + allowed overrides).

    Raises:
        ValueError: If a blocked override is attempted.
    """
    merged = dict(checkpoint_config)

    for key, new_val in current_config.items():
        old_val = checkpoint_config.get(key)
        if old_val == new_val:
            continue  # no change

        if key in BLOCKED_OVERRIDES:
            raise ValueError(
                f"Cannot override '{key}' on resume: "
                f"checkpoint={old_val}, requested={new_val}. "
                f"This would break checkpoint compatibility."
            )

        if key in WARNING_OVERRIDES:
            logger.warning(
                "config_override_warning",
                key=key,
                old_value=old_val,
                new_value=new_val,
            )
            merged[key] = new_val

        elif key in SAFE_OVERRIDES:
            logger.info(
                "config_override_applied",
                key=key,
                old_value=old_val,
                new_value=new_val,
            )
            merged[key] = new_val

        else:
            # Unknown keys — apply silently (custom family-specific keys)
            merged[key] = new_val

    return merged


# ── Compatibility Validation ─────────────────────────────────────────────


def validate_compatibility(
    checkpoint_config: dict[str, Any],
    current_config: dict[str, Any],
) -> list[str]:
    """
    Check that a checkpoint is compatible with the current training config.

    Returns a list of warning messages. Raises ``ValueError`` on fatal
    incompatibility.

    Args:
        checkpoint_config: Config from the saved checkpoint.
        current_config: Config for the new run.

    Returns:
        List of warning strings (empty if fully compatible).

    Raises:
        ValueError: If rank or alpha mismatch detected.
    """
    warnings: list[str] = []

    # Fatal: rank/alpha mismatch would corrupt weight loading
    for key in ("network_rank", "network_alpha"):
        ckpt_val = checkpoint_config.get(key)
        curr_val = current_config.get(key)
        if ckpt_val is not None and curr_val is not None and ckpt_val != curr_val:
            raise ValueError(
                f"Checkpoint incompatible: {key} was {ckpt_val}, "
                f"current config has {curr_val}. Cannot resume."
            )

    # Warning: model definition changed
    ckpt_def = checkpoint_config.get("model_definition")
    curr_def = current_config.get("model_definition")
    if ckpt_def and curr_def and ckpt_def != curr_def:
        warnings.append(
            f"Model definition changed: checkpoint={ckpt_def}, current={curr_def}"
        )

    # Warning: TE training flag changed
    ckpt_te = checkpoint_config.get("train_text_encoder")
    curr_te = current_config.get("train_text_encoder")
    if ckpt_te is not None and curr_te is not None and ckpt_te != curr_te:
        warnings.append(
            f"train_text_encoder changed: checkpoint={ckpt_te}, current={curr_te}"
        )

    for w in warnings:
        logger.warning("checkpoint_compatibility_warning", message=w)

    return warnings


# ── LoRA Name Resolution ─────────────────────────────────────────────────


def resolve_lora_name(config: dict[str, Any]) -> str:
    """Resolve ``{placeholder}`` tokens in ``lora_name`` using config values.

    This is a backend safety-net: the frontend normally resolves
    placeholders before submission, but API consumers that bypass
    the UI may send raw template strings.

    Args:
        config: Full training config dict.

    Returns:
        Resolved LoRA name with all ``{key}`` tokens replaced.
    """
    import re

    raw = config.get("lora_name")
    raw = "lora" if raw is None else str(raw)  # a stored null reads as left out

    def _replacer(match: re.Match) -> str:  # type: ignore[type-arg]
        key = match.group(1)
        val = config.get(key, "")
        return str(val) if val else ""

    return re.sub(r"\{(\w+)\}", _replacer, raw)


# ── Crash-safe folders: validation + selection (LANE-133) ────────────────
#
# A checkpoint is written into ``<name>.staging-<uuid>``, completed with a
# format-2 manifest, then moved to its final name.  A final-named folder is
# therefore complete-new (format-2 manifest) or legacy (no/unversioned
# manifest); an interrupted save only ever leaves ``.staging-*`` /
# ``.replaced-*`` folders, which are never resumable.

MANIFEST_NAME = "checkpoint_manifest.json"
MANIFEST_FORMAT = 2
RNG_STATE_NAME = "rng_state.pt"
VALIDATION_SPLIT_NAME = "validation_split.json"
STAGING_MARK = ".staging-"
REPLACED_MARK = ".replaced-"
_RESUMABLE_NAME_RE = re.compile(r"^(final|checkpoint-\d{3,})$")
# Only this run's own unfinished saves are ever deleted: anchored full-name
# match, so e.g. ``notes.staging-personal`` is never touched.
_OWN_UNFINISHED_RE = re.compile(
    r"^(?:final|checkpoint-\d{3,})\.(?:staging|replaced)-[0-9a-f]{12}$"
)
_FINAL_RANK = 10**9  # a final checkpoint outranks any numbered step


class CheckpointFolderLocked(PermissionError):
    """A checkpoint folder stayed locked by another process past the retry bound."""


class CheckpointUnreadable(ValueError):
    """A checkpoint folder cannot be resumed (truncated/unreadable/absent).

    A ``ValueError`` so the HTTP layer maps it to a 400 with the message.
    """


def legacy_adapter_layout_problem(adapter_dir: str) -> str | None:
    """First adapter key on the retired fused ideogram4 layout, else None.

    Before LANE-150 the ideogram4 transformer used ``attention.qkv`` / ``attention.o``;
    the release layout is ``to_q/to_k/to_v/to_out.0``. Only the key names are read.
    """
    f = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.isfile(f):
        return None
    from safetensors import safe_open

    try:
        with safe_open(f, framework="pt") as sf:
            keys = list(sf.keys())
    except Exception:  # noqa: BLE001 - a corrupt file is load_adapter's named error, not ours
        return None
    for key in keys:
        if ".attention.qkv." in key or ".attention.o." in key:
            return key
    return None


def _pt_problem(path: str) -> str | None:
    """None when ``path`` has a readable zip central directory, else why not.

    torch checkpoints are zip archives whose central directory sits at the
    END of the file, so a cached-but-never-flushed tail (zeros) is caught by
    opening the archive without reading any tensor.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            zf.namelist()
    except PermissionError:
        raise  # a lock says nothing about the file: see _checkpoint_content_intact
    except (zipfile.BadZipFile, OSError, EOFError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
    return None


def checkpoint_resumable(folder: str | os.PathLike[str]) -> tuple[bool, str]:
    """Whether ``folder`` is a complete, intact training-state checkpoint.

    Returns ``(True, "")`` or ``(False, reason)``; the reason names the file.
    """
    folder = os.fspath(folder)
    name = os.path.basename(os.path.normpath(folder))
    if STAGING_MARK in name or REPLACED_MARK in name:
        return False, f"{name} is an unfinished save (staging/replaced folder)"
    try:
        return _checkpoint_content_intact(folder)
    except PermissionError as e:
        return False, f"{name} is unreadable, a file in it is locked ({e})"


def _stat_mode(path: str) -> int:
    """``st_mode`` of ``path``, 0 if it's absent. ``os.path.isfile`` and ``isdir``
    report a locked path as absent; this raises its ``PermissionError``."""
    try:
        return os.stat(path).st_mode
    except PermissionError:
        raise
    except OSError:
        return 0


def _state_problem(path: str) -> str | None:
    """Why ``load_checkpoint`` would refuse this ``training_state.json``, or None.

    A lock proves nothing: its ``PermissionError`` is raised to the caller.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except PermissionError:
        raise
    except (OSError, ValueError) as e:
        return f"is truncated or unreadable ({type(e).__name__})"
    if not isinstance(meta, dict):
        return "is not a JSON object"
    if not is_step(meta.get("global_step", 0)):
        return f"has global_step {meta.get('global_step')!r}, not a step number"
    return None


def _checkpoint_content_intact(folder: str) -> tuple[bool, str]:
    """``checkpoint_resumable`` without its check of the folder's name.

    ``(False, reason)`` is proof of damage. A read that hits a lock proves
    nothing, so its ``PermissionError`` is raised to the caller.
    """
    name = os.path.basename(os.path.normpath(folder))
    if not stat.S_ISDIR(_stat_mode(folder)):
        return False, f"{name} does not exist"

    manifest_path = os.path.join(folder, MANIFEST_NAME)
    pt_files: set[str] = set()
    if stat.S_ISREG(_stat_mode(manifest_path)):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except PermissionError:
            raise
        except (OSError, ValueError) as e:
            return False, f"{MANIFEST_NAME} is unreadable ({e})"
        if not isinstance(manifest, dict):
            return False, f"{MANIFEST_NAME} is malformed"
        if "format" in manifest:
            if manifest["format"] != MANIFEST_FORMAT:
                return False, f"{MANIFEST_NAME} has unknown format {manifest['format']!r}"
            files = manifest.get("files")
            if not isinstance(files, dict) or not files:
                return False, f"{MANIFEST_NAME} lists no files"
            if "training_state.json" not in files:
                return False, f"{MANIFEST_NAME} omits training_state.json"
            for rel, size in files.items():
                fpath = os.path.join(folder, *str(rel).split("/"))
                try:
                    actual = os.path.getsize(fpath)
                except PermissionError:
                    raise
                except OSError:
                    return False, f"{rel} is missing"
                if actual != size:
                    return False, f"{rel} has size {actual}, manifest says {size}"
                if str(rel).endswith(".pt"):
                    pt_files.add(str(rel))
        # else: legacy (unversioned size map) — validated like no manifest.

    state_path = os.path.join(folder, "training_state.json")
    if not stat.S_ISREG(_stat_mode(state_path)):
        return False, "training_state.json is missing"
    problem = _state_problem(state_path)
    if problem:
        return False, f"training_state.json {problem}"
    try:
        for entry in os.listdir(folder):
            if entry.endswith(".pt") and stat.S_ISREG(_stat_mode(os.path.join(folder, entry))):
                pt_files.add(entry)
    except PermissionError:
        raise
    except OSError as e:
        return False, f"folder is unreadable ({e})"
    for rel in sorted(pt_files):
        problem = _pt_problem(os.path.join(folder, *rel.split("/")))
        if problem:
            return False, f"{rel} is truncated or unreadable ({problem})"
    return True, ""


def _checkpoint_rank(name: str) -> int:
    if name == "final":
        return _FINAL_RANK
    m = re.match(r"checkpoint-(\d+)$", name)
    return int(m.group(1)) if m else 0


def select_resumable_checkpoint(
    run_dir: str | os.PathLike[str],
) -> tuple[tuple[str, int] | None, list[tuple[str, str]]]:
    """Newest resumable folder of a run: ``((name, rank) | None, skipped)``.

    ``skipped`` lists ``(folder, reason)`` for each NEWER folder that was
    passed over; the CALLER logs each (failure never silent).

    A backup left by an interrupted save is restored first, so call this only
    for a run that is not training.
    """
    run_dir = os.fspath(run_dir)
    restore_replaced_saves(run_dir)
    candidates: list[tuple[int, str]] = []
    try:
        for entry in os.scandir(run_dir):
            if entry.is_dir() and _RESUMABLE_NAME_RE.match(entry.name):
                candidates.append((_checkpoint_rank(entry.name), entry.name))
    except OSError:
        return None, []
    candidates.sort(reverse=True)
    skipped: list[tuple[str, str]] = []
    for rank, name in candidates:
        ok, reason = checkpoint_resumable(os.path.join(run_dir, name))
        if ok:
            return (name, rank), skipped
        skipped.append((name, reason))
    return None, skipped


def _fsync_path(path: str) -> None:
    # r+b: Windows refuses to fsync a read-only descriptor (EBADF).
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def _atomic_write_bytes_file(path: str, write: Any) -> None:
    """``write(tmp_path)`` then flush to disk and ``os.replace`` onto ``path``."""
    tmp = f"{path}.tmp"
    try:
        write(tmp)
        _fsync_path(tmp)
        retry_file_lock(os.replace, tmp, path)
    except BaseException:
        # A failed/killed write must not leave a half file under the final
        # name; the tmp is this run's own and is removed best-effort.
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _atomic_torch_save(obj: Any, path: str) -> None:
    _atomic_write_bytes_file(path, lambda tmp: torch.save(obj, tmp))


def _atomic_write_json(path: str, data: Any, **dump_kwargs: Any) -> None:
    def _w(tmp: str) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, **dump_kwargs)
            f.flush()

    _atomic_write_bytes_file(path, _w)


def _atomic_write_text(path: str, text: str) -> None:
    def _w(tmp: str) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)

    _atomic_write_bytes_file(path, _w)


def _fsync_tree(root: str) -> None:
    """Flush every file under ``root`` to disk (adapters, safetensors, ...)."""
    for dirpath, _dirs, files in os.walk(root):
        for fname in files:
            _fsync_path(os.path.join(dirpath, fname))


def _load_pt(path: str, last_good: str | None) -> Any:
    """``torch.load`` a checkpoint file; any read failure is a named error."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001 - re-raised as the named error below
        folder = os.path.basename(os.path.dirname(path))
        raise CheckpointUnreadable(
            f"{folder}/{os.path.basename(path)} is truncated or unreadable; "
            f"last good: {last_good or 'none'} ({type(e).__name__})"
        ) from e


# ── The random streams ───────────────────────────────────────────────────


def _run_seed(config: dict[str, Any]) -> int | None:
    """``config["seed"]`` as ``_apply_run_seed`` reads it: None when unseeded."""
    seed = config.get("seed")
    if seed in (None, ""):
        return None
    try:
        return int(seed)
    except (TypeError, ValueError):
        return None


def _capture_rng_state(config: dict[str, Any]) -> dict[str, Any]:
    """The process's streams as plain types and tensors, for ``weights_only``.

    Reading a state moves no stream. A process that never started CUDA has no
    CUDA draws to continue, and asking for them would start it.
    """
    numpy_state = np.random.get_state()
    python_version, python_internal, python_gauss = random.getstate()
    cuda_in_use = torch.cuda.is_available() and torch.cuda.is_initialized()
    return {
        "seed": _run_seed(config),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if cuda_in_use else [],
        "python": {
            "version": python_version,
            "internal": list(python_internal),
            "gauss_next": python_gauss,
        },
        "numpy": {
            "algorithm": str(numpy_state[0]),
            "keys": torch.from_numpy(numpy_state[1].astype(np.int64)),
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
    }


def _validated_rng_state(saved: Any) -> dict[str, Any]:
    """``saved`` as the arguments of each stream's restore; raises if malformed.

    Each state is tried on a throwaway generator, so a bad file moves nothing.
    """
    numpy_saved = saved["numpy"]
    python_saved = saved["python"]
    states = {
        "torch": saved["torch"],
        "cuda": list(saved["cuda"]),
        "python": (python_saved["version"], tuple(python_saved["internal"]), python_saved["gauss_next"]),
        "numpy": (
            numpy_saved["algorithm"],
            numpy_saved["keys"].numpy().astype(np.uint32),
            numpy_saved["pos"],
            numpy_saved["has_gauss"],
            numpy_saved["cached_gaussian"],
        ),
    }
    torch.Generator().set_state(states["torch"])
    random.Random().setstate(states["python"])
    np.random.RandomState().set_state(states["numpy"])
    for state in states["cuda"]:
        if state.dtype != torch.uint8:
            raise TypeError(f"a CUDA stream has dtype {state.dtype}")
    return states


def _own_unfinished_folders(output_dir: str) -> list[os.DirEntry]:
    try:
        return [e for e in os.scandir(output_dir) if e.is_dir() and _OWN_UNFINISHED_RE.match(e.name)]
    except OSError:
        return []


def restore_replaced_saves(output_dir: str | os.PathLike[str]) -> set[str]:
    """Move a ``.replaced-*`` folder back when it is the last complete save.

    If a swap died between renaming the old folder away and moving the new one
    in, the final name is missing and the ``.replaced-*`` folder IS that save.
    It is moved back when it validates. One that can't be read or moved is kept
    where it is, and its name returned. Nothing is deleted here.
    """
    output_dir = os.fspath(output_dir)
    kept: set[str] = set()
    for entry in _own_unfinished_folders(output_dir):
        if REPLACED_MARK not in entry.name:
            continue
        final_name = entry.name.split(REPLACED_MARK)[0]
        final_path = os.path.join(output_dir, final_name)
        if os.path.exists(final_path):
            continue
        try:
            if _checkpoint_content_intact(entry.path)[0]:
                retry_file_lock(os.rename, entry.path, final_path)
                logger.warning("restored_replaced_checkpoint", folder=final_name)
        except OSError as e:
            logger.error("restore_replaced_checkpoint_failed", folder=entry.name, error=str(e))
            kept.add(entry.name)
    return kept


def remove_unfinished_saves(output_dir: str | os.PathLike[str]) -> None:
    """Remove this run's own ``.staging-*`` / ``.replaced-*`` folders.

    ``restore_replaced_saves`` runs first, and what it kept is not removed.
    """
    output_dir = os.fspath(output_dir)
    kept = restore_replaced_saves(output_dir)
    for entry in _own_unfinished_folders(output_dir):
        if entry.name not in kept:
            shutil.rmtree(entry.path, ignore_errors=True)


def _publish_folder(staging: str, final: str) -> None:
    """Move a completed staging folder to ``final``, replacing it whole.

    An existing ``final`` is renamed aside first and removed only after the
    new one is in place, so the earlier complete folder survives a failure.
    Each rename retries a transient file lock on its own; a lock past that bound
    is a ``CheckpointFolderLocked`` naming the folder.
    """
    name = os.path.basename(final)
    replaced: str | None = None
    if os.path.exists(final):
        replaced = f"{final}{REPLACED_MARK}{uuid.uuid4().hex[:12]}"
        try:
            retry_file_lock(os.rename, final, replaced)
        except PermissionError as e:
            if is_file_lock_error(e):
                raise CheckpointFolderLocked(f"{name} is locked by another process; it was not replaced") from e
            raise
    try:
        retry_file_lock(os.replace, staging, final)
    except BaseException as e:
        rolled_back = replaced is None or os.path.exists(final)
        if not rolled_back:
            try:
                retry_file_lock(os.rename, replaced, final)
                rolled_back = True
            except OSError:
                pass
        if is_file_lock_error(e):
            kept = f"the earlier save is under {final if rolled_back else replaced}" if replaced else "no earlier save"
            raise CheckpointFolderLocked(f"{name} could not be published, a folder is locked; {kept}") from e
        raise
    if replaced is not None:
        shutil.rmtree(replaced, ignore_errors=True)


# ── CheckpointManager ────────────────────────────────────────────────────


class CheckpointManager:
    """
    Manages saving and loading of training state for resume.

    Handles model weights (via saver), PEFT adapters, optimizer,
    scheduler, scaler, EMA, and training metadata.
    """

    def __init__(self, output_dir: str, saver_impl: Any = None):
        """
        Args:
            output_dir: Root directory for checkpoint output.
            saver_impl: Object with ``save(components, path, metadata)`` method
                        for producing distribution-format LoRA files.
        """
        self.output_dir = output_dir
        self.saver = saver_impl
        self.last_save_time = 0.0
        # Absolute path of the most recently saved distribution LoRA (None
        # until the first successful save, or when a save produced no LoRA).
        self.last_lora_path: str | None = None
        # weight_shapes is a static per-tensor snapshot — PEFT adapter
        # shapes never change mid-run, so recomputing + re-serializing it
        # into training_log.json on EVERY periodic save was thousands of
        # identical JSON entries for a high-rank 14B LoRA. Only the first
        # save (recorded at least once) and the final save need it.
        self._weight_shapes_written = False
        # The text of the run's held-out split, None with validation off. On the
        # manager, so no save path can publish a folder without it: a checkpoint
        # moves without its run folder, and the split must move with the weights.
        self.validation_split_content: str | None = None
        # The ordered (segment, first step) pairs of the starts that led to the
        # weights now training, set by the trainer; None writes no key.
        self.lineage: list[tuple[str, int]] | None = None

    # ── Save ─────────────────────────────────────────────────────────

    def save_checkpoint(
        self,
        step: int,
        components: dict[str, Any],
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        config: dict[str, Any] | None = None,
        ema_handler: Any | None = None,
        is_final: bool = False,
        elapsed_time: float = 0.0,
        te_cache: dict[str, dict[str, torch.Tensor]] | None = None,
        cache_manifest: dict[str, list[str]] | None = None,
        adaptive_state: dict[str, Any] | None = None,
        optimizer_param_names: list[str] | None = None,
        radc_controller_state: dict[str, Any] | None = None,
        next_step: int | None = None,
    ) -> str:
        """
        Save a full checkpoint (distribution LoRA + resume state).

        Args:
            step: Current global training step.
            components: Dict of model components (UNet, TEs, etc.).
            optimizer: Optimizer to save state_dict from.
            scheduler: LR scheduler to save state_dict from.
            scaler: GradScaler to save state_dict from.
            config: Training configuration dict.
            ema_handler: EMA handler to save shadow weights from.
            is_final: True for the final save at training end.
            adaptive_state: Adaptive-layer-targeting controller state, so a
                resume re-adopts the narrowed active set instead of silently
                training every module again.
            optimizer_param_names: Ordered names of the params handed to the
                optimizer. Only these make ``optimizer.pt`` remappable onto a
                narrowed param set after a rebuild restart (spec §5).
            radc_controller_state: The opt-in RADC controller and its observer's open sums,
                written under ``training_state.json["radc_controller"]`` only when given.
            next_step: The loop index a resume from this checkpoint trains first,
                written as ``training_state.json["next_step"]`` only when given.

        Returns:
            Path to the checkpoint directory.
        """
        config = config or {}
        self.last_lora_path = None

        # Determine paths
        resolved_name = resolve_lora_name(config)
        if is_final:
            folder_name = "final"
            lora_filename = f"{resolved_name}_final.safetensors"
        else:
            folder_name = f"checkpoint-{step:06d}"
            lora_filename = f"{resolved_name}_{step:06d}.safetensors"

        save_path = os.path.join(self.output_dir, folder_name)
        os.makedirs(self.output_dir, exist_ok=True)
        # Leftovers of an earlier interrupted save of this run (never resumable).
        remove_unfinished_saves(self.output_dir)
        # Everything is written into a staging folder and published whole, so a
        # crash never leaves a half-written folder under a final name.
        staging_path = f"{save_path}{STAGING_MARK}{uuid.uuid4().hex[:12]}"
        os.makedirs(staging_path)
        staged: list[tuple[str, str]] = [(staging_path, save_path)]

        logger.info("saving_checkpoint", step=step, path=save_path, is_final=is_final)

        # 1. Save distribution LoRA (for inference)
        if self.saver:
            if ema_handler:
                logger.debug("swapping_ema_weights_for_save")
                ema_handler.store_and_swap()

            metadata = {
                "ss_session_id": config.get("job_id", "unknown"),
                "step": step,
                # The opt-in noise sampler and its objective; nothing when it is off.
                **noise_sampler_labels(config),
            }

            # Inject config into components so savers can access training params
            save_components = dict(components)
            save_components["config"] = config

            # To root output dir (filenames are step-unique, e.g. lora_001050.safetensors)
            dist_path = Path(self.output_dir) / lora_filename
            try:
                self.saver.save(save_components, dist_path, metadata=metadata)
                self.last_lora_path = str(dist_path)
                logger.info("saved_distribution_lora", path=str(dist_path))
            except Exception as e:
                # A LoRA save failure must never be a silent no-file
                # "success". Always log loudly here. Whether it is FATAL
                # depends on which checkpoint this is:
                #   - periodic (is_final=False): the training loop should
                #     survive a bad mid-run save and keep training — log
                #     and continue, resume state below still gets written.
                #   - final (is_final=True): this IS the deliverable. No
                #     silent success — re-raise so the job fails loudly.
                logger.error(
                    "failed_to_save_distribution_lora",
                    error=str(e), path=str(dist_path), is_final=is_final,
                )
                if is_final:
                    raise
            finally:
                if ema_handler:
                    ema_handler.restore()

        # 2. Save resume state
        try:
            self._save_train_state(staging_path, components, optimizer, scheduler, scaler, config, step, ema_handler, elapsed_time, te_cache=te_cache, cache_manifest=cache_manifest, adaptive_state=adaptive_state, optimizer_param_names=optimizer_param_names, radc_controller_state=radc_controller_state, next_step=next_step)

            # 2b. Also save step-numbered checkpoint when final (rollback safety)
            if is_final:
                step_folder = f"checkpoint-{step:06d}"
                step_save_path = os.path.join(self.output_dir, step_folder)
                step_staging = f"{step_save_path}{STAGING_MARK}{uuid.uuid4().hex[:12]}"
                os.makedirs(step_staging)
                staged.append((step_staging, step_save_path))
                logger.info("saving_step_numbered_final", step=step, path=step_save_path)
                self._save_train_state(step_staging, components, optimizer, scheduler, scaler, config, step, ema_handler, elapsed_time, te_cache=te_cache, cache_manifest=cache_manifest, adaptive_state=adaptive_state, optimizer_param_names=optimizer_param_names, radc_controller_state=radc_controller_state, next_step=next_step)

            # Every folder is complete and flushed: publish them (numbered
            # sibling first, so the last step is never the only copy moved).
            for stage, final in reversed(staged):
                _publish_folder(stage, final)
        except Exception:
            # A failed save leaves no half folder; a hard kill (BaseException)
            # leaves the staging folder, which the next save removes.
            for stage, _final in staged:
                shutil.rmtree(stage, ignore_errors=True)
            raise

        # 3. Write verbose training log (to root output dir for easy access)
        self._write_training_log(
            step=step,
            components=components,
            optimizer=optimizer,
            config=config,
            is_final=is_final,
            elapsed_time=elapsed_time,
            lora_filename=lora_filename,
        )

        # 4. Cleanup old checkpoint folders (never LoRA files in root)
        keep_last = int(config.get("keep_last_checkpoints", 0))
        if keep_last > 0:
            self._cleanup_old_checkpoints(keep_last)

        self.last_save_time = time.time()
        return save_path

    def _cleanup_old_checkpoints(self, keep_last: int) -> None:
        """Delete checkpoint folders older than the retention window.

        Only removes ``checkpoint-NNNNNN/`` directories.  ``final/`` and
        LoRA ``.safetensors`` files in the root output dir are never touched.
        """
        checkpoint_dirs = sorted([
            d for d in os.listdir(self.output_dir)
            if re.match(r"^checkpoint-\d+$", d)  # never a .staging-/.replaced- folder
            and os.path.isdir(os.path.join(self.output_dir, d))
        ])

        if len(checkpoint_dirs) <= keep_last:
            return

        to_delete = checkpoint_dirs[:-keep_last]
        for d in to_delete:
            dir_path = os.path.join(self.output_dir, d)
            try:
                shutil.rmtree(dir_path)
                logger.info("deleted_old_checkpoint", path=dir_path)
            except OSError as e:
                logger.warning("failed_to_delete_checkpoint", path=dir_path, error=str(e))

    def _write_training_log(
        self,
        step: int,
        components: dict[str, Any],
        optimizer: Any | None,
        config: dict[str, Any],
        is_final: bool,
        elapsed_time: float,
        lora_filename: str,
    ) -> None:
        """Write comprehensive training log to the output directory.

        Captures everything needed to debug issues like rank mismatches,
        wrong alpha values, or weight shape problems. Written on every
        checkpoint so even intermediate saves are fully debuggable.

        Args:
            step: Current global training step.
            components: Dict of model components.
            optimizer: Optimizer instance (for type/LR info).
            config: Full training configuration.
            is_final: Whether this is the final save.
            elapsed_time: Total elapsed training time in seconds.
            lora_filename: Name of the saved LoRA file.
        """
        try:
            log: dict[str, Any] = {
                "software": "Arcane Tuner",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "step": step,
                "is_final": is_final,
                "elapsed_seconds": round(elapsed_time, 2),
                "elapsed_human": self._format_elapsed(elapsed_time),
                "output_dir": self.output_dir,
                "lora_filename": lora_filename,
            }

            # ── Full training config ──
            log["config"] = config

            # ── PEFT / LoRA details (from actual model, not just config) ──
            peft_info = {}
            for name, comp in components.items():
                if name == "config":
                    continue
                if hasattr(comp, "peft_config"):
                    comp_peft = {}
                    for adapter_name, peft_cfg in comp.peft_config.items():
                        adapter_info = {
                            "adapter_name": adapter_name,
                            "peft_type": str(getattr(peft_cfg, "peft_type", "unknown")),
                            "r": getattr(peft_cfg, "r", None),
                            "lora_alpha": getattr(peft_cfg, "lora_alpha", None),
                            "lora_dropout": getattr(peft_cfg, "lora_dropout", None),
                            "bias": getattr(peft_cfg, "bias", None),
                            "target_modules": sorted(peft_cfg.target_modules)
                                if hasattr(peft_cfg, "target_modules") and peft_cfg.target_modules
                                else None,
                            "modules_to_save": getattr(peft_cfg, "modules_to_save", None),
                        }
                        comp_peft[adapter_name] = adapter_info
                    peft_info[name] = comp_peft
            if peft_info:
                log["peft_config"] = peft_info

            # ── Trainable parameter counts ──
            param_counts = {}
            for name, comp in components.items():
                if name == "config":
                    continue
                if isinstance(comp, torch.nn.Module):
                    trainable = sum(p.numel() for p in comp.parameters() if p.requires_grad)
                    total = sum(p.numel() for p in comp.parameters())
                    param_counts[name] = {
                        "trainable": trainable,
                        "total": total,
                        "trainable_pct": round(trainable / total * 100, 4) if total > 0 else 0,
                    }
            if param_counts:
                log["parameter_counts"] = param_counts

            # ── Weight shape verification (per-tensor snapshot) ──
            # Only the first save and the final save build this — see
            # ``_weight_shapes_written`` docstring in __init__.
            if not self._weight_shapes_written or is_final:
                weight_shapes = {}
                for name, comp in components.items():
                    if name == "config":
                        continue
                    if hasattr(comp, "peft_config"):
                        try:
                            from peft import get_peft_model_state_dict
                            sd = get_peft_model_state_dict(comp)
                            shapes = {}
                            for key, tensor in sd.items():
                                if isinstance(tensor, torch.Tensor):
                                    shapes[key] = {
                                        "shape": list(tensor.shape),
                                        "dtype": str(tensor.dtype),
                                        "numel": tensor.numel(),
                                    }
                            weight_shapes[name] = shapes
                        except (ImportError, RuntimeError) as e:
                            weight_shapes[name] = {"error": str(e)}
                if weight_shapes:
                    log["weight_shapes"] = weight_shapes
                self._weight_shapes_written = True

            # ── Optimizer info ──
            if optimizer:
                opt_info = {"type": type(optimizer).__name__}
                if hasattr(optimizer, "param_groups") and optimizer.param_groups:
                    pg = optimizer.param_groups[0]
                    opt_info["lr"] = pg.get("lr")
                    opt_info["weight_decay"] = pg.get("weight_decay")
                    opt_info["betas"] = pg.get("betas")
                log["optimizer"] = opt_info

            # ── LoRA file size ──
            dist_path = os.path.join(self.output_dir, lora_filename)
            if os.path.exists(dist_path):
                size_bytes = os.path.getsize(dist_path)
                log["lora_file_size_mb"] = round(size_bytes / (1024 * 1024), 2)

            # ── Write ──
            log_path = os.path.join(self.output_dir, "training_log.json")
            os.makedirs(self.output_dir, exist_ok=True)
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log, f, indent=2, default=str)

            logger.info("training_log_written", path=log_path)

        except (OSError, ValueError, TypeError) as e:
            logger.error("failed_to_write_training_log", error=str(e))

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        """Format elapsed seconds as human-readable string."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        elif m > 0:
            return f"{m}m {s}s"
        return f"{s}s"

    def _save_train_state(
        self,
        path: str,
        components: dict[str, Any],
        optimizer: Any,
        scheduler: Any,
        scaler: Any,
        config: dict[str, Any],
        step: int,
        ema_handler: Any,
        elapsed_time: float = 0.0,
        te_cache: dict[str, dict[str, torch.Tensor]] | None = None,
        cache_manifest: dict[str, list[str]] | None = None,
        adaptive_state: dict[str, Any] | None = None,
        optimizer_param_names: list[str] | None = None,
        radc_controller_state: dict[str, Any] | None = None,
        next_step: int | None = None,
    ) -> None:
        """Save all training state files for resume."""
        logger.info("saving_train_state", path=path)
        manifest: dict[str, int] = {}

        # 1. Components (PEFT adapters + standard modules)
        for name, comp in components.items():
            if hasattr(comp, "save_pretrained"):
                # PEFT model → save adapter via save_pretrained.
                #
                # Deliberately UNGUARDED: a failed adapter save must not be
                # logged-and-swallowed, because doing so let this function
                # go on to write a "valid-looking" training_state.json for
                # a checkpoint that actually holds zero adapter weights — a
                # later resume from it would silently start training from
                # fresh random adapters (lora_B zeroed) with no signal
                # anything is wrong. Let the failure propagate out of
                # save_checkpoint(); the caller decides fatality.
                comp_subfolder = os.path.join(path, name)
                os.makedirs(comp_subfolder, exist_ok=True)
                # Pre-clear existing safetensors to avoid mmap locks on resume
                for existing in os.listdir(comp_subfolder):
                    if existing.endswith(".safetensors"):
                        try:
                            os.remove(os.path.join(comp_subfolder, existing))
                        except OSError:
                            pass  # locked — save_pretrained will overwrite
                # The training adapter stays out: a resume attaches it from its pinned file.
                comp.save_pretrained(comp_subfolder, **training_adapter.resumable_save_kwargs(comp))
                # Record adapter files in manifest
                for f in os.listdir(comp_subfolder):
                    fpath = os.path.join(comp_subfolder, f)
                    if os.path.isfile(fpath):
                        manifest[f"{name}/{f}"] = os.path.getsize(fpath)
                logger.info("saved_peft_component", component=name, path=comp_subfolder)

            elif isinstance(comp, torch.nn.Module) or hasattr(comp, "state_dict"):
                try:
                    comp_path = os.path.join(path, f"{name}.pt")
                    _atomic_torch_save(comp.state_dict(), comp_path)
                    manifest[f"{name}.pt"] = os.path.getsize(comp_path)
                except Exception as e:
                    # A folder missing a file it should hold must never be
                    # published: fail the save (LANE-133).
                    logger.error("failed_to_save_component", component=name, error=str(e))
                    raise

            else:
                logger.debug("skipping_component_no_state_dict", component=name)

        # 2. Optimizer
        if optimizer:
            try:
                opt_path = os.path.join(path, "optimizer.pt")
                _atomic_torch_save(optimizer.state_dict(), opt_path)
                manifest["optimizer.pt"] = os.path.getsize(opt_path)
            except Exception as e:
                logger.error("failed_to_save_optimizer", error=str(e))
                raise  # an incomplete folder is never published (LANE-133)
            # 2b. The names that make the state above remappable. Optimizer
            # state is keyed by a param's POSITION in the flat group, so after
            # a rebuild restart narrows the trainable set the positions no
            # longer line up — only this list can re-key them (spec §5).
            # tmp+replace: the next process reads it back and a torn write is
            # indistinguishable from a valid shorter list.
            if optimizer_param_names:
                try:
                    names_path = os.path.join(path, "optimizer_param_names.json")
                    _atomic_write_json(names_path, list(optimizer_param_names))
                    manifest["optimizer_param_names.json"] = os.path.getsize(names_path)
                except OSError as e:
                    # Degraded, not fatal: a resume without it still loads the
                    # optimizer verbatim; only a rebuild restart needs it.
                    logger.error("failed_to_save_optimizer_param_names", error=str(e))
        else:
            logger.warning("optimizer_is_none_skipping_save")

        # 3. Scheduler
        if scheduler:
            try:
                sch_path = os.path.join(path, "scheduler.pt")
                _atomic_torch_save(scheduler.state_dict(), sch_path)
                manifest["scheduler.pt"] = os.path.getsize(sch_path)
            except Exception as e:
                logger.error("failed_to_save_scheduler", error=str(e))
                raise

        # 4. Scaler (AMP)
        if scaler:
            try:
                sc_path = os.path.join(path, "scaler.pt")
                _atomic_torch_save(scaler.state_dict(), sc_path)
                manifest["scaler.pt"] = os.path.getsize(sc_path)
            except Exception as e:
                logger.error("failed_to_save_scaler", error=str(e))
                raise

        # 5. EMA Shadow
        if ema_handler:
            try:
                ema_path = os.path.join(path, "ema_shadow.pt")
                _atomic_torch_save(ema_handler.state_dict(), ema_path)
                manifest["ema_shadow.pt"] = os.path.getsize(ema_path)
            except Exception as e:
                logger.error("failed_to_save_ema", error=str(e))
                raise

        # 6. Text Embedding Cache
        if te_cache:
            try:
                flat_tensors: dict[str, torch.Tensor] = {}
                index: dict[str, list[str]] = {}  # cache_name → [caption, ...]
                for cache_name, cap_dict in te_cache.items():
                    captions_list = list(cap_dict.keys())
                    index[cache_name] = captions_list
                    for i, cap in enumerate(captions_list):
                        value = cap_dict[cap]
                        if isinstance(value, torch.Tensor):
                            flat_tensors[f"{cache_name}::{i}"] = value
                        elif isinstance(value, (tuple, list)):
                            # Multi-tensor entry (e.g. qwen_image's
                            # (embedding, attention_mask) pairs).
                            for j, t in enumerate(value):
                                if isinstance(t, torch.Tensor):
                                    flat_tensors[f"{cache_name}::{i}::{j}"] = t
                        else:
                            logger.warning(
                                "skipping_non_tensor_cache_entry",
                                cache=cache_name, index=i,
                                type=type(value).__name__,
                            )
                if flat_tensors:
                    te_path = os.path.join(path, "te_cache.safetensors")
                    safe_save_file(flat_tensors, te_path)
                    manifest["te_cache.safetensors"] = os.path.getsize(te_path)
                    idx_path = os.path.join(path, "te_cache_index.json")
                    # The tensors beside this go through safe_save; the index
                    # that makes them addressable must be just as atomic, or a
                    # torn write leaves a cache whose contents cannot be found.
                    _atomic_write_json(idx_path, index, ensure_ascii=False)
                    manifest["te_cache_index.json"] = os.path.getsize(idx_path)
                    logger.info(
                        "saved_te_cache",
                        caches=list(index.keys()),
                        total_entries=sum(len(v) for v in index.values()),
                    )
            except Exception as e:
                logger.error("failed_to_save_te_cache", error=str(e))

        # 6b. Random streams. Degraded, not fatal: a resume without them still
        # loads everything else, as a checkpoint from before they were saved does.
        try:
            rng_path = os.path.join(path, RNG_STATE_NAME)
            _atomic_torch_save(_capture_rng_state(config), rng_path)
            manifest[RNG_STATE_NAME] = os.path.getsize(rng_path)
        except Exception as e:  # noqa: BLE001 - logged, the save goes on
            logger.error("failed_to_save_rng_state", error=str(e))

        # 6c. The held-out split. Fatal when it fails: a folder without it could
        # be resumed on another split with nothing to say so.
        if self.validation_split_content is not None:
            split_path = os.path.join(path, VALIDATION_SPLIT_NAME)
            _atomic_write_text(split_path, self.validation_split_content)
            manifest[VALIDATION_SPLIT_NAME] = os.path.getsize(split_path)

        # 7. Metadata — use atomic write to handle locked files on resume
        state = {
            "global_step": step,
            "elapsed_time": elapsed_time,
            # An off noise sampler leaves no key: the file is what a run without the keys writes.
            "config": without_off_noise_sampler(config),
            "timestamp": time.time(),
        }
        if next_step is not None:
            # The loop index a resume trains first; ``global_step`` keeps its meaning.
            state["next_step"] = next_step
        if cache_manifest:
            state["cache_manifest"] = cache_manifest
        if adaptive_state:
            # The narrowed active set, the heat map and the rebuild counters.
            # Without it a resume re-adopts the FULL module set and quietly
            # discards every freeze decision the run had made.
            state["adaptive_targeting"] = adaptive_state
        if radc_controller_state is not None:
            # The controller, its accepted tables and the observer's open sums; an off
            # controller leaves no key.
            state["radc_controller"] = radc_controller_state
        if self.lineage is not None:
            # A resume from this folder inherits it, so its histories keep only this branch.
            state["lineage"] = [[segment, first] for segment, first in self.lineage]
        state_path = os.path.join(path, "training_state.json")
        try:
            _atomic_write_json(state_path, state, indent=2, default=str)
            manifest["training_state.json"] = os.path.getsize(state_path)
        except OSError as e:
            logger.error("failed_to_save_training_state", error=str(e))
            # Without it the folder can never be resumed: fail the save so an
            # earlier complete folder of the same name is not replaced by it.
            raise

        # 8. Manifest — LAST, atomically, after every file is on disk: its
        # presence is the marker that this folder is complete.
        _fsync_tree(path)
        _atomic_write_json(
            os.path.join(path, MANIFEST_NAME),
            {"format": MANIFEST_FORMAT, "files": manifest},
            indent=2,
        )

        logger.info(
            "train_state_saved",
            path=path,
            files_saved=len(manifest),
            total_bytes=sum(manifest.values()),
        )

    # ── Load ─────────────────────────────────────────────────────────

    def _last_good_checkpoint(self, path: str) -> str | None:
        """Newest resumable sibling of ``path`` (never ``path`` itself)."""
        run_dir = os.path.dirname(os.path.abspath(path))
        here = os.path.basename(os.path.normpath(path))
        try:
            for entry in sorted(
                (e.name for e in os.scandir(run_dir)
                 if e.is_dir() and _RESUMABLE_NAME_RE.match(e.name)
                 and e.name != here),
                key=_checkpoint_rank, reverse=True,
            ):
                if checkpoint_resumable(os.path.join(run_dir, entry))[0]:
                    return entry
        except OSError:
            pass
        return None

    def _remap_optimizer_state(
        self,
        path: str,
        saved_state: dict[str, Any],
        current_names: list[str] | None,
    ) -> dict[str, Any]:
        """Re-key a saved optimizer state onto THIS process's param set.

        Returns ``saved_state`` UNCHANGED — the same object, so an ordinary
        resume is byte-identical to what it was before rebuilds existed —
        unless all of: the caller named its params, the checkpoint saved a name
        list, and the two lists differ. That combination only happens on a
        rebuild restart, whose optimizer covers a narrowed subset (spec §5).
        """
        if not current_names:
            return saved_state
        names_path = os.path.join(path, "optimizer_param_names.json")
        if not os.path.isfile(names_path):
            # Every checkpoint written before this feature. The saved state
            # matches the current optimizer 1:1, so load it verbatim.
            return saved_state
        try:
            with open(names_path, "r", encoding="utf-8") as f:
                saved_names = json.load(f)
        except (OSError, ValueError) as e:
            # Unreadable list: fall back to the verbatim load rather than
            # inventing a mapping. If the sets really do differ,
            # load_state_dict raises with a clear size mismatch — and this
            # warning names the cause.
            logger.warning(
                "optimizer_param_names_unreadable", path=names_path, error=str(e),
            )
            return saved_state
        if saved_names == list(current_names):
            return saved_state

        from app.engine.core.optimization.optimizer_remap import remap_optimizer_state

        remapped, unmapped = remap_optimizer_state(
            saved_state, saved_names, list(current_names)
        )
        for name in unmapped:
            # Named, one line each: a param that silently starts from zeroed
            # moments looks converged and drags the next few hundred steps.
            logger.warning("optimizer_state_not_remapped", param=name)
        logger.info(
            "optimizer_state_remapped",
            saved_params=len(saved_names),
            current_params=len(current_names),
            fresh=len(unmapped),
        )
        return remapped

    def _restore_rng_state(
        self,
        path: str,
        current_config: dict[str, Any] | None,
        last_good: str | None,
    ) -> None:
        """Continue the streams the checkpoint saved, unless a new seed was chosen.

        Every path that doesn't restore leaves the streams as they are, which
        is as ``_apply_run_seed`` left them, and warns.
        """
        rng_path = os.path.join(path, RNG_STATE_NAME)
        if not os.path.exists(rng_path):
            logger.warning("rng_state_missing_on_resume", path=rng_path)
            return
        saved = _load_pt(rng_path, last_good)
        try:
            saved_seed = saved["seed"]
            states = _validated_rng_state(saved)
        except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as e:
            logger.warning("rng_state_unreadable_on_resume", path=rng_path, error=str(e))
            return
        # A config without the key keeps the checkpoint's seed (apply_overrides).
        if current_config and "seed" in current_config:
            current_seed = _run_seed(current_config)
            if current_seed != saved_seed:
                logger.warning(
                    "rng_state_seed_changed_on_resume",
                    saved_seed=saved_seed,
                    current_seed=current_seed,
                )
                return
        if states["cuda"]:
            present = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if present < len(states["cuda"]):
                logger.warning(
                    "rng_state_fewer_cuda_devices_on_resume",
                    saved=len(states["cuda"]),
                    present=present,
                )
            try:
                for device, state in enumerate(states["cuda"][:present]):
                    torch.cuda.set_rng_state(state, device)
            except (RuntimeError, TypeError) as e:
                # Only the device can judge its state, so this comes before the
                # streams that can't fail: a refusal here moves none of them.
                logger.warning("rng_state_unreadable_on_resume", path=rng_path, error=str(e))
                return
        torch.set_rng_state(states["torch"])
        random.setstate(states["python"])
        np.random.set_state(states["numpy"])
        logger.info("restored_rng_state", seed=saved_seed, cuda_streams=len(states["cuda"]))

    def load_checkpoint(
        self,
        path: str,
        components: dict[str, Any] | None = None,
        peft_components: dict[str, Any] | None = None,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        ema_handler: Any | None = None,
        current_config: dict[str, Any] | None = None,
        skip_scheduler: bool = False,
        optimizer_param_names: list[str] | None = None,
    ) -> CheckpointState:
        """
        Load training state from a checkpoint directory.

        Args:
            path: Path to the checkpoint directory.
            components: Standard PyTorch modules to load state_dicts into.
            peft_components: PEFT models — will auto-detect adapter subdirs.
            optimizer: Optimizer to restore state into.
            scheduler: LR scheduler to restore state into.
            scaler: GradScaler to restore state into.
            ema_handler: EMA handler to restore shadow weights into.
            current_config: If provided, validates compatibility and applies overrides.
            skip_scheduler: If True, skip loading scheduler state (e.g. LR override).
            optimizer_param_names: Ordered names of the params THIS process
                handed to the optimizer. Only used when they differ from the
                names saved beside the checkpoint's ``optimizer.pt`` — i.e. a
                rebuild restart, where the state must be re-keyed by name.

        Returns:
            CheckpointState with step, config, loaded components list.

        Raises:
            FileNotFoundError: If checkpoint path does not exist.
            ValueError: If checkpoint is incompatible with current config.
        """
        logger.info("loading_checkpoint", path=path)

        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = CheckpointState()
        # Named in the error of any unreadable file below (LANE-133).
        last_good = self._last_good_checkpoint(path)
        folder_name = os.path.basename(os.path.normpath(path))

        # 0. Validate the folder whole before loading anything: every resume
        # path (job manager AND the pipeline's configured resume) lands here,
        # so a folder missing training_state.json or disagreeing with its
        # manifest is refused by name instead of loading as step 0.
        ok, reason = checkpoint_resumable(path)
        if not ok:
            raise CheckpointUnreadable(
                f"{folder_name}/{reason}; not resumable; last good: {last_good or 'none'}"
            )

        # 1. Read metadata
        state_path = os.path.join(path, "training_state.json")
        if os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if not isinstance(meta, dict):
                    raise ValueError("not a JSON object")
            except (OSError, ValueError) as e:
                raise CheckpointUnreadable(
                    f"{folder_name}/training_state.json is truncated or unreadable; "
                    f"last good: {last_good or 'none'} ({type(e).__name__})"
                ) from e
            state.global_step = meta.get("global_step", 0)
            state.next_step = next_step_of(meta, folder_name, last_good)
            state.elapsed_time = meta.get("elapsed_time", 0.0)
            state.config = meta.get("config", {})
            state.timestamp = meta.get("timestamp", 0.0)
            state.cache_manifest = meta.get("cache_manifest")

        # 2. Validate compatibility & apply overrides
        if current_config and state.config:
            validate_compatibility(state.config, current_config)

            # Detect scheduler change BEFORE merging (merged config won't show the diff)
            ckpt_sched = state.config.get("lr_scheduler")
            curr_sched = current_config.get("lr_scheduler")
            if ckpt_sched and curr_sched and ckpt_sched != curr_sched:
                skip_scheduler = True
                logger.info("skipping_scheduler_load_due_to_override",
                            checkpoint_scheduler=ckpt_sched, new_scheduler=curr_sched)

            merged = apply_overrides(state.config, current_config)
            state.config = merged

        # 3. Standard components (.pt files)
        if components:
            for name, comp in components.items():
                pt_path = os.path.join(path, f"{name}.pt")
                if os.path.exists(pt_path) and hasattr(comp, "load_state_dict"):
                    sd = _load_pt(pt_path, last_good)
                    comp.load_state_dict(sd)
                    state.components_loaded.append(name)
                    logger.debug("loaded_component", name=name)

        # 4. PEFT adapters (auto-detect subdirs with adapter_config.json)
        if peft_components:
            for name, model in peft_components.items():
                adapter_dir = os.path.join(path, name)
                adapter_config = os.path.join(adapter_dir, "adapter_config.json")
                if os.path.exists(adapter_config):
                    legacy_key = legacy_adapter_layout_problem(adapter_dir)
                    if legacy_key is not None:
                        raise CheckpointUnreadable(
                            f"{os.path.basename(os.path.normpath(path))}/{name} adapter was "
                            f"written before LANE-150 on the retired fused ideogram4 layout "
                            f"(key {legacy_key}); it cannot be resumed on the release layout. "
                            f"Start a new job; the LoRA files this job exported stay loadable. "
                            f"Checkpoint: {path}; last good: {last_good or 'none'}"
                        )
                    try:
                        model.load_adapter(adapter_dir, adapter_name="default", is_trainable=True)
                    except Exception as e:  # noqa: BLE001 - re-raised as the named error
                        raise CheckpointUnreadable(
                            f"{os.path.basename(os.path.normpath(path))}/{name} adapter is "
                            f"truncated or unreadable; last good: {last_good or 'none'} "
                            f"({type(e).__name__})"
                        ) from e
                    state.adapters_loaded.append(name)
                    logger.info("loaded_peft_adapter", component=name, path=adapter_dir)

            if not state.adapters_loaded:
                # PEFT components were REQUESTED but NOT ONE adapter was
                # found on disk. A dual-expert (or any multi-adapter) run
                # legitimately loads a SUBSET of requested components —
                # that's fine and handled above. Zero loaded means either
                # the checkpoint's adapter save silently failed (see
                # _save_train_state) or resume is pointed at the wrong
                # directory. Either way, continuing would silently train
                # from fresh random adapters with no signal that anything
                # is wrong — fail loud instead of a plausible-looking ruined
                # run.
                raise RuntimeError(
                    f"Checkpoint {path} has no adapter weights for the "
                    f"requested PEFT component(s) {sorted(peft_components)} — "
                    "resuming would train from fresh random adapters."
                )

            # Release mmap file locks from PEFT adapter safetensors
            # by cloning trainable parameters into regular memory
            for name, model in peft_components.items():
                for param in model.parameters():
                    if param.requires_grad:
                        param.data = param.data.clone()
            gc.collect()

        # 5. Optimizer
        if optimizer:
            opt_path = os.path.join(path, "optimizer.pt")
            if os.path.exists(opt_path):
                sd = _load_pt(opt_path, last_good)
                sd = self._remap_optimizer_state(path, sd, optimizer_param_names)
                optimizer.load_state_dict(sd)
                state.components_loaded.append("optimizer")
                logger.debug("loaded_optimizer")
            else:
                # Legitimate but degraded: resume restarts momentum/Adam
                # moments from scratch instead of crashing. Unlike a
                # missing adapter this doesn't silently retrain from
                # scratch, so it isn't fatal — but it must not be silent
                # either.
                logger.warning("optimizer_state_missing_on_resume", path=opt_path)

        # 6. Scheduler
        if scheduler and not skip_scheduler:
            sch_path = os.path.join(path, "scheduler.pt")
            if os.path.exists(sch_path):
                sd = _load_pt(sch_path, last_good)
                scheduler.load_state_dict(sd)
                state.components_loaded.append("scheduler")
                logger.debug("loaded_scheduler")

        # 7. Scaler
        if scaler:
            sc_path = os.path.join(path, "scaler.pt")
            if os.path.exists(sc_path):
                sd = _load_pt(sc_path, last_good)
                scaler.load_state_dict(sd)
                state.components_loaded.append("scaler")
                logger.debug("loaded_scaler")

        # 8. EMA
        if ema_handler:
            ema_path = os.path.join(path, "ema_shadow.pt")
            if os.path.exists(ema_path):
                sd = _load_pt(ema_path, last_good)
                ema_handler.load_state_dict(sd)
                state.components_loaded.append("ema")
                logger.debug("loaded_ema")

        # 9. Text Embedding Cache
        te_cache_path = os.path.join(path, "te_cache.safetensors")
        te_index_path = os.path.join(path, "te_cache_index.json")
        if os.path.exists(te_cache_path) and os.path.exists(te_index_path):
            try:
                flat = st_load(te_cache_path, device="cpu")
                # Clone tensors to release mmap file lock
                flat = {k: v.clone() for k, v in flat.items()}
                gc.collect()
                with open(te_index_path, "r", encoding="utf-8") as f:
                    index = json.load(f)
                caches: dict[str, dict[str, torch.Tensor]] = {}
                for cache_name, captions_list in index.items():
                    cap_dict: dict[str, Any] = {}
                    for i, cap in enumerate(captions_list):
                        single_key = f"{cache_name}::{i}"
                        if single_key in flat:
                            # Single-tensor entry (original format)
                            cap_dict[cap] = flat[single_key]
                        else:
                            # Multi-tensor entry — collect sub-parts
                            parts: list[torch.Tensor] = []
                            j = 0
                            while True:
                                part_key = f"{cache_name}::{i}::{j}"
                                if part_key not in flat:
                                    break
                                parts.append(flat[part_key])
                                j += 1
                            if parts:
                                cap_dict[cap] = tuple(parts)
                    caches[cache_name] = cap_dict
                state.te_cache = caches
                state.components_loaded.append("te_cache")
                logger.info(
                    "loaded_te_cache",
                    caches=list(caches.keys()),
                    total_entries=sum(len(v) for v in caches.values()),
                )
            except (OSError, RuntimeError, json.JSONDecodeError) as e:
                logger.warning("failed_to_load_te_cache", error=str(e))

        # 10. Random streams, LAST: loading the above may draw from them.
        self._restore_rng_state(path, current_config, last_good)

        logger.info(
            "checkpoint_loaded",
            step=state.global_step,
            components=state.components_loaded,
            adapters=state.adapters_loaded,
        )

        return state
