"""Request and response models of the storage routes (run folders and cleanup).

The preset ids are a public contract: the UI and saved requests name them.
Never rename one once shipped.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, RootModel, model_validator

from app.core.run_storage.planner import EVERY_N_MAX, EVERY_N_MIN, SELECTED

NAMES_MAX = 10000

PresetId = Literal[
    "keep_last",
    "keep_weights_last_state",
    "keep_final",
    "delete_all",
    "keep_every_nth",
    "keep_best_validation",
]


class CleanupRequest(BaseModel):
    preset: PresetId | Literal["delete_selected"]
    every_n: int | None = Field(None, ge=EVERY_N_MIN, le=EVERY_N_MAX)
    # Item names of the run, never paths; only for ``delete_selected``.
    names: list[str] | None = Field(None, min_length=1, max_length=NAMES_MAX)
    dry_run: bool = True
    confirm_delete: list[str] | None = None
    plan_token: str | None = None

    @model_validator(mode="after")
    def _every_n_only_for_its_preset(self) -> CleanupRequest:
        if self.preset == "keep_every_nth" and self.every_n is None:
            raise ValueError("every_n is required for keep_every_nth")
        if self.preset != "keep_every_nth" and self.every_n is not None:
            raise ValueError("every_n applies only to keep_every_nth")
        return self

    @model_validator(mode="after")
    def _names_only_for_a_selection(self) -> CleanupRequest:
        if self.preset == SELECTED and self.names is None:
            raise ValueError("names is required for delete_selected")
        if self.preset != SELECTED and self.names is not None:
            raise ValueError("names applies only to delete_selected")
        return self


class StorageRunJob(BaseModel):
    id: str
    status: str
    created_at: float


class StorageRunRow(BaseModel):
    run_id: str
    run_dir: str
    job_id: str
    run_name: str
    lora_name: str
    definition_id: str
    jobs: list[StorageRunJob]
    datasets: list[str]
    exists: bool
    blocked: str | None
    state_count: int
    weights_count: int
    has_final: bool
    bytes: int | None = None  # None: not asked for, or not readable


class StorageRunList(RootModel[list[StorageRunRow]]):
    pass


class StorageItem(BaseModel):
    name: str
    kind: Literal["state", "weights"]
    step: int | None
    is_final: bool
    bytes: int
    link: bool
    problem: str | None
    resume: bool
    score: float | None
    score_step: int | None


class StoragePreset(BaseModel):
    id: PresetId
    available: bool
    reason: str | None


class StorageRunDetail(StorageRunRow):
    """A run with its items. ``bytes`` is the sum of the readable items: where
    one can't be read (its ``problem`` says why), the list's ``bytes`` is null."""

    items: list[StorageItem]
    bytes: int
    presets: list[StoragePreset]


class CleanupDeleteItem(BaseModel):
    name: str
    bytes: int
    resume: bool = False


class CleanupKeptItem(BaseModel):
    name: str
    reason: str


class CleanupItemResult(BaseModel):
    name: str
    deleted: bool
    error: str | None


class CleanupResult(BaseModel):
    dry_run: bool
    blocked: str | None
    delete: list[CleanupDeleteItem]
    keep: list[CleanupKeptItem]
    bytes_freed: int
    plan_token: str
    results: list[CleanupItemResult]
