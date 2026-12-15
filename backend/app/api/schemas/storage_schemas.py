"""Request and response models of the storage routes (run folders and cleanup).

The preset ids are a public contract: the UI and saved requests name them.
Never rename one once shipped.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, RootModel

PresetId = Literal[
    "keep_last",
    "keep_weights_last_state",
    "keep_final",
    "delete_all",
    "keep_every_nth",
    "keep_best_validation",
]


class CleanupRequest(BaseModel):
    preset: PresetId
    every_n: int | None = Field(None, ge=2, le=1000)
    dry_run: bool = True
    confirm_delete: list[str] | None = None
    plan_token: str | None = None


class StorageRunJob(BaseModel):
    id: str
    status: str
    created_at: float


class StorageRunRow(BaseModel):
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


class StorageRunList(RootModel[list[StorageRunRow]]):
    pass


class StorageItem(BaseModel):
    name: str
    kind: Literal["state", "weights"]
    step: int | None
    is_final: bool
    bytes: int
    link: bool
    resume: bool
    score: float | None
    score_step: int | None


class StoragePreset(BaseModel):
    id: PresetId
    available: bool
    reason: str | None


class StorageRunDetail(StorageRunRow):
    items: list[StorageItem]
    bytes: int
    presets: list[StoragePreset]


class CleanupDeleteItem(BaseModel):
    name: str
    bytes: int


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
