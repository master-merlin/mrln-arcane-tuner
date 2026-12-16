import { Injectable, inject, signal } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable, tap } from 'rxjs';
import { RuntimeConfigService } from './runtime-config.service';

/** Retention preset ids: a public contract with the backend, never renamed. */
export type StoragePresetId =
    | 'keep_last'
    | 'keep_weights_last_state'
    | 'keep_final'
    | 'delete_all'
    | 'keep_every_nth'
    | 'keep_best_validation';

export interface StorageRunJob {
    id: string;
    status: string;
    created_at: number;
}

/** One training run folder (several jobs can share it). */
export interface StorageRun {
    /** What the run is addressed by: never a path. */
    run_id: string;
    /** The run folder's path, so two runs of one name can be told apart. */
    run_dir: string;
    job_id: string;
    run_name: string;
    lora_name: string;
    definition_id: string;
    jobs: StorageRunJob[];
    datasets: string[];
    exists: boolean;
    blocked: string | null;
    state_count: number;
    weights_count: number;
    has_final: boolean;
}

export interface StorageItem {
    name: string;
    kind: 'state' | 'weights';
    step: number | null;
    is_final: boolean;
    bytes: number;
    link: boolean;
    /** Why the item can't be read (kept, never deleted), or null. */
    problem: string | null;
    resume: boolean;
    score: number | null;
    score_step: number | null;
}

export interface StoragePreset {
    id: StoragePresetId;
    available: boolean;
    reason: string | null;
}

export interface StorageRunDetail extends StorageRun {
    items: StorageItem[];
    bytes: number;
    presets: StoragePreset[];
}

export interface CleanupRequest {
    preset: StoragePresetId;
    every_n?: number | null;
    dry_run: boolean;
    confirm_delete?: string[] | null;
    plan_token?: string | null;
}

export interface CleanupResult {
    dry_run: boolean;
    blocked: string | null;
    delete: { name: string; bytes: number }[];
    keep: { name: string; reason: string }[];
    bytes_freed: number;
    plan_token: string;
    results: { name: string; deleted: boolean; error: string | null }[];
}

/**
 * Training run folders and their checkpoint cleanup (`/api/storage/runs`).
 *
 * `applied` outlives the component that asked: the confirm modal destroys
 * the storage modal and builds a new one when it closes, so the section
 * alive when an apply answers reads this signal and reloads its run.
 * `latentPurged` does the same for a latent-cache purge: a new object per
 * purge, so a second purge of one dataset is a change too.
 */
@Injectable({ providedIn: 'root' })
export class StorageService {
    private http = inject(HttpClient);
    private baseUrl = `${inject(RuntimeConfigService).apiUrl}/storage/runs`;

    readonly applied = signal<{ runId: string; result: CleanupResult } | null>(null);
    readonly latentPurged = signal<{ dataset: string } | null>(null);

    listRuns(dataset?: string): Observable<StorageRun[]> {
        const params = dataset ? new HttpParams().set('dataset', dataset) : undefined;
        return this.http.get<StorageRun[]>(this.baseUrl, { params });
    }

    getRun(runId: string): Observable<StorageRunDetail> {
        return this.http.get<StorageRunDetail>(`${this.baseUrl}/${encodeURIComponent(runId)}`);
    }

    cleanupRun(runId: string, body: CleanupRequest): Observable<CleanupResult> {
        return this.http.post<CleanupResult>(`${this.baseUrl}/${encodeURIComponent(runId)}/cleanup`, body);
    }

    /** Apply a previewed plan; `applied` names the run once the answer arrives. */
    apply(runId: string, body: CleanupRequest): Observable<CleanupResult> {
        return this.cleanupRun(runId, body).pipe(
            tap(result => this.applied.set({ runId, result })),
        );
    }

    /** A latent-cache purge of `dataset` answered: the section showing it reloads. */
    notifyLatentPurged(dataset: string): void {
        this.latentPurged.set({ dataset });
    }
}
