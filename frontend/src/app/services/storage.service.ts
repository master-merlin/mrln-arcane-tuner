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
 */
@Injectable({ providedIn: 'root' })
export class StorageService {
    private http = inject(HttpClient);
    private baseUrl = `${inject(RuntimeConfigService).apiUrl}/storage/runs`;

    readonly applied = signal<{ jobId: string; result: CleanupResult } | null>(null);

    listRuns(dataset?: string): Observable<StorageRun[]> {
        const params = dataset ? new HttpParams().set('dataset', dataset) : undefined;
        return this.http.get<StorageRun[]>(this.baseUrl, { params });
    }

    getRun(jobId: string): Observable<StorageRunDetail> {
        return this.http.get<StorageRunDetail>(`${this.baseUrl}/${encodeURIComponent(jobId)}`);
    }

    cleanupRun(jobId: string, body: CleanupRequest): Observable<CleanupResult> {
        return this.http.post<CleanupResult>(`${this.baseUrl}/${encodeURIComponent(jobId)}/cleanup`, body);
    }

    /** Apply a previewed plan; `applied` names the run once the answer arrives. */
    apply(jobId: string, body: CleanupRequest): Observable<CleanupResult> {
        return this.cleanupRun(jobId, body).pipe(
            tap(result => this.applied.set({ jobId, result })),
        );
    }
}
