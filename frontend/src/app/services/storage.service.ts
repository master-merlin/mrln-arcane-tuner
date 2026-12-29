import { Injectable, inject, signal } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable, catchError, concatMap, defer, from, map, of, retry, throwError, timeout, timer } from 'rxjs';
import { STORAGE_BUSY } from '../interceptors/transient-error.interceptor';
import { formatBytes } from '../shared/format-bytes';
import { plural } from '../shared/plural';
import { RuntimeConfigService } from './runtime-config.service';
import { ToastService } from './toast';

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
    /** The checkpoints' size; null when it was not asked for or can't be read. */
    bytes: number | null;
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
    /** `delete_selected` deletes the items in `names`; it is no preset. */
    preset: StoragePresetId | 'delete_selected';
    names?: string[] | null;
    every_n?: number | null;
    dry_run: boolean;
    confirm_delete?: string[] | null;
    plan_token?: string | null;
}

export interface CleanupResult {
    dry_run: boolean;
    blocked: string | null;
    /** `resume`: a job would resume from it. */
    delete: { name: string; bytes: number; resume: boolean }[];
    keep: { name: string; reason: string }[];
    bytes_freed: number;
    plan_token: string;
    results: { name: string; deleted: boolean; error: string | null }[];
}

/** The run a cleanup is about. Its folder is its label: two runs can share a name. */
export interface RunRef {
    runId: string;
    runName: string;
    runDir: string;
}

export function runRef(run: StorageRun): RunRef {
    return { runId: run.run_id, runName: run.run_name, runDir: run.run_dir };
}

/** One run's confirmed apply in a batch. */
export interface BatchStep extends RunRef {
    body: CleanupRequest;
}

export interface BatchOutcome extends RunRef {
    deleted: number;
    freed: number;
    failed: { name: string; error: string }[];
    /** Why the whole run was refused, or null. */
    error: string | null;
    /** No answer came: what became of the run is not known. */
    lost?: boolean;
}

/** The runs whose answer was lost, one line each: neither deleted nor kept for sure. */
export function lostLines(outcomes: BatchOutcome[]): string[] {
    return outcomes.filter(o => o.lost).map(o => `${o.runDir}: no answer; the delete may still be running or done`);
}

/** What the outcomes left undeleted and why, one line each. */
export function failureLines(outcomes: BatchOutcome[]): string[] {
    return outcomes.flatMap(o => [
        ...(o.error ? [`${o.runDir}: ${o.error}`] : []),
        ...o.failed.map(f => `${o.runDir}, ${f.name}: ${f.error}`),
    ]);
}

export interface StorageBatch {
    running: boolean;
    total: number;
    done: number;
    outcomes: BatchOutcome[];
}

export type StorageHttpError = { status?: number; error?: { detail?: unknown; error_code?: string } | null; message?: string };

/** The server's reason, or the transport's. */
export function storageErrorText(err: StorageHttpError): string {
    const detail = err?.error?.detail;
    return typeof detail === 'string' ? detail : (err?.message ?? 'unknown error');
}

const TOAST_FAILURES = 3;

/** The waits (ms) before a cleanup is sent again to a server that had no free slot. */
const BUSY_WAITS = [1000, 2000, 4000];
/** The wait (ms) for another cleanup to end, and how often: a minute in all. */
const RUNNING_WAIT = 5000;
const RUNNING_WAITS = 12;

/** How long (ms) one dry run may take: it reads the newest saves of a run. */
const DRY_RUN_LIMIT = 10 * 60_000;
/** How long (ms) one apply may take: it reads each state before its removal, over a terabyte at 100 MB/s. */
const APPLY_LIMIT = 4 * 60 * 60_000;

/** A gateway's word that the server's answer did not come (520 to 524: a proxy such as Cloudflare). */
const GATEWAY = new Set([502, 504, 520, 522, 524]);

/** The request went out and no whole answer came back: the server may have acted on it. */
function answerLost(status: number | undefined): boolean {
    return !status || status < 400 || GATEWAY.has(status);
}

/** Send again what the server refused before it started: no free slot, or another cleanup running. */
function resent<T>(request: Observable<T>): Observable<T> {
    return defer(() => {
        let busy = 0;
        let running = 0;
        return request.pipe(retry({
            delay: (err: StorageHttpError) => {
                const code = err?.error?.error_code;
                if (code === STORAGE_BUSY && busy < BUSY_WAITS.length) return timer(BUSY_WAITS[busy++]);
                if (code === 'STORAGE_CLEANUP_RUNNING' && running++ < RUNNING_WAITS) {
                    return timer(RUNNING_WAIT);
                }
                return throwError(() => err);
            },
        }));
    });
}

/**
 * Training run folders and their checkpoint cleanup (`/api/storage/runs`).
 *
 * Both signals outlive the component that asked: the confirm modal destroys
 * the storage modal and builds a new one when it closes. `batch` is the one
 * confirmed delete in progress, over one or more runs; the section alive when
 * it ends reloads. `latentPurged` tells of a latent-cache purge: a new object
 * per purge, so a second purge of one dataset is a change too.
 */
@Injectable({ providedIn: 'root' })
export class StorageService {
    private http = inject(HttpClient);
    private toast = inject(ToastService);
    private baseUrl = `${inject(RuntimeConfigService).apiUrl}/storage/runs`;

    readonly latentPurged = signal<{ dataset: string } | null>(null);
    readonly batch = signal<StorageBatch | null>(null);

    /** The runs with their sizes, only those trained on `dataset` when given. */
    listRuns(dataset?: string): Observable<StorageRun[]> {
        let params = new HttpParams().set('sizes', true);
        if (dataset) params = params.set('dataset', dataset);
        return this.http.get<StorageRun[]>(this.baseUrl, { params });
    }

    getRun(runId: string): Observable<StorageRunDetail> {
        return this.http.get<StorageRunDetail>(`${this.baseUrl}/${encodeURIComponent(runId)}`);
    }

    /**
     * A preview or an apply. The reads above are sent again by the app's interceptor; a POST is not.
     * One without an answer at its deadline ends as an error with no status: for an apply, a lost answer.
     */
    cleanupRun(runId: string, body: CleanupRequest): Observable<CleanupResult> {
        const limit = body.dry_run ? DRY_RUN_LIMIT : APPLY_LIMIT;
        return resent(this.http.post<CleanupResult>(`${this.baseUrl}/${encodeURIComponent(runId)}/cleanup`, body).pipe(
            timeout({ first: limit, with: () => throwError(() => ({ message: `no answer in ${limit / 60_000} minutes` })) }),
        ));
    }

    /**
     * Apply confirmed plans one run at a time (the server takes one apply at a
     * time); a refused run does not stop the next. False, and nothing sent,
     * while a batch runs or without steps. One toast sums it up at the end.
     */
    applyBatch(steps: BatchStep[]): boolean {
        if (!steps.length || this.batch()?.running) return false;
        this.batch.set({ running: true, total: steps.length, done: 0, outcomes: [] });
        from(steps).pipe(concatMap(step => this.applyStep(step))).subscribe({
            next: outcome => this.batch.update(b => b && { ...b, done: b.done + 1, outcomes: [...b.outcomes, outcome] }),
            complete: () => {
                this.batch.update(b => b && { ...b, running: false });
                this.toastBatch(this.batch()!.outcomes);
            },
        });
        return true;
    }

    /** Forget a finished batch (its failures were read). */
    dismissBatch(): void {
        if (!this.batch()?.running) this.batch.set(null);
    }

    private applyStep({ body, ...run }: BatchStep): Observable<BatchOutcome> {
        return this.cleanupRun(run.runId, body).pipe(
            map(res => ({
                ...run,
                deleted: res.results.filter(r => r.deleted).length,
                freed: res.bytes_freed,
                failed: res.results.filter(r => !r.deleted)
                    .map(r => ({ name: r.name, error: r.error ?? 'unknown error' })),
                error: null,
            })),
            catchError((err: StorageHttpError) => {
                const lost = answerLost(err?.status);
                return of({ ...run, deleted: 0, freed: 0, failed: [], error: lost ? null : storageErrorText(err), lost });
            }),
        );
    }

    private toastBatch(outcomes: BatchOutcome[]): void {
        const deleted = outcomes.reduce((n, o) => n + o.deleted, 0);
        const freed = outcomes.reduce((n, o) => n + o.freed, 0);
        const sum = `Deleted ${plural(deleted, 'item')}, freed ${formatBytes(freed)}.`;
        const some = (title: string, lines: string[]) => {
            const more = lines.length - TOAST_FAILURES;
            return lines.length
                ? ` ${title}: ${lines.slice(0, TOAST_FAILURES).join('; ')}${more > 0 ? `; and ${more} more` : ''}` : '';
        };
        const trouble = some('Not deleted', failureLines(outcomes)) + some('Not known', lostLines(outcomes));
        if (trouble) this.toast.error(sum + trouble);
        else this.toast.success(sum);
    }

    /** A latent-cache purge of `dataset` answered: the section showing it reloads. */
    notifyLatentPurged(dataset: string): void {
        this.latentPurged.set({ dataset });
    }
}
