import {
    ChangeDetectionStrategy, Component, DestroyRef, OnInit, computed, effect, inject, input, signal, untracked,
} from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { EMPTY, Observable, Subject, catchError, map, switchMap } from 'rxjs';
import { IcoComponent } from '../../icons/ico.component';
import {
    StorageService, type CleanupRequest, type CleanupResult, type StoragePresetId, type StorageRun,
    type StorageRunDetail,
} from '../../services/storage.service';
import { ToastService } from '../../services/toast';
import { OverlayStore } from '../../state/overlay.store';
import { formatBytes } from '../../shared/format-bytes';
import { FormatBytesPipe } from '../../shared/format-bytes.pipe';

const PRESET_LABELS: Record<StoragePresetId, string> = {
    keep_last: 'Keep only the last checkpoint',
    keep_weights_last_state: 'Keep all weights, only the last resume state',
    keep_final: 'Keep final only',
    delete_all: 'Delete all checkpoints',
    keep_every_nth: 'Keep every Nth checkpoint',
    keep_best_validation: 'Keep the best by validation score',
};

type HttpError = { status?: number; error?: { detail?: unknown }; message?: string };

/** One request through the single switchMap: a newer one drops an older answer. */
type Req =
    | { kind: 'detail'; runId: string }
    | { kind: 'preview'; runId: string; body: CleanupRequest }
    | { kind: 'cancel' };

function errorText(err: HttpError): string {
    const detail = err?.error?.detail;
    return typeof detail === 'string' ? detail : (err?.message ?? 'unknown error');
}

/**
 * Checkpoints section of the storage modal: training run folders (one per
 * `{lora_name}_{model}` folder, shared by every job writing there), their
 * checkpoint folders and step weights, and preset cleanup after a preview.
 *
 * A run is addressed by its run id and shown with its folder path and job
 * ids: two runs of one name under different output roots stay apart.
 *
 * The confirm modal destroys this component and builds a new one when it
 * closes, so the open run is kept in the modal data (`runId`) and the
 * apply's answer arrives through `StorageService.applied`.
 */
@Component({
    selector: 'app-checkpoints-section',
    standalone: true,
    imports: [IcoComponent, FormatBytesPipe],
    changeDetection: ChangeDetectionStrategy.OnPush,
    template: `
        <div class="modal-body">
            @if (!detail()) {
                @if (runs() === null) {
                    <div class="cp-empty">Loading runs…</div>
                } @else if (runs()!.length === 0) {
                    <div class="cp-empty"><app-ico name="Info" [size]="20"/> No training runs found.</div>
                } @else {
                    <table class="cp-table">
                        <thead><tr><th>Run</th><th>Model</th><th>Jobs</th><th>Saves</th><th></th></tr></thead>
                        <tbody>
                            @for (r of runs(); track r.run_id) {
                                <tr class="cp-row" (click)="openRun(r.run_id)">
                                    <td class="mono">{{ r.run_name }}<div class="cp-sub cp-path">{{ r.run_dir }}</div></td>
                                    <td class="mono">{{ r.definition_id }}</td>
                                    <td class="mono cp-sub">{{ jobIds(r) }}</td>
                                    <td>{{ r.exists ? r.state_count + ' states · ' + r.weights_count + ' weights' : 'folder missing' }}</td>
                                    <td>@if (r.blocked) { <span class="chip warning" [attr.title]="r.blocked">in use</span> }</td>
                                </tr>
                            }
                        </tbody>
                    </table>
                }
            } @else {
                @let d = detail()!;
                <div class="cp-head">
                    <button class="btn sm ghost" type="button" (click)="closeRun()">← All runs</button>
                    <span class="mono">{{ d.run_name }}</span>
                    <span class="mono cp-sub cp-path">{{ d.run_dir }}</span>
                    <span class="mono cp-sub">{{ d.bytes | formatBytes }}</span>
                </div>
                @if (d.blocked) {
                    <div class="cp-blocked"><app-ico name="Info" [size]="13"/> {{ d.blocked }}</div>
                }
                @if (d.items.length === 0) {
                    <div class="cp-empty">No checkpoints in this run folder.</div>
                } @else {
                    <table class="cp-table">
                        <thead><tr><th>Name</th><th>Kind</th><th>Size</th><th>Validation</th><th></th></tr></thead>
                        <tbody>
                            @for (i of d.items; track i.name) {
                                <tr [class.cp-doomed]="doomed().has(i.name)">
                                    <td class="mono">{{ i.name }}</td>
                                    <td>{{ i.kind === 'state' ? 'resume state' : 'weights' }}</td>
                                    <td class="mono">{{ i.link || i.problem ? '—' : (i.bytes | formatBytes) }}</td>
                                    <td class="mono">{{ i.score !== null ? i.score + ' @ ' + i.score_step : '' }}</td>
                                    <td>
                                        @if (i.resume) { <span class="chip success">resume</span> }
                                        @if (i.link) { <span class="chip warning">link</span> }
                                        @if (i.problem) { <span class="chip warning" [attr.title]="i.problem">{{ i.problem }}</span> }
                                    </td>
                                </tr>
                            }
                        </tbody>
                    </table>
                    <div class="cp-controls">
                        <select class="input" [value]="preset()" (change)="setPreset($any($event.target).value)">
                            @for (p of d.presets; track p.id) {
                                <option [value]="p.id" [disabled]="!p.available" [attr.title]="p.reason">{{ label(p.id) }}</option>
                            }
                        </select>
                        @if (preset() === 'keep_every_nth') {
                            <label class="cp-sub">N <input class="input cp-n" type="number" min="2" max="1000"
                                   [value]="everyN()" (change)="setEveryN($any($event.target))"></label>
                        }
                        <button class="btn sm" type="button" data-action="preview"
                                [disabled]="!!d.blocked || !presetAvailable()" (click)="preview()">Preview</button>
                    </div>
                    @if (plan(); as p) {
                        <div class="cp-preview">
                            @if (p.blocked) {
                                <div class="cp-blocked"><app-ico name="Info" [size]="13"/> {{ p.blocked }}</div>
                            }
                            @if (p.delete.length === 0) {
                                Nothing to delete with this preset.
                            } @else {
                                <div>Deletes {{ p.delete.length }} item{{ p.delete.length === 1 ? '' : 's' }}. Frees {{ p.bytes_freed | formatBytes }}</div>
                                <div class="mono cp-sub">{{ deleteNames(p) }}</div>
                            }
                            @if (keptForAReason(p).length) {
                                <div class="cp-kept cp-sub">Kept:
                                    @for (k of keptForAReason(p); track k.name) {
                                        <div class="mono">{{ k.name }} — {{ k.reason }}</div>
                                    }
                                </div>
                            }
                        </div>
                    }
                }
            }
        </div>

        <div class="modal-foot">
            @if (plan()?.delete?.length && !plan()?.blocked && !detail()?.blocked) {
                <button class="btn danger-out" type="button" data-action="delete"
                        style="margin-right: auto;" (click)="confirmDelete()">
                    <app-ico name="Trash2" [size]="13"/> Delete
                </button>
            }
            <button class="btn ghost" type="button" (click)="overlay.closeModal()">Close</button>
        </div>
    `,
    styles: [`
        /* Sits between the modal-layer shell and .modal-body: keep the flex chain. */
        :host { display: contents; }
        .cp-empty { display: flex; align-items: center; gap: 10px; padding: 28px; justify-content: center;
                    color: var(--color-text-muted); font-size: 13px; }
        .cp-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-bottom: 12px; }
        .cp-table th { text-align: left; font-weight: 600; color: var(--color-text-muted); padding: 4px 6px; }
        .cp-table td { padding: 4px 6px; border-top: 1px solid var(--color-border-subtle); }
        .cp-row { cursor: pointer; }
        .cp-row:hover { background: var(--color-surface-mid); }
        .cp-doomed td { color: var(--color-danger); text-decoration: line-through; }
        .cp-head { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
        .cp-sub { font-size: 11px; color: var(--color-text-muted); }
        .cp-path { overflow-wrap: anywhere; }
        .cp-blocked { display: flex; align-items: center; gap: 8px; padding: 8px 10px; margin-bottom: 10px;
                      border: 1px solid var(--color-warning); border-radius: 4px; font-size: 12px; }
        .cp-controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
        .cp-controls select { flex: 1; min-width: 220px; }
        .cp-n { width: 70px; }
        .cp-preview { margin-top: 10px; font-size: 12px; display: flex; flex-direction: column; gap: 4px; }
    `],
})
export class CheckpointsSectionComponent implements OnInit {
    readonly datasetName = input<string | undefined>(undefined);
    /** The run open before a confirm rebuilt the modal (modal data `runId`). */
    readonly runId = input<string | undefined>(undefined);

    protected overlay = inject(OverlayStore);
    private storage = inject(StorageService);
    private toast = inject(ToastService);
    private destroyRef = inject(DestroyRef);

    protected runs = signal<StorageRun[] | null>(null);
    protected detail = signal<StorageRunDetail | null>(null);
    protected preset = signal<StoragePresetId>('keep_last');
    protected everyN = signal(2);
    protected plan = signal<CleanupResult | null>(null);
    protected doomed = computed(() => new Set((this.plan()?.delete ?? []).map(d => d.name)));
    protected presetAvailable = computed(
        () => !!this.detail()?.presets.find(p => p.id === this.preset() && p.available),
    );

    private openId: string | null = null;
    private requests = new Subject<Req>();
    private seenApplied = this.storage.applied();

    constructor() {
        this.requests.pipe(
            switchMap(req => this.send(req)),
            takeUntilDestroyed(this.destroyRef),
        ).subscribe(({ req, res }) => {
            if (req.kind === 'detail') this.showDetail(res as StorageRunDetail);
            else if (req.kind === 'preview') this.plan.set(res as CleanupResult);
        });
        effect(() => {
            const applied = this.storage.applied();
            if (!applied || applied === this.seenApplied) return;
            this.seenApplied = applied;
            // The list always; the open run only when it is the applied one:
            // reopening another run would drop its preview.
            untracked(() => {
                this.loadRuns();
                if (this.openId && this.openId === applied.runId) this.openRun(this.openId);
            });
        });
    }

    ngOnInit(): void {
        this.loadRuns();
        const runId = this.runId();
        if (runId) this.openRun(runId);
    }

    private send(req: Req): Observable<{ req: Req; res: unknown }> {
        if (req.kind === 'cancel') return EMPTY;
        const call: Observable<unknown> = req.kind === 'detail'
            ? this.storage.getRun(req.runId)
            : this.storage.cleanupRun(req.runId, req.body);
        return call.pipe(
            map(res => ({ req, res })),
            catchError((err: HttpError) => {
                const what = req.kind === 'detail' ? 'Failed to load the run' : 'Preview failed';
                this.toast.error(`${what}: ${errorText(err)}`);
                return EMPTY;
            }),
        );
    }

    private loadRuns(): void {
        this.storage.listRuns(this.datasetName()).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
            next: runs => this.runs.set(runs),
            error: (err: HttpError) => {
                this.runs.set([]);
                this.toast.error('Failed to load runs: ' + errorText(err));
            },
        });
    }

    private showDetail(d: StorageRunDetail): void {
        this.detail.set(d);
        const current = d.presets.find(p => p.id === this.preset() && p.available);
        if (!current) {
            const first = d.presets.find(p => p.available);
            if (first) this.preset.set(first.id);
        }
    }

    protected openRun(runId: string): void {
        this.openId = runId;
        this.plan.set(null);
        this.overlay.patchModalData({ runId });
        this.requests.next({ kind: 'detail', runId });
    }

    protected closeRun(): void {
        this.openId = null;
        this.detail.set(null);
        this.plan.set(null);
        this.overlay.patchModalData({ runId: undefined });
        this.requests.next({ kind: 'cancel' });
    }

    protected setPreset(id: StoragePresetId): void {
        this.preset.set(id);
        this.clearPlan();
    }

    protected setEveryN(input: HTMLInputElement): void {
        const n = +input.value;
        this.everyN.set(Number.isFinite(n) ? Math.min(1000, Math.max(2, Math.round(n))) : 2);
        // An unchanged signal re-renders nothing: the input would keep the raw text.
        input.value = String(this.everyN());
        this.clearPlan();
    }

    private clearPlan(): void {
        this.plan.set(null);
        this.requests.next({ kind: 'cancel' });
    }

    private body(): CleanupRequest {
        return {
            preset: this.preset(),
            every_n: this.preset() === 'keep_every_nth' ? this.everyN() : null,
            dry_run: true,
        };
    }

    protected preview(): void {
        if (!this.openId) return;
        this.plan.set(null);
        this.requests.next({ kind: 'preview', runId: this.openId, body: this.body() });
    }

    protected confirmDelete(): void {
        const plan = this.plan();
        const runId = this.openId;
        const runDir = this.detail()?.run_dir ?? '';
        if (!plan || !runId) return;
        const body: CleanupRequest = {
            ...this.body(),
            dry_run: false,
            confirm_delete: plan.delete.map(d => d.name),
            plan_token: plan.plan_token,
        };
        const n = plan.delete.length;
        this.overlay.openModal('confirm', {
            title: 'Delete checkpoints?',
            message: `${n} item${n === 1 ? '' : 's'} (${formatBytes(plan.bytes_freed)}) in ${runDir} `
                + 'will be deleted. This cannot be undone.',
            confirmLabel: 'Delete',
            destructive: true,
            onConfirm: () => this.apply(runId, body),
        });
    }

    /** Runs from the confirm's callback: this instance may be gone by then. */
    private apply(runId: string, body: CleanupRequest): void {
        this.storage.apply(runId, body).subscribe({
            next: res => {
                const done = res.results.filter(r => r.deleted).length;
                this.toast.success(`Deleted ${done} item${done === 1 ? '' : 's'}, freed ${formatBytes(res.bytes_freed)}.`);
                const failed = res.results.find(r => !r.deleted);
                if (failed) this.toast.error(`Could not delete ${failed.name}: ${failed.error ?? 'unknown error'}`);
            },
            error: (err: HttpError) => {
                this.plan.set(null);
                this.toast.error('Delete refused: ' + errorText(err));
            },
        });
    }

    protected label(id: StoragePresetId): string {
        return PRESET_LABELS[id] ?? id;
    }

    protected deleteNames(p: CleanupResult): string {
        return p.delete.map(d => d.name).join(', ');
    }

    /** Kept items whose reason is more than the preset's choice (resume, link, a problem). */
    protected keptForAReason(p: CleanupResult): { name: string; reason: string }[] {
        return p.keep.filter(k => k.reason !== 'preset');
    }

    protected jobIds(r: StorageRun): string {
        return r.jobs.map(j => j.id).join(', ');
    }
}
