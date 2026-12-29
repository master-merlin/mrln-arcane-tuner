import {
    ChangeDetectionStrategy, Component, DestroyRef, OnInit, computed, effect, inject, input, signal, untracked,
} from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { EMPTY, Observable, Subject, catchError, concatMap, from, map, mergeMap, of, switchMap, toArray } from 'rxjs';
import { IcoComponent } from '../../icons/ico.component';
import {
    StorageService, failureLines, lostLines, runRef, storageErrorText, type CleanupRequest, type StorageHttpError,
    type StoragePresetId, type StorageRun, type StorageRunDetail,
} from '../../services/storage.service';
import { ToastService } from '../../services/toast';
import { OverlayStore } from '../../state/overlay.store';
import { formatBytes } from '../../shared/format-bytes';
import { plural } from '../../shared/plural';
import { ModalEmptyComponent } from '../../ui/modal-empty/modal-empty.component';
import {
    blockedReason, confirmText, itemKey, keptText, reconcile, rowsOf, runIdOf, type PlannedRun, type SkippedRun, type StepRow,
} from './checkpoint-cleanup';
import { CheckpointRunCardComponent } from './checkpoint-run-card.component';
import { StorageBreakdownComponent, TONES, type BreakdownSegment } from './storage-breakdown.component';
import { STORAGE_STYLES } from './storage-styles';

/** The server takes four storage requests at once: the list, the details and a delete share them. */
const DETAILS_AT_ONCE = 2;

/** One action's dry runs, in order; a newer action drops the answers still to come. */
interface Ask {
    steps: { run: StorageRun; body: CleanupRequest }[];
    /** Runs left out before any request (in use). */
    skipped: SkippedRun[];
    /** A preset shows its plan in the card first; every other delete goes on to the confirm. */
    then: 'confirm' | 'preview';
}

type Answer = { planned: PlannedRun } | { skipped: SkippedRun; stale: boolean };

/**
 * Checkpoints section of the storage modal: a bar of space per training run
 * and a card per run folder (one per `{lora_name}_{model}` folder, shared by
 * every job writing there) to delete checkpoints one by one, by selection, by
 * run, by retention preset, or all of them.
 *
 * Every delete asks the server for a dry run first and applies only from the
 * confirm, with that dry run's names and token. The confirm modal destroys
 * this component and builds a new one when it closes: the expanded cards and
 * the selection are kept in the modal data, and so is the list until the next
 * one answers; the confirmed deletes run in `StorageService.batch`.
 *
 * An answer changes the screen only while it is the newest of its kind: the
 * list and an action's dry runs drop their predecessor, each run's detail
 * has its own number (`waiting`).
 */
@Component({
    selector: 'app-checkpoints-section',
    standalone: true,
    imports: [IcoComponent, CheckpointRunCardComponent, ModalEmptyComponent, StorageBreakdownComponent],
    changeDetection: ChangeDetectionStrategy.OnPush,
    template: `
        <div class="modal-body">
            @if (listError(); as error) {
                <app-modal-empty icon="AlertTriangle" [message]="'Could not load the training runs: ' + error">
                    <button class="btn sm cp-retry" type="button" data-action="retry-list" (click)="reload()">Retry</button>
                </app-modal-empty>
            } @else if (runs() === null) {
                <div class="ca-empty">Loading runs…</div>
            } @else if (runs()!.length === 0) {
                <app-modal-empty message="No training runs found."/>
            } @else {
                @if (segments().length) {
                    <app-storage-breakdown title="Checkpoints by run" [total]="total()" [segments]="segments()"/>
                }
                @for (r of runs(); track r.run_id; let i = $index) {
                    <app-checkpoint-run-card
                        [run]="r" [tone]="tone(i)" [detail]="details().get(r.run_id) ?? null"
                        [detailError]="detailErrors().get(r.run_id) ?? null" [expanded]="expanded().has(r.run_id)"
                        [selected]="selected()" [busy]="busy()" [refreshing]="refreshing()"
                        [preview]="preview()?.runId === r.run_id ? preview() : null"
                        (toggled)="toggle(r)" (retry)="loadDetail(r.run_id)" (deleteAll)="deleteRun(r)"
                        (deleteRow)="deleteRow(r, $event)" (rowSelect)="select(r, $event.row, $event.on)"
                        (presetPreview)="previewPreset(r, $event)" (presetApply)="confirmPreview()"
                        (presetCancel)="dropDryRuns()"/>
                }
            }
        </div>

        @if (progress(); as p) {
            <div class="cp-status" role="status">{{ p }}</div>
        } @else if (trouble().length) {
            <div class="cp-status cp-failures" role="alert">
                @for (t of trouble(); track t.title) {
                    <div class="cp-failures-head">
                        <app-ico name="AlertTriangle" [size]="13"/> {{ t.title }}
                        @if ($first) {
                            <button class="btn sm ghost" type="button" data-action="dismiss" (click)="dismiss()">Dismiss</button>
                        }
                    </div>
                    @for (line of t.lines; track $index) { <div class="mono">{{ line }}</div> }
                }
            </div>
        }

        <div class="modal-foot">
            <div class="cp-all">
                @if (clearable().length) {
                    <button class="btn danger-out" type="button" data-action="clear-all"
                            [disabled]="busy() || refreshing()" (click)="clearAll()">
                        <app-ico name="Trash2" [size]="13"/> Clear all checkpoints
                    </button>
                }
                @if (refreshing() && !busy()) { <span class="ca-sub" role="status">Refreshing…</span> }
            </div>
            @if (selection().count) {
                <span class="mono ca-sub cp-count">{{ selection().count }} selected · {{ selection().size }}</span>
                <button class="btn danger-out" type="button" data-action="delete-selected"
                        [disabled]="busy()" (click)="deleteSelected()">
                    <app-ico name="Trash2" [size]="13"/> Delete selected
                </button>
            }
            <button class="btn ghost" type="button" (click)="overlay.closeModal()">Close</button>
        </div>
    `,
    styles: [STORAGE_STYLES, `
        /* Sits between the modal-layer shell and .modal-body: keep the flex chain. */
        :host { display: contents; }
        .cp-retry { align-self: center; }
        .cp-all { display: flex; align-items: center; gap: 10px; margin-right: auto; }
        .cp-count { align-self: center; }
        .cp-status {
            flex: none; max-height: 140px; overflow-y: auto; padding: 10px 22px; font-size: 12px;
            border-top: 1px solid var(--color-border-subtle); color: var(--color-text-secondary);
            overflow-wrap: anywhere;
        }
        .cp-failures-head { display: flex; align-items: center; gap: 8px; color: var(--color-danger); font-weight: 600; }
        .cp-failures-head .btn { margin-left: auto; }
    `],
})
export class CheckpointsSectionComponent implements OnInit {
    readonly datasetName = input<string | undefined>(undefined);
    /** Run ids of the cards open, and item keys selected, before a confirm rebuilt the modal (modal data). */
    readonly expandedRuns = input<string[] | undefined>(undefined);
    readonly selectedItems = input<string[] | undefined>(undefined);
    /** The list on screen when a confirm opened. */
    readonly keptRuns = input<StorageRun[] | undefined>(undefined);

    protected overlay = inject(OverlayStore);
    private storage = inject(StorageService);
    private toast = inject(ToastService);
    private destroyRef = inject(DestroyRef);

    protected runs = signal<StorageRun[] | null>(null);
    protected listError = signal<string | null>(null);
    protected details = signal<ReadonlyMap<string, StorageRunDetail>>(new Map());
    protected detailErrors = signal<ReadonlyMap<string, string>>(new Map());
    protected expanded = signal<ReadonlySet<string>>(new Set());
    protected selected = signal<ReadonlySet<string>>(new Set());
    protected preview = signal<PlannedRun | null>(null);
    private checking = signal(false);
    /** The runs an action left alone when it opened no confirm. */
    private refused = signal<SkippedRun[]>([]);

    /** A list answer is still to come. */
    private listing = signal(false);
    /** The list on screen may be out of date. */
    protected refreshing = computed(() => this.listing() && this.runs() !== null);
    protected busy = computed(() => !!this.storage.batch()?.running);
    protected clearable = computed(() => (this.runs() ?? []).filter(r => r.exists && hasItems(r) && !this.blocked(r)));
    protected segments = computed<BreakdownSegment[]>(() => (this.runs() ?? []).flatMap((r, i) =>
        !r.exists || r.bytes === 0 ? [] : [{
            key: r.run_id, name: r.run_name, hint: r.run_dir, tone: this.tone(i), bytes: r.bytes ?? 0,
            size: r.bytes === null ? '—' : formatBytes(r.bytes),
        }]));
    protected total = computed(() => {
        const present = (this.runs() ?? []).filter(r => r.exists);
        const unread = present.filter(r => r.bytes === null).length;
        const sum = formatBytes(present.reduce((n, r) => n + (r.bytes ?? 0), 0));
        return unread ? `${sum} + ${plural(unread, 'run')} not readable` : sum;
    });
    /** Every loaded row with its item keys: not grouped again at each click. */
    private rows = computed(() => [...this.details()].flatMap(([runId, d]) =>
        rowsOf(d.items).map(({ names, bytes }) => ({ runId, names, keys: names.map(name => itemKey(runId, name)), bytes }))));
    /** The checked rows: a two-expert step is one, checked only as a whole. */
    private picked = computed(() => this.rows().filter(r => r.keys.every(key => this.selected().has(key))));
    protected selection = computed(() => {
        const rows = this.picked();
        return { count: rows.length, size: formatBytes(rows.reduce((n, r) => n + (r.bytes ?? 0), 0)) };
    });
    protected progress = computed(() => {
        const batch = this.storage.batch();
        if (batch?.running) return `Deleting ${batch.done} of ${batch.total}…`;
        return this.checking() ? 'Checking what can be deleted…' : null;
    });
    protected trouble = computed(() => {
        const outcomes = this.storage.batch()?.outcomes ?? [];
        return [
            {
                title: 'Not deleted:',
                lines: [...this.refused().map(s => `${s.runDir}: ${s.reason}`), ...failureLines(outcomes)],
            },
            { title: 'Not known:', lines: lostLines(outcomes) },
        ].filter(t => t.lines.length);
    });

    private lists = new Subject<void>();
    private detailQueue = new Subject<{ runId: string; turn: number }>();
    /** Each run whose detail is still to come, with the number of its newest request. */
    private waiting = new Map<string, number>();
    /** Runs whose detail failed for a while (a busy disk, no connection): their ticks wait for a Retry. */
    private unread = new Set<string>();
    private turn = 0;
    private asks = new Subject<Ask | null>();
    private seenBatch = this.storage.batch();

    constructor() {
        this.lists.pipe(
            switchMap(() => this.storage.listRuns(this.datasetName()).pipe(
                map(runs => ({ runs, error: null })),
                catchError((err: StorageHttpError) => of({ runs: null, error: storageErrorText(err) })),
            )),
            takeUntilDestroyed(this.destroyRef),
        ).subscribe(({ runs, error }) => this.showList(runs, error));
        this.detailQueue.pipe(
            mergeMap(({ runId, turn }) => this.fetchDetail(runId, turn), DETAILS_AT_ONCE),
            takeUntilDestroyed(this.destroyRef),
        ).subscribe();
        this.asks.pipe(
            switchMap(ask => (ask ? this.dryRuns(ask) : EMPTY)),
            takeUntilDestroyed(this.destroyRef),
        ).subscribe(({ ask, answers }) => this.showAnswers(ask, answers));
        effect(() => {
            const batch = this.storage.batch();
            // Not at each run of a batch: once, at its end.
            if (!batch || batch.running || batch === this.seenBatch) return;
            this.seenBatch = batch;
            untracked(() => this.reload());
        });
    }

    ngOnInit(): void {
        this.expanded.set(new Set(this.expandedRuns() ?? []));
        this.selected.set(new Set(this.selectedItems() ?? []));
        // A batch that has ended made the kept list wrong (every action forgets the batch before it).
        this.runs.set((this.seenBatch?.running !== false && this.keptRuns()) || null);
        // The end of a running batch reloads: a scan before it would be thrown away.
        if (this.runs() && this.busy()) this.listing.set(true);
        else this.reload();
    }

    /** Load the list again, and the detail of every run expanded or selected in. */
    protected reload(): void {
        this.dropDryRuns();
        this.waiting.clear();
        this.unread.clear();
        const needed = new Set([...this.expanded(), ...[...this.selected()].map(runIdOf)]);
        this.details.update(d => new Map([...d].filter(([runId]) => needed.has(runId))));
        this.detailErrors.set(new Map());
        this.listError.set(null);
        // Both before either answers: a selected item is dropped only by an answer.
        this.listing.set(true);
        needed.forEach(runId => this.loadDetail(runId));
        this.lists.next();
    }

    private showList(runs: StorageRun[] | null, error: string | null): void {
        this.listing.set(false);
        if (this.keptRuns()) this.overlay.patchModalData({ keptRuns: undefined });
        this.runs.set(runs);
        this.listError.set(error);
        this.settle();
    }

    protected loadDetail(runId: string): void {
        const turn = ++this.turn;
        this.waiting.set(runId, turn);
        this.unread.delete(runId);
        this.detailErrors.update(errors => without(errors, runId));
        this.detailQueue.next({ runId, turn });
    }

    private fetchDetail(runId: string, turn: number): Observable<void> {
        const current = () => this.waiting.get(runId) === turn;
        if (!current()) return EMPTY;
        return this.storage.getRun(runId).pipe(
            map(detail => ({ detail, error: '', gone: false })),
            catchError((err: StorageHttpError) => of({ detail: null, error: storageErrorText(err), gone: refusedNow(err) })),
            map(({ detail, error, gone }) => {
                if (!current()) return;
                this.waiting.delete(runId);
                if (detail) {
                    this.details.update(d => new Map(d).set(runId, detail));
                } else {
                    if (!gone) this.unread.add(runId);
                    this.details.update(d => without(d, runId));
                    this.detailErrors.update(errors => new Map(errors).set(runId, error));
                }
                this.settle();
            }),
        );
    }

    /** Drop every selected item the newest answers no longer let go; one whose detail is to come, or can be asked again, waits. */
    private settle(): void {
        const runs = this.runs();
        if (this.listing() || !runs || !this.selected().size) return;
        this.setSelected([...reconcile(this.selected(), runs, this.details(), new Set([...this.waiting.keys(), ...this.unread]))]);
    }

    private setSelected(keys: string[]): void {
        if (keys.length === this.selected().size && keys.every(key => this.selected().has(key))) return;
        this.selected.set(new Set(keys));
        this.overlay.patchModalData({ selectedItems: keys });
    }

    protected toggle(run: StorageRun): void {
        const id = run.run_id;
        const open = new Set(this.expanded());
        if (!open.delete(id)) {
            open.add(id);
            if (!this.details().has(id) && !this.waiting.has(id)) this.loadDetail(id);
        }
        this.expanded.set(open);
        this.overlay.patchModalData({ expandedRuns: [...open] });
    }

    protected select(run: StorageRun, row: StepRow, on: boolean): void {
        // A dry run on its way would confirm the selection as it was.
        this.dropDryRuns();
        const keys = new Set(this.selected());
        for (const name of row.names) {
            if (on) keys.add(itemKey(run.run_id, name));
            else keys.delete(itemKey(run.run_id, name));
        }
        this.setSelected([...keys]);
    }

    protected deleteRow(run: StorageRun, row: StepRow): void {
        this.ask([{ run, body: { preset: 'delete_selected', names: row.names, dry_run: true } }]);
    }

    protected deleteSelected(): void {
        this.ask((this.runs() ?? []).flatMap(run => {
            const names = this.picked().filter(r => r.runId === run.run_id).flatMap(r => r.names);
            const body: CleanupRequest = { preset: 'delete_selected', names, dry_run: true };
            return names.length ? [{ run, body }] : [];
        }), this.unreadTicks());
    }

    /** The runs with ticks but no loaded rows: a delete of the selection says that it leaves them out. */
    private unreadTicks(): SkippedRun[] {
        const ticked = new Set([...this.selected()].map(runIdOf));
        return (this.runs() ?? []).filter(r => ticked.has(r.run_id) && !this.details().has(r.run_id)).map(r => {
            const error = this.detailErrors().get(r.run_id);
            const why = error ? `could not be loaded (${error})` : 'are still loading';
            return { ...runRef(r), reason: `its selected checkpoints ${why}` };
        });
    }

    protected deleteRun(run: StorageRun): void {
        this.ask([{ run, body: { preset: 'delete_all', dry_run: true } }]);
    }

    /** What the run's card shows. */
    private blocked(run: StorageRun): string | null {
        return blockedReason(run, this.details().get(run.run_id));
    }

    protected clearAll(): void {
        this.ask(
            this.clearable().map(run => ({ run, body: { preset: 'delete_all', dry_run: true } })),
            // No size: its folder could not be listed, so its zero counts prove nothing.
            (this.runs() ?? []).filter(r => r.exists && (hasItems(r) || r.bytes === null))
                .flatMap(r => { const reason = this.blocked(r); return reason ? [{ ...runRef(r), reason }] : []; }),
        );
    }

    protected previewPreset(run: StorageRun, { preset, everyN }: { preset: StoragePresetId; everyN: number | null }): void {
        const body: CleanupRequest = { preset, ...(everyN === null ? {} : { every_n: everyN }), dry_run: true };
        this.ask([{ run, body }], [], 'preview');
    }

    private ask(steps: Ask['steps'], skipped: SkippedRun[] = [], then: Ask['then'] = 'confirm'): void {
        this.dismiss();
        this.preview.set(null);
        this.checking.set(true);
        this.asks.next({ steps, skipped, then });
    }

    /** Forget the shown preview and any dry run still to answer. */
    protected dropDryRuns(): void {
        this.preview.set(null);
        this.checking.set(false);
        this.asks.next(null);
    }

    private dryRuns(ask: Ask): Observable<{ ask: Ask; answers: Answer[] }> {
        return from(ask.steps).pipe(
            concatMap(({ run, body }) => {
                const ref = runRef(run);
                return this.storage.cleanupRun(run.run_id, body).pipe(
                    map((plan): Answer => ({ planned: { ...ref, body, plan } })),
                    catchError((err: StorageHttpError) => of<Answer>({
                        skipped: { ...ref, reason: storageErrorText(err) },
                        stale: refusedNow(err),
                    })),
                );
            }),
            toArray(),
            map(answers => ({ ask, answers })),
        );
    }

    private showAnswers(ask: Ask, answers: Answer[]): void {
        this.checking.set(false);
        const planned = answers.flatMap(a => ('planned' in a ? [a.planned] : []));
        if (ask.then === 'preview' && planned.length) {
            this.preview.set(planned[0]);
            return;
        }
        const skipped = [...ask.skipped, ...answers.flatMap(a => ('skipped' in a ? [a.skipped] : []))];
        const plans: PlannedRun[] = [];
        for (const p of planned) {
            const reason = p.plan.blocked ?? (p.plan.delete.length ? null : keptText(p));
            if (reason) skipped.push({ ...p, reason });
            else if (p.plan.delete.length) plans.push(p);
        }
        if (plans.length) {
            this.confirm(plans, skipped);
            return;
        }
        // The server knows a run this list doesn't: show what it is now.
        if (answers.some(a => 'stale' in a && a.stale)) this.reload();
        this.refused.set(skipped);
        if (!skipped.length) this.toast.info('Nothing to delete.');
    }

    protected confirmPreview(): void {
        const planned = this.preview();
        if (planned) this.confirm([planned], []);
    }

    private confirm(plans: PlannedRun[], skipped: SkippedRun[]): void {
        const steps = plans.map(({ body, plan, ...ref }) => ({
            ...ref,
            body: {
                ...body, dry_run: false, confirm_delete: plan.delete.map(d => d.name), plan_token: plan.plan_token,
            },
        }));
        this.overlay.patchModalData({ keptRuns: this.runs() ?? undefined });
        this.overlay.openModal('confirm', {
            title: 'Delete checkpoints?',
            message: confirmText(plans, skipped),
            confirmLabel: 'Delete',
            destructive: true,
            // This instance is gone by then: only root services from here on.
            onConfirm: () => {
                if (!this.storage.applyBatch(steps)) {
                    this.toast.error('Another delete is still running; try again when it ends.');
                }
            },
        });
    }

    protected dismiss(): void {
        this.refused.set([]);
        this.storage.dismissBatch();
    }

    protected tone(index: number): string {
        return TONES[index % TONES.length];
    }
}

function hasItems(run: StorageRun): boolean {
    return run.state_count + run.weights_count > 0;
}

/** The server knows better than this list: the run is gone or no longer as shown. */
function refusedNow(err: StorageHttpError): boolean {
    return err?.status === 404 || err?.status === 409;
}

function without<V>(entries: ReadonlyMap<string, V>, key: string): Map<string, V> {
    const out = new Map(entries);
    out.delete(key);
    return out;
}
