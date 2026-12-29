import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { IcoComponent } from '../../icons/ico.component';
import type {
    CleanupResult, StoragePresetId, StorageRun, StorageRunDetail,
} from '../../services/storage.service';
import { formatBytes } from '../../shared/format-bytes';
import { groupItems, itemKey, keptForAReason, type StepRow } from './checkpoint-cleanup';
import { toneColor } from './storage-breakdown.component';

const PRESET_LABELS: Record<StoragePresetId, string> = {
    keep_last: 'Keep only the last checkpoint',
    keep_weights_last_state: 'Keep all weights, only the last resume state',
    keep_final: 'Keep final only',
    delete_all: 'Delete all checkpoints',
    keep_every_nth: 'Keep every Nth checkpoint',
    keep_best_validation: 'Keep the best by validation score',
};

const EVERY_N_MIN = 2;
const EVERY_N_MAX = 1000;

/**
 * One training run in the storage modal: its head (name, model, folder, size,
 * Delete all) and, expanded, its checkpoints by step with a checkbox and a
 * delete button each, and the retention presets.
 *
 * It only shows and asks: the section owns every request, the selection and
 * the confirm. A run in use, or `busy`, leaves nothing to press but the toggle.
 */
@Component({
    selector: 'app-checkpoint-run-card',
    standalone: true,
    imports: [IcoComponent],
    changeDetection: ChangeDetectionStrategy.OnPush,
    template: `
        <div class="card ca-model">
            <div class="card-head">
                @if (run().exists) {
                    <button class="cp-toggle" type="button" data-action="toggle"
                            [attr.aria-expanded]="expanded()" [attr.aria-controls]="bodyId()"
                            (click)="toggled.emit()">
                        <app-ico [name]="expanded() ? 'ChevronDown' : 'ChevronRight'" [size]="16"/>
                        <span class="ca-legend-dot" [style.background]="color()"></span>
                        <span class="cp-title">{{ run().run_name }}</span>
                    </button>
                } @else {
                    <div class="cp-toggle">
                        <span class="ca-legend-dot" [style.background]="color()"></span>
                        <span class="cp-title">{{ run().run_name }}</span>
                    </div>
                }
                <div class="ca-head-right">
                    @if (run().exists) {
                        @if (blocked()) { <span class="chip warning">in use</span> }
                        <span class="mono ca-sub cp-size">{{ size(run().bytes) }}</span>
                        <button class="btn sm danger-out" type="button" data-action="delete-all"
                                [disabled]="off() || !hasItems()" (click)="deleteAll.emit()">
                            <app-ico name="Trash2" [size]="12"/> Delete all
                        </button>
                    } @else {
                        <span class="chip warning">folder missing</span>
                    }
                </div>
            </div>
            <div class="cp-meta mono ca-sub">
                <span>{{ run().definition_id }}</span>
                <span class="cp-path">{{ run().run_dir }}</span>
                <span>{{ jobIds() }}</span>
            </div>
            @if (blocked(); as reason) {
                <div class="cp-blocked"><app-ico name="Info" [size]="13"/> {{ reason }}</div>
            }
            @if (expanded() && run().exists) {
                <div class="card-body ca-versions" [id]="bodyId()">
                    @if (detailError(); as error) {
                        <div class="cp-note">
                            <app-ico name="AlertTriangle" [size]="14"/> Could not load the checkpoints: {{ error }}
                            <button class="btn sm" type="button" data-action="retry" (click)="retry.emit()">Retry</button>
                        </div>
                    } @else if (!detail()) {
                        <div class="cp-note">Loading checkpoints…</div>
                    } @else if (groups().length === 0) {
                        <div class="cp-note">No checkpoints in this run folder.</div>
                    } @else {
                        <div>
                            <div class="cp-presets">
                                @for (p of presets(); track p.id) {
                                    <button class="btn sm" type="button" [attr.data-preset]="p.id"
                                            [disabled]="off() || !p.available" [attr.title]="p.reason"
                                            [attr.aria-pressed]="!!preview() && asked() === p.id"
                                            (click)="ask(p.id)">{{ label(p.id) }}</button>
                                    @if (p.id === 'keep_every_nth') {
                                        <label class="ca-sub">N
                                            <input class="input cp-n" type="number" min="2" max="1000" [disabled]="off()"
                                                   [value]="everyN()" (change)="setEveryN($any($event.target))">
                                        </label>
                                    }
                                }
                            </div>
                            @if (preview(); as p) {
                                <div class="cp-preview">
                                    @if (p.blocked) {
                                        <div class="cp-warn">{{ p.blocked }}</div>
                                    } @else if (p.delete.length === 0) {
                                        <div>Nothing to delete with this preset.</div>
                                    } @else {
                                        <div class="cp-preview-line">
                                            <span>Deletes {{ p.delete.length }} item{{ p.delete.length === 1 ? '' : 's' }}. Frees {{ size(p.bytes_freed) }}</span>
                                            <button class="btn sm danger-out" type="button" data-action="apply"
                                                    [disabled]="off()" (click)="presetApply.emit()">
                                                <app-ico name="Trash2" [size]="12"/> Delete
                                            </button>
                                            <button class="btn sm ghost" type="button" data-action="cancel-preview"
                                                    (click)="presetCancel.emit()">Cancel</button>
                                        </div>
                                    }
                                    @if (kept().length) {
                                        <div class="cp-kept ca-sub">Kept:
                                            @for (k of kept(); track k.name) {
                                                <div class="mono">{{ k.name }} — {{ k.reason }}</div>
                                            }
                                        </div>
                                    }
                                </div>
                            }
                        </div>
                        @for (g of groups(); track g.label) {
                            <div class="ca-version">
                                <div class="ca-version-head">
                                    <span class="ca-ver-tag">{{ g.label }}</span>
                                    @if (g.score; as s) {
                                        <span class="mono ca-sub">validation {{ s.value }} @ {{ s.step }}</span>
                                    }
                                </div>
                                @for (r of g.rows; track r.key) {
                                    <div class="cp-item" [class.cp-doomed]="isDoomed(r)">
                                        @if (r.held) {
                                            <span class="cp-nobox"></span>
                                        } @else {
                                            <input class="cp-box" type="checkbox" [checked]="isSelected(r)" [disabled]="off()"
                                                   [attr.aria-label]="'Select ' + r.names.join(', ')"
                                                   (change)="rowSelect.emit({ row: r, on: $any($event.target).checked })">
                                        }
                                        <span class="mono cp-name">
                                            @for (name of r.names; track name) { <span>{{ name }}</span> }
                                        </span>
                                        <span class="ca-sub cp-kind">{{ r.kind === 'state' ? 'resume state' : 'weights' }}</span>
                                        @if (r.resume) {
                                            <span class="chip success" title="Training resumes from this state">resume</span>
                                        }
                                        @if (r.held) { <span class="chip warning cp-why">{{ r.held }}</span> }
                                        <span class="mono ca-sub cp-size">{{ size(r.bytes) }}</span>
                                        @if (!r.held) {
                                            <button class="btn sm danger-out" type="button" data-action="delete-row"
                                                    [disabled]="off()" [attr.aria-label]="'Delete ' + r.names.join(', ')"
                                                    (click)="deleteRow.emit(r)">
                                                <app-ico name="Trash2" [size]="12"/> Delete
                                            </button>
                                        }
                                    </div>
                                }
                            </div>
                        }
                    }
                </div>
            }
        </div>
    `,
    styles: [`
        :host { display: block; }
        .card { margin-bottom: 14px; }
        .card-head { gap: 12px; }
        .ca-sub { font-size: 11px; }
        .ca-legend-dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
        .ca-head-right { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
        .ca-versions { display: flex; flex-direction: column; gap: 12px; }
        .ca-version { border-left: 2px solid var(--color-border-default); padding-left: 12px; }
        .ca-version-head { display: flex; align-items: center; gap: 10px; margin-bottom: 7px; }
        .ca-ver-tag {
            font-size: 10px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
            color: var(--color-brand-light); font-family: var(--font-mono);
        }
        .cp-toggle {
            display: flex; align-items: center; gap: 7px; flex: 1; min-width: 0; padding: 0; border: 0;
            background: none; color: var(--color-text-secondary); font: 600 12px var(--font-mono); text-align: left;
        }
        button.cp-toggle { cursor: pointer; }
        button.cp-toggle:hover { color: var(--color-text-primary); }
        .cp-title { overflow-wrap: anywhere; }
        .cp-meta { display: flex; flex-wrap: wrap; gap: 4px 14px; padding: 8px 16px; color: var(--color-text-muted); }
        .cp-path { overflow-wrap: anywhere; }
        .cp-blocked {
            display: flex; align-items: center; gap: 8px; padding: 8px 10px; margin: 0 16px 12px;
            border: 1px solid var(--color-warning); border-radius: 4px; font-size: 12px;
        }
        .cp-note { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--color-text-muted); }
        .cp-warn { color: var(--color-warning); }
        .cp-presets { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
        .cp-presets .btn[aria-pressed="true"] { border-color: var(--color-brand); }
        .cp-n { width: 70px; }
        .cp-preview { margin-top: 10px; font-size: 12px; display: flex; flex-direction: column; gap: 4px; }
        .cp-preview-line { display: flex; align-items: center; gap: 10px; }
        .cp-item { display: flex; align-items: center; gap: 10px; padding: 4px 0; font-size: 12px; }
        .cp-item + .cp-item { border-top: 1px solid var(--color-border-subtle); }
        .cp-box, .cp-nobox { width: 15px; height: 15px; flex-shrink: 0; }
        .cp-box { accent-color: var(--color-brand); cursor: pointer; }
        .cp-box:disabled { cursor: not-allowed; }
        .cp-name { display: flex; flex-direction: column; min-width: 0; overflow-wrap: anywhere; }
        .cp-kind { color: var(--color-text-muted); white-space: nowrap; }
        .cp-why { white-space: normal; overflow-wrap: anywhere; }
        .cp-item .cp-size { margin-left: auto; white-space: nowrap; }
        .cp-doomed .cp-name { color: var(--color-danger); text-decoration: line-through; }
    `],
})
export class CheckpointRunCardComponent {
    readonly run = input.required<StorageRun>();
    readonly tone = input.required<string>();
    readonly detail = input<StorageRunDetail | null>(null);
    readonly detailError = input<string | null>(null);
    readonly expanded = input(false);
    /** Selected item keys (`itemKey`), of every run. */
    readonly selected = input<ReadonlySet<string>>(new Set<string>());
    readonly busy = input(false);
    readonly preview = input<CleanupResult | null>(null);

    // Not `toggle` and `select`: those are DOM events too, and the number
    // field's native `select` would reach the listener.
    readonly toggled = output<void>();
    readonly deleteAll = output<void>();
    readonly deleteRow = output<StepRow>();
    readonly rowSelect = output<{ row: StepRow; on: boolean }>();
    readonly presetPreview = output<{ preset: StoragePresetId; everyN: number | null }>();
    readonly presetApply = output<void>();
    readonly presetCancel = output<void>();
    readonly retry = output<void>();

    protected everyN = signal(EVERY_N_MIN);
    /** The preset whose preview is shown. */
    protected asked = signal<StoragePresetId | null>(null);

    protected blocked = computed(() => this.run().blocked ?? this.detail()?.blocked ?? null);
    protected off = computed(() => this.busy() || !!this.blocked());
    protected hasItems = computed(() => this.run().state_count + this.run().weights_count > 0);
    protected bodyId = computed(() => `cp-run-${this.run().run_id}`);
    protected color = computed(() => toneColor(this.tone()));
    protected jobIds = computed(() => this.run().jobs.map(j => j.id).join(', '));
    protected groups = computed(() => groupItems(this.detail()?.items ?? []));
    /** Deleting everything is the head's button. */
    protected presets = computed(() => (this.detail()?.presets ?? []).filter(p => p.id !== 'delete_all'));
    protected kept = computed(() => {
        const plan = this.preview();
        return plan ? keptForAReason(plan) : [];
    });
    private doomed = computed(() => new Set(this.preview()?.delete.map(d => d.name)));

    protected ask(preset: StoragePresetId): void {
        this.asked.set(preset);
        this.presetPreview.emit({ preset, everyN: preset === 'keep_every_nth' ? this.everyN() : null });
    }

    protected setEveryN(field: HTMLInputElement): void {
        const n = Math.round(+field.value);
        this.everyN.set(Number.isFinite(n) ? Math.min(EVERY_N_MAX, Math.max(EVERY_N_MIN, n)) : EVERY_N_MIN);
        // An unchanged signal re-renders nothing: the field would keep the raw text.
        field.value = String(this.everyN());
        this.presetCancel.emit();
    }

    protected isDoomed(row: StepRow): boolean {
        return row.names.some(name => this.doomed().has(name));
    }

    protected isSelected(row: StepRow): boolean {
        return row.names.every(name => this.selected().has(itemKey(this.run().run_id, name)));
    }

    protected label(id: StoragePresetId): string {
        return PRESET_LABELS[id] ?? id;
    }

    protected size(bytes: number | null): string {
        return bytes === null ? '—' : formatBytes(bytes);
    }
}
