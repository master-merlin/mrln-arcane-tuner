import type {
    CleanupRequest, CleanupResult, StorageItem, StorageRun, StorageRunDetail,
} from '../../services/storage.service';
import { formatBytes } from '../../shared/format-bytes';

/** What one checkbox and one delete button act on: a state folder, or a step's weights. */
export interface StepRow {
    key: string;
    kind: 'state' | 'weights';
    /** Every file name of the row: a two-expert step saves two weights files. */
    names: string[];
    /** null when a size could not be read (or a link's, which is never sized). */
    bytes: number | null;
    /** Why the row can't be deleted, or null. */
    held: string | null;
    resume: boolean;
}

export interface StepGroup {
    label: string;
    rows: StepRow[];
    score: { value: number; step: number } | null;
}

/** A run whose dry run answered: what its apply will ask for. */
export interface PlannedRun {
    runId: string;
    runName: string;
    runDir: string;
    body: CleanupRequest;
    plan: CleanupResult;
}

export interface SkippedRun {
    runName: string;
    runDir: string;
    reason: string;
}

function itemBytes(item: StorageItem): number | null {
    return item.link || (item.problem && !item.bytes) ? null : item.bytes;
}

function rowOf(kind: StepRow['kind'], items: StorageItem[]): StepRow {
    const sizes = items.map(itemBytes);
    const held = items.find(i => i.link || i.problem);
    return {
        key: `${kind}:${items[0].name}`,
        kind,
        names: items.map(i => i.name),
        bytes: sizes.includes(null) ? null : sizes.reduce<number>((n, b) => n + b!, 0),
        held: held ? (held.link ? 'link' : held.problem) : null,
        resume: items.some(i => i.resume),
    };
}

/** The run's items by step: `final` first, then the newest step; the state before the weights. */
export function groupItems(items: StorageItem[]): StepGroup[] {
    const order = (i: StorageItem) => (i.is_final ? Infinity : i.step ?? -1);
    const steps = new Map<number, StorageItem[]>();
    for (const item of items) {
        steps.set(order(item), [...(steps.get(order(item)) ?? []), item]);
    }
    return [...steps].sort(([a], [b]) => (a === b ? 0 : b > a ? 1 : -1)).map(([step, members]) => {
        const weights = members.filter(i => i.kind === 'weights');
        const scored = members.find(i => i.score !== null);
        return {
            label: step === Infinity ? 'final' : `step ${step}`,
            rows: [
                ...members.filter(i => i.kind === 'state').map(i => rowOf('state', [i])),
                ...(weights.length ? [rowOf('weights', weights)] : []),
            ],
            score: scored ? { value: scored.score!, step: scored.score_step ?? step } : null,
        };
    });
}

/** A selected item's key; a run id holds no slash. */
export function itemKey(runId: string, name: string): string {
    return `${runId}/${name}`;
}

/** The selected items that can still be deleted, by the newest list and details. */
export function reconcile(
    selected: ReadonlySet<string>, runs: StorageRun[], details: ReadonlyMap<string, StorageRunDetail>,
): Set<string> {
    const free = new Set<string>();
    for (const run of runs) {
        const detail = details.get(run.run_id);
        if (!detail || run.blocked || detail.blocked) continue;
        for (const row of groupItems(detail.items).flatMap(g => g.rows)) {
            if (!row.held) row.names.forEach(name => free.add(itemKey(run.run_id, name)));
        }
    }
    return new Set([...selected].filter(key => free.has(key)));
}

const count = (n: number) => `${n} item${n === 1 ? '' : 's'}`;

/** The plan's kept items worth a word: held or protected ones the request would have deleted. */
export function keptForAReason(plan: CleanupResult, names?: string[] | null): { name: string; reason: string }[] {
    return plan.keep.filter(k => k.reason !== 'preset' && (!names || names.includes(k.name)));
}

/** The confirm's words: what goes, what it frees, from where, and what stays and why. */
export function confirmText(plans: PlannedRun[], skipped: SkippedRun[]): string {
    const total = plans.reduce((n, p) => n + p.plan.delete.length, 0);
    const bytes = plans.reduce((n, p) => n + p.plan.bytes_freed, 0);
    const where = plans.length === 1
        ? `in ${plans[0].runDir} will be deleted.`
        : `in ${plans.length} runs will be deleted: ` + plans
            .map(p => `${p.runDir} (${count(p.plan.delete.length)}, ${formatBytes(p.plan.bytes_freed)})`).join('; ') + '.';
    const out = [`${count(total)} (${formatBytes(bytes)}) ${where}`];
    const listed = (names: (p: PlannedRun) => string[]) => plans
        .filter(p => names(p).length)
        .map(p => (plans.length > 1 ? `${p.runDir}: ` : '') + names(p).join(', ')).join('; ');
    const resume = listed(p => p.plan.delete.filter(d => d.resume).map(d => d.name));
    if (resume) out.push(`Warning: this deletes the state training would resume from: ${resume}.`);
    const kept = listed(p => keptForAReason(p.plan, p.body.names).map(k => `${k.name} (${k.reason})`));
    if (kept) out.push(`Kept: ${kept}.`);
    if (skipped.length) {
        out.push(`Skipped: ${skipped.map(s => `${s.runName} in ${s.runDir}: ${s.reason}`).join('; ')}.`);
    }
    out.push('This cannot be undone.');
    return out.join(' ');
}
