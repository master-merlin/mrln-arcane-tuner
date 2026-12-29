import type {
    CleanupRequest, CleanupResult, RunRef, StorageItem, StorageRun, StorageRunDetail,
} from '../../services/storage.service';
import { formatBytes } from '../../shared/format-bytes';
import { plural } from '../../shared/plural';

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
export interface PlannedRun extends RunRef {
    body: CleanupRequest;
    plan: CleanupResult;
}

export interface SkippedRun extends RunRef {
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

/** The name of what an interrupted delete left: a file under the old name is another save. */
const LEFTOVER = /^\..+\.removing-[0-9a-f]{12}$/;

/** The run's items by step: `final` first, then the newest step; the state before the weights. */
export function groupItems(items: StorageItem[]): StepGroup[] {
    const order = (i: StorageItem) => (i.is_final ? Infinity : i.step ?? -1);
    const steps = new Map<number, StorageItem[]>();
    for (const item of items) {
        steps.set(order(item), [...(steps.get(order(item)) ?? []), item]);
    }
    return [...steps].sort(([a], [b]) => (a === b ? 0 : b > a ? 1 : -1)).map(([step, members]) => {
        const weights = members.filter(i => i.kind === 'weights');
        const pairs = [weights.filter(i => !LEFTOVER.test(i.name)), weights.filter(i => LEFTOVER.test(i.name))];
        const scored = members.find(i => i.score !== null);
        return {
            label: step === Infinity ? 'final' : `step ${step}`,
            rows: [
                ...members.filter(i => i.kind === 'state').map(i => rowOf('state', [i])),
                ...pairs.filter(files => files.length).map(files => rowOf('weights', files)),
            ],
            score: scored ? { value: scored.score!, step: scored.score_step ?? step } : null,
        };
    });
}

/** The run's rows, in the order of `groupItems`. */
export function rowsOf(items: StorageItem[]): StepRow[] {
    return groupItems(items).flatMap(g => g.rows);
}

/** Why nothing of the run can be deleted now, by the list or its loaded detail, or null. */
export function blockedReason(run: StorageRun, detail: StorageRunDetail | null | undefined): string | null {
    return run.blocked ?? detail?.blocked ?? null;
}

/** A selected item's key; a run id holds no slash. */
export function itemKey(runId: string, name: string): string {
    return `${runId}/${name}`;
}

/** The run id of an `itemKey`. */
export function runIdOf(key: string): string {
    return key.slice(0, key.indexOf('/'));
}

/**
 * The selected items that can still be deleted, by the newest list and
 * details; those of a run in `pending` stay until its detail answers.
 */
export function reconcile(
    selected: ReadonlySet<string>, runs: StorageRun[], details: ReadonlyMap<string, StorageRunDetail>,
    pending: ReadonlySet<string> = new Set(),
): Set<string> {
    const waiting = new Set<string>();
    const free = new Set<string>();
    for (const { run_id: id, blocked } of runs) {
        const detail = details.get(id);
        if (blocked) continue;
        if (pending.has(id)) waiting.add(id);
        else if (detail && !detail.blocked) {
            for (const row of rowsOf(detail.items)) {
                if (!row.held) row.names.forEach(name => free.add(itemKey(id, name)));
            }
        }
    }
    return new Set([...selected].filter(key => free.has(key) || waiting.has(runIdOf(key))));
}

/** The plan's kept items worth a word: held or protected ones the request would have deleted. */
export function keptForAReason(plan: CleanupResult, names?: string[] | null): { name: string; reason: string }[] {
    return plan.keep.filter(k => k.reason !== 'preset' && (!names || names.includes(k.name)));
}

/** Those items as `name (reason)`, '' when the plan keeps none. */
export function keptText({ plan, body }: PlannedRun): string {
    return keptForAReason(plan, body.names).map(k => `${k.name} (${k.reason})`).join(', ');
}

/** The confirm's words, one part a line: what goes, what it frees, from where, and what stays and why. */
export function confirmText(plans: PlannedRun[], skipped: SkippedRun[]): string {
    const total = plans.reduce((n, p) => n + p.plan.delete.length, 0);
    const bytes = plans.reduce((n, p) => n + p.plan.bytes_freed, 0);
    const what = `${plural(total, 'item')} (${formatBytes(bytes)})`;
    const several = plans.length > 1;
    const out = several
        ? [`${what} in ${plans.length} runs will be deleted:`, ...plans
            .map(p => `${p.runDir} (${plural(p.plan.delete.length, 'item')}, ${formatBytes(p.plan.bytes_freed)})`)]
        : [`${what} in ${plans[0].runDir} will be deleted.`];
    out.push('');
    const section = (title: string, lines: string[]) => { if (lines.length) out.push(title, ...lines); };
    const perRun = (words: (p: PlannedRun) => string) => plans
        .filter(words).map(p => (several ? `${p.runDir}: ` : '') + words(p));
    section('Warning: this deletes the state training would resume from:',
        perRun(p => p.plan.delete.filter(d => d.resume).map(d => d.name).join(', ')));
    section('Kept:', perRun(keptText));
    section('Skipped:', skipped.map(s => `${s.runName} in ${s.runDir}: ${s.reason}`));
    out.push('This cannot be undone.');
    return out.join('\n');
}
