/**
 * The checkpoints tab's pure helpers: rows, selection and the confirm's words.
 * Expected values are literals, never computed by the code under test.
 */
import { confirmText, groupItems, itemKey, reconcile, type PlannedRun } from './checkpoint-cleanup';
import type { CleanupResult, StorageItem, StorageRun, StorageRunDetail } from '../../services/storage.service';

function item(name: string, step: number | null, extra: Partial<StorageItem> = {}): StorageItem {
    return {
        name, kind: name.endsWith('.safetensors') ? 'weights' : 'state', step, is_final: step === null, bytes: 1000,
        link: false, problem: null, resume: false, score: null, score_step: null, ...extra,
    };
}

function run(id: string, extra: Partial<StorageRun> = {}): StorageRun {
    return {
        run_id: id, run_dir: `/out/${id}_dev`, job_id: `job-${id}`, run_name: `${id}_dev`, lora_name: id,
        definition_id: 'flux/dev', jobs: [], datasets: [], exists: true, blocked: null, state_count: 2,
        weights_count: 0, has_final: false, bytes: 2000, ...extra,
    };
}

function detail(id: string, items: StorageItem[]): StorageRunDetail {
    return { ...run(id), items, bytes: 2000, presets: [] };
}

const HIGH = 'run1_000100_high_noise.safetensors';
const LOW = 'run1_000100_low_noise.safetensors';

describe('groupItems', () => {
    it('groups run newest first, final on top, the state before the weights', () => {
        const groups = groupItems([
            item('checkpoint-000100', 100), item('checkpoint-000200', 200), item('final', null),
            item('run1_000100.safetensors', 100, { bytes: 100 }), item('run1_final.safetensors', null, { bytes: 100 }),
        ]);
        expect(groups.map(g => g.label)).toEqual(['final', 'step 200', 'step 100']);
        expect(groups.map(g => g.rows.map(r => r.kind))).toEqual([['state', 'weights'], ['state'], ['state', 'weights']]);
        expect(groups[2].rows.map(r => r.names)).toEqual([['checkpoint-000100'], ['run1_000100.safetensors']]);
    });

    it('a two-expert pair is one weights row', () => {
        const pair = [item(HIGH, 100, { bytes: 100 }), item(LOW, 100, { bytes: 100 })];
        const [group] = groupItems(pair);
        expect(group.rows).toHaveLength(1);
        expect(group.rows[0]).toMatchObject({ kind: 'weights', names: [HIGH, LOW], bytes: 200, held: null });
        const [linked] = groupItems([pair[0], { ...pair[1], link: true, bytes: 0 }]);
        expect(linked.rows[0].held).toBe('link');
    });

    it('a size that could not be read is null, never 0', () => {
        const [group] = groupItems([
            item('checkpoint-000100', 100, { bytes: 0, problem: 'unreadable: denied' }),
            item(HIGH, 100, { bytes: 100 }), item(LOW, 100, { bytes: 0, problem: 'unreadable: denied' }),
        ]);
        expect(group.rows.map(r => r.bytes)).toEqual([null, null]);
        expect(group.rows.map(r => r.held)).toEqual(['unreadable: denied', 'unreadable: denied']);
    });

    it('carries the resume mark and the validation score of the step', () => {
        const [group] = groupItems([item('checkpoint-000100', 100, { resume: true, score: 0.3, score_step: 80 })]);
        expect(group.rows[0].resume).toBe(true);
        expect(group.score).toEqual({ value: 0.3, step: 80 });
    });
});

describe('reconcile', () => {
    const items = [item('checkpoint-000100', 100), item('checkpoint-000200', 200, { problem: 'unreadable: denied' })];

    it('drops what is gone, held or in a run in use', () => {
        const selected = new Set([
            'J1/checkpoint-000100', 'J1/checkpoint-000200', 'J1/checkpoint-000300', 'J2/checkpoint-000100', 'J9/x',
        ]);
        const details = new Map([['J1', detail('J1', items)], ['J2', detail('J2', items)], ['J9', detail('J9', items)]]);
        const kept = reconcile(selected, [run('J1'), run('J2', { blocked: 'job J2 is pending' })], details);
        expect([...kept]).toEqual(['J1/checkpoint-000100']);
    });

    it('drops an item of a run whose detail is not loaded or answers in use', () => {
        const selected = new Set([itemKey('J1', 'checkpoint-000100')]);
        expect([...reconcile(selected, [run('J1')], new Map())]).toEqual([]);
        const busy = { ...detail('J1', items), blocked: 'job J1 is running' };
        expect([...reconcile(selected, [run('J1')], new Map([['J1', busy]]))]).toEqual([]);
    });
});

describe('confirmText', () => {
    function planned(id: string, doomed: CleanupResult['delete'], extra: Partial<CleanupResult> = {}): PlannedRun {
        return {
            runId: id, runName: 'run1_dev', runDir: `/${id}/run1_dev`,
            body: { preset: 'delete_all', dry_run: false },
            plan: {
                dry_run: true, blocked: null, delete: doomed, keep: [], plan_token: 't', results: [],
                bytes_freed: doomed.reduce((n, d) => n + d.bytes, 0), ...extra,
            },
        };
    }
    const plain = { name: 'checkpoint-000100', bytes: 1000, resume: false };
    const resume = { name: 'checkpoint-000200', bytes: 1000, resume: true };

    it('states items, bytes, runs, the resume state and what is skipped', () => {
        const text = confirmText(
            [planned('J1', [plain, resume])],
            [{ runName: 'J2_dev', runDir: '/out/J2_dev', reason: 'job J2 is pending' }],
        );
        for (const part of ['2 items', '2.0 KB', '/J1/run1_dev', 'checkpoint-000200', 'resume', 'J2_dev',
            '/out/J2_dev', 'job J2 is pending', 'cannot be undone']) {
            expect(text).toContain(part);
        }
    });

    it('says nothing of a resume when no such item goes', () => {
        const text = confirmText([planned('J1', [plain])], []);
        expect(text).toContain('1 item (1000 B)');
        expect(text).not.toMatch(/resum/i);
        expect(text).not.toContain('Skipped');
    });

    it('names each folder of several runs and every resume state', () => {
        const other = { ...resume, name: 'checkpoint-000900' };
        const text = confirmText([planned('A', [plain, resume, other]), planned('B', [plain])], []);
        expect(text).toContain('4 items (3.9 KB) in 2 runs');
        expect(text).toContain('/A/run1_dev (3 items, 2.9 KB)');
        expect(text).toContain('/B/run1_dev (1 item, 1000 B)');
        expect(text).toContain('checkpoint-000200');
        expect(text).toContain('checkpoint-000900');
    });

    it('names a selected item the server keeps, and only that one', () => {
        const kept = [{ name: 'checkpoint-000300', reason: 'link' }, { name: 'checkpoint-000400', reason: 'link' },
            { name: 'checkpoint-000500', reason: 'preset' }];
        const plan = planned('J1', [plain], { keep: kept });
        plan.body = { preset: 'delete_selected', names: ['checkpoint-000100', 'checkpoint-000300'], dry_run: false };
        const text = confirmText([plan], []);
        expect(text).toContain('checkpoint-000300 (link)');
        expect(text).not.toContain('checkpoint-000400');
        plan.body = { preset: 'delete_all', dry_run: false };
        expect(confirmText([plan], [])).toContain('checkpoint-000400 (link)');
        expect(confirmText([plan], [])).not.toContain('checkpoint-000500');
    });
});
