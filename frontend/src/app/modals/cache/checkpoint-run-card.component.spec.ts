/**
 * CheckpointRunCardComponent — one training run: its head, its checkpoints by
 * step, and the buttons that ask for a delete. It sends no request itself.
 */
import { TestBed } from '@angular/core/testing';
import { CheckpointRunCardComponent } from './checkpoint-run-card.component';
import type { PlannedRun } from './checkpoint-cleanup';
import { NEW, OLD, detail as runDetail, item, run } from '../../../testing/checkpoint-runs';
import { runRef, type CleanupResult } from '../../services/storage.service';

const RUN = run('J1');

const detail = (items = [item(OLD, { score: 0.3, score_step: 80 }), item(NEW, { resume: true })]) => runDetail('J1', {
    items,
    presets: [
        { id: 'keep_last', available: true, reason: null },
        { id: 'keep_final', available: false, reason: 'this run has no final save' },
        { id: 'delete_all', available: true, reason: null },
        { id: 'keep_every_nth', available: true, reason: null },
    ],
});

const PLAN: CleanupResult = {
    dry_run: true, blocked: null, delete: [{ name: 'checkpoint-000100', bytes: 1000, resume: false }],
    keep: [{ name: 'checkpoint-000200', reason: 'resume' }], bytes_freed: 1000, plan_token: 'tok', results: [],
};
const preview = (extra: Partial<CleanupResult> = {}): PlannedRun =>
    ({ ...runRef(RUN), body: { preset: 'keep_last', dry_run: true }, plan: { ...PLAN, ...extra } });
const PREVIEW = preview();

function render(inputs: Record<string, unknown> = {}) {
    const fixture = TestBed.createComponent(CheckpointRunCardComponent);
    const all: Record<string, unknown> = {
        run: RUN, tone: 'brand', detail: null, detailError: null, expanded: false, selected: new Set<string>(),
        busy: false, preview: null, ...inputs,
    };
    for (const [name, value] of Object.entries(all)) fixture.componentRef.setInput(name, value);
    fixture.detectChanges();
    const el = fixture.nativeElement as HTMLElement;
    const heard: Record<string, unknown[]> = {};
    for (const name of ['toggled', 'deleteAll', 'deleteRow', 'rowSelect', 'presetPreview', 'presetApply', 'presetCancel', 'retry'] as const) {
        heard[name] = [];
        (fixture.componentInstance[name] as { subscribe(fn: (v: unknown) => void): unknown }).subscribe(v => heard[name].push(v));
    }
    return { fixture, el, heard };
}

const button = (el: HTMLElement, css: string) => el.querySelector(css) as HTMLButtonElement;
const text = (el: Element | null) => (el?.textContent ?? '').replace(/\s+/g, ' ').trim();
/** Every control that deletes, selects or plans a delete. */
const actions = (el: HTMLElement) => Array.from(el.querySelectorAll(
    '[data-action="delete-all"], [data-action="delete-row"], [data-preset], input[type="checkbox"], input[type="number"], [data-action="apply"]',
)) as HTMLButtonElement[];

describe('CheckpointRunCardComponent — head', () => {
    it('shows name, model, folder, jobs and size, and toggles by a button', () => {
        const { fixture, el, heard } = render();
        for (const part of ['J1_dev', 'flux/dev', '/out/J1_dev', 'job-J1', '2.0 KB']) expect(text(el)).toContain(part);
        const toggle = button(el, '[data-action="toggle"]');
        expect(toggle.tagName).toBe('BUTTON');
        expect(toggle.getAttribute('aria-expanded')).toBe('false');
        expect(toggle.querySelector('app-ico')).not.toBeNull();
        toggle.click();
        expect(heard['toggled']).toHaveLength(1);
        fixture.componentRef.setInput('expanded', true);
        fixture.detectChanges();
        expect(toggle.getAttribute('aria-expanded')).toBe('true');
        expect(el.querySelector('.card-body')?.id).toBe(toggle.getAttribute('aria-controls'));
        button(el, '[data-action="delete-all"]').click();
        expect(heard['deleteAll']).toHaveLength(1);
    });

    it('an unknown size is a dash, never 0', () => {
        const { el } = render({ run: { ...RUN, bytes: null } });
        expect(text(el.querySelector('.cp-size'))).toBe('—');
    });

    it('a missing folder has no toggle and no actions', () => {
        const { el } = render({ run: { ...RUN, exists: false, bytes: null, state_count: 0 } });
        expect(text(el)).toContain('folder missing');
        expect(el.querySelectorAll('button, input')).toHaveLength(0);
    });
});

describe('CheckpointRunCardComponent — checkpoints', () => {
    it('an expanded card lists its rows with size, checkbox and delete', () => {
        const { el, heard } = render({ expanded: true, detail: detail(), selected: new Set(['J1/checkpoint-000100']) });
        const rows = Array.from(el.querySelectorAll('.cp-item')) as HTMLElement[];
        expect(rows.map(r => text(r.querySelector('.cp-name')))).toEqual(['checkpoint-000200', 'checkpoint-000100']);
        expect(rows.map(r => text(r.querySelector('.cp-size')))).toEqual(['1000 B', '1000 B']);
        expect(rows.map(r => text(r.querySelector('.chip')))).toEqual(['resume', '']);
        expect(Array.from(el.querySelectorAll('.ca-ver-tag')).map(text)).toEqual(['step 200', 'step 100']);
        expect(text(el)).toContain('0.3 @ 80');
        const boxes = rows.map(r => r.querySelector('input[type="checkbox"]') as HTMLInputElement);
        expect(boxes.map(b => b.checked)).toEqual([false, true]);
        boxes[0].click();
        expect(heard['rowSelect']).toEqual([{ row: expect.objectContaining({ names: ['checkpoint-000200'] }), on: true }]);
        button(rows[1], '[data-action="delete-row"]').click();
        expect(heard['deleteRow']).toEqual([expect.objectContaining({ names: ['checkpoint-000100'] })]);
    });

    it('a held row has no checkbox or delete and shows why', () => {
        const { el } = render({
            expanded: true, detail: detail([item(OLD, { problem: 'unreadable: denied', bytes: 0 }), item(NEW)]),
        });
        const held = (Array.from(el.querySelectorAll('.cp-item')) as HTMLElement[])
            .find(r => text(r).includes('checkpoint-000100'))!;
        expect(text(held)).toContain('unreadable: denied');
        expect(text(held.querySelector('.cp-size'))).toBe('—');
        expect(held.querySelectorAll('input, button')).toHaveLength(0);
        expect(el.querySelectorAll('input[type="checkbox"]')).toHaveLength(1);
    });

    it('a run in use shows its reason and disables every action', () => {
        const { el } = render({
            expanded: true, detail: detail(), preview: PREVIEW, run: { ...RUN, blocked: 'job J2 is pending' },
        });
        expect(text(el)).toContain('job J2 is pending');
        expect(actions(el).length).toBeGreaterThanOrEqual(8);
        expect(actions(el).filter(a => !a.disabled)).toEqual([]);
        expect(button(el, '[data-action="toggle"]').disabled).toBe(false);
    });

    it('a run whose detail answers in use is in use too', () => {
        const { el } = render({ expanded: true, detail: { ...detail(), blocked: 'job J1 is running' } });
        expect(text(el)).toContain('job J1 is running');
        expect(actions(el).filter(a => !a.disabled)).toEqual([]);
    });

    it('busy disables every action', () => {
        const free = render({ expanded: true, detail: detail() });
        expect(actions(free.el).filter(a => !a.disabled).length).toBeGreaterThanOrEqual(7);
        const { el } = render({ expanded: true, detail: detail(), preview: PREVIEW, busy: true });
        expect(actions(el).filter(a => !a.disabled)).toEqual([]);
    });

    it('a collapsed card shows a failed detail on its head, with Retry', () => {
        const { el, heard } = render({ detailError: 'the disk is asleep' });
        expect(text(el)).toContain('Could not load the checkpoints: the disk is asleep');
        button(el, '[data-action="retry"]').click();
        expect(heard['retry']).toHaveLength(1);
        const open = render({ expanded: true, detailError: 'the disk is asleep' });
        expect(open.el.querySelectorAll('[data-action="retry"]')).toHaveLength(1);
    });

    it('shows loading, an error with Retry, and an empty folder', () => {
        expect(text(render({ expanded: true }).el)).toContain('Loading checkpoints');
        const failed = render({ expanded: true, detailError: 'Access is denied' });
        expect(text(failed.el)).toContain('Access is denied');
        button(failed.el, '[data-action="retry"]').click();
        expect(failed.heard['retry']).toHaveLength(1);
        expect(text(render({ expanded: true, detail: detail([]) }).el)).toContain('No checkpoints in this run folder.');
    });
});

describe('CheckpointRunCardComponent — presets', () => {
    it('presets are quick actions; an unavailable one is disabled with its reason', () => {
        const { el, heard } = render({ expanded: true, detail: detail() });
        const ids = Array.from(el.querySelectorAll('[data-preset]')).map(b => b.getAttribute('data-preset'));
        expect(ids).toEqual(['keep_last', 'keep_final', 'keep_every_nth']); // delete_all is the head's button
        const last = button(el, '[data-preset="keep_last"]');
        expect(text(last)).toBe('Keep only the last checkpoint');
        last.click();
        expect(heard['presetPreview']).toEqual([{ preset: 'keep_last', everyN: null }]);
        const final = button(el, '[data-preset="keep_final"]');
        expect(final.disabled).toBe(true);
        expect(final.title).toBe('this run has no final save');
    });

    it('Every Nth sends its N, clamped 2 to 1000', () => {
        const { fixture, el, heard } = render({ expanded: true, detail: detail() });
        const n = el.querySelector('input[type="number"]') as HTMLInputElement;
        const go = () => button(el, '[data-preset="keep_every_nth"]').click();
        for (const [typed, shown] of [['1', '2'], ['5', '5'], ['4000', '1000'], ['', '2']]) {
            n.value = typed;
            n.dispatchEvent(new Event('change'));
            fixture.detectChanges();
            expect(n.value).toBe(shown);
            go();
            expect(heard['presetPreview'].at(-1)).toEqual({ preset: 'keep_every_nth', everyN: Number(shown) });
        }
        expect(heard['presetCancel']).toHaveLength(4); // another N voids the preview
    });

    it('a preview strikes its doomed rows and offers Delete', () => {
        const { fixture, el, heard } = render({ expanded: true, detail: detail(), preview: PREVIEW });
        const pressed = Array.from(el.querySelectorAll('[aria-pressed="true"]')).map(b => b.getAttribute('data-preset'));
        expect(pressed).toEqual(['keep_last']);
        const doomed = Array.from(el.querySelectorAll('.cp-doomed .cp-name')).map(text);
        expect(doomed).toEqual(['checkpoint-000100']);
        expect(text(el)).toContain('Deletes 1 item. Frees 1000 B');
        expect(text(el.querySelector('.cp-kept'))).toContain('checkpoint-000200 — resume');
        button(el, '[data-action="apply"]').click();
        expect(heard['presetApply']).toHaveLength(1);
        fixture.componentRef.setInput('preview', preview({ blocked: 'job J1 is running' }));
        fixture.detectChanges();
        expect(text(el)).toContain('job J1 is running');
        expect(el.querySelector('[data-action="apply"]')).toBeNull();
        fixture.componentRef.setInput('preview', preview({ delete: [], bytes_freed: 0 }));
        fixture.detectChanges();
        expect(text(el)).toContain('Nothing to delete with this preset.');
        expect(el.querySelector('[data-action="apply"]')).toBeNull();
    });
});
