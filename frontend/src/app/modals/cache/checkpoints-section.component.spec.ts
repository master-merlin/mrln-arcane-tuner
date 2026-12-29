/**
 * CheckpointsSectionComponent — the storage modal's checkpoints tab.
 *
 * A delete is irreversible: every one asks the server what it would delete
 * first, and only the confirm modal's onConfirm applies it, with exactly the
 * names and token of that answer. An answer older than what is on screen
 * never lands. The specs press the rendered buttons.
 */
import { TestBed, type ComponentFixture } from '@angular/core/testing';
import { signal } from '@angular/core';
import { Observable, Subject, of, throwError } from 'rxjs';
import { CheckpointsSectionComponent } from './checkpoints-section.component';
import { NEW, OLD, detail, item, run } from '../../../testing/checkpoint-runs';
import { OverlayStore } from '../../state/overlay.store';
import type {
    CleanupRequest, CleanupResult, StorageBatch, StorageRun, StorageRunDetail,
} from '../../services/storage.service';
import { StorageService } from '../../services/storage.service';
import { ToastService } from '../../services/toast';

/** What the server would answer: a selection deletes the first of its names (the others are kept),
 *  keep_last deletes the old state, delete_all both. */
function plan(id: string, body: CleanupRequest, extra: Partial<CleanupResult> = {}): CleanupResult {
    const names = body.preset === 'delete_selected' ? body.names!.slice(0, 1) : body.preset === 'delete_all' ? [OLD, NEW] : [OLD];
    return {
        dry_run: true, blocked: null, delete: names.map(name => ({ name, bytes: 1000, resume: name === NEW })),
        keep: (body.names ?? []).slice(1).map(name => ({ name, reason: 'link' })), bytes_freed: 1000 * names.length, plan_token: `tok-${id}`, results: [], ...extra,
    };
}

const J2 = run('J2', { blocked: 'job J2 is pending', bytes: 3000 });
const J3 = run('J3', { bytes: 1100 });

let storage: {
    listRuns: ReturnType<typeof vi.fn>; getRun: ReturnType<typeof vi.fn>; cleanupRun: ReturnType<typeof vi.fn>;
    applyBatch: ReturnType<typeof vi.fn>; dismissBatch: ReturnType<typeof vi.fn>;
    batch: ReturnType<typeof signal<StorageBatch | null>>;
};
let toast: { success: ReturnType<typeof vi.fn>; error: ReturnType<typeof vi.fn>; info: ReturnType<typeof vi.fn> };
type Fixture = ComponentFixture<CheckpointsSectionComponent>;

function build(inputs: { datasetName?: string; expandedRuns?: string[]; selectedItems?: string[]; keptRuns?: StorageRun[] } = {}): Fixture {
    const fixture = TestBed.createComponent(CheckpointsSectionComponent);
    for (const [name, value] of Object.entries(inputs)) fixture.componentRef.setInput(name, value);
    fixture.detectChanges();
    return fixture;
}

function setup(inputs: Parameters<typeof build>[0] = {}): Fixture {
    TestBed.configureTestingModule({
        providers: [
            OverlayStore,
            { provide: StorageService, useValue: storage },
            { provide: ToastService, useValue: toast },
        ],
    });
    TestBed.inject(OverlayStore).openModal('cache', { section: 'checkpoints' });
    return build(inputs);
}

const text = (el: Element | null) => (el?.textContent ?? '').replace(/\s+/g, ' ').trim();
const all = (fixture: Fixture) => text(fixture.nativeElement);
const cards = (fixture: Fixture) =>
    Array.from(fixture.nativeElement.querySelectorAll('app-checkpoint-run-card')) as HTMLElement[];
const card = (fixture: Fixture, folder: string) => cards(fixture).find(c => text(c).includes(folder))!;
const row = (el: HTMLElement, name: string) =>
    (Array.from(el.querySelectorAll('.cp-item')) as HTMLElement[]).find(r => text(r).includes(name))!;
const find = (fixture: Fixture, action: string) =>
    fixture.nativeElement.querySelector(`[data-action="${action}"]`) as HTMLButtonElement | null;

function press(fixture: Fixture, button: HTMLElement | null): void {
    expect(button).not.toBeNull();
    button!.click();
    fixture.detectChanges();
}

function pressIn(fixture: Fixture, folder: string, css: string): void {
    press(fixture, card(fixture, folder).querySelector(css) as HTMLElement);
}

const toggle = (fixture: Fixture, folder: string) => pressIn(fixture, folder, '[data-action="toggle"]');

function tick(fixture: Fixture, folder: string, name: string): void {
    press(fixture, row(card(fixture, folder), name).querySelector('input[type="checkbox"]') as HTMLElement);
}

/** A batch ended: the section loads everything again. */
function reload(fixture: Fixture): void {
    storage.batch.set({ running: false, total: 1, done: 1, outcomes: [] });
    fixture.detectChanges();
    TestBed.tick();
    fixture.detectChanges();
}

/** The open confirm's data, or null. */
function confirmed(): { message: string; destructive: boolean; onConfirm: () => void } | null {
    const top = TestBed.inject(OverlayStore).topModal();
    return top?.kind === 'confirm' ? top.data as { message: string; destructive: boolean; onConfirm: () => void } : null;
}

const modalData = () => TestBed.inject(OverlayStore).topModal()?.data as Record<string, unknown>;
const refusal = (detailText: string, status = 409) =>
    throwError(() => ({ status, error: { detail: detailText } }));

beforeEach(() => {
    storage = {
        listRuns: vi.fn().mockReturnValue(of([run('J1'), J2])),
        getRun: vi.fn((id: string) => of(detail(id))),
        cleanupRun: vi.fn((id: string, body: CleanupRequest) => of(plan(id, body))),
        applyBatch: vi.fn().mockReturnValue(true),
        dismissBatch: vi.fn(),
        batch: signal(null),
    };
    toast = { success: vi.fn(), error: vi.fn(), info: vi.fn() };
});

describe('CheckpointsSectionComponent — the list', () => {
    it('shows the bar and a card per run', () => {
        const fixture = setup({ datasetName: 'ds1' });
        expect(storage.listRuns).toHaveBeenCalledWith('ds1');
        const el = fixture.nativeElement as HTMLElement;
        const segments = Array.from(el.querySelectorAll('.ca-stack-seg')) as HTMLElement[];
        expect(segments.map(s => s.title)).toEqual(['J1_dev · 2.0 KB · /out/J1_dev', 'J2_dev · 2.9 KB · /out/J2_dev']);
        expect(text(el.querySelector('app-storage-breakdown .card-head .ca-sub'))).toBe('4.9 KB');
        expect(cards(fixture).map(c => text(c.querySelector('.cp-title')))).toEqual(['J1_dev', 'J2_dev']);
        expect(storage.getRun).not.toHaveBeenCalled();
    });

    it('two runs of one name are two segments and two cards, told apart by their folder', () => {
        storage.listRuns.mockReturnValue(of([
            run('A', { run_name: 'run1_dev', run_dir: '/a/run1_dev' }), run('B', { run_name: 'run1_dev', run_dir: '/b/run1_dev' }),
        ]));
        const fixture = setup();
        const legend = Array.from(fixture.nativeElement.querySelectorAll('.ca-legend-row')) as HTMLElement[];
        expect(legend.map(l => l.title)).toEqual(['/a/run1_dev', '/b/run1_dev']);
        pressIn(fixture, '/b/run1_dev', '[data-action="delete-all"]');
        expect(storage.cleanupRun.mock.calls.map(c => c[0])).toEqual(['B']);
        expect(confirmed()!.message).toContain('/b/run1_dev');
        expect(confirmed()!.message).not.toContain('/a/run1_dev');
    });

    it('an unread size is said, never summed as 0', () => {
        storage.listRuns.mockReturnValue(of([run('J1'), run('J3', { bytes: null })]));
        const fixture = setup();
        expect(text(fixture.nativeElement.querySelector('app-storage-breakdown .card-head .ca-sub')))
            .toBe('2.0 KB + 1 run not readable');
        expect(fixture.nativeElement.querySelectorAll('.ca-stack-seg')).toHaveLength(2);
    });

    it('shows loading, then no runs', () => {
        const list = new Subject<StorageRun[]>();
        storage.listRuns.mockReturnValue(list);
        const fixture = setup();
        expect(all(fixture)).toContain('Loading runs');
        list.next([]);
        fixture.detectChanges();
        expect(all(fixture)).toContain('No training runs found.');
        expect(find(fixture, 'clear-all')).toBeNull();
    });

    it('a failed list shows an error with Retry, never the empty state', () => {
        storage.listRuns.mockReturnValueOnce(refusal('Storage is busy; try again shortly', 503));
        const fixture = setup();
        expect(all(fixture)).toContain('Storage is busy; try again shortly');
        expect(all(fixture)).not.toContain('No training runs found');
        press(fixture, find(fixture, 'retry-list'));
        expect(storage.listRuns).toHaveBeenCalledTimes(2);
        expect(cards(fixture)).toHaveLength(2);
        expect(all(fixture)).not.toContain('Storage is busy');
    });
});

describe('CheckpointsSectionComponent — expanding', () => {
    it('expanding a card loads its detail once and writes expandedRuns', () => {
        const fixture = setup();
        toggle(fixture, 'J1_dev');
        expect(text(card(fixture, 'J1_dev'))).toContain(OLD);
        expect(modalData()['expandedRuns']).toEqual(['J1']);
        toggle(fixture, 'J1_dev');
        expect(text(card(fixture, 'J1_dev'))).not.toContain(OLD);
        expect(modalData()['expandedRuns']).toEqual([]);
        toggle(fixture, 'J1_dev');
        expect(storage.getRun.mock.calls).toEqual([['J1']]);
    });

    it('two cards expanded before the first answers both load', () => {
        const pending: Record<string, Subject<StorageRunDetail>> = { J1: new Subject(), J3: new Subject() };
        storage.listRuns.mockReturnValue(of([run('J1'), J3]));
        storage.getRun.mockImplementation((id: string) => pending[id]);
        const fixture = setup();
        toggle(fixture, 'J1_dev');
        toggle(fixture, 'J3_dev');
        pending['J3'].next(detail('J3', { items: [item('checkpoint-000333')] }));
        pending['J1'].next(detail('J1'));
        fixture.detectChanges();
        expect(text(card(fixture, 'J1_dev'))).toContain(OLD);
        expect(text(card(fixture, 'J3_dev'))).toContain('checkpoint-000333');
    });

    it('never asks for more than two details at once, and loads them all', () => {
        const ids = ['A', 'B', 'C', 'D'];
        const pending = new Map(ids.map(id => [id, new Subject<StorageRunDetail>()]));
        storage.listRuns.mockReturnValue(of(ids.map(id => run(id))));
        storage.getRun.mockImplementation((id: string) => pending.get(id));
        const fixture = setup({ expandedRuns: ids });
        expect(storage.getRun).toHaveBeenCalledTimes(2);
        for (const id of ids) {
            pending.get(id)!.next(detail(id));
            pending.get(id)!.complete();
        }
        fixture.detectChanges();
        expect(storage.getRun.mock.calls.map(c => c[0])).toEqual(ids);
        expect(all(fixture)).not.toContain('Loading checkpoints');
    });

    it('a failed detail shows in its card with Retry', () => {
        storage.getRun.mockReturnValueOnce(refusal('the run folder cannot be listed'));
        const fixture = setup();
        toggle(fixture, 'J1_dev');
        expect(text(card(fixture, 'J1_dev'))).toContain('the run folder cannot be listed');
        pressIn(fixture, 'J1_dev', '[data-action="retry"]');
        expect(storage.getRun).toHaveBeenCalledTimes(2);
        expect(text(card(fixture, 'J1_dev'))).toContain(OLD);
        expect(text(card(fixture, 'J1_dev'))).not.toContain('cannot be listed');
    });
});

describe('CheckpointsSectionComponent — every delete path previews first and applies only from the confirm', () => {
    const paths: [string, (f: Fixture) => void, CleanupRequest, string[]][] = [
        ['a row', f => press(f, row(card(f, 'J1_dev'), OLD).querySelector('[data-action="delete-row"]')),
            { preset: 'delete_selected', names: [OLD], dry_run: true }, [OLD]],
        ['the selection, one of it kept by the server', f => {
            tick(f, 'J1_dev', NEW);
            tick(f, 'J1_dev', OLD);
            press(f, find(f, 'delete-selected'));
        }, { preset: 'delete_selected', names: [NEW, OLD], dry_run: true }, [NEW]],
        ['a run', f => pressIn(f, 'J1_dev', '[data-action="delete-all"]'),
            { preset: 'delete_all', dry_run: true }, [OLD, NEW]],
        ['a preset', f => {
            pressIn(f, 'J1_dev', '[data-preset="keep_last"]');
            expect(confirmed()).toBeNull();
            pressIn(f, 'J1_dev', '[data-action="apply"]');
        }, { preset: 'keep_last', dry_run: true }, [OLD]],
        ['every Nth', f => {
            pressIn(f, 'J1_dev', '[data-preset="keep_every_nth"]');
            pressIn(f, 'J1_dev', '[data-action="apply"]');
        }, { preset: 'keep_every_nth', every_n: 2, dry_run: true }, [OLD]],
        ['clear all', f => press(f, find(f, 'clear-all')), { preset: 'delete_all', dry_run: true }, [OLD, NEW]],
    ];

    it.each(paths)('%s', (_name, act, dry, names) => {
        const fixture = setup({ expandedRuns: ['J1'] });
        act(fixture);
        expect(storage.cleanupRun.mock.calls).toEqual([['J1', dry]]);
        expect(confirmed()!.destructive).toBe(true);
        expect(storage.applyBatch).not.toHaveBeenCalled();
        confirmed()!.onConfirm();
        expect(storage.applyBatch.mock.calls).toEqual([[[{
            runId: 'J1', runName: 'J1_dev', runDir: '/out/J1_dev',
            body: { ...dry, dry_run: false, confirm_delete: names, plan_token: 'tok-J1' },
        }]]]);
    });

    it('a preset preview strikes its rows; another N, or Cancel, clears it', () => {
        const fixture = setup({ expandedRuns: ['J1'] });
        pressIn(fixture, 'J1_dev', '[data-preset="keep_every_nth"]');
        expect(fixture.nativeElement.querySelectorAll('.cp-doomed')).toHaveLength(1);
        const n = fixture.nativeElement.querySelector('input[type="number"]') as HTMLInputElement;
        n.value = '3';
        n.dispatchEvent(new Event('change'));
        fixture.detectChanges();
        expect(fixture.nativeElement.querySelectorAll('.cp-doomed')).toHaveLength(0);
        pressIn(fixture, 'J1_dev', '[data-preset="keep_last"]');
        pressIn(fixture, 'J1_dev', '[data-action="cancel-preview"]');
        expect(find(fixture, 'apply')).toBeNull();
    });

    it('a confirm that finds another delete running says so', () => {
        const fixture = setup();
        pressIn(fixture, 'J1_dev', '[data-action="delete-all"]');
        storage.applyBatch.mockReturnValue(false);
        confirmed()!.onConfirm();
        expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('still running'));
    });
});

describe('CheckpointsSectionComponent — selecting', () => {
    it('shows the count and bytes, and the confirm warns of the resume state', () => {
        const fixture = setup({ expandedRuns: ['J1'] });
        expect(find(fixture, 'delete-selected')).toBeNull();
        tick(fixture, 'J1_dev', OLD);
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 1000 B');
        expect(modalData()['selectedItems']).toEqual([`J1/${OLD}`]);
        tick(fixture, 'J1_dev', NEW);
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('2 selected · 2.0 KB');
        press(fixture, find(fixture, 'delete-selected'));
        expect(confirmed()!.message).toContain('resume');
        expect(confirmed()!.message).toContain(NEW);
    });

    it('unticking takes the item out again', () => {
        const fixture = setup({ expandedRuns: ['J1'] });
        tick(fixture, 'J1_dev', OLD);
        tick(fixture, 'J1_dev', OLD);
        expect(find(fixture, 'delete-selected')).toBeNull();
        expect(modalData()['selectedItems']).toEqual([]);
    });

    it('a two-expert pair is one box and both its files go', () => {
        const pair = ['run1_000100_high_noise.safetensors', 'run1_000100_low_noise.safetensors'];
        storage.getRun.mockReturnValue(of(detail('J1', {
            items: pair.map(name => item(name, { bytes: 100 })),
        })));
        const fixture = setup({ expandedRuns: ['J1'] });
        tick(fixture, 'J1_dev', pair[0]);
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 200 B');
        press(fixture, find(fixture, 'delete-selected'));
        expect(storage.cleanupRun.mock.calls[0][1].names).toEqual(pair);
    });

    it('one file of a pair selected without the other is not sent', () => {
        const pair = ['run1_000100_high_noise.safetensors', 'run1_000100_low_noise.safetensors'];
        storage.getRun.mockReturnValue(of(detail('J1', { items: [item(OLD), ...pair.map(name => item(name))] })));
        const fixture = setup({ expandedRuns: ['J1'], selectedItems: [`J1/${OLD}`, `J1/${pair[0]}`] });
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 1000 B');
        press(fixture, find(fixture, 'delete-selected'));
        expect(storage.cleanupRun.mock.calls[0][1].names).toEqual([OLD]);
    });

    it('Delete selected across two runs sends one dry run per run', () => {
        storage.listRuns.mockReturnValue(of([run('J1'), J2, J3]));
        const fixture = setup({ expandedRuns: ['J1', 'J3'] });
        tick(fixture, 'J3_dev', NEW);
        tick(fixture, 'J1_dev', OLD);
        press(fixture, find(fixture, 'delete-selected'));
        expect(storage.cleanupRun.mock.calls).toEqual([
            ['J1', { preset: 'delete_selected', names: [OLD], dry_run: true }],
            ['J3', { preset: 'delete_selected', names: [NEW], dry_run: true }],
        ]);
        expect(confirmed()!.message).toContain('2 items (2.0 KB) in 2 runs');
    });
});

describe('CheckpointsSectionComponent — skipped runs', () => {
    beforeEach(() => storage.listRuns.mockReturnValue(of([run('J1'), J2, J3])));

    it('Clear all checkpoints skips a run in use and says so', () => {
        const fixture = setup();
        press(fixture, find(fixture, 'clear-all'));
        expect(storage.cleanupRun.mock.calls.map(c => c[0])).toEqual(['J1', 'J3']);
        expect(confirmed()!.message).toContain('J2_dev');
        expect(confirmed()!.message).toContain('job J2 is pending');
        confirmed()!.onConfirm();
        expect(storage.applyBatch.mock.calls[0][0].map((s: { runId: string }) => s.runId)).toEqual(['J1', 'J3']);
    });

    it('Clear all skips a run blocked only by its loaded detail', () => {
        storage.getRun.mockImplementation((id: string) => of(detail(id, { blocked: 'job J3 is running' })));
        const fixture = setup({ expandedRuns: ['J3'] });
        expect(text(card(fixture, 'J3_dev'))).toContain('job J3 is running');
        press(fixture, find(fixture, 'clear-all'));
        expect(storage.cleanupRun.mock.calls.map(c => c[0])).toEqual(['J1']);
        expect(confirmed()!.message).toContain('J3_dev in /out/J3_dev: job J3 is running');
    });

    it('a dry run that answers blocked is skipped, not applied', () => {
        storage.cleanupRun.mockImplementation((id: string, body: CleanupRequest) =>
            of(plan(id, body, id === 'J3' ? { blocked: 'job J3 is running' } : {})));
        const fixture = setup();
        press(fixture, find(fixture, 'clear-all'));
        expect(confirmed()!.message).toContain('job J3 is running');
        confirmed()!.onConfirm();
        expect(storage.applyBatch.mock.calls[0][0].map((s: { runId: string }) => s.runId)).toEqual(['J1']);
    });

    it('Clear all names a run whose folder cannot be listed, and no empty one', () => {
        const none = { state_count: 0, weights_count: 0 };
        storage.listRuns.mockReturnValue(of([
            run('J1'),
            run('J4', { ...none, bytes: null, blocked: 'the run folder cannot be listed (Access is denied)' }),
            run('J5', { ...none, bytes: 0, blocked: 'job J5 is pending' }),
            run('J6', { ...none, bytes: null, blocked: 'job J6 is pending', exists: false }),
        ]));
        const fixture = setup();
        press(fixture, find(fixture, 'clear-all'));
        expect(storage.cleanupRun.mock.calls.map(c => c[0])).toEqual(['J1']);
        const { message } = confirmed()!;
        expect(message).toContain('/out/J4_dev');
        expect(message).toContain('the run folder cannot be listed (Access is denied)');
        expect(message).not.toContain('J5_dev');
        expect(message).not.toContain('J6_dev');
    });

    it.each([404, 409, 503])('a dry run that fails with %i skips its run and the next still goes', status => {
        storage.cleanupRun.mockImplementation((id: string, body: CleanupRequest) =>
            id === 'J1' ? refusal('no plan for J1', status) : of(plan(id, body)));
        const fixture = setup();
        press(fixture, find(fixture, 'clear-all'));
        expect(confirmed()!.message).toContain('/out/J1_dev: no plan for J1');
        confirmed()!.onConfirm();
        expect(storage.applyBatch.mock.calls[0][0].map((s: { runId: string }) => s.runId)).toEqual(['J3']);
    });

    it('when every dry run fails no confirm opens and the reasons are shown', () => {
        storage.cleanupRun.mockImplementation((id: string) => refusal(`no plan for ${id}`));
        const fixture = setup();
        press(fixture, find(fixture, 'clear-all'));
        expect(confirmed()).toBeNull();
        for (const part of ['no plan for J1', 'no plan for J3', '/out/J1_dev']) expect(all(fixture)).toContain(part);
        press(fixture, find(fixture, 'dismiss'));
        expect(all(fixture)).not.toContain('no plan for');
    });

    it('a refused single delete reloads the list the refusal proved stale and keeps its reason', () => {
        storage.cleanupRun.mockReturnValue(refusal('not a checkpoint of this run any more'));
        const fixture = setup();
        pressIn(fixture, 'J1_dev', '[data-action="delete-all"]');
        expect(storage.listRuns).toHaveBeenCalledTimes(2);
        expect(all(fixture)).toContain('not a checkpoint of this run any more');
    });

    it('nothing to delete opens no confirm', () => {
        storage.cleanupRun.mockImplementation((id: string, body: CleanupRequest) =>
            of(plan(id, body, { delete: [], bytes_freed: 0 })));
        const fixture = setup();
        pressIn(fixture, 'J1_dev', '[data-action="delete-all"]');
        expect(confirmed()).toBeNull();
        expect(toast.info).toHaveBeenCalledWith('Nothing to delete.');
    });

    it('a run in use offers no working delete', () => {
        const fixture = setup({ expandedRuns: ['J2'] });
        const shown = card(fixture, 'J2_dev');
        expect(text(shown)).toContain('job J2 is pending');
        const off = Array.from(shown.querySelectorAll('button:not([data-action="toggle"]), input')) as HTMLButtonElement[];
        expect(off.length).toBeGreaterThan(5);
        expect(off.every(b => b.disabled)).toBe(true);
    });
});

describe('CheckpointsSectionComponent — reload and late answers', () => {
    it('a reload after an apply reconciles the selection', () => {
        const fixture = setup({ expandedRuns: ['J1'] });
        tick(fixture, 'J1_dev', OLD);
        storage.getRun.mockReturnValue(of(detail('J1', { items: [item(NEW)] })));
        reload(fixture);
        expect(storage.listRuns).toHaveBeenCalledTimes(2);
        expect(find(fixture, 'delete-selected')).toBeNull();
        expect(modalData()['selectedItems']).toEqual([]);
    });

    it('a reload drops the selection of a run now in use, and keeps what is still there', () => {
        storage.listRuns.mockReturnValue(of([run('J1'), J3]));
        const fixture = setup({ expandedRuns: ['J1', 'J3'] });
        tick(fixture, 'J1_dev', OLD);
        tick(fixture, 'J3_dev', OLD);
        storage.listRuns.mockReturnValue(of([run('J1', { blocked: 'job J1 is running' }), J3]));
        reload(fixture);
        expect(modalData()['selectedItems']).toEqual([`J3/${OLD}`]);
    });

    it('the selection of a collapsed card is reconciled too', () => {
        const fixture = setup({ expandedRuns: ['J1'] });
        tick(fixture, 'J1_dev', OLD);
        toggle(fixture, 'J1_dev');
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 1000 B');
        storage.getRun.mockReturnValue(of(detail('J1', { items: [item(NEW)] })));
        reload(fixture);
        expect(modalData()['selectedItems']).toEqual([]);
    });

    it('a detail that fails for a while keeps the ticks of its run, and Retry brings them back', () => {
        const fixture = setup({ expandedRuns: ['J1'] });
        tick(fixture, 'J1_dev', OLD);
        toggle(fixture, 'J1_dev');
        storage.getRun.mockReturnValueOnce(refusal('the disk is asleep', 500));
        reload(fixture);
        expect(modalData()['selectedItems']).toEqual([`J1/${OLD}`]);
        expect(text(card(fixture, 'J1_dev'))).toContain('the disk is asleep');
        pressIn(fixture, 'J1_dev', '[data-action="retry"]');
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 1000 B');
        expect(text(card(fixture, 'J1_dev'))).not.toContain('the disk is asleep');
    });

    it.each([404, 409])('a detail refused with %i drops the ticks of its run', status => {
        const fixture = setup({ expandedRuns: ['J1'] });
        tick(fixture, 'J1_dev', OLD);
        storage.getRun.mockReturnValue(refusal('no such run', status));
        reload(fixture);
        expect(modalData()['selectedItems']).toEqual([]);
    });

    it('Delete selected names a run whose ticks it could not read as skipped', () => {
        storage.listRuns.mockReturnValue(of([run('J1'), J3]));
        const fixture = setup({ expandedRuns: ['J1', 'J3'] });
        tick(fixture, 'J1_dev', OLD);
        tick(fixture, 'J3_dev', OLD);
        storage.getRun.mockImplementation((id: string) =>
            id === 'J3' ? refusal('the disk is asleep', 500) : of(detail(id)));
        reload(fixture);
        press(fixture, find(fixture, 'delete-selected'));
        expect(storage.cleanupRun.mock.calls.map(c => c[0])).toEqual(['J1']);
        expect(confirmed()!.message)
            .toContain('/out/J3_dev: its selected checkpoints could not be loaded (the disk is asleep)');
    });

    it('a late list answer after a newer reload is dropped', () => {
        const old = new Subject<StorageRun[]>();
        storage.listRuns.mockReturnValueOnce(old).mockReturnValueOnce(of([J3]));
        const fixture = setup();
        reload(fixture);
        expect(cards(fixture).map(c => text(c.querySelector('.cp-title')))).toEqual(['J3_dev']);
        old.next([run('J1')]);
        fixture.detectChanges();
        expect(cards(fixture).map(c => text(c.querySelector('.cp-title')))).toEqual(['J3_dev']);
    });

    it('a late dry run after another action is dropped and opens no confirm', () => {
        const late = new Subject<CleanupResult>();
        storage.listRuns.mockReturnValue(of([run('J1'), J3]));
        storage.cleanupRun.mockReturnValueOnce(late);
        const fixture = setup({ expandedRuns: ['J1', 'J3'] });
        pressIn(fixture, 'J1_dev', '[data-action="delete-all"]');
        expect(all(fixture)).toContain('Checking what can be deleted');
        pressIn(fixture, 'J3_dev', '[data-preset="keep_last"]');
        late.next(plan('J1', { preset: 'delete_all', dry_run: true }));
        late.complete();
        fixture.detectChanges();
        expect(confirmed()).toBeNull();
        expect(all(fixture)).not.toContain('Checking what can be deleted');
        expect(card(fixture, 'J3_dev').querySelector('[data-action="apply"]')).not.toBeNull();
    });

    it('a dry run of a selection changed meanwhile is dropped', () => {
        const late = new Subject<CleanupResult>();
        storage.cleanupRun.mockReturnValueOnce(late);
        const fixture = setup({ expandedRuns: ['J1'] });
        tick(fixture, 'J1_dev', OLD);
        press(fixture, find(fixture, 'delete-selected'));
        tick(fixture, 'J1_dev', OLD);
        late.next(plan('J1', { preset: 'delete_selected', names: [OLD], dry_run: true }));
        late.complete();
        fixture.detectChanges();
        expect(confirmed()).toBeNull();
    });

    it('a late detail for a collapsed card after a reload is dropped', () => {
        const late = new Subject<StorageRunDetail>();
        storage.getRun.mockReturnValueOnce(late);
        const fixture = setup();
        toggle(fixture, 'J1_dev');
        toggle(fixture, 'J1_dev');
        reload(fixture);
        late.next(detail('J1', { items: [item('checkpoint-000999')] }));
        fixture.detectChanges();
        toggle(fixture, 'J1_dev');
        expect(storage.getRun).toHaveBeenCalledTimes(2);
        expect(text(card(fixture, 'J1_dev'))).toContain(OLD);
        expect(text(card(fixture, 'J1_dev'))).not.toContain('checkpoint-000999');
    });
});

describe('CheckpointsSectionComponent — a batch', () => {
    const outcome = (id: string) => ({
        runId: id, runName: `${id}_dev`, runDir: `/out/${id}_dev`, deleted: 1, freed: 1000,
        failed: [] as { name: string; error: string }[], error: null as string | null,
    });

    it('while a batch runs every action is disabled and progress is shown', () => {
        storage.batch.set({ running: true, total: 2, done: 1, outcomes: [outcome('J1')] });
        const fixture = setup({ expandedRuns: ['J1'], selectedItems: [`J1/${OLD}`] });
        expect(all(fixture)).toContain('Deleting 1 of 2');
        const live = (Array.from(fixture.nativeElement.querySelectorAll('button, input')) as HTMLButtonElement[])
            .filter(b => !b.disabled).map(b => b.getAttribute('data-action') ?? text(b));
        expect(live).toEqual(['toggle', 'toggle', 'Close']);
    });

    it('the list is loaded again once when a batch ends, not at each of its runs', () => {
        storage.batch.set({ running: true, total: 2, done: 0, outcomes: [] });
        const fixture = setup();
        storage.batch.set({ running: true, total: 2, done: 1, outcomes: [outcome('J1')] });
        fixture.detectChanges();
        TestBed.tick();
        expect(storage.listRuns).toHaveBeenCalledTimes(1);
        storage.batch.set({ running: false, total: 2, done: 2, outcomes: [outcome('J1'), outcome('J3')] });
        fixture.detectChanges();
        TestBed.tick();
        expect(storage.listRuns).toHaveBeenCalledTimes(2);
        storage.batch.set(null);
        fixture.detectChanges();
        TestBed.tick();
        expect(storage.listRuns).toHaveBeenCalledTimes(2);
    });

    it('a run whose answer was lost is not listed as not deleted', () => {
        storage.batch.set({ running: false, total: 1, done: 1, outcomes: [{ ...outcome('J1'), deleted: 0, lost: true }] });
        const fixture = setup();
        const list = text(fixture.nativeElement.querySelector('.cp-failures'));
        expect(list).toContain('/out/J1_dev: no answer; the delete may still be running or done');
        expect(list).not.toContain('Not deleted');
        expect(find(fixture, 'dismiss')).not.toBeNull();
    });

    it('a finished batch lists each failure with its reason', () => {
        storage.batch.set({
            running: false, total: 2, done: 2, outcomes: [
                { ...outcome('J1'), deleted: 0, error: 'job J1 is pending' },
                { ...outcome('J3'), failed: [{ name: NEW, error: 'skipped: a file in it is in use' }] },
            ],
        });
        const fixture = setup();
        const list = text(fixture.nativeElement.querySelector('.cp-failures'));
        for (const part of ['/out/J1_dev', 'job J1 is pending', '/out/J3_dev', NEW, 'skipped: a file in it is in use']) {
            expect(list).toContain(part);
        }
        press(fixture, find(fixture, 'dismiss'));
        expect(storage.dismissBatch).toHaveBeenCalledTimes(1);
        storage.batch.set({ running: false, total: 1, done: 1, outcomes: [outcome('J1')] });
        fixture.detectChanges();
        expect(fixture.nativeElement.querySelector('.cp-failures')).toBeNull();
    });
});

describe('CheckpointsSectionComponent — across the confirm', () => {
    it('an instance built after the confirm restores expanded cards and selection from the modal data', () => {
        const first = setup();
        toggle(first, 'J1_dev');
        tick(first, 'J1_dev', NEW);
        press(first, find(first, 'delete-selected'));
        expect(confirmed()).not.toBeNull();
        first.destroy();
        TestBed.inject(OverlayStore).closeModal();
        const kept = modalData() as { expandedRuns: string[]; selectedItems: string[] };
        const second = build({ expandedRuns: kept.expandedRuns, selectedItems: kept.selectedItems });
        expect(text(card(second, 'J1_dev'))).toContain(OLD);
        expect((row(card(second, 'J1_dev'), NEW).querySelector('input') as HTMLInputElement).checked).toBe(true);
        expect(text(second.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 1000 B');
    });

    const titles = (fixture: Fixture) => cards(fixture).map(c => text(c.querySelector('.cp-title')));

    it('a confirm keeps the list for the section built after it, until the newer answer', () => {
        const first = setup();
        pressIn(first, 'J1_dev', '[data-action="delete-all"]');
        first.destroy();
        TestBed.inject(OverlayStore).closeModal();
        const kept = modalData()['keptRuns'] as StorageRun[];
        expect(kept.map(r => r.run_id)).toEqual(['J1', 'J2']);
        const list = new Subject<StorageRun[]>();
        storage.listRuns.mockReturnValue(list);
        const second = build({ keptRuns: kept });
        expect(titles(second)).toEqual(['J1_dev', 'J2_dev']);
        list.next([J3]);
        second.detectChanges();
        expect(titles(second)).toEqual(['J3_dev']);
        expect(modalData()['keptRuns']).toBeUndefined();
    });

    it('Clear all and Delete all wait for the fresh list', () => {
        const list = new Subject<StorageRun[]>();
        storage.listRuns.mockReturnValue(list);
        const fixture = setup({ keptRuns: [run('J1')] });
        const deleteAll = () => card(fixture, 'J1_dev').querySelector('[data-action="delete-all"]') as HTMLButtonElement;
        expect([find(fixture, 'clear-all')!.disabled, deleteAll().disabled]).toEqual([true, true]);
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('Refreshing');
        list.next([run('J1')]);
        fixture.detectChanges();
        expect([find(fixture, 'clear-all')!.disabled, deleteAll().disabled]).toEqual([false, false]);
        expect(all(fixture)).not.toContain('Refreshing');
    });

    it('a list kept from before a batch that ended is not shown', () => {
        storage.listRuns.mockReturnValue(new Subject<StorageRun[]>());
        storage.batch.set({ running: false, total: 1, done: 1, outcomes: [] });
        const fixture = setup({ keptRuns: [run('J1')] });
        expect(titles(fixture)).toEqual([]);
        expect(all(fixture)).toContain('Loading runs');
    });

    it('with a kept list nothing is fetched while the batch runs, and everything once at its end', () => {
        storage.batch.set({ running: true, total: 1, done: 0, outcomes: [] });
        const fixture = setup({ expandedRuns: ['J1'], selectedItems: [`J1/${OLD}`, `J1/${NEW}`], keptRuns: [run('J1'), J2] });
        expect(titles(fixture)).toEqual(['J1_dev', 'J2_dev']);
        expect(storage.listRuns).not.toHaveBeenCalled();
        expect(storage.getRun).not.toHaveBeenCalled();
        storage.getRun.mockReturnValue(of(detail('J1', { items: [item(NEW)] })));
        reload(fixture);
        expect(storage.listRuns).toHaveBeenCalledTimes(1);
        expect(storage.getRun.mock.calls).toEqual([['J1']]);
        expect(modalData()['selectedItems']).toEqual([`J1/${NEW}`]);
    });

    it('a card opened while the batch runs leaves the other selections alone', () => {
        storage.batch.set({ running: true, total: 1, done: 0, outcomes: [] });
        const fixture = setup({ selectedItems: [`J1/${OLD}`], keptRuns: [run('J1'), J3] });
        toggle(fixture, 'J3_dev');
        expect(text(card(fixture, 'J3_dev'))).toContain(OLD);
        storage.listRuns.mockReturnValue(of([run('J1'), J3]));
        reload(fixture);
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 1000 B');
    });

    it('without a kept list the runs are loaded though a batch runs', () => {
        storage.batch.set({ running: true, total: 1, done: 0, outcomes: [] });
        expect(titles(setup())).toEqual(['J1_dev', 'J2_dev']);
        expect(storage.listRuns).toHaveBeenCalledTimes(1);
    });

    it('a restored selection waits for its detail before it is dropped or counted', () => {
        const late = new Subject<StorageRunDetail>();
        storage.getRun.mockReturnValue(late as Observable<StorageRunDetail>);
        const fixture = setup({ selectedItems: [`J1/${OLD}`, 'J1/checkpoint-000999'] });
        expect(storage.getRun).toHaveBeenCalledWith('J1');
        expect(find(fixture, 'delete-selected')).toBeNull();
        late.next(detail('J1'));
        fixture.detectChanges();
        expect(text(fixture.nativeElement.querySelector('.modal-foot'))).toContain('1 selected · 1000 B');
        expect(modalData()['selectedItems']).toEqual([`J1/${OLD}`]);
    });
});
