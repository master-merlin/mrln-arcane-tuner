/**
 * CheckpointsSectionComponent — run folders and their retention cleanup.
 *
 * A delete is irreversible, so it only fires from the confirm modal's
 * onConfirm, with exactly the names and token of the preview the user saw;
 * an answer for a run, preset or N no longer shown never lands.
 */
import { TestBed } from '@angular/core/testing';
import { signal } from '@angular/core';
import { Subject, of, throwError } from 'rxjs';
import { CheckpointsSectionComponent } from './checkpoints-section.component';
import { OverlayStore } from '../../state/overlay.store';
import { StorageService, type CleanupResult, type StorageRun, type StorageRunDetail } from '../../services/storage.service';
import { ToastService } from '../../services/toast';

/** A run addressed by its run id `id`; its one job is `job-<id>`. */
function run(id: string, extra: Partial<StorageRun> = {}): StorageRun {
    return {
        run_id: id, run_dir: `/out/${id}_dev`, job_id: `job-${id}`, run_name: `${id}_dev`, lora_name: id,
        definition_id: 'flux/dev',
        jobs: [{ id: `job-${id}`, status: 'completed', created_at: 1 }], datasets: ['ds1'], exists: true,
        blocked: null, state_count: 2, weights_count: 2, has_final: false, bytes: 2000, ...extra,
    };
}

function detail(id: string, extra: Partial<StorageRunDetail> = {}): StorageRunDetail {
    return {
        ...run(id),
        items: [
            { name: 'checkpoint-000100', kind: 'state', step: 100, is_final: false, bytes: 1000,
              link: false, problem: null, resume: false, score: 0.3, score_step: 80 },
            { name: 'checkpoint-000200', kind: 'state', step: 200, is_final: false, bytes: 1000,
              link: false, problem: null, resume: true, score: null, score_step: null },
        ],
        bytes: 2000,
        presets: [
            { id: 'keep_last', available: true, reason: null },
            { id: 'keep_final', available: false, reason: 'this run has no final save' },
            { id: 'keep_every_nth', available: true, reason: null },
        ],
        ...extra,
    };
}

const PREVIEW: CleanupResult = {
    dry_run: true, blocked: null, delete: [{ name: 'checkpoint-000100', bytes: 1000, resume: false }],
    keep: [{ name: 'checkpoint-000200', reason: 'resume' }], bytes_freed: 1000, plan_token: 'tok', results: [],
};

let storage: {
    listRuns: ReturnType<typeof vi.fn>; getRun: ReturnType<typeof vi.fn>;
    cleanupRun: ReturnType<typeof vi.fn>; apply: ReturnType<typeof vi.fn>;
    applied: ReturnType<typeof signal<{ runId: string; result: CleanupResult } | null>>;
};
let toast: { success: ReturnType<typeof vi.fn>; error: ReturnType<typeof vi.fn>; info: ReturnType<typeof vi.fn> };

function setup(inputs: { datasetName?: string; runId?: string } = {}) {
    TestBed.configureTestingModule({
        providers: [
            OverlayStore,
            { provide: StorageService, useValue: storage },
            { provide: ToastService, useValue: toast },
        ],
    });
    TestBed.inject(OverlayStore).openModal('cache', { section: 'checkpoints' });
    const fixture = TestBed.createComponent(CheckpointsSectionComponent);
    fixture.componentRef.setInput('datasetName', inputs.datasetName);
    fixture.componentRef.setInput('runId', inputs.runId);
    fixture.detectChanges();
    return fixture;
}

function text(fixture: { nativeElement: HTMLElement }): string {
    return fixture.nativeElement.textContent ?? '';
}

/** Open a run the way a user does: click its rendered row. */
function clickRun(fixture: any, runDir: string): void {
    const rows = Array.from(fixture.nativeElement.querySelectorAll('tr.cp-row')) as HTMLElement[];
    rows.find(r => r.textContent?.includes(runDir))!.click();
    fixture.detectChanges();
}

beforeEach(() => {
    storage = {
        listRuns: vi.fn().mockReturnValue(of([run('J1'), run('J2', { blocked: 'job J2 is pending' })])),
        getRun: vi.fn((id: string) => of(detail(id))),
        cleanupRun: vi.fn().mockReturnValue(of(PREVIEW)),
        apply: vi.fn(),
        applied: signal(null),
    };
    toast = { success: vi.fn(), error: vi.fn(), info: vi.fn() };
});

describe('CheckpointsSectionComponent — runs', () => {
    it("lists runs and loads a run's items on open", () => {
        const fixture = setup({ datasetName: 'ds1' });
        expect(storage.listRuns).toHaveBeenCalledWith('ds1');
        expect(text(fixture)).toContain('J1_dev');
        clickRun(fixture, '/out/J1_dev');
        expect(storage.getRun).toHaveBeenCalledWith('J1');
        expect(text(fixture)).toContain('checkpoint-000100');
        expect(text(fixture)).toContain('0.3 @ 80');
        expect(text(fixture)).toContain('resume');
        const data = TestBed.inject(OverlayStore).topModal()?.data as Record<string, unknown>;
        expect(data['runId']).toBe('J1');
    });

    it('a blocked run shows the reason and cannot be previewed', () => {
        storage.getRun = vi.fn((id: string) => of(detail(id, { blocked: 'job J2 is pending' })));
        const fixture = setup({ runId: 'J2' });
        expect(text(fixture)).toContain('job J2 is pending');
        const preview = fixture.nativeElement.querySelector('[data-action="preview"]') as HTMLButtonElement;
        expect(preview.disabled).toBe(true);
    });
});

describe('CheckpointsSectionComponent — presets', () => {
    it('the validation preset is offered only when the response holds it', () => {
        const fixture = setup({ runId: 'J1' });
        const values = () => Array.from(fixture.nativeElement.querySelectorAll('option'))
            .map(o => (o as HTMLOptionElement).value);
        expect(values()).not.toContain('keep_best_validation');
        storage.getRun = vi.fn((id: string) => of(detail(id, {
            presets: [...detail(id).presets, { id: 'keep_best_validation', available: true, reason: null }],
        })));
        (fixture.componentInstance as any).closeRun();
        fixture.detectChanges();
        clickRun(fixture, '/out/J1_dev');
        expect(values()).toContain('keep_best_validation');
    });

    it('an unavailable preset is disabled with its reason', () => {
        const fixture = setup({ runId: 'J1' });
        const opt = fixture.nativeElement.querySelector('option[value="keep_final"]') as HTMLOptionElement;
        expect(opt.disabled).toBe(true);
        expect(opt.title).toBe('this run has no final save');
    });
});

describe('CheckpointsSectionComponent — apply', () => {
    function previewed() {
        const fixture = setup({ runId: 'J1' });
        (fixture.componentInstance as any).preview();
        fixture.detectChanges();
        return fixture;
    }

    it('apply fires only from the confirm with the previewed names and token', () => {
        storage.apply = vi.fn().mockReturnValue(of({ ...PREVIEW, dry_run: false,
            results: [{ name: 'checkpoint-000100', deleted: true, error: null }] }));
        const fixture = previewed();
        expect(storage.cleanupRun).toHaveBeenCalledWith('J1', { preset: 'keep_last', every_n: null, dry_run: true });
        expect(text(fixture)).toContain('Frees 1000 B');
        const overlay = TestBed.inject(OverlayStore);
        const openSpy = vi.spyOn(overlay, 'openModal');

        (fixture.nativeElement.querySelector('[data-action="delete"]') as HTMLButtonElement).click();
        expect(openSpy).toHaveBeenCalledWith('confirm', expect.objectContaining({ destructive: true, confirmLabel: 'Delete' }));
        expect(storage.apply).not.toHaveBeenCalled();

        (openSpy.mock.calls.at(-1)![1] as { onConfirm: () => void }).onConfirm();
        expect(storage.apply).toHaveBeenCalledWith('J1', {
            preset: 'keep_last', every_n: null, dry_run: false,
            confirm_delete: ['checkpoint-000100'], plan_token: 'tok',
        });
        expect(toast.success).toHaveBeenCalledWith(expect.stringContaining('Deleted 1 item'));
    });

    it('an instance made after the confirm reopens the run and reloads when the apply answers', () => {
        const fixture = setup({ runId: 'J1' });
        expect(storage.getRun).toHaveBeenCalledTimes(1);
        storage.applied.set({ runId: 'J1', result: PREVIEW });
        fixture.detectChanges();
        TestBed.tick();
        expect(storage.getRun).toHaveBeenCalledTimes(2);
        expect(storage.listRuns).toHaveBeenCalledTimes(2);
    });

    it("an apply on another run refreshes the list but keeps the open run's preview", () => {
        const fixture = setup({ runId: 'J2' });
        (fixture.componentInstance as any).preview();
        fixture.detectChanges();
        expect(text(fixture)).toContain('Frees 1000 B');
        storage.applied.set({ runId: 'J1', result: PREVIEW });
        fixture.detectChanges();
        TestBed.tick();
        expect(storage.listRuns).toHaveBeenCalledTimes(2);
        expect(storage.getRun).toHaveBeenCalledTimes(1);
        expect(text(fixture)).toContain('Frees 1000 B');
    });

    it('a preview that answers blocked shows its reason and no Delete', () => {
        storage.cleanupRun = vi.fn().mockReturnValue(of({ ...PREVIEW, blocked: 'job J1 is running' }));
        const fixture = previewed();
        expect(fixture.nativeElement.querySelector('[data-action="delete"]')).toBeNull();
        expect(text(fixture)).toContain('job J1 is running');
    });

    it('an N below the minimum is shown clamped after blur', () => {
        const fixture = setup({ runId: 'J1' });
        (fixture.componentInstance as any).setPreset('keep_every_nth');
        fixture.detectChanges();
        const input = fixture.nativeElement.querySelector('input[type="number"]') as HTMLInputElement;
        expect(input.value).toBe('2');
        input.value = '1';
        input.dispatchEvent(new Event('change'));
        fixture.detectChanges();
        expect(input.value).toBe('2');
    });

    it('changing the preset clears the preview so Delete is gone', () => {
        const fixture = previewed();
        expect(fixture.nativeElement.querySelector('[data-action="delete"]')).not.toBeNull();
        (fixture.componentInstance as any).setPreset('keep_every_nth');
        fixture.detectChanges();
        expect(fixture.nativeElement.querySelector('[data-action="delete"]')).toBeNull();
        expect(fixture.nativeElement.querySelector('input[type="number"]')).not.toBeNull();
    });
});

describe('CheckpointsSectionComponent — late answers', () => {
    it('a late detail for a run no longer open is dropped', () => {
        const pending: Record<string, Subject<StorageRunDetail>> = { J1: new Subject(), J2: new Subject() };
        storage.getRun = vi.fn((id: string) => pending[id]);
        const fixture = setup();
        const comp = fixture.componentInstance as any;
        comp.openRun('J1');
        comp.openRun('J2');
        pending['J2'].next(detail('J2', { bytes: 2 }));
        pending['J1'].next(detail('J1', { bytes: 1 }));
        fixture.detectChanges();
        expect(comp.detail()?.run_id).toBe('J2');
    });

    it('a late preview after the preset or the run changed is dropped and Delete stays hidden', () => {
        const late = new Subject<CleanupResult>();
        storage.cleanupRun = vi.fn().mockReturnValue(late);
        const fixture = setup({ runId: 'J1' });
        const comp = fixture.componentInstance as any;
        comp.preview();
        comp.setPreset('keep_every_nth');
        late.next(PREVIEW);
        fixture.detectChanges();
        expect(comp.plan()).toBeNull();
        expect(fixture.nativeElement.querySelector('[data-action="delete"]')).toBeNull();
    });
});

describe('CheckpointsSectionComponent — failures', () => {
    function confirmApply(fixture: any) {
        const overlay = TestBed.inject(OverlayStore);
        const openSpy = vi.spyOn(overlay, 'openModal');
        (fixture.componentInstance as any).preview();
        fixture.detectChanges();
        (fixture.nativeElement.querySelector('[data-action="delete"]') as HTMLButtonElement).click();
        (openSpy.mock.calls.at(-1)![1] as { onConfirm: () => void }).onConfirm();
        fixture.detectChanges();
    }

    it('a failed item is named in an error toast', () => {
        storage.apply = vi.fn().mockReturnValue(of({ ...PREVIEW, dry_run: false, bytes_freed: 0,
            results: [{ name: 'checkpoint-000100', deleted: false, error: 'locked by another process' }] }));
        const fixture = setup({ runId: 'J1' });
        confirmApply(fixture);
        expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('checkpoint-000100'));
        expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('locked by another process'));
    });

    it("a 409 on apply shows the server's detail and clears the preview", () => {
        storage.apply = vi.fn().mockReturnValue(throwError(() => ({
            status: 409, error: { detail: 'the run folder changed since the preview; preview again' },
        })));
        const fixture = setup({ runId: 'J1' });
        confirmApply(fixture);
        expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('the run folder changed since the preview'));
        expect((fixture.componentInstance as any).plan()).toBeNull();
    });
});

describe('CheckpointsSectionComponent — telling runs apart', () => {
    it('two runs with one name show their folders and the confirm names the folder', () => {
        const a = run('A', { run_dir: '/a/outputs/run1_dev', run_name: 'run1_dev', jobs: [{ id: 'job-a', status: 'completed', created_at: 1 }] });
        const b = run('B', { run_dir: '/b/outputs/run1_dev', run_name: 'run1_dev', jobs: [{ id: 'job-b', status: 'completed', created_at: 1 }] });
        storage.listRuns = vi.fn().mockReturnValue(of([a, b]));
        storage.getRun = vi.fn((id: string) => of(detail(id, { ...(id === 'A' ? a : b), bytes: 2000 })));
        const fixture = setup();
        for (const shown of ['/a/outputs/run1_dev', '/b/outputs/run1_dev', 'job-a', 'job-b']) {
            expect(text(fixture)).toContain(shown);
        }
        clickRun(fixture, '/b/outputs/run1_dev');
        expect(storage.getRun).toHaveBeenCalledWith('B');
        expect(fixture.nativeElement.querySelector('.cp-head')?.textContent).toContain('/b/outputs/run1_dev');
        const overlay = TestBed.inject(OverlayStore);
        const openSpy = vi.spyOn(overlay, 'openModal');
        (fixture.nativeElement.querySelector('[data-action="preview"]') as HTMLButtonElement).click();
        fixture.detectChanges();
        (fixture.nativeElement.querySelector('[data-action="delete"]') as HTMLButtonElement).click();
        const message = (openSpy.mock.calls.at(-1)![1] as { message: string }).message;
        expect(message).toContain('/b/outputs/run1_dev');
        expect(message).toContain('1 item');
        expect(message).toContain('1000 B');
        expect(storage.cleanupRun).toHaveBeenCalledWith('B', expect.anything());
    });
});

describe('CheckpointsSectionComponent — problems', () => {
    it('an unreadable item shows its problem and is never doomed', () => {
        const broken = detail('J1');
        broken.items[1] = { ...broken.items[1], bytes: 0, problem: 'unreadable: Access is denied' };
        storage.getRun = vi.fn(() => of(broken));
        storage.cleanupRun = vi.fn().mockReturnValue(of({
            ...PREVIEW, keep: [{ name: 'checkpoint-000200', reason: 'unreadable: Access is denied' }],
        }));
        const fixture = setup({ runId: 'J1' });
        const row = (Array.from(fixture.nativeElement.querySelectorAll('tr')) as HTMLElement[])
            .find(r => r.textContent?.includes('checkpoint-000200'))!;
        expect(row.querySelector('.chip.warning')?.textContent).toContain('unreadable');
        (fixture.nativeElement.querySelector('[data-action="preview"]') as HTMLButtonElement).click();
        fixture.detectChanges();
        expect(row.classList.contains('cp-doomed')).toBe(false);
        expect(fixture.nativeElement.querySelector('.cp-kept')?.textContent).toContain('checkpoint-000200');
        expect(fixture.nativeElement.querySelector('.cp-kept')?.textContent).toContain('unreadable: Access is denied');
    });
});
