import { TestBed } from '@angular/core/testing';
import { provideHttpClient, withInterceptors } from '@angular/common/http';
import { HttpClientTestingModule, HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { transientErrorInterceptor } from '../interceptors/transient-error.interceptor';
import { StorageService, storageErrorText, type BatchStep, type CleanupResult, type StorageHttpError } from './storage.service';
import { RuntimeConfigService } from './runtime-config.service';
import { ToastService } from './toast';

const RESULT: CleanupResult = {
    dry_run: false,
    blocked: null,
    delete: [{ name: 'checkpoint-000100', bytes: 1000, resume: false }],
    keep: [],
    bytes_freed: 1000,
    plan_token: 't1',
    results: [{ name: 'checkpoint-000100', deleted: true, error: null }],
};

/** The server's refusal while all its storage slots are taken. */
const BUSY = { detail: 'Storage is busy; try again shortly', error_code: 'STORAGE_BUSY' };

describe('StorageService', () => {
    let svc: StorageService;
    let http: HttpTestingController;
    let toast: { success: ReturnType<typeof vi.fn>; error: ReturnType<typeof vi.fn> };

    beforeEach(() => {
        toast = { success: vi.fn(), error: vi.fn() };
        TestBed.configureTestingModule({
            imports: [HttpClientTestingModule],
            providers: [
                StorageService,
                { provide: RuntimeConfigService, useValue: { apiUrl: '/api' } },
                { provide: ToastService, useValue: toast },
            ],
        });
        svc = TestBed.inject(StorageService);
        http = TestBed.inject(HttpTestingController);
    });

    afterEach(() => {
        vi.useRealTimers();
        http.verify();
    });

    it('lists runs with their sizes, filtered by a dataset when one is given', () => {
        svc.listRuns().subscribe();
        http.expectOne('/api/storage/runs?sizes=true').flush([]);
        svc.listRuns('my ds').subscribe();
        const req = http.expectOne(r => r.url === '/api/storage/runs');
        expect(req.request.params.get('dataset')).toBe('my ds');
        expect(req.request.params.get('sizes')).toBe('true');
        req.flush([]);
    });

    it('gets a run by run id, encoded', () => {
        svc.getRun('a/b').subscribe();
        const req = http.expectOne('/api/storage/runs/a%2Fb');
        expect(req.request.method).toBe('GET');
        req.flush({});
    });

    it('posts a cleanup body to the encoded run', () => {
        const body = { preset: 'keep_last' as const, dry_run: true };
        svc.cleanupRun('a/b', body).subscribe();
        const req = http.expectOne('/api/storage/runs/a%2Fb/cleanup');
        expect(req.request.method).toBe('POST');
        expect(req.request.body).toEqual(body);
        req.flush(RESULT);
    });

    it('a dry run asks a busy server again, three times at most', () => {
        vi.useFakeTimers();
        const seen: unknown[] = [];
        const ask = () => svc.cleanupRun('J1', { preset: 'keep_last', dry_run: true })
            .subscribe({ next: v => seen.push(v), error: (e: { status: number }) => seen.push(e.status) });
        const busy = () => http.expectOne('/api/storage/runs/J1/cleanup')
            .flush(BUSY, { status: 503, statusText: 'Busy' });
        const waits = [1000, 2000, 4000];
        ask();
        for (const wait of waits) {
            busy();
            vi.advanceTimersByTime(wait - 1);
            http.expectNone('/api/storage/runs/J1/cleanup');
            vi.advanceTimersByTime(1);
        }
        http.expectOne('/api/storage/runs/J1/cleanup').flush(RESULT);
        expect(seen).toEqual([RESULT]);
        ask();
        for (const wait of waits) {
            busy();
            vi.advanceTimersByTime(wait);
        }
        busy();
        expect(seen).toEqual([RESULT, 503]);
    });

    it('a dry run without an answer ends as an error after its deadline, never sent again', () => {
        vi.useFakeTimers();
        const seen: string[] = [];
        svc.cleanupRun('J1', { preset: 'keep_last', dry_run: true })
            .subscribe({ next: () => seen.push('answer'), error: (e: { message: string }) => seen.push(e.message) });
        const sent = http.expectOne('/api/storage/runs/J1/cleanup');
        vi.advanceTimersByTime(10 * 60_000 - 1);
        expect(seen).toEqual([]);
        vi.advanceTimersByTime(1);
        expect(seen).toEqual(['no answer in 10 minutes']);
        expect(sent.cancelled).toBe(true);
        vi.advanceTimersByTime(3_600_000);
        http.expectNone('/api/storage/runs/J1/cleanup');
    });

    it.each([
        ['a server that is down', { detail: 'upstream down' }],
        ['another refusal', { detail: 'no', error_code: 'HTTP_503' }],
    ])('a 503 of %s is not asked again', (_who, body) => {
        vi.useFakeTimers();
        const seen: number[] = [];
        svc.cleanupRun('J1', { preset: 'keep_last', dry_run: true }).subscribe({ error: (e: { status: number }) => seen.push(e.status) });
        http.expectOne('/api/storage/runs/J1/cleanup').flush(body, { status: 503, statusText: 'x' });
        expect(seen).toEqual([503]);
        vi.advanceTimersByTime(60_000);
        http.expectNone('/api/storage/runs/J1/cleanup');
    });

    /** The service behind the interceptor the app installs. */
    function throughInterceptor(): void {
        TestBed.resetTestingModule();
        TestBed.configureTestingModule({
            providers: [
                provideHttpClient(withInterceptors([transientErrorInterceptor])), provideHttpClientTesting(),
                { provide: RuntimeConfigService, useValue: { apiUrl: '/api' } },
                { provide: ToastService, useValue: toast },
            ],
        });
        svc = TestBed.inject(StorageService);
        http = TestBed.inject(HttpTestingController);
    }

    it("an exhausted busy cleanup keeps the server's reason through the app's interceptor", () => {
        vi.useFakeTimers();
        throughInterceptor();
        const url = '/api/storage/runs/J1/cleanup';
        const exhaust = () => {
            for (const wait of [1000, 2000, 4000, 0]) {
                http.expectOne(url).flush(BUSY, { status: 503, statusText: 'Busy' });
                vi.advanceTimersByTime(wait);
            }
            http.expectNone(url);
        };
        const seen: string[] = [];
        svc.cleanupRun('J1', { preset: 'keep_last', dry_run: true })
            .subscribe({ error: (e: StorageHttpError) => seen.push(storageErrorText(e)) });
        exhaust();
        expect(seen).toEqual([BUSY.detail]);
        svc.applyBatch([{ runId: 'J1', runName: 'J1_dev', runDir: '/out/J1_dev', body: { preset: 'delete_all', dry_run: false } }]);
        exhaust();
        expect(svc.batch()).toMatchObject({ running: false, outcomes: [{ error: BUSY.detail, lost: false }] });
    });

    it("the list and a detail ask a busy server again through the app's interceptor", () => {
        vi.useFakeTimers();
        throughInterceptor();
        const seen: unknown[] = [];
        svc.listRuns().subscribe(v => seen.push(v));
        svc.getRun('J1').subscribe(v => seen.push(v));
        for (const url of ['/api/storage/runs?sizes=true', '/api/storage/runs/J1']) {
            http.expectOne(url).flush(BUSY, { status: 503, statusText: 'Busy' });
        }
        vi.advanceTimersByTime(1000);
        http.expectOne('/api/storage/runs?sizes=true').flush(['list']);
        http.expectOne('/api/storage/runs/J1').flush('detail');
        expect(seen).toEqual([['list'], 'detail']);
    });

    it('a purge notice is a new object each time, the same dataset twice included', () => {
        expect(svc.latentPurged()).toBeNull();
        svc.notifyLatentPurged('ds1');
        const first = svc.latentPurged();
        svc.notifyLatentPurged('ds1');
        expect(svc.latentPurged()).toEqual({ dataset: 'ds1' });
        expect(svc.latentPurged()).not.toBe(first);
    });

    describe('batch', () => {
        const step = (id: string): BatchStep => ({
            runId: id, runName: `${id}_dev`, runDir: `/out/${id}_dev`,
            body: { preset: 'delete_all', dry_run: false, confirm_delete: ['checkpoint-000100'], plan_token: `t-${id}` },
        });
        const url = (id: string) => `/api/storage/runs/${id}/cleanup`;

        it('a batch applies its runs one at a time, in order', () => {
            expect(svc.applyBatch([step('J1'), step('J3')])).toBe(true);
            const first = http.expectOne(url('J1'));
            http.expectNone(url('J3'));
            expect(first.request.body).toEqual(step('J1').body);
            expect(svc.batch()).toEqual({ running: true, total: 2, done: 0, outcomes: [] });
            first.flush(RESULT);
            expect(svc.batch()?.done).toBe(1);
            expect(svc.batch()?.running).toBe(true);
            http.expectOne(url('J3')).flush(RESULT);
            expect(svc.batch()?.running).toBe(false);
            expect(toast.success).toHaveBeenCalledTimes(1);
            expect(toast.success).toHaveBeenCalledWith('Deleted 2 items, freed 2.0 KB.');
            expect(toast.error).not.toHaveBeenCalled();
        });

        it('a refused run does not stop the batch', () => {
            svc.applyBatch([step('J1'), step('J3')]);
            http.expectOne(url('J1')).flush({ detail: 'job J1 is pending' }, { status: 409, statusText: 'Conflict' });
            http.expectOne(url('J3')).flush(RESULT);
            const batch = svc.batch()!;
            expect([batch.running, batch.total, batch.done]).toEqual([false, 2, 2]);
            expect(batch.outcomes[0]).toEqual({
                runId: 'J1', runName: 'J1_dev', runDir: '/out/J1_dev',
                deleted: 0, freed: 0, failed: [], error: 'job J1 is pending', lost: false,
            });
            expect(toast.success).not.toHaveBeenCalled();
            expect(toast.error).toHaveBeenCalledTimes(1);
            const said = toast.error.mock.calls[0][0] as string;
            expect(said).toContain('/out/J1_dev: job J1 is pending');
            expect(said).toContain('Deleted 1 item, freed 1000 B');
        });

        const refuse = (id: string, status: number, body: object = { detail: 'refused' }) =>
            http.expectOne(url(id)).flush(body, { status, statusText: 'x' });
        const RUNNING = { detail: 'another storage cleanup is running', error_code: 'STORAGE_CLEANUP_RUNNING' };

        it('a busy server is asked again before the run is refused', () => {
            vi.useFakeTimers();
            svc.applyBatch([step('J1')]);
            refuse('J1', 503, BUSY);
            http.expectNone(url('J1'));
            vi.advanceTimersByTime(1000);
            http.expectOne(url('J1')).flush(RESULT);
            expect(svc.batch()!.outcomes[0]).toMatchObject({ deleted: 1, error: null });
        });

        it.each([0, 502, 504, 524])('a lost answer (%i) is neither deleted nor failed, and the next run goes on', status => {
            svc.applyBatch([step('J1'), step('J3')]);
            if (status) refuse('J1', status);
            else http.expectOne(url('J1')).error(new ProgressEvent('error'));
            http.expectOne(url('J3')).flush(RESULT);
            expect(svc.batch()!.outcomes[0]).toMatchObject({ deleted: 0, freed: 0, failed: [], error: null, lost: true });
            const said = toast.error.mock.calls[0][0] as string;
            expect(said).toContain('Deleted 1 item, freed 1000 B.');
            expect(said).toContain('/out/J1_dev: no answer; the delete may still be running or done');
            expect(said).not.toContain('Not deleted');
        });

        it('a stalled apply becomes unknown after its deadline and releases the batch', () => {
            vi.useFakeTimers();
            svc.applyBatch([step('J1'), step('J3')]);
            http.expectOne(url('J1'));
            vi.advanceTimersByTime(4 * 3_600_000 - 1);
            http.expectNone(url('J3'));
            vi.advanceTimersByTime(1);
            http.expectNone(url('J1'));
            http.expectOne(url('J3')).flush(RESULT);
            expect(svc.batch()).toMatchObject({ running: false, done: 2 });
            expect(svc.batch()!.outcomes[0]).toMatchObject({ deleted: 0, freed: 0, failed: [], error: null, lost: true });
            expect(toast.error.mock.calls[0][0]).toContain('/out/J1_dev: no answer; the delete may still be running or done');
            expect(svc.applyBatch([step('J1')])).toBe(true);
            http.expectOne(url('J1')).flush(RESULT);
        });

        it('a batch ends even when no run answers', () => {
            vi.useFakeTimers();
            svc.applyBatch([step('J1'), step('J3')]);
            vi.advanceTimersByTime(8 * 3_600_000);
            http.match(() => true);
            expect(svc.batch()).toMatchObject({ running: false, done: 2 });
            expect(svc.batch()!.outcomes.map(o => o.lost)).toEqual([true, true]);
        });

        it('waits for another cleanup to end before the next run', () => {
            vi.useFakeTimers();
            svc.applyBatch([step('J1'), step('J3')]);
            refuse('J1', 504);
            refuse('J3', 409, RUNNING);
            vi.advanceTimersByTime(5000);
            refuse('J3', 409, RUNNING);
            vi.advanceTimersByTime(5000);
            http.expectOne(url('J3')).flush(RESULT);
            expect(svc.batch()!.outcomes[1]).toMatchObject({ deleted: 1, error: null });
        });

        it('gives up on another cleanup after a minute', () => {
            vi.useFakeTimers();
            svc.applyBatch([step('J1')]);
            for (let waited = 0; waited < 60; waited += 5) {
                refuse('J1', 409, RUNNING);
                expect(svc.batch()!.running).toBe(true);
                vi.advanceTimersByTime(5000);
            }
            refuse('J1', 409, RUNNING);
            expect(svc.batch()!.outcomes[0].error).toBe('another storage cleanup is running');
        });

        it('a second batch while one runs is refused, and an empty one sends nothing', () => {
            expect(svc.applyBatch([])).toBe(false);
            expect(svc.batch()).toBeNull();
            svc.applyBatch([step('J1')]);
            expect(svc.applyBatch([step('J3')])).toBe(false);
            http.expectNone(url('J3'));
            http.expectOne(url('J1')).flush(RESULT);
            http.expectNone(url('J3'));
            expect(svc.applyBatch([step('J3')])).toBe(true);
            http.expectOne(url('J3')).flush(RESULT);
        });

        it('a failed item is an outcome, not a success', () => {
            svc.applyBatch([step('J1')]);
            http.expectOne(url('J1')).flush({
                ...RESULT, bytes_freed: 0,
                results: [{ name: 'checkpoint-000100', deleted: false, error: 'skipped: a file in it is in use' }],
            });
            expect(svc.batch()!.outcomes[0]).toMatchObject({
                deleted: 0, error: null,
                failed: [{ name: 'checkpoint-000100', error: 'skipped: a file in it is in use' }],
            });
            expect(toast.success).not.toHaveBeenCalled();
            expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('/out/J1_dev, checkpoint-000100: skipped'));
        });

        it("a partly failed run counts what went and only the server's freed bytes", () => {
            svc.applyBatch([step('J1')]);
            http.expectOne(url('J1')).flush({
                ...RESULT, bytes_freed: 700,
                delete: ['a', 'b', 'c'].map(name => ({ name, bytes: 1000, resume: false })),
                results: [
                    { name: 'a', deleted: true, error: null },
                    { name: 'b', deleted: false, error: 'skipped: locked' },
                    { name: 'c', deleted: false, error: null },
                ],
            });
            expect(svc.batch()!.outcomes[0]).toMatchObject({
                deleted: 1, freed: 700,
                failed: [{ name: 'b', error: 'skipped: locked' }, { name: 'c', error: 'unknown error' }],
            });
            expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('Deleted 1 item, freed 700 B'));
        });

        it('a finished batch can be dismissed, a running one cannot', () => {
            svc.applyBatch([step('J1')]);
            svc.dismissBatch();
            expect(svc.batch()?.running).toBe(true);
            http.expectOne(url('J1')).flush(RESULT);
            svc.dismissBatch();
            expect(svc.batch()).toBeNull();
        });
    });
});
