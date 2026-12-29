import { TestBed } from '@angular/core/testing';
import { HttpClientTestingModule, HttpTestingController } from '@angular/common/http/testing';
import { StorageService, type BatchStep, type CleanupResult } from './storage.service';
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

    afterEach(() => http.verify());

    it('lists runs, filtered by a dataset when one is given', () => {
        svc.listRuns(undefined, false).subscribe();
        http.expectOne('/api/storage/runs').flush([]);
        svc.listRuns('my ds', false).subscribe();
        const req = http.expectOne(r => r.url === '/api/storage/runs');
        expect(req.request.params.get('dataset')).toBe('my ds');
        expect(req.request.params.has('sizes')).toBe(false);
        req.flush([]);
    });

    it('listRuns sends sizes=true and the dataset', () => {
        svc.listRuns('ds1').subscribe();
        const req = http.expectOne(r => r.url === '/api/storage/runs');
        expect(req.request.params.get('sizes')).toBe('true');
        expect(req.request.params.get('dataset')).toBe('ds1');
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

    it('apply sets applied when the answer arrives', () => {
        const body = {
            preset: 'keep_last' as const, dry_run: false,
            confirm_delete: ['checkpoint-000100'], plan_token: 't1',
        };
        svc.apply('J1', body).subscribe();
        expect(svc.applied()).toBeNull();
        const req = http.expectOne('/api/storage/runs/J1/cleanup');
        expect(req.request.body).toEqual(body);
        req.flush(RESULT);
        expect(svc.applied()).toEqual({ runId: 'J1', result: RESULT });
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
            const applied = vi.spyOn(svc.applied, 'set');
            svc.applyBatch([step('J1'), step('J3')]);
            http.expectOne(url('J1')).flush({ detail: 'job J1 is pending' }, { status: 409, statusText: 'Conflict' });
            http.expectOne(url('J3')).flush(RESULT);
            const batch = svc.batch()!;
            expect([batch.running, batch.total, batch.done]).toEqual([false, 2, 2]);
            expect(batch.outcomes[0]).toEqual({
                runId: 'J1', runName: 'J1_dev', runDir: '/out/J1_dev',
                deleted: 0, freed: 0, failed: [], error: 'job J1 is pending',
            });
            expect(applied).toHaveBeenCalledTimes(1);
            expect(applied).toHaveBeenCalledWith({ runId: 'J3', result: RESULT });
            expect(toast.success).not.toHaveBeenCalled();
            expect(toast.error).toHaveBeenCalledTimes(1);
            const said = toast.error.mock.calls[0][0] as string;
            expect(said).toContain('J1');
            expect(said).toContain('job J1 is pending');
            expect(said).toContain('Deleted 1 item, freed 1000 B');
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
            expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('checkpoint-000100'));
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
