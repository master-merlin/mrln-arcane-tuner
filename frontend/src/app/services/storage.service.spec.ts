import { TestBed } from '@angular/core/testing';
import { HttpClientTestingModule, HttpTestingController } from '@angular/common/http/testing';
import { StorageService, type CleanupResult } from './storage.service';
import { RuntimeConfigService } from './runtime-config.service';

const RESULT: CleanupResult = {
    dry_run: false,
    blocked: null,
    delete: [{ name: 'checkpoint-000100', bytes: 1000 }],
    keep: [],
    bytes_freed: 1000,
    plan_token: 't1',
    results: [{ name: 'checkpoint-000100', deleted: true, error: null }],
};

describe('StorageService', () => {
    let svc: StorageService;
    let http: HttpTestingController;

    beforeEach(() => {
        TestBed.configureTestingModule({
            imports: [HttpClientTestingModule],
            providers: [StorageService, { provide: RuntimeConfigService, useValue: { apiUrl: '/api' } }],
        });
        svc = TestBed.inject(StorageService);
        http = TestBed.inject(HttpTestingController);
    });

    afterEach(() => http.verify());

    it('lists runs, filtered by a dataset when one is given', () => {
        svc.listRuns().subscribe();
        http.expectOne('/api/storage/runs').flush([]);
        svc.listRuns('my ds').subscribe();
        const req = http.expectOne(r => r.url === '/api/storage/runs');
        expect(req.request.params.get('dataset')).toBe('my ds');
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
});
