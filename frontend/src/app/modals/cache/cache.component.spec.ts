/**
 * CacheModalComponent — the storage modal shell: sections and layout.
 *
 * The section's own behaviour is pinned in its spec
 * (latent-cache-section.component.spec.ts).
 */
import { TestBed } from '@angular/core/testing';
import { of } from 'rxjs';
import { CacheModalComponent } from './cache.component';
import { OverlayStore } from '../../state/overlay.store';
import { DatasetService } from '../../services/dataset';
import { StorageService } from '../../services/storage.service';
import { ToastService } from '../../services/toast';

function setup(data: Record<string, unknown>) {
    TestBed.configureTestingModule({
        providers: [
            OverlayStore,
            {
                provide: DatasetService,
                useValue: {
                    listCache: vi.fn().mockReturnValue(of({ cache: {} })),
                    purgeCache: vi.fn(),
                    listDatasets: vi.fn().mockReturnValue(of([])),
                },
            },
            {
                provide: StorageService,
                useValue: {
                    listRuns: vi.fn().mockReturnValue(of([])),
                    getRun: vi.fn(),
                    cleanupRun: vi.fn(),
                    apply: vi.fn(),
                    applied: () => null,
                    latentPurged: () => null,
                },
            },
            { provide: ToastService, useValue: { success: vi.fn(), error: vi.fn(), info: vi.fn() } },
        ],
    });
    TestBed.inject(OverlayStore).openModal('cache', data);
    const fixture = TestBed.createComponent(CacheModalComponent);
    fixture.detectChanges();
    return fixture;
}

/** The shell's tabs: the shared tab strip's buttons. */
function tabs(el: HTMLElement): HTMLButtonElement[] {
    return Array.from(el.querySelectorAll('app-tabs .tab')) as HTMLButtonElement[];
}

describe('CacheModalComponent — storage sections', () => {
    it('opens on the section its data names', () => {
        const fixture = setup({ datasetName: 'ds1', section: 'checkpoints' });
        const on = tabs(fixture.nativeElement).find(b => b.classList.contains('active'));
        expect(on?.textContent?.trim()).toBe('Checkpoints');
        expect(fixture.nativeElement.querySelector('app-latent-cache-section')).toBeNull();
        expect(fixture.nativeElement.textContent).toContain('ds1 · storage');
    });

    it('opens on the latent section by default, titled Storage without a dataset', () => {
        const fixture = setup({});
        expect(fixture.nativeElement.querySelector('app-latent-cache-section')).not.toBeNull();
        expect(fixture.nativeElement.querySelector('.modal-title')?.textContent?.trim()).toBe('Storage');
        expect(fixture.nativeElement.textContent).toContain('STORAGE');
    });

    it('switching sections writes the section to the modal data', () => {
        const fixture = setup({ datasetName: 'ds1' });
        const overlay = TestBed.inject(OverlayStore);
        const labels = tabs(fixture.nativeElement).map(b => b.textContent?.trim());
        expect(labels).toEqual(['Latent cache', 'Checkpoints']);

        tabs(fixture.nativeElement).find(b => b.textContent?.trim() === 'Checkpoints')!.click();
        fixture.detectChanges();

        expect((overlay.topModal()?.data as Record<string, unknown>)['section']).toBe('checkpoints');
        expect((overlay.topModal()?.data as Record<string, unknown>)['datasetName']).toBe('ds1');
        expect(fixture.nativeElement.querySelector('app-latent-cache-section')).toBeNull();
    });
});

describe('CacheModalComponent — modal shell scroll contract', () => {
    it('each rendered host uses display:contents so .modal-body scrolls inside the flex shell', () => {
        // The modal-layer shell (.modal) is a max-height flex column with
        // overflow:hidden; .modal-body is the flex:1 scroll area. Every host
        // element between them (the modal and the open section) must be
        // display:contents, or it breaks the flex chain and a long list gets
        // CLIPPED instead of scrolling.
        const fixture = setup({ datasetName: 'ds1' });
        const styles = Array.from(document.head.querySelectorAll('style'))
            .map(s => s.textContent ?? '')
            .join('\n');
        const hosts = [
            fixture.nativeElement as HTMLElement,
            fixture.nativeElement.querySelector('app-latent-cache-section') as HTMLElement,
        ];
        for (const host of hosts) {
            const attr = Array.from(host.attributes).map(a => a.name).find(n => n.startsWith('_nghost-'));
            expect(attr).toBeTruthy();
            const rule = new RegExp(`\\[${attr}\\][^{}]*\\{[^{}]*display:\\s*contents`);
            expect(styles).toMatch(rule);
        }
    });
});
