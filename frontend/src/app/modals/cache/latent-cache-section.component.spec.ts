/**
 * LatentCacheSectionComponent — the storage modal's latent cache section.
 *
 * purge() wipes cached latents/embeddings from disk and cannot be undone, so it
 * must route through the themed confirm modal: purgeCache only fires from the
 * modal's onConfirm callback, never synchronously.
 */
import { TestBed } from '@angular/core/testing';
import { of } from 'rxjs';
import { LatentCacheSectionComponent } from './latent-cache-section.component';
import { OverlayStore } from '../../state/overlay.store';
import { DatasetService } from '../../services/dataset';
import { ToastService } from '../../services/toast';

function setup(api: Record<string, ReturnType<typeof vi.fn>>, datasetName?: string) {
    TestBed.configureTestingModule({
        providers: [
            OverlayStore,
            { provide: DatasetService, useValue: api },
            { provide: ToastService, useValue: { success: vi.fn(), error: vi.fn(), info: vi.fn() } },
        ],
    });
    TestBed.inject(OverlayStore).openModal('cache', datasetName ? { datasetName } : {});
    const fixture = TestBed.createComponent(LatentCacheSectionComponent);
    fixture.componentRef.setInput('datasetName', datasetName);
    fixture.detectChanges();
    return fixture;
}

describe('LatentCacheSectionComponent — purge confirm contract', () => {
    it('purgeAll opens a destructive confirm (label "Purge") and purges only on confirm', () => {
        const api = {
            listCache: vi.fn().mockReturnValue(of({ cache: {} })),
            purgeCache: vi.fn().mockReturnValue(of({ deleted: 3, freed_bytes: 1024 })),
            listDatasets: vi.fn().mockReturnValue(of([])),
        };
        const comp = setup(api, 'ds1').componentInstance as any;
        const overlay = TestBed.inject(OverlayStore);
        const openSpy = vi.spyOn(overlay, 'openModal');

        comp.purgeAll();

        // A themed destructive confirm opens; nothing is purged yet.
        expect(openSpy).toHaveBeenCalledWith(
            'confirm',
            expect.objectContaining({ destructive: true, confirmLabel: 'Purge' }),
        );
        expect(api.purgeCache).not.toHaveBeenCalled();

        // The purge only fires from the modal's confirm callback.
        const data = openSpy.mock.calls.at(-1)![1] as { onConfirm: () => void };
        data.onConfirm();
        expect(api.purgeCache).toHaveBeenCalledWith('ds1', {});
    });
});

describe('LatentCacheSectionComponent — datasets', () => {
    it('without a dataset it offers the cached datasets and loads the one chosen', () => {
        const api = {
            listCache: vi.fn().mockReturnValue(of({ cache: {} })),
            purgeCache: vi.fn(),
            listDatasets: vi.fn().mockReturnValue(of([
                { name: 'cached', has_cache: true },
                { name: 'plain', has_cache: false },
            ])),
        };
        const fixture = setup(api);
        const select = fixture.nativeElement.querySelector('select') as HTMLSelectElement;
        const options = Array.from(select.options).map(o => o.value).filter(Boolean);
        expect(options).toEqual(['cached']);
        expect(api.listCache).not.toHaveBeenCalled();

        select.value = 'cached';
        select.dispatchEvent(new Event('change'));
        fixture.detectChanges();
        expect(api.listCache).toHaveBeenCalledWith('cached');
    });

    it('a dataset with no cache shows no cache data', () => {
        const api = {
            listCache: vi.fn().mockReturnValue(of({ cache: {} })),
            purgeCache: vi.fn(),
            listDatasets: vi.fn().mockReturnValue(of([])),
        };
        const fixture = setup(api, 'ds1');
        expect(fixture.nativeElement.textContent).toContain('No cache data');
    });
});
