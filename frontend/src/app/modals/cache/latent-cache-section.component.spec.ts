/**
 * LatentCacheSectionComponent — the storage modal's latent cache section.
 *
 * purge() wipes cached latents/embeddings from disk and cannot be undone, so it
 * must route through the themed confirm modal: purgeCache only fires from the
 * modal's onConfirm callback, never synchronously.
 */
import { signal } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { of } from 'rxjs';
import { LatentCacheSectionComponent } from './latent-cache-section.component';
import { OverlayStore } from '../../state/overlay.store';
import { DatasetService } from '../../services/dataset';
import { StorageService } from '../../services/storage.service';
import { ToastService } from '../../services/toast';

/** The storage service's purge notice, as the real one keeps it. */
function fakeStorage() {
    const latentPurged = signal<{ dataset: string } | null>(null);
    return { latentPurged, notifyLatentPurged: (dataset: string) => latentPurged.set({ dataset }) };
}

function setup(api: Record<string, ReturnType<typeof vi.fn>>, datasetName?: string) {
    TestBed.configureTestingModule({
        providers: [
            OverlayStore,
            { provide: DatasetService, useValue: api },
            { provide: StorageService, useValue: fakeStorage() },
            { provide: ToastService, useValue: { success: vi.fn(), error: vi.fn(), info: vi.fn() } },
        ],
    });
    TestBed.inject(OverlayStore).openModal('cache', datasetName ? { datasetName } : {});
    return build(datasetName);
}

/** A section instance, as the shell builds one (again after a confirm closes). */
function build(datasetName?: string, pickedDataset?: string) {
    const fixture = TestBed.createComponent(LatentCacheSectionComponent);
    fixture.componentRef.setInput('datasetName', datasetName);
    fixture.componentRef.setInput('pickedDataset', pickedDataset);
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

describe('LatentCacheSectionComponent — breakdown', () => {
    it('draws one segment and one legend row per cached model, the largest first', () => {
        const mb = 1024 * 1024;
        const types = { latents: { v: {} } };
        const api = {
            listCache: vi.fn().mockReturnValue(of({ cache: {
                sdxl: { '1': { size_bytes: 1 * mb, types } },
                flux: { '1': { size_bytes: 3 * mb, types } },
            } })),
            purgeCache: vi.fn(),
            listDatasets: vi.fn().mockReturnValue(of([])),
        };
        const el = setup(api, 'ds1').nativeElement as HTMLElement;
        const segments = Array.from(el.querySelectorAll('.ca-stack .ca-stack-seg')) as HTMLElement[];
        expect(segments.map(s => s.title)).toEqual(['flux · 3.0 MB', 'sdxl · 1.0 MB']);
        expect(segments.map(s => s.style.flexGrow)).toEqual([String(3 * mb), String(1 * mb)]);
        expect(segments.map(s => s.style.background)).toEqual(['var(--color-success)', 'var(--color-brand)']);
        const legend = Array.from(el.querySelectorAll('.ca-legend .ca-legend-row'));
        expect(legend.map(r => r.textContent?.trim().replace(/\s+/g, ' '))).toEqual(['flux 3.0 MB', 'sdxl 1.0 MB']);
        const head = el.querySelector('.card .card-head')!;
        expect(head.querySelector('.card-title')?.textContent?.trim()).toBe('Cache breakdown');
        expect(head.querySelector('.ca-sub')?.textContent?.trim()).toBe('4.0 MB');
    });
});

describe('LatentCacheSectionComponent — the global modal across a confirm', () => {
    it('the picked dataset survives the confirm and reloads after each of two purges', () => {
        const api = {
            listCache: vi.fn().mockReturnValue(of({ cache: {} })),
            purgeCache: vi.fn().mockReturnValue(of({ deleted: 1, freed_bytes: 10 })),
            listDatasets: vi.fn().mockReturnValue(of([{ name: 'cached', has_cache: true }])),
        };
        const first = setup(api);
        const overlay = TestBed.inject(OverlayStore);
        const select = first.nativeElement.querySelector('select') as HTMLSelectElement;
        select.value = 'cached';
        select.dispatchEvent(new Event('change'));
        first.detectChanges();
        expect((overlay.topModal()?.data as Record<string, unknown>)['latentDataset']).toBe('cached');

        const openSpy = vi.spyOn(overlay, 'openModal');
        let current = first;
        for (const round of [1, 2]) {
            (current.componentInstance as any).purgeAll();
            const confirm = openSpy.mock.calls.at(-1)![1] as { onConfirm: () => void };
            // The confirm replaces the section; once it closes the shell builds a new one
            // from the storage modal's data.
            overlay.closeModal();
            current.destroy();
            const picked = (overlay.topModal()?.data as Record<string, unknown>)['latentDataset'] as string;
            const live = build(undefined, picked);
            expect((live.componentInstance as any).activeName()).toBe('cached');
            const loads = api.listCache.mock.calls.length;
            confirm.onConfirm();
            live.detectChanges();
            expect(api.listCache.mock.calls.length, `round ${round}`).toBe(loads + 1);
            current = live;
        }
    });
});
