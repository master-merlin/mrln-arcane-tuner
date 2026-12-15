import { TestBed, type ComponentFixture } from '@angular/core/testing';
import { signal } from '@angular/core';
import { of } from 'rxjs';
import { DatasetsScreen } from '../datasets-screen';
import { DatasetStore } from '../../../state/dataset.store';
import { DatasetService } from '../../../services/dataset';
import { ProjectService } from '../../../services/project.service';
import { RuntimeConfigService } from '../../../services/runtime-config.service';
import { ToastService } from '../../../services/toast';
import { ScopeStore } from '../../../state/scope.store';
import { OverlayStore } from '../../../state/overlay.store';
import { SearchStore } from '../../../state/search.store';

/**
 * The storage modal's entry points: the Datasets header opens it for all
 * datasets; each dataset card (action bar and overflow menu) opens it for that
 * dataset, on the latent section when it has a cache and on the checkpoints
 * section when it has none (it may still have training runs).
 */
describe('DatasetsScreen — storage entry points', () => {
    let fixture: ComponentFixture<DatasetsScreen>;
    let openModal: ReturnType<typeof vi.fn>;

    function ds(name: string, hasCache: boolean) {
        return {
            id: name, name, version: '1', classifier: 'portrait', tags: [], file_count: 1,
            multimedia_count: 1, caption_count: 1, mask_count: 0, has_cache: hasCache,
        };
    }

    beforeEach(() => {
        openModal = vi.fn();
        TestBed.configureTestingModule({
            imports: [DatasetsScreen],
            providers: [
                {
                    provide: DatasetStore,
                    useValue: {
                        loadAll: () => Promise.resolve(),
                        loading: signal(false),
                        entities: signal([ds('cached', true), ds('plain', false)]),
                    },
                },
                {
                    provide: DatasetService,
                    useValue: { getCacheStats: () => of(null), getLegacyThumbnailSurvey: () => of({ datasets: [], dataset_count: 0, total_files: 0, total_bytes: 0 }), getMpxDistribution: () => of(null) },
                },
                {
                    provide: ProjectService,
                    useValue: { getProjectDatasets: () => of([]), allProjects: signal([]) },
                },
                { provide: RuntimeConfigService, useValue: { apiUrl: '/api', mediaBaseUrl: '/media' } },
                { provide: ToastService, useValue: { success: () => {}, error: () => {} } },
                { provide: ScopeStore, useValue: { projectId: signal<string | null>(null) } },
                {
                    provide: OverlayStore,
                    useValue: { workspace: signal(null), openModal, openWorkspace: vi.fn() },
                },
                { provide: SearchStore, useValue: { query: signal(''), fields: signal(new Set<string>()) } },
            ],
        });
        fixture = TestBed.createComponent(DatasetsScreen);
        document.body.appendChild(fixture.nativeElement);
        fixture.detectChanges();
    });

    afterEach(() => fixture.nativeElement.remove());

    /** Open a card's overflow menu the way a user does: click its trigger. */
    function openOverflow(name: string): void {
        el(`[aria-label="More actions for ${name}"]`).click();
        fixture.detectChanges();
    }

    function el(selector: string): HTMLButtonElement {
        const found = fixture.nativeElement.querySelector(selector) as HTMLButtonElement | null;
        expect(found, selector).not.toBeNull();
        return found!;
    }

    it("the header's Storage button opens the storage modal with no dataset", () => {
        el('[data-testid="btn-storage"]').click();
        expect(openModal).toHaveBeenCalledWith('cache', {});
    });

    it('both card entries open storage for a dataset without a cache on the checkpoints section', () => {
        const bar = el('[data-testid="btn-storage-plain"]');
        expect(bar.disabled).toBe(false);
        bar.click();
        expect(openModal).toHaveBeenLastCalledWith('cache', { datasetName: 'plain', section: 'checkpoints' });

        openOverflow('plain');
        const item = el('[data-testid="overflow-storage-plain"]');
        expect(item.disabled).toBe(false);
        item.click();
        expect(openModal).toHaveBeenLastCalledWith('cache', { datasetName: 'plain', section: 'checkpoints' });
    });

    it('with a cache they open the latent section', () => {
        el('[data-testid="btn-storage-cached"]').click();
        expect(openModal).toHaveBeenLastCalledWith('cache', { datasetName: 'cached', section: 'latent' });
        openOverflow('cached');
        el('[data-testid="overflow-storage-cached"]').click();
        expect(openModal).toHaveBeenLastCalledWith('cache', { datasetName: 'cached', section: 'latent' });
    });
});
