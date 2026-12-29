import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import type { StorageRun } from '../../services/storage.service';
import { OverlayStore } from '../../state/overlay.store';
import { TabsComponent, type TabItem } from '../../ui/tabs/tabs.component';
import { CheckpointsSectionComponent } from './checkpoints-section.component';
import { LatentCacheSectionComponent } from './latent-cache-section.component';

export type StorageSectionId = 'latent' | 'checkpoints';

interface StorageModalData {
    datasetName?: string;
    datasetId?: string;
    section?: StorageSectionId;
    /** The checkpoints section: run ids of its open cards, keys of its selected items. */
    expandedRuns?: string[];
    selectedItems?: string[];
    /** Its list, from a confirm's opening until the next answer. */
    keptRuns?: StorageRun[];
    /** The dataset picked in the latent section of the global modal. */
    latentDataset?: string;
}

/** The modal's sections, in tab order: a new section is one more entry here. */
export const SECTIONS: readonly TabItem<StorageSectionId>[] = [
    { value: 'latent', label: 'Latent cache' },
    { value: 'checkpoints', label: 'Checkpoints' },
];

/**
 * Storage modal (modal kind `'cache'`, kept for compatibility): one shell
 * with a tab per section. Opened from a dataset card it is scoped to that
 * dataset; opened from the Datasets header it is global. The open section
 * lives in the modal's data, so it survives the confirm modal destroying
 * and rebuilding this component.
 */
@Component({
    selector: 'app-modal-cache',
    standalone: true,
    imports: [LatentCacheSectionComponent, CheckpointsSectionComponent, TabsComponent],
    changeDetection: ChangeDetectionStrategy.OnPush,
    template: `
        <div class="modal-head">
            <div>
                <div class="eyebrow">STORAGE</div>
                <div class="modal-title">{{ data.datasetName ? data.datasetName + ' · storage' : 'Storage' }}</div>
                <app-tabs class="st-tabs" [tabs]="sections" [active]="section()" (changed)="open($event)"/>
            </div>
            <button class="icon-btn" type="button" (click)="overlay.closeModal()" aria-label="Close">×</button>
        </div>

        @switch (section()) {
            @case ('latent') {
                <app-latent-cache-section [datasetName]="data.datasetName" [pickedDataset]="data.latentDataset"/>
            }
            @case ('checkpoints') {
                <app-checkpoints-section [datasetName]="data.datasetName" [expandedRuns]="data.expandedRuns"
                                         [selectedItems]="data.selectedItems" [keptRuns]="data.keptRuns"/>
            }
        }
    `,
    styles: [`
        /* The modal-layer shell (.modal) is a max-height flex column with
           overflow:hidden and .modal-body as the flex:1 scroll area. This host
           element sits between them — without display:contents it breaks the
           flex chain and a long list gets CLIPPED instead of scrolling. */
        :host { display: contents; }
        .modal-title { font-size: 16px; font-weight: 700; margin-top: 2px; }
        .st-tabs { display: block; margin-top: 10px; }
    `],
})
export class CacheModalComponent {
    protected overlay = inject(OverlayStore);
    protected readonly sections = SECTIONS;
    /** Read live: a section writes its state here, and a tab built again reads it back.
     *  The modal is not the top one while its confirm is open. */
    private entry = computed(() => this.overlay.modalStack().filter(m => m.kind === 'cache').at(-1));
    protected get data(): StorageModalData {
        return (this.entry()?.data as StorageModalData | undefined) ?? {};
    }
    protected section = signal<StorageSectionId>(
        SECTIONS.some(s => s.value === this.data.section) ? this.data.section! : 'latent',
    );

    protected open(id: StorageSectionId): void {
        this.section.set(id);
        this.overlay.patchModalData({ section: id });
    }
}
