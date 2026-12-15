import { ChangeDetectionStrategy, Component, inject, signal } from '@angular/core';
import { OverlayStore } from '../../state/overlay.store';
import { CheckpointsSectionComponent } from './checkpoints-section.component';
import { LatentCacheSectionComponent } from './latent-cache-section.component';

export type StorageSectionId = 'latent' | 'checkpoints';

interface StorageModalData {
    datasetName?: string;
    datasetId?: string;
    section?: StorageSectionId;
    /** The run open in the checkpoints section (any job id on it). */
    runJobId?: string;
}

/** The modal's sections, in tab order: a new section is one more entry here. */
export const SECTIONS: readonly { id: StorageSectionId; label: string }[] = [
    { id: 'latent', label: 'Latent cache' },
    { id: 'checkpoints', label: 'Checkpoints' },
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
    imports: [LatentCacheSectionComponent, CheckpointsSectionComponent],
    changeDetection: ChangeDetectionStrategy.OnPush,
    template: `
        <div class="modal-head">
            <div>
                <div class="eyebrow">STORAGE</div>
                <div class="modal-title">{{ data.datasetName ? data.datasetName + ' · storage' : 'Storage' }}</div>
                <div class="seg st-tabs">
                    @for (s of sections; track s.id) {
                        <button type="button" [attr.data-section]="s.id"
                                [class.on]="section() === s.id"
                                (click)="open(s.id)">{{ s.label }}</button>
                    }
                </div>
            </div>
            <button class="icon-btn" type="button" (click)="overlay.closeModal()" aria-label="Close">×</button>
        </div>

        @switch (section()) {
            @case ('latent') {
                <app-latent-cache-section [datasetName]="data.datasetName"/>
            }
            @case ('checkpoints') {
                <app-checkpoints-section [datasetName]="data.datasetName" [runJobId]="data.runJobId"/>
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
        .st-tabs { margin-top: 10px; }
    `],
})
export class CacheModalComponent {
    protected overlay = inject(OverlayStore);
    protected readonly sections = SECTIONS;
    protected data: StorageModalData = (this.overlay.topModal()?.data as StorageModalData) ?? {};
    protected section = signal<StorageSectionId>(
        SECTIONS.some(s => s.id === this.data.section) ? this.data.section! : 'latent',
    );

    protected open(id: StorageSectionId): void {
        this.section.set(id);
        this.overlay.patchModalData({ section: id });
    }
}
