import { ChangeDetectionStrategy, Component, input } from '@angular/core';
import { IcoComponent } from '../../icons/ico.component';

/** The colours the entries of a breakdown take in turn. */
export const TONES = ['brand', 'success', 'violet', 'teal', 'warning'];

export function toneColor(tone: string): string {
    return `var(--color-${tone})`;
}

export interface BreakdownSegment {
    /** What the entry is: two entries can share a name. */
    key: string;
    name: string;
    size: string;
    bytes: number;
    tone: string;
    /** More on the entry (a folder), shown on hover. */
    hint?: string;
}

/** A card with one bar of space, split per entry, and its legend: every storage section opens with it. */
@Component({
    selector: 'app-storage-breakdown',
    standalone: true,
    imports: [IcoComponent],
    changeDetection: ChangeDetectionStrategy.OnPush,
    template: `
        <div class="card">
            <div class="card-head">
                <div class="card-title">
                    <app-ico name="Database" [size]="11"/> {{ title() }}
                </div>
                <span class="mono ca-sub">{{ total() }}</span>
            </div>
            <div class="card-body">
                <div class="ca-stack">
                    @for (s of segments(); track s.key) {
                        <div class="ca-stack-seg"
                             [style.flex]="s.bytes || 1"
                             [style.background]="toneColor(s.tone)"
                             [attr.title]="s.name + ' · ' + s.size + (s.hint ? ' · ' + s.hint : '')"></div>
                    }
                </div>
                <div class="ca-legend">
                    @for (s of segments(); track s.key) {
                        <span class="ca-legend-row mono" [attr.title]="s.hint">
                            <span class="ca-legend-dot" [style.background]="toneColor(s.tone)"></span>
                            {{ s.name }} {{ s.size }}
                        </span>
                    }
                </div>
            </div>
        </div>
    `,
    styles: [`
        :host { display: block; }
        .card { margin-bottom: 14px; }
        .ca-sub { font-size: 11px; }
        .ca-stack {
            display: flex;
            height: 14px;
            border-radius: 4px;
            overflow: hidden;
            border: 1px solid var(--color-border-subtle);
            margin-bottom: 8px;
            background: var(--color-surface-mid);
        }
        .ca-stack-seg { height: 100%; }
        .ca-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
            font-size: 10.5px;
            color: var(--color-text-muted);
        }
        .ca-legend-row { display: flex; align-items: center; gap: 5px; }
        .ca-legend-dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
    `],
})
export class StorageBreakdownComponent {
    readonly title = input.required<string>();
    readonly total = input.required<string>();
    readonly segments = input.required<BreakdownSegment[]>();

    protected readonly toneColor = toneColor;
}
