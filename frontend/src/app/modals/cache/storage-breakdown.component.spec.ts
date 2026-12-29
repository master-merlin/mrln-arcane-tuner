/** StorageBreakdownComponent — the storage modal's bar of space per entry. */
import { TestBed } from '@angular/core/testing';
import { StorageBreakdownComponent, TONES, toneColor, type BreakdownSegment } from './storage-breakdown.component';

function render(segments: BreakdownSegment[]): HTMLElement {
    const fixture = TestBed.createComponent(StorageBreakdownComponent);
    fixture.componentRef.setInput('title', 'Checkpoints');
    fixture.componentRef.setInput('total', '4.9 KB');
    fixture.componentRef.setInput('segments', segments);
    fixture.detectChanges();
    return fixture.nativeElement;
}

const titles = (el: HTMLElement, css: string) =>
    (Array.from(el.querySelectorAll(css)) as HTMLElement[]).map(e => e.title);

describe('StorageBreakdownComponent', () => {
    it('every tone is a theme colour written out, never a name built at run time', () => {
        // The build drops a theme colour whose full name no source file holds.
        expect(TONES.map(toneColor)).toEqual([
            'var(--color-brand)', 'var(--color-success)', 'var(--color-violet)', 'var(--color-teal)', 'var(--color-warning)',
        ]);
        expect(toneColor('no-such-tone')).not.toContain('no-such-tone');
    });

    it('draws one segment and one legend row per entry', () => {
        const el = render([
            { key: 'a', name: 'J1_dev', size: '2.0 KB', bytes: 2000, tone: 'brand' },
            { key: 'b', name: 'J2_dev', size: '2.9 KB', bytes: 3000, tone: 'teal' },
        ]);
        expect(titles(el, '.ca-stack-seg')).toEqual(['J1_dev · 2.0 KB', 'J2_dev · 2.9 KB']);
        const legend = Array.from(el.querySelectorAll('.ca-legend-row')).map(r => r.textContent?.trim().replace(/\s+/g, ' '));
        expect(legend).toEqual(['J1_dev 2.0 KB', 'J2_dev 2.9 KB']);
        expect(el.querySelector('.card-title')?.textContent?.trim()).toBe('Checkpoints');
        expect(el.querySelector('.card-head .ca-sub')?.textContent?.trim()).toBe('4.9 KB');
    });

    it("a segment is as wide as its entry's share of the bytes", () => {
        const el = render([
            { key: 'a', name: 'J1_dev', size: '2.0 KB', bytes: 2000, tone: 'brand' },
            { key: 'b', name: 'J2_dev', size: '5.9 KB', bytes: 6000, tone: 'teal' },
        ]);
        const grow = (Array.from(el.querySelectorAll('.ca-stack-seg')) as HTMLElement[]).map(s => Number(s.style.flexGrow));
        expect(grow[0]).toBeGreaterThan(0);
        expect(grow[1] / grow[0]).toBe(3);
    });

    it('two entries of one name stay two, told apart by their folder', () => {
        const el = render([
            { key: 'a', name: 'run1_dev', size: '2.0 KB', bytes: 2000, tone: 'brand', hint: '/a/run1_dev' },
            { key: 'b', name: 'run1_dev', size: '—', bytes: 0, tone: 'teal', hint: '/b/run1_dev' },
        ]);
        expect(titles(el, '.ca-stack-seg')).toEqual(['run1_dev · 2.0 KB · /a/run1_dev', 'run1_dev · — · /b/run1_dev']);
        expect(titles(el, '.ca-legend-row')).toEqual(['/a/run1_dev', '/b/run1_dev']);
    });
});
