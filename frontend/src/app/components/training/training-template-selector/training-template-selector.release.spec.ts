import type { Mock } from 'vitest';
import { TestBed } from '@angular/core/testing';
import { of, Subject } from 'rxjs';

import { TrainingTemplateSelectorComponent } from './training-template-selector';
import { TemplateService, Template } from '../../../services/template.service';
import { ProjectService } from '../../../services/project.service';
import { ToastService } from '../../../services/toast';

function tpl(over: Partial<Template>): Template {
    return {
        id: 't', name: 'T', project_id: null, config: {}, created_at: 0, updated_at: 0,
        used_count: 0, is_default: false, readonly: false, definition_id: 'd1', ...over,
    };
}

/**
 * The auto-save suppression has one owner: the Training form's numbered release, which only the
 * latest template or job apply's timer runs. The selector latches the suppression where it
 * starts an apply, but never releases it on a timer of its own: a timer of its own, started by
 * an adopt that resolved earlier, would clear the suppression in the middle of a later apply and
 * let the debounced save write a half-applied form.
 */
describe('TrainingTemplateSelectorComponent: the auto-save suppression is released only by the form', () => {
    let create$: Subject<Template>;
    let svc: { listTrainingTemplates: Mock; createTrainingTemplate: Mock; updateTemplate: Mock; recordUse: Mock };

    beforeEach(() => vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] }));
    afterEach(() => vi.useRealTimers());

    function build(templates: Template[]) {
        create$ = new Subject<Template>();
        svc = {
            listTrainingTemplates: vi.fn().mockReturnValue(of(templates)),
            createTrainingTemplate: vi.fn().mockReturnValue(create$.asObservable()),
            updateTemplate: vi.fn().mockReturnValue(of(null)),
            recordUse: vi.fn(),
        };
        TestBed.configureTestingModule({
            imports: [TrainingTemplateSelectorComponent],
            providers: [
                { provide: TemplateService, useValue: svc },
                {
                    provide: ProjectService,
                    useValue: {
                        getPreferences: vi.fn().mockReturnValue(of({ training_selections: {} })),
                        updatePreferences: vi.fn().mockReturnValue(of({})),
                    },
                },
                { provide: ToastService, useValue: { success: () => {}, error: () => {} } },
            ],
        });
        const fixture = TestBed.createComponent(TrainingTemplateSelectorComponent);
        fixture.detectChanges(); // loads the templates; the one-time auto apply latches the suppression
        const c = fixture.componentInstance;
        c.autoSaveLatch.claim().release(); // the form's release of that auto apply
        return c;
    }

    it('an adopt that resolves before a later template apply does not release that apply early', () => {
        const c = build([tpl({ id: 'T', name: 'T', config: { learning_rate: 2 } })]);
        // 0 ms: a job reload onto a template that was deleted; the form latches the suppression.
        c.autoSaveLatch.claim();
        c.adoptExternalTemplate('gone', 'Gone', { learning_rate: 1 }, 'd1');
        vi.advanceTimersByTime(500);
        create$.next(tpl({ id: 'recreated', name: 'Gone' })); // 500 ms: the recreate resolves
        create$.complete();
        expect(c.activeTemplateId()).toBe('recreated');
        vi.advanceTimersByTime(700);
        c.applyTemplate('T'); // 1200 ms: the user applies T; the form releases at 2700 ms
        vi.advanceTimersByTime(800); // 2000 ms
        expect(c.autoSaveLatch.held()).toBe(true);
    });

    it('a pick of a template that is not listed leaves an apply in flight suppressed', () => {
        const c = build([]);
        c.autoSaveLatch.claim(); // an apply is settling
        c.applyTemplate('missing');
        expect(c.autoSaveLatch.held()).toBe(true);
    });

    it('the auto-save path can only read the latch: the selector exposes no setter for it', () => {
        const c = build([]);
        expect((c as unknown as { suppressAutoSave?: unknown }).suppressAutoSave).toBeUndefined();
        expect((c.autoSaveLatch.held as unknown as { set?: unknown }).set).toBeUndefined();
    });
});
