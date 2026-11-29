import { TestBed } from '@angular/core/testing';
import { FormControl } from '@angular/forms';
import { of, Subject } from 'rxjs';

import { TrainingDynamicConfigComponent } from './training-dynamic-config';
import { DatasetService } from '../../../services/dataset';
import { DatasetStore } from '../../../state/dataset.store';
import { ToastService } from '../../../services/toast';
import { SystemService } from '../../../services/system.service';
import { JobService } from '../../../services/job';
import { ConfigHelpService } from '../../../services/config-help.service';
import { ModelService } from '../../../services/model.service';
import { RegistryStore } from '../../../state/registry.store';
import { ModelCapabilitiesService } from '../../../services/model-capabilities.service';
import type { SchemaNode } from '../schema-node';
import { OwnedLatch } from '../../../shared/owned-latch';

/**
 * The Default template means "the selected model's default settings". A field the user edited
 * before picking it must show that model's default afterwards, not the schema default: the reset
 * hands every control back to the automatic seeding (nothing edited, restored or seed-owned is
 * left), and the model's defaults go back in.
 */
const SCHEMA: SchemaNode = {
    type: 'object',
    properties: {
        definition_id: { type: 'string', default: '' },
        model_family: { type: 'string', default: 'flux2' },
        learning_rate: { type: 'number', default: 1e-4 },
        datasets: {
            type: 'array',
            minItems: 1,
            items: { type: 'object', properties: { dataset_name: { type: 'string', default: '' } } },
        },
        timestep_sampling: {
            type: 'string',
            enum: ['logit_normal', 'uniform', 'sigmoid', 'cosmap', 'mode', 'flux_shift', 'radc', 'model_shift', 'fixed_sigmas'],
            default: 'logit_normal',
            group: 'STRATEGY',
        },
        logit_normal_mu: { type: 'number', default: 0.0, group: 'STRATEGY', depends_on: 'timestep_sampling:logit_normal' },
        logit_normal_sigma: { type: 'number', default: 1.0, group: 'STRATEGY', depends_on: 'timestep_sampling:logit_normal' },
        flux_shift_max: { type: 'number', default: 1.16, group: 'STRATEGY', depends_on: 'timestep_sampling:flux_shift' },
        radc_uniform_prob: { type: 'number', default: 0.0, group: 'STRATEGY', depends_on: 'timestep_sampling:radc' },
        fixed_sigmas: {
            anyOf: [{ type: 'array', items: { type: 'number' } }, { type: 'null' }],
            default: null,
            group: 'STRATEGY',
            depends_on: 'timestep_sampling:fixed_sigmas',
        },
    },
} as unknown as SchemaNode;

// resolve_capabilities(...)["defaults"], as the backend returns them (timestep keys and one other).
const MOSS = { learning_rate: 1e-4, timestep_sampling: 'logit_normal', logit_normal_mu: 1.09, logit_normal_sigma: 0.95 };
const FLUX2 = { learning_rate: 1e-4 };
const FLUX3 = { learning_rate: 1e-4, timestep_sampling: 'uniform' };
const H3_IMAGE = { learning_rate: 1e-4, timestep_sampling: 'fixed_sigmas', fixed_sigmas: [1.0, 0.75, 0.25] };

const DEFAULTS_BY_ID: Record<string, Record<string, unknown>> = {
    'moss-image-base': MOSS,
    'flux2-dev': FLUX2,
    'flux3-image-klein-base': FLUX3,
    'minimax-h3-image-t2i': H3_IMAGE,
};

function build(capabilities: { getCapabilities: (id: string) => unknown } = {
    getCapabilities: (id: string) => of({ defaults: DEFAULTS_BY_ID[id] }),
}) {
    TestBed.configureTestingModule({
        imports: [TrainingDynamicConfigComponent],
        providers: [
            { provide: DatasetService, useValue: { listDatasets: () => of([]) } },
            { provide: DatasetStore, useValue: {} },
            { provide: ToastService, useValue: { error: () => {}, success: () => {} } },
            { provide: SystemService, useValue: {} },
            { provide: JobService, useValue: { estimate: () => of(null) } },
            { provide: ConfigHelpService, useValue: { getConfigHelp: () => of({}) } },
            { provide: ModelService, useValue: { getGlobalSettings: () => of({ default_model_path: '' }) } },
            { provide: RegistryStore, useValue: { loadFor: () => Promise.resolve(), byId: () => () => null } },
            { provide: ModelCapabilitiesService, useValue: capabilities },
        ],
    });
    TestBed.overrideComponent(TrainingDynamicConfigComponent, { set: { template: '', imports: [] } });
    const fixture = TestBed.createComponent(TrainingDynamicConfigComponent);
    fixture.componentRef.setInput('schema', SCHEMA);
    fixture.detectChanges(); // runs the effect -> buildForm()
    return { fixture, c: fixture.componentInstance };
}

type Form = TrainingDynamicConfigComponent;

/** Select a definition and load its capabilities through the real loading path (what the
 *  capabilities effect does on a selection), without waiting for change detection. */
function load(c: Form, id: string) {
    c.form.get('definition_id')!.setValue(id, { emitEvent: false });
    (c as unknown as { _loadFieldCapabilities(id: string): void })._loadFieldCapabilities(id);
}

const value = (c: Form, key: string) => c.form.get(key)?.value;
const timestep = (c: Form) => ({
    mode: value(c, 'timestep_sampling'), mu: value(c, 'logit_normal_mu'), sigma: value(c, 'logit_normal_sigma'),
});
const muSigma = (c: Form) => [value(c, 'logit_normal_mu'), value(c, 'logit_normal_sigma')];

/** A user edit: the value, and the control marked edited. A list gets new rows, one marked edited. */
function edit(c: Form, key: string, v: unknown) {
    const control = c.form.get(key)!;
    if (Array.isArray(v)) {
        const rows = c.getFormArray(key);
        rows.clear();
        for (const item of v) rows.push(new FormControl(item));
        rows.at(0).markAsDirty();
        return;
    }
    control.setValue(v);
    control.markAsDirty();
}

function submitted(c: Form): Record<string, unknown> {
    let payload: Record<string, unknown> | undefined;
    const sub = c.configSubmitted.subscribe((cfg: Record<string, unknown>) => { payload = cfg; });
    c.onSubmit();
    sub.unsubscribe();
    if (!payload) throw new Error('the form did not submit');
    return payload;
}

/** Apply a template the way the selector does, then let the 1.5 s template guard lapse. */
function applyTemplate(c: Form, config: Record<string, unknown>) {
    c.onTemplateApplied({ config, isDefault: false });
    vi.advanceTimersByTime(1600);
}

const pickDefault = (c: Form) => c.onTemplateApplied({ config: {}, isDefault: true });

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe('TrainingDynamicConfig: a reset hands every field back to the model defaults', () => {

    it('the Default template after an edit shows the model default, not the schema default', () => {
        const { c } = build();
        load(c, 'moss-image-base');
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 1.09, sigma: 0.95 });
        edit(c, 'logit_normal_mu', 0.5);
        pickDefault(c);
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 1.09, sigma: 0.95 });
        expect(c.form.get('logit_normal_mu')!.dirty).toBe(false);
        expect(c.form.dirty).toBe(false);
        expect(submitted(c)['logit_normal_mu']).toBe(1.09);
    });

    it('the reset alone leaves nothing edited', () => {
        const { c } = build();
        edit(c, 'logit_normal_mu', 0.5);
        c.resetFormToDefaults();
        expect(value(c, 'logit_normal_mu')).toBe(0.0);
        expect(c.form.dirty).toBe(false);
        c.applyDefinitionDefaults(MOSS);
        expect(value(c, 'logit_normal_mu')).toBe(1.09);
        expect(value(c, 'logit_normal_sigma')).toBe(0.95);
    });

    it('the reset alone leaves nothing restored', () => {
        const { c } = build();
        applyTemplate(c, { logit_normal_mu: 0.3 });
        c.resetFormToDefaults();
        c.applyDefinitionDefaults(MOSS);
        expect(value(c, 'logit_normal_mu')).toBe(1.09);
    });

    it('the reset alone schedules no auto-save', () => {
        vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
        const { fixture, c } = build();
        c.form.get('definition_id')!.setValue('moss-image-base');
        fixture.detectChanges();
        vi.advanceTimersByTime(3000);
        const selector = { autoSaveLatch: new OwnedLatch(), triggerAutoSave: vi.fn() };
        (c as unknown as { templateSelector: unknown }).templateSelector = selector;
        edit(c, 'logit_normal_mu', 0.5);
        vi.advanceTimersByTime(1300);
        expect(selector.triggerAutoSave).toHaveBeenCalledTimes(1); // the pipeline is live
        c.resetFormToDefaults();
        vi.advanceTimersByTime(3000);
        expect(selector.triggerAutoSave).toHaveBeenCalledTimes(1);
    });

    it('an edited list goes back to the model list', () => {
        const { c } = build();
        load(c, 'minimax-h3-image-t2i');
        expect(c.getFormArray('fixed_sigmas').value).toEqual([1.0, 0.75, 0.25]);
        edit(c, 'fixed_sigmas', [0.5]);
        pickDefault(c);
        expect(c.getFormArray('fixed_sigmas').value).toEqual([1.0, 0.75, 0.25]);
        expect(c.getFormArray('fixed_sigmas').dirty).toBe(false);
    });

    it('after the Default template a model switch re-seeds the field', () => {
        const { c } = build();
        load(c, 'moss-image-base');
        edit(c, 'logit_normal_mu', 0.5);
        pickDefault(c);
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 1.09, sigma: 0.95 });
        vi.advanceTimersByTime(1600);
        load(c, 'flux2-dev');
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 0.0, sigma: 1.0 });
    });

    it('a template with values keeps an edit it does not name, and the Default template hands both back', () => {
        const { c } = build();
        load(c, 'moss-image-base');
        edit(c, 'logit_normal_mu', 0.5);
        applyTemplate(c, { logit_normal_sigma: 0.8 });
        expect(muSigma(c)).toEqual([0.5, 0.8]);
        c.applyDefinitionDefaults(MOSS);
        expect(muSigma(c)).toEqual([0.5, 0.8]);
        pickDefault(c);
        expect(muSigma(c)).toEqual([1.09, 0.95]);
    });

    it('a model switch on the same form keeps an edit', () => {
        const { c } = build();
        edit(c, 'logit_normal_mu', 0.5);
        load(c, 'moss-image-base');
        expect(value(c, 'logit_normal_mu')).toBe(0.5);
        load(c, 'flux2-dev');
        expect(value(c, 'logit_normal_mu')).toBe(0.5);
        expect(c.form.get('logit_normal_mu')!.dirty).toBe(true);
    });

    it('a rebuilt form has nothing edited', () => {
        const { fixture, c } = build();
        edit(c, 'logit_normal_mu', 0.5);
        fixture.componentRef.setInput('schema', { ...SCHEMA });
        fixture.detectChanges();
        c.applyDefinitionDefaults(MOSS);
        expect(muSigma(c)).toEqual([1.09, 0.95]);
        expect(c.form.dirty).toBe(false);
    });

    const routes: Record<string, (c: Form, config: Record<string, unknown>) => void> = {
        importTemplate: (c, config) => c.importTemplate('restored', config, ''),
        applyExistingTemplate: (c, config) => c.applyExistingTemplate('tpl-1', 'restored', config, ''),
        loadExternalConfig: (c, config) => c.loadExternalConfig(config),
    };

    it.each(Object.keys(routes))('%s restores a value the Default template later hands back', (route) => {
        const { c } = build();
        edit(c, 'logit_normal_mu', 0.5);
        routes[route](c, { logit_normal_mu: 0.3 });
        vi.advanceTimersByTime(1600);
        load(c, 'moss-image-base');
        expect(muSigma(c)).toEqual([0.3, 0.95]);
        pickDefault(c);
        expect(muSigma(c)).toEqual([1.09, 0.95]);
    });
});

describe('TrainingDynamicConfig: a reset while a capabilities answer is in flight', () => {
    function held() {
        const pending: Record<string, Subject<unknown>> = {};
        const { fixture, c } = build({ getCapabilities: (id: string) => (pending[id] = new Subject<unknown>()) });
        const answer = (id: string) => pending[id].next({ defaults: DEFAULTS_BY_ID[id] });
        const caps = () => (c as unknown as { capabilities(): { defaults?: unknown } | null }).capabilities();
        return { fixture, c, pending, answer, caps, load: (id: string) => load(c, id) };
    }

    it('the Default template in the same tick as a model switch seeds nothing of the previous model', () => {
        const { fixture, c, pending, answer, load } = held();
        load('moss-image-base');
        answer('moss-image-base');
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 1.09, sigma: 0.95 });
        // The switch, then Default, before change detection lets the capabilities effect ask for FLUX.3.
        c.form.get('definition_id')!.setValue('flux3-image-klein-base');
        pickDefault(c);
        expect(pending['flux3-image-klein-base']).toBeUndefined();
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 0.0, sigma: 1.0 });
        fixture.detectChanges(); // the effect asks for FLUX.3
        answer('flux3-image-klein-base');
        expect(timestep(c)).toEqual({ mode: 'uniform', mu: 0.0, sigma: 1.0 });
    });

    it('the Default template picked before the selected model answers takes that model defaults, not the previous one', () => {
        const { c, answer, load } = held();
        load('moss-image-base');
        answer('moss-image-base');
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 1.09, sigma: 0.95 });
        load('flux3-image-klein-base');
        pickDefault(c);
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 0.0, sigma: 1.0 });
        answer('flux3-image-klein-base');
        expect(timestep(c)).toEqual({ mode: 'uniform', mu: 0.0, sigma: 1.0 });
    });

    it('out of order: the earlier model answers after the Default template and is dropped', () => {
        const { c, answer, caps, load } = held();
        load('moss-image-base');
        load('flux3-image-klein-base');
        pickDefault(c);
        answer('moss-image-base');
        expect([value(c, 'timestep_sampling'), value(c, 'logit_normal_mu')]).toEqual(['logit_normal', 0.0]);
        answer('flux3-image-klein-base');
        expect(value(c, 'timestep_sampling')).toBe('uniform');
        expect(caps()?.defaults).toEqual(FLUX3);
    });

    it('a model picked within 1.5 s of the Default template still gets its defaults', () => {
        const { c, answer, load } = held();
        pickDefault(c);
        vi.advanceTimersByTime(100);
        load('moss-image-base');
        answer('moss-image-base');
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 1.09, sigma: 0.95 });
    });

    it('a request started under a template is seeded once the Default template resets the form', () => {
        const { c, answer, load } = held();
        c.onTemplateApplied({ config: { logit_normal_mu: 0.3 }, isDefault: false });
        load('moss-image-base');
        pickDefault(c);
        answer('moss-image-base');
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 1.09, sigma: 0.95 });
    });

    it('a template with values still wins over an answer that lands inside its guard', () => {
        const { c, answer, load } = held();
        load('moss-image-base');
        c.onTemplateApplied({ config: { logit_normal_mu: 0.3 }, isDefault: false });
        answer('moss-image-base');
        expect(muSigma(c)).toEqual([0.3, 1.0]);
        vi.advanceTimersByTime(1600);
        expect(muSigma(c)).toEqual([0.3, 1.0]);
    });

    it('an answer that errors after the Default template leaves the schema defaults', () => {
        const { c, pending, caps, load } = held();
        load('moss-image-base');
        pickDefault(c);
        expect(() => pending['moss-image-base'].error(new Error('x'))).not.toThrow();
        expect(timestep(c)).toEqual({ mode: 'logit_normal', mu: 0.0, sigma: 1.0 });
        expect(caps()).toBeNull();
    });
});

describe('TrainingDynamicConfig: overlapping template applies', () => {
    it('the Default template timer does not release a later template guard', () => {
        const { c } = build();
        pickDefault(c);
        vi.advanceTimersByTime(1000);
        c.onTemplateApplied({ config: { logit_normal_mu: 0.3 }, isDefault: false });
        vi.advanceTimersByTime(600); // 1600 ms
        c.applyDefinitionDefaults(MOSS);
        expect(value(c, 'logit_normal_sigma')).toBe(1.0); // still guarded
        vi.advanceTimersByTime(1000); // 2600 ms
        c.applyDefinitionDefaults(MOSS);
        expect(muSigma(c)).toEqual([0.3, 0.95]);
    });

    it('an auto apply that yields to an earlier handoff still releases the auto-save suppression', () => {
        const { c } = build();
        const selector = { autoSaveLatch: new OwnedLatch(), triggerAutoSave: vi.fn() };
        (c as unknown as { templateSelector: unknown }).templateSelector = selector;
        c.loadExternalConfig({ logit_normal_mu: 0.3 });
        expect(selector.autoSaveLatch.held()).toBe(true);
        vi.advanceTimersByTime(1600); // the handoff's own release has fired
        expect(selector.autoSaveLatch.held()).toBe(false);
        // The selector latches suppression before it emits its one-time auto apply.
        selector.autoSaveLatch.claim();
        c.onTemplateApplied({ config: {}, isDefault: true, auto: true });
        expect(value(c, 'logit_normal_mu')).toBe(0.3); // the handoff still wins
        vi.advanceTimersByTime(1600);
        expect(selector.autoSaveLatch.held()).toBe(false);
    });

    it.each(['applyExistingTemplate', 'loadExternalConfig'] as const)(
        'a handoff whose patch throws (%s) still releases the auto-save suppression',
        (entry) => {
            const { c } = build();
            const selector = {
                autoSaveLatch: new OwnedLatch(), triggerAutoSave: vi.fn(), adoptExternalTemplate: vi.fn(),
            };
            (c as unknown as { templateSelector: unknown }).templateSelector = selector;
            vi.spyOn(c, 'patchFormRecursive').mockImplementation(() => { throw new Error('bad saved config'); });
            const run = () => entry === 'applyExistingTemplate'
                ? c.applyExistingTemplate('t1', 'T', { datasets: null } as never, '')
                : c.loadExternalConfig({ datasets: null } as never);
            expect(run).toThrow('bad saved config');
            expect(selector.autoSaveLatch.held()).toBe(true);
            vi.advanceTimersByTime(1600);
            expect(selector.autoSaveLatch.held()).toBe(false);
        },
    );
});
