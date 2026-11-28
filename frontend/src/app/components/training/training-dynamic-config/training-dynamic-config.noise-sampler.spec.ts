import { TestBed } from '@angular/core/testing';
import { FormArray } from '@angular/forms';
import { of } from 'rxjs';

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

/**
 * The opt-in noise sampler fields come from the schema, as the backend sends them: `noise_sampler`
 * (off by default) and the settings of each sampler, shown only while that sampler is chosen.
 */
const LIST = { anyOf: [{ type: 'array', items: { type: 'number' } }, { type: 'null' }], default: null };
const SCHEMA: SchemaNode = {
    type: 'object',
    properties: {
        definition_id: { type: 'string', default: '' },
        model_family: { type: 'string', default: 'sdxl' },
        datasets: {
            type: 'array',
            minItems: 1,
            items: { type: 'object', properties: { dataset_name: { type: 'string', default: '' } } },
        },
        timestep_sampling: { type: 'string', enum: ['logit_normal', 'uniform', 'fixed_sigmas'], default: 'logit_normal', group: 'STRATEGY' },
        fixed_sigmas: { ...LIST, group: 'STRATEGY', depends_on: 'timestep_sampling:fixed_sigmas' },
        noise_sampler: { type: 'string', enum: ['off', 'two_phase', 'band_table'], default: 'off', group: 'STRATEGY' },
        two_phase_warm_fraction: { type: 'number', default: 0.3, group: 'STRATEGY', depends_on: 'noise_sampler:two_phase' },
        two_phase_transition_fraction: { type: 'number', default: 0.3, group: 'STRATEGY', depends_on: 'noise_sampler:two_phase' },
        two_phase_middle_width: { type: 'number', default: 1.0, group: 'STRATEGY', depends_on: 'noise_sampler:two_phase' },
        two_phase_end_uniform: { type: 'number', default: 1.0, group: 'STRATEGY', depends_on: 'noise_sampler:two_phase' },
        band_table: { ...LIST, group: 'STRATEGY', depends_on: 'noise_sampler:band_table' },
        band_table_floor: { type: 'number', default: 0.01, group: 'STRATEGY', depends_on: 'noise_sampler:band_table' },
        band_table_objective: {
            type: 'string', enum: ['reweighted', 'fixed_target'], default: 'reweighted',
            group: 'STRATEGY', depends_on: 'noise_sampler:band_table',
        },
    },
} as unknown as SchemaNode;

const TWO_PHASE = ['two_phase_warm_fraction', 'two_phase_transition_fraction', 'two_phase_middle_width', 'two_phase_end_uniform'];
const BAND_TABLE = ['band_table', 'band_table_floor', 'band_table_objective'];

function build() {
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
            { provide: RegistryStore, useValue: {} },
            { provide: ModelCapabilitiesService, useValue: { getCapabilities: () => of(null) } },
        ],
    });
    TestBed.overrideComponent(TrainingDynamicConfigComponent, { set: { template: '', imports: [] } });
    const fixture = TestBed.createComponent(TrainingDynamicConfigComponent);
    fixture.componentRef.setInput('schema', SCHEMA);
    fixture.detectChanges(); // runs the effect -> buildForm()
    return fixture.componentInstance;
}

type Form = ReturnType<typeof build>;

const shown = (c: Form, keys: string[]) =>
    keys.filter(key => !c.shouldHideField((SCHEMA.properties as Record<string, SchemaNode>)[key], key));

function submitted(c: Form): Record<string, unknown> {
    let payload: Record<string, unknown> | undefined;
    const sub = c.configSubmitted.subscribe((cfg: Record<string, unknown>) => { payload = cfg; });
    c.onSubmit();
    sub.unsubscribe();
    if (!payload) throw new Error('the form did not submit');
    return payload;
}

describe('TrainingDynamicConfig: the noise sampler fields', () => {
    it("shows each sampler's fields only for the selected sampler", () => {
        const c = build();
        expect(shown(c, [...TWO_PHASE, ...BAND_TABLE])).toEqual([]);
        c.form.get('noise_sampler')!.setValue('two_phase');
        expect(shown(c, [...TWO_PHASE, ...BAND_TABLE])).toEqual(TWO_PHASE);
        c.form.get('noise_sampler')!.setValue('band_table');
        expect(shown(c, [...TWO_PHASE, ...BAND_TABLE])).toEqual(BAND_TABLE);
    });

    it('renders band_table as the list control fixed_sigmas uses', () => {
        const c = build();
        expect(c.isPrimitiveArray('fixed_sigmas')).toBe(true);
        expect(c.isPrimitiveArray('band_table')).toBe(true);
        expect(c.form.get('band_table')).toBeInstanceOf(FormArray);
        c.form.get('noise_sampler')!.setValue('band_table');
        c.patchFormRecursive(c.form, { datasets: [{ dataset_name: 'foxes' }], band_table: [0.25, 0.25, 0.5] });
        expect(c.getFormArray('band_table').value).toEqual([0.25, 0.25, 0.5]);
        expect(submitted(c)['band_table']).toEqual([0.25, 0.25, 0.5]);
    });

    it('submits noise_sampler off by default', () => {
        const c = build();
        c.patchFormRecursive(c.form, { datasets: [{ dataset_name: 'foxes' }] });
        const payload = submitted(c);
        expect(payload['noise_sampler']).toBe('off');
        for (const key of [...TWO_PHASE, ...BAND_TABLE]) {
            expect(key in payload).toBe(false);
        }
    });

    it('places the noise sampler and its settings after the timestep settings in Training Dynamics', () => {
        const c = build();
        const props = ['band_table_objective', 'two_phase_warm_fraction', 'noise_sampler', 'logit_normal_sigma',
            'band_table', 'timestep_sampling', 'distillation_handling']
            .map(key => ({ key, schema: { group: 'STRATEGY' } }));
        c.organizeGroups(props as unknown as Parameters<typeof c.organizeGroups>[0]);
        const strategy = c.groups().find(g => g.name === 'Training Dynamics');
        expect(strategy?.props.map(p => p.key)).toEqual([
            'timestep_sampling', 'logit_normal_sigma', 'noise_sampler', 'two_phase_warm_fraction',
            'band_table', 'band_table_objective', 'distillation_handling',
        ]);
    });
});
