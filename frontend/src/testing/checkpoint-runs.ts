/** Builders of what `/api/storage/runs` answers, for the checkpoint specs. */
import type { StorageItem, StorageRun, StorageRunDetail } from '../app/services/storage.service';

export const OLD = 'checkpoint-000100';
export const NEW = 'checkpoint-000200';

/** A run addressed by its run id `id`; its one job is `job-<id>`. */
export function run(id: string, extra: Partial<StorageRun> = {}): StorageRun {
    return {
        run_id: id, run_dir: `/out/${id}_dev`, job_id: `job-${id}`, run_name: `${id}_dev`, lora_name: id,
        definition_id: 'flux/dev', jobs: [{ id: `job-${id}`, status: 'completed', created_at: 1 }],
        datasets: ['ds1'], exists: true, blocked: null, state_count: 2, weights_count: 0, has_final: false,
        bytes: 2000, ...extra,
    };
}

/** A checkpoint of 1000 bytes; its kind and step are its name's (no six digits: the final save). */
export function item(name: string, extra: Partial<StorageItem> = {}): StorageItem {
    const digits = /\d{6}/.exec(name);
    return {
        name, kind: name.endsWith('.safetensors') ? 'weights' : 'state', step: digits ? Number(digits[0]) : null,
        is_final: !digits, bytes: 1000, link: false, problem: null, resume: false, score: null, score_step: null,
        ...extra,
    };
}

/** The run `id` with two resume states, the newer one the one a job resumes from. */
export function detail(id: string, extra: Partial<StorageRunDetail> = {}): StorageRunDetail {
    return {
        ...run(id), bytes: 2000, items: [item(OLD), item(NEW, { resume: true })],
        presets: [
            { id: 'keep_last', available: true, reason: null },
            { id: 'delete_all', available: true, reason: null },
            { id: 'keep_every_nth', available: true, reason: null },
        ],
        ...extra,
    };
}
