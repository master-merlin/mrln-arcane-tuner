/**
 * A vitest reporter that fails the run when a scheduled spec file never reached a
 * final state, for example because its worker never started. Without it such a file
 * is simply absent from the summary and the run stays green.
 *
 * Completion is taken only from the module-end events of the current run: the module
 * list a run ends with can carry a file's result from an earlier watch run. Under
 * `--shard` the schedule is narrowed with the run's own sequencer, as vitest's pool
 * does after `onTestRunStart`.
 *
 * It imports nothing from Node or vitest: the runner config loads it in Node, and its
 * own spec loads it in the jsdom test environment.
 *
 * The Angular unit-test builder does not exit with vitest's own status: it fails the
 * build when `process.exitCode` is 1 after the run (its check for coverage thresholds),
 * which is what the default `fail` sets. A builder that drops that check would let a
 * missing file pass again; the dropped-file run in the Try list proves the exit code.
 */

/** The states in which a test module has run to its end. */
const FINISHED_STATES: ReadonlySet<string> = new Set(['passed', 'failed', 'skipped']);

const toSlash = (path: string): string => path.replace(/\\/g, '/');

/** The slice of Node's `process` the reporter writes to. */
export interface NodeProcess {
  exitCode: number | string | undefined;
  stderr: { write: (chunk: string) => boolean };
}

export const nodeProcess = (): NodeProcess =>
  (globalThis as unknown as { process: NodeProcess }).process;

function failTheRun(message: string): void {
  const proc = nodeProcess();
  proc.stderr.write(`\n${message}\n`);
  proc.exitCode = 1;
}

interface Specification {
  moduleId: string;
}

/** The slice of vitest's context the reporter reads: the shard and its sequencer. */
interface RunContext {
  config: {
    shard?: { index: number; count: number } | null;
    sequence: { sequencer: new (ctx: never) => { shard(specs: Specification[]): Promise<Specification[]> } };
  };
}

export class SpecCompletenessReporter {
  /** The root with a trailing slash, lower-cased, or '' when paths stay absolute. */
  private readonly rootPrefix: string;
  private readonly fail: (message: string) => void;
  private ctx: RunContext | undefined;
  /** This run's scheduled files, slash-normalised and unique. */
  private scheduled = new Set<string>();
  /** This run's files that reported a finished module end. */
  private finished = new Set<string>();

  constructor(options: { root?: string; fail?: (message: string) => void } = {}) {
    const root = toSlash(options.root ?? '').replace(/\/+$/, '');
    this.rootPrefix = root === '' ? '' : `${root}/`.toLowerCase();
    this.fail = options.fail ?? failTheRun;
  }

  onInit(ctx: RunContext): void {
    this.ctx = ctx;
  }

  async onTestRunStart(specifications: ReadonlyArray<Specification>): Promise<void> {
    this.finished = new Set();
    let specs = [...specifications];
    const config = this.ctx?.config;
    if (config?.shard) {
      const Sequencer = config.sequence.sequencer;
      specs = await new Sequencer(this.ctx as never).shard(specs);
    }
    this.scheduled = new Set(specs.map(spec => toSlash(spec.moduleId)));
  }

  onTestModuleEnd(testModule: { moduleId: string; state(): string }): void {
    if (FINISHED_STATES.has(testModule.state())) this.finished.add(toSlash(testModule.moduleId));
  }

  onTestRunEnd(
    _testModules: ReadonlyArray<unknown>,
    _unhandledErrors: ReadonlyArray<unknown>,
    reason: string,
  ): void {
    const { scheduled, finished } = this;
    this.scheduled = new Set();
    this.finished = new Set();
    if (reason === 'interrupted') return;
    const missing = [...scheduled].filter(file => !finished.has(file)).sort();
    if (missing.length === 0) return;
    const lines = missing.map(file => `  ${this.relative(file)}`);
    this.fail([`SPEC FILES NOT RUN (${missing.length} of ${scheduled.size}):`, ...lines].join('\n'));
  }

  private relative(file: string): string {
    if (this.rootPrefix === '') return file;
    return file.toLowerCase().startsWith(this.rootPrefix) ? file.slice(this.rootPrefix.length) : file;
  }
}
