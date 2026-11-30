/**
 * A vitest reporter that fails the run when a scheduled spec file never reached a
 * final state, for example because its worker never started. Without it such a file
 * is simply absent from the summary and the run stays green.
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

export class SpecCompletenessReporter {
  /** The root with a trailing slash, lower-cased, or '' when paths stay absolute. */
  private readonly rootPrefix: string;
  private readonly fail: (message: string) => void;
  /** The scheduled files, slash-normalised and unique. */
  private scheduled = new Set<string>();

  constructor(options: { root?: string; fail?: (message: string) => void } = {}) {
    const root = toSlash(options.root ?? '').replace(/\/+$/, '');
    this.rootPrefix = root === '' ? '' : `${root}/`.toLowerCase();
    this.fail = options.fail ?? failTheRun;
  }

  onTestRunStart(specifications: ReadonlyArray<{ moduleId: string }>): void {
    this.scheduled = new Set(specifications.map(spec => toSlash(spec.moduleId)));
  }

  onTestRunEnd(
    testModules: ReadonlyArray<{ moduleId: string; state(): string }>,
    _unhandledErrors: ReadonlyArray<unknown>,
    reason: string,
  ): void {
    const scheduled = this.scheduled;
    this.scheduled = new Set();
    if (reason === 'interrupted') return;
    const done = new Set(
      testModules.filter(m => FINISHED_STATES.has(m.state())).map(m => toSlash(m.moduleId)),
    );
    const missing = [...scheduled].filter(file => !done.has(file)).sort();
    if (missing.length === 0) return;
    const lines = missing.map(file => `  ${this.relative(file)}`);
    this.fail([`SPEC FILES NOT RUN (${missing.length} of ${scheduled.size}):`, ...lines].join('\n'));
  }

  private relative(file: string): string {
    if (this.rootPrefix === '') return file;
    return file.toLowerCase().startsWith(this.rootPrefix) ? file.slice(this.rootPrefix.length) : file;
  }
}
