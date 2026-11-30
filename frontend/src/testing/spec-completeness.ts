/**
 * A vitest reporter that fails the run when a scheduled spec file never reached a
 * final state, for example because its worker never started. Without it such a file
 * is simply absent from the summary and the run stays green.
 *
 * It imports nothing from Node or vitest: the runner config loads it in Node, and its
 * own spec loads it in the jsdom test environment.
 */

/** The states in which a test module has run to its end. */
const FINISHED_STATES: ReadonlySet<string> = new Set(['passed', 'failed', 'skipped']);

const toSlash = (path: string): string => path.replace(/\\/g, '/');

/** The scheduled files with no finished counterpart: slash-normalised, unique, sorted. */
export function missingSpecFiles(
  scheduled: readonly string[],
  finished: readonly string[],
): string[] {
  const done = new Set(finished.map(toSlash));
  return [...new Set(scheduled.map(toSlash))].filter(file => !done.has(file)).sort();
}

interface NodeProcess {
  exitCode: number | string | undefined;
  stderr: { write: (chunk: string) => boolean };
}

function failTheRun(message: string): void {
  const nodeProcess = (globalThis as unknown as { process: NodeProcess }).process;
  nodeProcess.stderr.write(`\n${message}\n`);
  nodeProcess.exitCode = 1;
}

export class SpecCompletenessReporter {
  private readonly root: string;
  private readonly fail: (message: string) => void;
  private scheduled: string[] = [];

  constructor(options: { root?: string; fail?: (message: string) => void } = {}) {
    this.root = options.root === undefined ? '' : toSlash(options.root).replace(/\/+$/, '');
    this.fail = options.fail ?? failTheRun;
  }

  onTestRunStart(specifications: ReadonlyArray<{ moduleId: string }>): void {
    this.scheduled = specifications.map(spec => spec.moduleId);
  }

  onTestRunEnd(
    testModules: ReadonlyArray<{ moduleId: string; state(): string }>,
    _unhandledErrors: ReadonlyArray<unknown>,
    reason: string,
  ): void {
    const scheduled = this.scheduled;
    this.scheduled = [];
    if (reason === 'interrupted') return;
    const finished = testModules.filter(m => FINISHED_STATES.has(m.state())).map(m => m.moduleId);
    const missing = missingSpecFiles(scheduled, finished);
    if (missing.length === 0) return;
    const total = new Set(scheduled.map(toSlash)).size;
    const lines = missing.map(file => `  ${this.relative(file)}`);
    this.fail([`SPEC FILES NOT RUN (${missing.length} of ${total}):`, ...lines].join('\n'));
  }

  private relative(file: string): string {
    if (this.root === '') return file;
    const prefix = `${this.root}/`;
    const sameCase = file.toLowerCase().startsWith(prefix.toLowerCase());
    return sameCase ? file.slice(prefix.length) : file;
  }
}
