import { SpecCompletenessReporter } from './spec-completeness';

interface NodeProcess {
  exitCode: number | string | undefined;
  stderr: { write: (chunk: string) => boolean };
}

const nodeProcess = (globalThis as unknown as { process: NodeProcess }).process;

const A = 'C:/r/frontend/src/a.spec.ts';
const B = 'C:/r/frontend/src/b.spec.ts';
const C = 'C:/r/frontend/src/c.spec.ts';

const scheduled = (...ids: string[]) => ids.map(moduleId => ({ moduleId }));
const module = (moduleId: string, state: string) => ({ moduleId, state: () => state });

describe('SpecCompletenessReporter', () => {
  it('names the one file that never finished', () => {
    const fail = vi.fn();
    const reporter = new SpecCompletenessReporter({ root: 'C:/r', fail });
    reporter.onTestRunStart(scheduled(A, B, C));
    reporter.onTestRunEnd([module(A, 'passed'), module(C, 'passed')], [], 'passed');
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith('SPEC FILES NOT RUN (1 of 3):\n  frontend/src/b.spec.ts');
  });

  it('says nothing when every file finished', () => {
    const fail = vi.fn();
    const reporter = new SpecCompletenessReporter({ root: 'C:/r', fail });
    reporter.onTestRunStart(scheduled(A, B, C));
    reporter.onTestRunEnd(
      [module(A, 'passed'), module(B, 'failed'), module(C, 'skipped')],
      [],
      'failed',
    );
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('counts a module still queued or pending as not run', () => {
    const fail = vi.fn();
    const reporter = new SpecCompletenessReporter({ root: 'C:/r', fail });
    reporter.onTestRunStart(scheduled(A, B, C));
    reporter.onTestRunEnd(
      [module(A, 'passed'), module(B, 'queued'), module(C, 'passed')],
      [],
      'passed',
    );
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith('SPEC FILES NOT RUN (1 of 3):\n  frontend/src/b.spec.ts');

    const pendingFail = vi.fn();
    const pending = new SpecCompletenessReporter({ root: 'C:/r', fail: pendingFail });
    pending.onTestRunStart(scheduled(A, B, C));
    pending.onTestRunEnd(
      [module(A, 'passed'), module(B, 'pending'), module(C, 'passed')],
      [],
      'passed',
    );
    expect(pendingFail).toHaveBeenCalledWith(
      'SPEC FILES NOT RUN (1 of 3):\n  frontend/src/b.spec.ts',
    );
  });

  it('treats backslash and slash paths as one file', () => {
    const fail = vi.fn();
    const reporter = new SpecCompletenessReporter({ root: 'C:/r', fail });
    reporter.onTestRunStart(scheduled('C:\\r\\frontend\\src\\a.spec.ts'));
    reporter.onTestRunEnd([module(A, 'passed')], [], 'passed');
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('says nothing for an interrupted run', () => {
    const fail = vi.fn();
    const reporter = new SpecCompletenessReporter({ root: 'C:/r', fail });
    reporter.onTestRunStart(scheduled(A, B));
    reporter.onTestRunEnd([], [], 'interrupted');
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('compares each run with its own schedule', () => {
    const fail = vi.fn();
    const reporter = new SpecCompletenessReporter({ root: 'C:/r', fail });
    reporter.onTestRunStart(scheduled(A, B));
    reporter.onTestRunEnd([module(A, 'passed'), module(B, 'passed')], [], 'passed');
    reporter.onTestRunStart(scheduled(A));
    reporter.onTestRunEnd([module(A, 'passed')], [], 'passed');
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('the default fail sets exit code 1 and restores nothing', () => {
    const savedExitCode = nodeProcess.exitCode;
    const writes: string[] = [];
    const write = vi.spyOn(nodeProcess.stderr, 'write').mockImplementation((chunk: string) => {
      writes.push(String(chunk));
      return true;
    });
    try {
      const reporter = new SpecCompletenessReporter({ root: 'C:/r' });
      reporter.onTestRunStart(scheduled(A, B));
      reporter.onTestRunEnd([module(A, 'passed')], [], 'passed');
      expect(nodeProcess.exitCode).toBe(1);
      expect(writes.join('')).toContain('frontend/src/b.spec.ts');
    } finally {
      write.mockRestore();
      nodeProcess.exitCode = savedExitCode;
    }
  });
});
