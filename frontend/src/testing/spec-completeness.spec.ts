import { SpecCompletenessReporter, nodeProcess } from './spec-completeness';

const A = 'C:/r/frontend/src/a.spec.ts';
const B = 'C:/r/frontend/src/b.spec.ts';
const C = 'C:/r/frontend/src/c.spec.ts';
const B_NOT_RUN = 'SPEC FILES NOT RUN (1 of 3):\n  frontend/src/b.spec.ts';

const scheduled = (...ids: string[]) => ids.map(moduleId => ({ moduleId }));
const module = (moduleId: string, state: string) => ({ moduleId, state: () => state });

const setup = () => {
  const fail = vi.fn();
  return { fail, reporter: new SpecCompletenessReporter({ root: 'C:/r', fail }) };
};

describe('SpecCompletenessReporter', () => {
  it('names the one file that never finished', () => {
    const { fail, reporter } = setup();
    reporter.onTestRunStart(scheduled(A, B, C));
    reporter.onTestRunEnd([module(A, 'passed'), module(C, 'passed')], [], 'passed');
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(B_NOT_RUN);
  });

  it('says nothing when every file finished', () => {
    const { fail, reporter } = setup();
    reporter.onTestRunStart(scheduled(A, B, C));
    reporter.onTestRunEnd(
      [module(A, 'passed'), module(B, 'failed'), module(C, 'skipped')],
      [],
      'failed',
    );
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it.each(['queued', 'pending'])('counts a module still %s as not run', state => {
    const { fail, reporter } = setup();
    reporter.onTestRunStart(scheduled(A, B, C));
    reporter.onTestRunEnd([module(A, 'passed'), module(B, state), module(C, 'passed')], [], 'passed');
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(B_NOT_RUN);
  });

  it('treats backslash and slash paths as one file', () => {
    const { fail, reporter } = setup();
    reporter.onTestRunStart(scheduled('C:\\r\\frontend\\src\\a.spec.ts'));
    reporter.onTestRunEnd([module(A, 'passed')], [], 'passed');
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('says nothing for an interrupted run', () => {
    const { fail, reporter } = setup();
    reporter.onTestRunStart(scheduled(A, B));
    reporter.onTestRunEnd([], [], 'interrupted');
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('compares each run with its own schedule', () => {
    const { fail, reporter } = setup();
    reporter.onTestRunStart(scheduled(A, B));
    reporter.onTestRunEnd([module(A, 'passed'), module(B, 'passed')], [], 'passed');
    reporter.onTestRunStart(scheduled(A));
    reporter.onTestRunEnd([module(A, 'passed')], [], 'passed');
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('the default fail writes the names to stderr and sets exit code 1', () => {
    const proc = nodeProcess();
    const savedExitCode = proc.exitCode;
    const writes: string[] = [];
    const write = vi.spyOn(proc.stderr, 'write').mockImplementation((chunk: string) => {
      writes.push(String(chunk));
      return true;
    });
    try {
      const reporter = new SpecCompletenessReporter({ root: 'C:/r' });
      reporter.onTestRunStart(scheduled(A, B));
      reporter.onTestRunEnd([module(A, 'passed')], [], 'passed');
      expect(proc.exitCode).toBe(1);
      expect(writes.join('')).toContain('frontend/src/b.spec.ts');
    } finally {
      write.mockRestore();
      proc.exitCode = savedExitCode;
    }
  });
});
