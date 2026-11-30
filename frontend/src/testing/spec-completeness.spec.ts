import { SpecCompletenessReporter, nodeProcess } from './spec-completeness';

const A = 'C:/r/frontend/src/a.spec.ts';
const B = 'C:/r/frontend/src/b.spec.ts';
const C = 'C:/r/frontend/src/c.spec.ts';
const B_NOT_RUN = 'SPEC FILES NOT RUN (1 of 3):\n  frontend/src/b.spec.ts';

type Module = { moduleId: string; state(): string };

const scheduled = (...ids: string[]) => ids.map(moduleId => ({ moduleId }));
const module = (moduleId: string, state: string): Module => ({ moduleId, state: () => state });

const setup = () => {
  const fail = vi.fn();
  return { fail, reporter: new SpecCompletenessReporter({ root: 'C:/r', fail }) };
};

/** One run: each module reports its end, then the run ends with them (as vitest does). */
async function run(
  reporter: SpecCompletenessReporter,
  ids: string[],
  ended: Module[],
  reason = 'passed',
  endList: Module[] = ended,
): Promise<void> {
  await reporter.onTestRunStart(scheduled(...ids));
  for (const m of ended) reporter.onTestModuleEnd(m);
  reporter.onTestRunEnd(endList, [], reason);
}

describe('SpecCompletenessReporter', () => {
  it('names the one file that never finished', async () => {
    const { fail, reporter } = setup();
    await run(reporter, [A, B, C], [module(A, 'passed'), module(C, 'passed')]);
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(B_NOT_RUN);
  });

  it('says nothing when every file finished', async () => {
    const { fail, reporter } = setup();
    await run(
      reporter,
      [A, B, C],
      [module(A, 'passed'), module(B, 'failed'), module(C, 'skipped')],
      'failed',
    );
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it.each(['queued', 'pending'])('counts a module still %s as not run', async state => {
    const { fail, reporter } = setup();
    await run(reporter, [A, B, C], [module(A, 'passed'), module(B, state), module(C, 'passed')]);
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(B_NOT_RUN);
  });

  it('treats backslash and slash paths as one file', async () => {
    const { fail, reporter } = setup();
    await run(reporter, ['C:\\r\\frontend\\src\\a.spec.ts'], [module(A, 'passed')]);
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('says nothing for an interrupted run', async () => {
    const { fail, reporter } = setup();
    await run(reporter, [A, B], [], 'interrupted');
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('compares each run with its own schedule', async () => {
    const { fail, reporter } = setup();
    await run(reporter, [A, B], [module(A, 'passed'), module(B, 'passed')]);
    await run(reporter, [A], [module(A, 'passed')]);
    expect(fail).toHaveBeenCalledTimes(0);
  });

  it('names a rerun file whose worker never started, though its last run passed', async () => {
    const { fail, reporter } = setup();
    await run(reporter, [A, B, C], [module(A, 'passed'), module(B, 'passed'), module(C, 'passed')]);
    // The rerun's end list still carries B's earlier result; only A and C ended this time.
    const retained = [module(A, 'passed'), module(B, 'passed'), module(C, 'passed')];
    await run(reporter, [A, B, C], [module(A, 'passed'), module(C, 'passed')], 'passed', retained);
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(B_NOT_RUN);
  });

  it('checks a shard against the files the shard runs', async () => {
    const { fail, reporter } = setup();
    class HalfSequencer {
      shard(specs: { moduleId: string }[]) {
        return Promise.resolve(specs.filter(spec => spec.moduleId !== B));
      }
    }
    reporter.onInit({ config: { shard: { index: 1, count: 2 }, sequence: { sequencer: HalfSequencer } } });
    await run(reporter, [A, B, C], [module(A, 'passed'), module(C, 'passed')]);
    expect(fail).toHaveBeenCalledTimes(0);

    await run(reporter, [A, B, C], [module(A, 'passed')]);
    expect(fail).toHaveBeenCalledWith('SPEC FILES NOT RUN (1 of 2):\n  frontend/src/c.spec.ts');
  });

  it('the default fail writes the names to stderr and sets exit code 1', async () => {
    const proc = nodeProcess();
    const savedExitCode = proc.exitCode;
    const writes: string[] = [];
    const write = vi.spyOn(proc.stderr, 'write').mockImplementation((chunk: string) => {
      writes.push(String(chunk));
      return true;
    });
    try {
      const reporter = new SpecCompletenessReporter({ root: 'C:/r' });
      await run(reporter, [A, B], [module(A, 'passed')]);
      expect(proc.exitCode).toBe(1);
      expect(writes.join('')).toContain('frontend/src/b.spec.ts');
    } finally {
      write.mockRestore();
      proc.exitCode = savedExitCode;
    }
  });
});
