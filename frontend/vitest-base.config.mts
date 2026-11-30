import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';
import { SpecCompletenessReporter } from './src/testing/spec-completeness';

// The repository root, one directory above this file: the reporter prints paths from it.
const repositoryRoot = fileURLToPath(new URL('..', import.meta.url));

// Runner options for @angular/build:unit-test (angular.json "runnerConfig").
export default defineConfig({
  test: {
    // vitest 5 forwards every console call from a worker to the main process over an rpc
    // ("onUserConsoleLog"); a call still in flight when the worker closes is raised as an
    // unhandled EnvironmentTeardownError that fails an otherwise green run. Writing the
    // console straight to the stream removes the rpc, so there is nothing to be pending.
    disableConsoleIntercept: true,
    // Every scheduled spec file is accounted for: one that never finishes fails the run by name.
    reporters: ['default', new SpecCompletenessReporter({ root: repositoryRoot })],
    // The worker count is bounded; vitest's worker-count environment variable can still lower it.
    maxWorkers: 4,
  },
});
