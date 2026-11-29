import { signal, type Signal } from '@angular/core';

/** The one thing that can open an `OwnedLatch`: handed out by `claim()`. */
export interface LatchToken {
  /** Opens the latch if this token is still its owner; returns whether it did. A token a later
   *  claim superseded, or one already released, changes nothing. */
  release(): boolean;
  /** `release()` after `ms` milliseconds (same rule: a later claim by then owns the latch). */
  releaseAfter(ms: number): void;
}

/**
 * A latch with one owner at a time. `claim()` closes it and returns a token; only that token's
 * `release()` opens it again, and a later `claim()` supersedes every earlier token, so an earlier
 * owner's release (a timer it started, a throw path's finally) can never open the latch while a
 * later owner holds it. Its state is a read-only signal: there is no setter to bypass the owner.
 */
export class OwnedLatch {
  private readonly _held = signal(false);
  private _owner: object | null = null;

  /** Whether some claim currently holds the latch closed. */
  readonly held: Signal<boolean> = this._held.asReadonly();

  claim(): LatchToken {
    const owner = {};
    this._owner = owner;
    this._held.set(true);
    const release = (): boolean => {
      if (this._owner !== owner) return false;
      this._owner = null;
      this._held.set(false);
      return true;
    };
    return {
      release,
      releaseAfter: (ms: number) => { setTimeout(release, ms); },
    };
  }
}
