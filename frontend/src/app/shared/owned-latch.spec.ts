import { OwnedLatch } from './owned-latch';

/**
 * A latch with one owner at a time: `claim()` closes it and hands out a token, only that token's
 * `release()` opens it, and a later claim supersedes every earlier token. The "latest claim wins"
 * rule is the type's, so no caller can open it on behalf of an apply it does not own.
 */
describe('OwnedLatch', () => {
    afterEach(() => vi.useRealTimers());

    it('a claim closes it', () => {
        const latch = new OwnedLatch();
        expect(latch.held()).toBe(false);
        latch.claim();
        expect(latch.held()).toBe(true);
    });

    it('the claim token release opens it', () => {
        const latch = new OwnedLatch();
        const token = latch.claim();
        token.release();
        expect(latch.held()).toBe(false);
    });

    it('a later claim supersedes an earlier token', () => {
        const latch = new OwnedLatch();
        const a = latch.claim();
        const b = latch.claim();
        a.release();
        expect(latch.held()).toBe(true);
        b.release();
        expect(latch.held()).toBe(false);
    });

    it('a released token releasing again is a no-op', () => {
        const latch = new OwnedLatch();
        const a = latch.claim();
        a.release();
        latch.claim(); // a new owner
        a.release();
        expect(latch.held()).toBe(true);
    });

    it('release tells whether this token opened the latch', () => {
        const latch = new OwnedLatch();
        const a = latch.claim();
        const b = latch.claim();
        expect(a.release()).toBe(false);
        expect(b.release()).toBe(true);
        expect(b.release()).toBe(false);
    });

    it('releaseAfter opens it after the delay, unless a later claim owns it by then', () => {
        vi.useFakeTimers();
        const latch = new OwnedLatch();
        latch.claim().releaseAfter(1500);
        vi.advanceTimersByTime(1499);
        expect(latch.held()).toBe(true);
        vi.advanceTimersByTime(1);
        expect(latch.held()).toBe(false);

        latch.claim().releaseAfter(1500);
        vi.advanceTimersByTime(1000);
        const later = latch.claim();
        vi.advanceTimersByTime(600);
        expect(latch.held()).toBe(true);
        later.release();
        expect(latch.held()).toBe(false);
    });

    it('nothing but a token opens it: its state is a read-only signal and it has no setter', () => {
        const latch = new OwnedLatch();
        latch.claim();
        expect((latch.held as unknown as { set?: unknown }).set).toBeUndefined();
        expect((latch.held as unknown as { update?: unknown }).update).toBeUndefined();
        expect((latch as unknown as { set?: unknown }).set).toBeUndefined();
        // @ts-expect-error — `held` is a read-only Signal<boolean>.
        expect(() => latch.held.set(false)).toThrow();
        expect(latch.held()).toBe(true);
    });
});
