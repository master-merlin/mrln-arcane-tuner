/** `1 item`, `2 items`: a count with its regular noun. */
export function plural(n: number, noun: string): string {
    return `${n} ${noun}${n === 1 ? '' : 's'}`;
}
