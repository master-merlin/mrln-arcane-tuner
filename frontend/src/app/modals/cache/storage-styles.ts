/** The look the storage sections share: a card per model or run, its groups, the plain note. */
export const STORAGE_STYLES = `
    .ca-empty {
        display: flex; align-items: center; gap: 10px; padding: 28px; justify-content: center;
        color: var(--color-text-muted); font-size: 13px;
    }
    .card { margin-bottom: 14px; }
    .ca-sub { font-size: 11px; }
    .ca-legend-dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
    .ca-head-right { display: flex; align-items: center; gap: 10px; }
    .ca-versions { display: flex; flex-direction: column; gap: 12px; }
    .ca-version { border-left: 2px solid var(--color-border-default); padding-left: 12px; }
    .ca-version-head { display: flex; align-items: center; gap: 10px; margin-bottom: 7px; }
    .ca-ver-tag {
        font-size: 10px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        color: var(--color-brand-light); font-family: var(--font-mono);
    }
`;
