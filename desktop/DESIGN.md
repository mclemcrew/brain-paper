# Composer workspace

Redesigned November 3, 2026 using Hallmark's Ink direction (dealt 1/3), app scope, and Impeccable product guidance. Hallmark is a development aid only; no runtime service or dependency was added.

## Hierarchy

Recordings opens with a searchable library beside the selected recording's waveform and description. Bulk actions appear after selection. Collection notes and analysis tools live in a disclosure. Suggestions remain optional and unverified until the composer reviews them.

Compose places passage controls beside saved takes. Personal sound pairs training controls with exact source excerpts and captions. The starting sound version stays visible; model parameters are disclosed on request. Settings contains model setup, terms, and hardware details.

## Visual system

System sans-serif fonts, neutral paper, dark text, teal selection states, thin separators, small consistent control radii. No remote assets or fonts. Shared tokens live in src/tokens.css; product overrides in src/style.css. At narrow widths, navigation and content stack without hiding workflows. Focus styles and reduced-motion handling are retained.

## Validation

Svelte check, production build, and 17 local Studio tests passed during implementation. Actual browser screens inspected: Recordings, Compose, Personal sound, Settings. Draft editing and saving tested on a copied five-recording collection, including navigation locks during unsaved edits. Source review identified and resolved hidden training origin, search/navigation mismatch, and search persistence across collections.

Hallmark static lint was used. Remaining stylistic findings include a time-range dash, kept-take indicator, selected-state backgrounds classified as primary buttons, wrapping labels, and Svelte expression parser false positives. Its automated browser render tier was not run; native computer-use inspection was used instead. No new training-quality or 8 GB hardware claim is made by this redesign.
