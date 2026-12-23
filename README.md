# Historical Recall

[简体中文](README.zh-CN.md) · Obsidian desktop 1.13+ · MIT

Rediscover a few past notes each day. The plugin works offline with Markdown, links, tags and optional local reading history. No model, API key or companion plugin is required.

## Start a daily review

1. Open **Daily recall** from the ribbon.
2. Select **Recall preferences**, add folders and set exclusions. Use `/` to include the vault root.
3. Save to see today's cards. The default is four notes at least 14 days old, with a 14-day cooldown. Fewer cards appear if too few notes qualify.

The daily selection combines anniversaries, connections to recent interests, notes worth revisiting and less familiar notes. A card shows an excerpt and a reason. Use the history selector to return to earlier days. Refreshing the data preserves the day's picks.

## Respond to a card

| Action | Effect |
| --- | --- |
| Inspiring | Gives the note more weight and helps surface related notes. |
| Swap | Replaces just this card when another candidate is available. |
| Not relevant | Removes the card and lowers its score for that recommendation type. The penalty halves every 30 days. |
| Later | Suppresses the note for the selected period. Normal cooldown rules still apply. |
| Hide | Keeps the note out of future picks until restored. |

## Optional daily note

By default, cards appear only in the panel. To insert them into an existing note, enable automatic insertion and set the daily folder, date format, heading and optional anchor. The default date format is `YYYY-MM-DD`. An empty anchor appends the block. A configured anchor must match exactly once.

Each link includes a one-line excerpt of up to 100 characters plus an ellipsis if truncated. A swap leaves the written list alone. Use **Preview diary update** to explicitly replace it. Recreating today's file at the same path restores the day's selection. Removing only the managed block leaves it removed. The plugin never creates a missing diary file.

## Privacy

Folder, filename, tag and property exclusions apply before reading note bodies. Reading history can be disabled. Explicit feedback and daily snapshots are kept separately from that preference. The plugin stores preferences, excerpts, paths and events in two rotating files under `.state/` in its plugin directory. Keep these files private. Clearing local history leaves your Markdown files intact.

## Install

Download `main.js`, `styles.css` and `manifest.json` from the [latest release](../../releases/latest). Put all three in `<vault>/.obsidian/plugins/historical-recall/`, restart Obsidian and enable **Historical Recall** in Community plugins. If you use a custom configuration folder, substitute it for `.obsidian`.

## Development

Use Node.js 22 and npm. Run `npm ci` and `npm run verify` to check types, run tests and build the three files in `release/`. Test changes in a disposable vault. For bug reports, use fictional sample notes and omit personal paths, screenshots of private data and local state files.

## License

[MIT](LICENSE)
