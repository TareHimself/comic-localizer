# Fonts

No font is bundled. `HorizontalDrawer` (`font_file` in the config) and `PolyglyphDrawer`
(`font_files`) need a path to a TrueType/OpenType file you supply.

Drop the files anywhere and point the setting at them (e.g.
`fonts/AnimeAce2.ttf` or an absolute path).

`font_files` takes several files with `;` between them. The first one is the main font. The others
are used in order for the letters that it lacks, so one setting can cover many languages:
`fonts/AnimeAce2.ttf; fonts/arial.ttf; fonts/msmincho.ttf`. A word that lacks a letter is drawn
completely in the next font that has all its letters.

## Known-good comic faces

| font | where | license |
|---|---|---|
| Anime Ace 2.0 | blambot.com | free for non-commercial; no redistribution |
| Blambot Classic | blambot.com | free for non-commercial; no redistribution |
| Komika | dafont.com | free |
| CC Wild Words | commercial (Comicraft) | paid |

## Japanese

| font | where | license |
|---|---|---|
| MS Mincho (`msmincho.ttf`) | ships with Windows / Office | proprietary — do not redistribute |
| Source Han Serif / Noto Serif CJK | github.com/adobe-fonts, github.com/notofonts | OFL — redistributable |
| IPAex Mincho/Gothic | moji.or.jp | IPA license — redistributable |

