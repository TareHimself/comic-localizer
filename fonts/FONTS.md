# Fonts

The tests use `LXGWMarkerGothic-Regular.ttf` in this folder (license: `LXGWMarkerGothic-OFL.txt`). You can use it
too, but no default font is set. `HorizontalDrawer` (`font` in the config) and `PolyglyphDrawer`
(`fonts`) need a TrueType or OpenType file. Give its path, such as `fonts/AnimeAce2.ttf`, or a
link to it. If `HorizontalDrawer` cannot open a path, it uses an installed font with the same file
name, if there is one.

A link starts with `https://` or `http://` and leads to the file itself, not to a page about the
font. The file may have up to 100 MB. It is downloaded the first time and kept in
`~/.cache/comic-localizer/fonts`, so later starts work offline. If the file behind the link changes,
the first download stays in use until you delete it there.

`fonts` takes several files or links with `;` between them. Write a `;` inside a link as `%3B`. The
first one is the main font. The others are used in order for the letters that it lacks, so one
setting can cover many languages: `fonts/AnimeAce2.ttf; fonts/arial.ttf; fonts/msmincho.ttf`. A word
that lacks a letter is drawn completely in the next font that has all its letters.

## Google fonts to use by link

Right-click a name to copy its link. The links name a fixed version, so the fonts never change. All
have the [Open Font License](https://openfontlicense.org), which also allows commercial use.

| Font | Good for | Letters |
|---|---|---|
| [LXGW Marker Gothic](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/lxgwmarkergothic/LXGWMarkerGothic-Regular.ttf) | dialogue in many languages, marker pen | Latin, Cyrillic, Greek, Vietnamese, Japanese, Chinese |
| [Comic Relief Bold](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/comicrelief/ComicRelief-Bold.ttf) | dialogue, heavy | Latin, Cyrillic |
| [Comic Neue Bold](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/comicneue/ComicNeue-Bold.ttf) | dialogue, lighter | Latin |
| [Balsamiq Sans Bold](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/balsamiqsans/BalsamiqSans-Bold.ttf) | dialogue, wide | Latin, Cyrillic |
| [Pangolin](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/pangolin/Pangolin-Regular.ttf) | dialogue, thin | Latin, Cyrillic, Vietnamese |
| [Mali SemiBold](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/mali/Mali-SemiBold.ttf) | dialogue, childlike | Latin, Vietnamese, Thai |
| [Patrick Hand SC](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/patrickhandsc/PatrickHandSC-Regular.ttf) | calm dialogue, thin small capitals | Latin, Vietnamese |
| [Bangers](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/bangers/Bangers-Regular.ttf) | shouting, capitals | Latin, Vietnamese |

These have the letters that the fonts above lack. Put one after your main font:

| Font | Good for | Letters |
|---|---|---|
| [Yusei Magic](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/yuseimagic/YuseiMagic-Regular.ttf) | felt pen | Japanese |
| [Gaegu Bold](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/gaegu/Gaegu-Bold.ttf) | handwriting | Korean |
| [ZCOOL KuaiLe](https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf) | playful | Simplified Chinese |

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

