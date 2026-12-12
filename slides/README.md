# Slides

Beamer deck for CPC 815, Physics-Based Machine Learning (theme: `focus`).

The deck shares its TikZ schematics (`fig_*.tex`) with the lecture notes;
`figures/` holds the versions published with the notes. Build with

```sh
cd slides
latexmk pbml_slides.tex
```

To build against a working copy of the notes, so that both documents draw the
same, edited figures, point `PBML_NOTES` at it:

```sh
PBML_NOTES=/path/to/notes latexmk pbml_slides.tex
```

Notation is shared with the notes: the notes follow the deck one section later,
and equation (n.k) on the slides is (n+1.k) in the notes.
