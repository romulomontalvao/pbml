# Slides

Beamer deck for CPC 815, Physics-Based Machine Learning (theme: `focus`).

The deck shares its TikZ schematics (`fig_*.tex`) with the lecture notes. Those
files live only in the notes folder (the Overleaf project that is submitted to
arXiv), so that the notes and the slides always draw the same figures. The
`latexmkrc` here adds the notes folder to TeX's search path:

```sh
cd slides
latexmk pbml_slides.tex                         # notes folder at ../../6aeddf9fc7f7b53a5d409580
PBML_NOTES=/path/to/notes latexmk pbml_slides.tex   # anywhere else
```

To change a figure, edit it in the notes folder and rebuild both documents.
Notation is shared too: the notes follow the deck one section later, and
equation (n.k) on the slides is (n+1.k) in the notes.

History: until commit 29ce5c2 the deck lived in the notes repository, where its
earlier history remains.
