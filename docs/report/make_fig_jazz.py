"""Figura do artigo: jazz humano x Transformer, no tamanho de uma coluna.

Rodar da raiz do repo: .venv/bin/python docs/report/make_fig_jazz.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot
from matplotlib.colors import LinearSegmentedColormap, Normalize
from symusic import Score

from drumgen.render import BEATS_PER_BAR, DRUM_PIECE_LABELS, SIXTEENTHS_PER_BEAT, ChartPalette
from drumgen.tokenizer import DrumPiece

SAMPLES = [
    ("Humano", Path("samples/humano/jazz/drummer3-session1-15_0.mid")),
    ("Transformer", Path("samples/transformer/jazz/0.mid")),
]
# de cima para baixo: as duas peças de condução e as duas que o gerado usa
ROWS = [DrumPiece.RIDE, DrumPiece.CLOSED_HIHAT, DrumPiece.SNARE, DrumPiece.KICK]
BARS = 4
TARGET = Path("docs/report/figs/jazz_humano_transformer.png")

pyplot.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
ramp = LinearSegmentedColormap.from_list("velocity", ChartPalette.ORDINAL_RAMP)
norm = Normalize(vmin=1, vmax=127)
beats = BARS * BEATS_PER_BAR
row_of = {piece: len(ROWS) - 1 - index for index, piece in enumerate(ROWS)}

figure, axes = pyplot.subplots(
    len(SAMPLES), 1, figsize=(3.3, 2.0), sharex=True, layout="constrained", facecolor=ChartPalette.SURFACE
)
for axis, (name, midi_file) in zip(axes, SAMPLES):
    score = Score(midi_file)
    notes = [
        (note.time / score.ticks_per_quarter, piece, note.velocity)
        for track in score.tracks
        for note in track.notes
        if (piece := DrumPiece.of(note.pitch)) in row_of and note.time / score.ticks_per_quarter < beats
    ]
    axis.set_facecolor(ChartPalette.SURFACE)
    for row in range(0, len(ROWS), 2):
        axis.axhspan(row - 0.5, row + 0.5, color=ChartPalette.ROW_BAND, linewidth=0, zorder=0)
    for step in range(beats * SIXTEENTHS_PER_BEAT + 1):
        beat = step / SIXTEENTHS_PER_BEAT
        if step % (BEATS_PER_BAR * SIXTEENTHS_PER_BEAT) == 0:
            axis.axvline(beat, color=ChartPalette.INK_SECONDARY, linewidth=0.8, zorder=1)
        elif step % SIXTEENTHS_PER_BEAT == 0:
            axis.axvline(beat, color=ChartPalette.BASELINE, linewidth=0.5, zorder=1)
    axis.vlines(
        [beat for beat, _, _ in notes],
        [row_of[piece] - 0.36 for _, piece, _ in notes],
        [row_of[piece] + 0.36 for _, piece, _ in notes],
        colors=[ramp(norm(velocity)) for _, _, velocity in notes],
        linewidth=1.6,
        zorder=2,
    )
    axis.set_xlim(-0.15, beats + 0.15)
    axis.set_ylim(-0.5, len(ROWS) - 0.5)
    axis.set_yticks([row_of[piece] for piece in ROWS], [DRUM_PIECE_LABELS[piece] for piece in ROWS])
    axis.set_title(name, fontsize=7, loc="left", color=ChartPalette.INK, pad=2)
    axis.tick_params(axis="both", length=0, colors=ChartPalette.INK_SECONDARY)
    for spine in axis.spines.values():
        spine.set_visible(False)

axes[-1].set_xticks([bar * BEATS_PER_BAR + BEATS_PER_BAR / 2 for bar in range(BARS)], [str(bar + 1) for bar in range(BARS)])
axes[-1].set_xlabel("compasso", color=ChartPalette.INK_SECONDARY, labelpad=1)
TARGET.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(TARGET, dpi=300, facecolor=ChartPalette.SURFACE)
print(TARGET)
