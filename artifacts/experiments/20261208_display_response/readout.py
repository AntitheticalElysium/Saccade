"""Causal phase decisions for the display. The world never consumes them."""
import numpy as np


def revise_phase(row,gru,risk,previous,cut=.7):
    phase=int(gru.argmax())
    if previous==0 and phase in (0,2):
        phase=2 if risk>=cut or (risk>.15 and phase==2) else 0
    return {**row,"phase":phase}
