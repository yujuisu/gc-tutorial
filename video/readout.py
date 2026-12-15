"""Numbers printed the way kingdon prints them (3 significant figures, e1 = time)."""


def fmt(x):
    return f"{x:.3g}"


def vec_tex(v):
    s = ""
    for i, c in enumerate(v):
        sign = "-" if c < 0 else ("+" if i else "")
        s += rf"{sign}{fmt(abs(c))}\,\mathbf{{e}}_{i + 1}"
    return s
