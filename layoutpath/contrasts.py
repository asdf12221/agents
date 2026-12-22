"""Four cells have a single physical orientation. Never average before differencing."""


def factorial(ww, bw, wb, bb):
    return dict(
        WW=ww,
        BW=bw,
        WB=wb,
        BB=bb,
        history_at_W=bw - ww,
        history_at_B=bb - wb,
        suffix_at_W=wb - ww,
        suffix_at_B=bb - bw,
        interaction=(bb - bw) - (wb - ww),
    )


def directions(w, b):
    """Both inputs are post minus pre. W receives B. B receives W."""
    return dict(into_W=w, into_B=b, transfer=(w - b) / 2, common=(w + b) / 2)


def split(whole, left, right, base):
    return whole - left - right + base
