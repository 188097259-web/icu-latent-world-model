import matplotlib as mpl

INK = "#1F2933"
MUTED = "#5F6B7A"
RULE = "#D5DBE2"
CARD = "#F5F7F9"
NAVY = "#243B53"
WM = "#D55E00"
XGB = "#0072B2"
COMBO = "#009E73"
SEQ = "#8E6BAF"
NODYN = "#E8A66B"
GREY = "#8A96A3"
T_WM = "#FBECE0"; T_XGB = "#E3EFF7"; T_COMBO = "#E2F3EE"; T_NAVY = "#E8EDF2"; T_SEQ = "#EFE9F4"

MM = 1 / 25.4


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600, "figure.dpi": 150,
        "legend.frameon": False, "axes.titleweight": "bold", "axes.titlelocation": "left", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    })


def save(fig, stem):
    fig.savefig(f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(f"{stem}.pdf", facecolor="white")
