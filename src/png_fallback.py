"""Minimal grayscale line-plot PNG writer using only the standard library.

Toy illustration on synthetic data. Used only when matplotlib is not
installed. Draws axes, ticks, lines, markers and upper case labels with a
5x7 bitmap font, then writes an 8-bit grayscale PNG (840 x 540 px).
"""

import math
import struct
import zlib

# 5x7 glyphs: 7 rows, each a 5-bit row pattern written as two hex digits.
FONT_HEX = {
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F",
    "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C", "A": "0E11111F111111", "B": "1E11111E11111E",
    "C": "0E11101010110E", "D": "1C12111111121C", "E": "1F10101E10101F",
    "F": "1F10101E101010", "G": "0E11101711110F", "H": "1111111F111111",
    "I": "0E04040404040E", "J": "0702020202120C", "K": "11121418141211",
    "L": "1010101010101F", "M": "111B1515111111", "N": "11111915131111",
    "O": "0E11111111110E", "P": "1E11111E101010", "Q": "0E11111115120D",
    "R": "1E11111E141211", "S": "0F10100E01011E", "T": "1F040404040404",
    "U": "1111111111110E", "V": "11111111110A04", "W": "1111111515150A",
    "X": "11110A040A1111", "Y": "1111110A040404", "Z": "1F01020408101F",
    " ": "00000000000000", ".": "00000000000C0C", ",": "000000000C0408",
    "-": "0000001F000000", "(": "02040808080402", ")": "08040202020408",
    "%": "18190204081303", "/": "00010204081000", ":": "000C0C000C0C00",
    "=": "00001F001F0000", "+": "0004041F040400", "|": "04040404040404",
}

GRAYS = [0, 110]   # series gray levels (black, dark gray)


def _glyph(ch):
    """Row bit patterns for one character (unknown characters are blank)."""
    h = FONT_HEX.get(ch, FONT_HEX[" "])
    return [int(h[i:i + 2], 16) for i in range(0, 14, 2)]


def text_width(s, scale=1):
    """Pixel width of a string in the bitmap font."""
    return 6 * scale * len(s)


class Canvas:
    """A white grayscale canvas with a few drawing helpers."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.px = bytearray(b"\xff" * (width * height))

    def dot(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def box(self, x0, y0, x1, y1, v=0, fill=True):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if fill or x in (x0, x1) or y in (y0, y1):
                    self.dot(x, y, v)

    def line(self, x0, y0, x1, y1, v=0, width=1, dash=0):
        """Straight line by uniform stepping. dash > 0 gives a dashed line."""
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(n + 1):
            if dash and (i // dash) % 2 == 1:
                continue
            x = int(round(x0 + (x1 - x0) * i / n))
            y = int(round(y0 + (y1 - y0) * i / n))
            for d in range(width):
                self.dot(x, y + d - width // 2, v)
                self.dot(x + d - width // 2, y, v)

    def text(self, x, y, s, scale=1, v=0):
        for ch in s.upper():
            for r, bits in enumerate(_glyph(ch)):
                for c in range(5):
                    if (bits >> (4 - c)) & 1:
                        xa = x + c * scale
                        ya = y + r * scale
                        self.box(xa, ya, xa + scale - 1, ya + scale - 1, v)
            x += 6 * scale

    def save_png(self, path):
        """Write an 8-bit grayscale PNG with zlib and CRC from the stdlib."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                       for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                    + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _nice_max(v):
    """Round an axis maximum up to 1, 2, 2.5 or 5 times a power of ten."""
    if v <= 0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(v))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * base >= v:
            return m * base
    return 10.0 * base


def _panel(cv, area, xs, panel):
    """Draw one line-plot panel inside the pixel box area = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = area
    ys_all = [y for _, ys in panel["series"] for y in ys]
    ymax = _nice_max(1.1 * max(ys_all))
    xmin, xmax = min(xs), max(xs)
    xspan = (xmax - xmin) or 1.0

    def px(v):
        return int(round(x0 + (v - xmin) / xspan * (x1 - x0)))

    def py(v):
        return int(round(y1 - v / ymax * (y1 - y0)))

    for i in range(6):
        t = ymax * i / 5
        y = py(t)
        cv.line(x0, y, x1, y, v=225)
        lab = "%.3g" % t
        cv.text(x0 - 6 - text_width(lab), y - 3, lab)
    for xv in xs:
        x = px(xv)
        cv.line(x, y1, x, y1 + 4)
        lab = "%.2g" % xv
        cv.text(x - text_width(lab) // 2, y1 + 8, lab)
    cv.line(x0, y0, x0, y1)
    cv.line(x0, y1, x1, y1)

    for i, (label, ys) in enumerate(panel["series"]):
        g = GRAYS[i % 2]
        dash = 0 if i % 2 == 0 else 6
        filled = i % 2 == 0
        pts = [(px(a), py(b)) for a, b in zip(xs, ys)]
        for (ax_, ay), (bx, by) in zip(pts, pts[1:]):
            cv.line(ax_, ay, bx, by, v=g, width=2, dash=dash)
        for mx, my in pts:
            cv.box(mx - 3, my - 3, mx + 3, my + 3, v=g, fill=filled)
        ly = y1 + 40 + 14 * i
        cv.line(x0, ly + 3, x0 + 24, ly + 3, v=g, width=2, dash=dash)
        cv.box(x0 + 9, ly, x0 + 15, ly + 6, v=g, fill=filled)
        cv.text(x0 + 32, ly, label)

    title = panel["title"]
    cv.text(x0 + ((x1 - x0) - text_width(title)) // 2, y0 - 30, title)
    cv.text(x0, y0 - 14, panel["ylabel"])
    xlab = panel["xlabel"]
    cv.text(x0 + ((x1 - x0) - text_width(xlab)) // 2, y1 + 22, xlab)


def draw_figure(path, xs, panels, suptitle, width=840, height=540):
    """Draw side-by-side panels with a title and save as PNG."""
    cv = Canvas(width, height)
    cv.text((width - text_width(suptitle, 2)) // 2, 12, suptitle, scale=2)
    slot = width // len(panels)
    for k, panel in enumerate(panels):
        area = (k * slot + 70, 90, (k + 1) * slot - 25, 420)
        _panel(cv, area, xs, panel)
    cv.save_png(path)
