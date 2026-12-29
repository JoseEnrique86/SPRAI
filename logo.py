"""Logo of SPRAI: the bow of a ship made of the nodes of a neural network, breaking the waves.

    python logo.py sprai.ico      writes the icon of the executable
"""
import sys

from PySide6 import QtCore, QtGui, QtSvg

_LAYERS = [[(48, 82), (128, 66), (208, 82)], [(76, 122), (128, 114), (180, 122)], [(98, 160), (128, 158), (158, 160)]]
_HULL = "M48 82 L128 66 L208 82 C196 102 186 112 180 122 L158 160 L128 210 L98 160 L76 122 C70 112 60 102 48 82 Z"


def _svg():
    links = [(a, b) for one, two in zip(_LAYERS, _LAYERS[1:]) for a in one for b in two]
    links += [(a, b) for layer in _LAYERS for a, b in zip(layer, layer[1:])]
    lines = "".join(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"/>' for a, b in links)
    nodes = "".join(f'<circle cx="{x}" cy="{y}" r="{7.5 if (x, y) != (128, 66) else 10}" '
                    f'fill="{"#ffffff" if (x, y) != (128, 66) else "#ffb347"}"/>' for layer in _LAYERS for x, y in layer)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#123a5e"/><stop offset="1" stop-color="#0a1c30"/></linearGradient>
<linearGradient id="hull" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2fc4d6"/><stop offset="1" stop-color="#1768ac"/></linearGradient>
</defs>
<rect x="6" y="6" width="244" height="244" rx="54" fill="url(#sky)" stroke="#3b7ea8" stroke-width="3"/>
<path d="M80 76 L80 50 L98 50 L98 34 L158 34 L158 50 L176 50 L176 76 L128 66 Z" fill="#e8f4f8"/>
<path d="M125 34 L125 16 L131 16 L131 34 Z" fill="#e8f4f8"/>
<path d="M104 40 H152 V47 H104 Z" fill="#123a5e"/>
<path d="{_HULL}" fill="url(#hull)" fill-opacity=".8" stroke="#8fe9f2" stroke-width="5" stroke-linejoin="round"/>
<g stroke="#d9fbff" stroke-width="2.6" stroke-opacity=".75">{lines}</g>
{nodes}
<path d="M22 176 C44 156 62 158 80 174 C96 188 112 190 128 180 C144 190 160 188 176 174 C194 158 212 156 234 176
 L234 196 C234 222 222 234 196 234 L60 234 C34 234 22 222 22 196 Z" fill="#1fa2c4" fill-opacity=".9"/>
<path d="M22 200 C44 184 62 186 80 198 C96 210 112 212 128 204 C144 212 160 210 176 198 C194 186 212 184 234 200
 C233 223 221 234 196 234 L60 234 C35 234 23 223 22 200 Z" fill="#0f6f9c"/>
<path d="M22 176 C44 156 62 158 80 174 C96 188 112 190 128 180 C144 190 160 188 176 174 C194 158 212 156 234 176"
 fill="none" stroke="#ffffff" stroke-width="5" stroke-linecap="round"/>
</svg>"""


def paint(painter, rect):
    QtSvg.QSvgRenderer(QtCore.QByteArray(_svg().encode())).render(painter, QtCore.QRectF(rect))


def image(size=256):
    out = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32)
    out.fill(0)
    painter = QtGui.QPainter(out)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    paint(painter, QtCore.QRect(0, 0, size, size))
    painter.end()
    return out


if __name__ == "__main__":
    if not image().save(sys.argv[1]):
        sys.exit(f"{sys.argv[1]} cannot be written")
