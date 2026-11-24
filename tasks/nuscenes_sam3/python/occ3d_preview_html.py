"""Render the same self-contained Occ3D viewer for new and saved previews."""
import json

from shared.python.runtime import ROOT


WEB = ROOT / 'tasks/nuscenes_sam3/web'


def render_viewer(data):
    template = (WEB / 'occ3d_viewer.html').read_text(encoding='utf-8')
    renderer = (WEB / 'occ3d_viewer_3d.js').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    if any(template.count(slot) != 1 for slot in ('__OCC3D_DATA__', '__OCC3D_RENDERER__')):
        raise ValueError('Invalid Occ3D viewer template slots')
    return template.replace('__OCC3D_RENDERER__', renderer).replace('__OCC3D_DATA__', payload)


def refresh_saved_viewer(html):
    """Reuse the saved frame references and grid while upgrading the viewer."""
    prefix = '\n  const DATA='
    _, marker, content = html.partition(prefix)
    if not marker:
        return html
    payload, marker, _ = content.partition(';\n  openPreview(DATA);')
    if not marker:
        return html
    try:
        data = json.loads(payload)
    except ValueError:
        return html
    if not isinstance(data, dict) or not {'grid', 'classes', 'frames'} <= data.keys():
        return html
    return render_viewer(data)
