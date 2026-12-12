"""Bounded SEG-Y section reads. Axis values retain file sample coordinates."""
from pathlib import Path
import base64
import io
import numpy as np
from PIL import Image


def _image(path, render):
    with Image.open(path) as img:
        if img.format not in ("PNG", "JPEG") or img.width*img.height > 32000000:
            raise ValueError("Expected a PNG/JPEG illustration up to 32 megapixels")
        width, height = img.size
        if not render:
            img.verify()
            return dict(rows=height,columns=[],width=width,height=height,
                        geometry="illustration",problems=["Illustration without calibrated trace or sample axes"])
        img.thumbnail((1024,1024))
        buf = io.BytesIO()
        img.convert("RGB").save(buf,format="PNG")
        src = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        return dict(kind="seismic",geometry="illustration",chart=dict(data=[dict(type="image",source=src)],layout={}))


def seismic(path, params=None):
    path = Path(path)
    if path.suffix.lower() in (".png",".jpg",".jpeg"):
        return _image(path,params is not None)
    if path.suffix.lower() not in (".sgy",".segy"):
        raise ValueError("Expected SEG-Y, PNG or JPEG")
    if path.stat().st_size < 3600:
        raise ValueError("SEG-Y is truncated: 3200-byte text and 400-byte binary headers are required")
    import segyio
    with segyio.open(str(path),"r",strict=False) as f:
        structured = not f.unstructured
        inlines = list(map(int,f.ilines)) if structured else []
        xlines = list(map(int,f.xlines)) if structured else []
        if not f.tracecount or not len(f.samples):
            raise ValueError("SEG-Y has no traces or samples")
        if params is None:
            return dict(rows=int(f.tracecount), samples=len(f.samples), format_code=int(f.format),
                        geometry="structured" if structured else "unstructured",
                        inlines=inlines[:5000],crosslines=xlines[:5000],columns=[],
                        problems=[] if structured else ["Inline/crossline geometry unavailable; displaying trace order."])
        axis = params.get("axis","trace")
        if axis == "trace":
            indices = np.arange(f.tracecount,dtype=np.int64)
        elif axis in ("inline","crossline") and structured:
            lines = inlines if axis=="inline" else xlines
            number = int(params.get("index",lines[0]))
            if number not in lines:
                raise ValueError("Requested line number does not occur in the SEG-Y file")
            attr = f.attributes(segyio.TraceField.INLINE_3D if axis=="inline" else segyio.TraceField.CROSSLINE_3D)
            indices = np.flatnonzero(attr[:]==number)
        else:
            raise ValueError("Selected seismic axis is unavailable")
        pick = indices[np.linspace(0,len(indices)-1,min(240,len(indices)),dtype=int)]
        samples = np.linspace(0,len(f.samples)-1,min(420,len(f.samples)),dtype=int)
        z = np.asarray([f.trace[int(i)][samples] for i in pick]).T
        if not np.isfinite(z).any():
            raise ValueError("Selected traces have no finite amplitudes")
        bound = max(float(np.quantile(np.abs(z[np.isfinite(z)]),.98)),1e-12)
        values = [[float(v) if np.isfinite(v) else None for v in row] for row in z]
        trace = dict(type="heatmap", x=pick.tolist(),y=f.samples[samples].tolist(),z=values,
                     zmin=-bound,zmax=bound,colorscale="RdBu",reversescale=True)
        return dict(kind="seismic",axis=axis,trace_count=len(indices),displayed_traces=len(pick),
                    chart=dict(data=[trace],layout=dict(xaxis=dict(title="Trace index (0-based)"),
                               yaxis=dict(title="SEG-Y sample coordinate",autorange="reversed"))))

