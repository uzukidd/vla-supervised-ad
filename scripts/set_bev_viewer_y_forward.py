"""Set the validation viewer display to +Y forward/up and +X right.
Only updates HTML/template; native probabilities, labels and metrics are unchanged.
中文：仅修正显示方向与悬停映射，不重训或改预测。
"""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]


def main():
    page=ROOT/'outputs/bevfusion_val_viewer/best_epoch5_full_val_v1/index.html'
    template=ROOT/'templates/bevfusion_val_viewer.html'
    text=page.read_text(encoding='utf-8')
    if 'pixel=((NY-1-y)*NX+x)*4' in text:
        print('Display already uses +Y up / +X right')
        return
    changes={
        '↑ +X':'↑ +Y (front)',
        '← +Y':'→ +X',
        '原数组为 [X,Y]，屏幕横坐标为 Y 反向、纵坐标为 X 反向，因此 +X 向上、+Y 向左。':'原数组仍为 [X,Y]；按指定显示约定，屏幕横坐标沿 +X 向右、纵坐标沿 +Y 向上，车头为 +Y。',
        'Arrays [X,Y] map to screen x = width−1−Y, y = height−1−X; +X points up and +Y left.':'Native arrays remain [X,Y]. Display uses screen x = X, y = height−1−Y: +Y forward/up and +X right.',
        '原数组 [X,Y] 映射屏幕 x = 宽度−1−Y、y = 高度−1−X；+X 向上、+Y 向左。':'原数组仍为 [X,Y]；屏幕 x = X、y = 高度−1−Y，+Y 车头向上、+X 向右。',
        'c.width = NY; c.height = NX;':'c.width = NX; c.height = NY;',
        'createImageData(NY,NX)':'createImageData(NX,NY)',
        'pixel=((NX-1-x)*NY+(NY-1-y))*4':'pixel=((NY-1-y)*NX+x)*4',
        'scale=Math.min(w/NY,h/NX)*state.zoom;return {w,h,scale,left:(w-NY*scale)/2+state.panX*scale,top:(h-NX*scale)/2+state.panY*scale}':'scale=Math.min(w/NX,h/NY)*state.zoom;return {w,h,scale,left:(w-NX*scale)/2+state.panX*scale,top:(h-NY*scale)/2+state.panY*scale}',
        'ctx.drawImage(layers[k],l.left,l.top,NY*l.scale,NX*l.scale)':'ctx.drawImage(layers[k],l.left,l.top,NX*l.scale,NY*l.scale)',
        'ctx.rect(l.left,l.top,NY*l.scale,NX*l.scale)':'ctx.rect(l.left,l.top,NX*l.scale,NY*l.scale)',
        'for(let meters=Math.ceil(bounds[2]/10)*10;meters<=bounds[3];meters+=10){const sx=(NY-(meters-bounds[2])/dy)*l.scale+l.left;ctx.beginPath();ctx.moveTo(sx,l.top);ctx.lineTo(sx,l.top+NX*l.scale);ctx.stroke();}':'for(let meters=Math.ceil(bounds[0]/10)*10;meters<=bounds[1];meters+=10){const sx=(meters-bounds[0])/dx*l.scale+l.left;ctx.beginPath();ctx.moveTo(sx,l.top);ctx.lineTo(sx,l.top+NY*l.scale);ctx.stroke();}',
        'for(let meters=Math.ceil(bounds[0]/10)*10;meters<=bounds[1];meters+=10){const sy=(NX-(meters-bounds[0])/dx)*l.scale+l.top;ctx.beginPath();ctx.moveTo(l.left,sy);ctx.lineTo(l.left+NY*l.scale,sy);ctx.stroke();}':'for(let meters=Math.ceil(bounds[2]/10)*10;meters<=bounds[3];meters+=10){const sy=(NY-(meters-bounds[2])/dy)*l.scale+l.top;ctx.beginPath();ctx.moveTo(l.left,sy);ctx.lineTo(l.left+NX*l.scale,sy);ctx.stroke();}',
        'const ox=l.left+(NY-(0-bounds[2])/dy)*l.scale,oy=l.top+(NX-(0-bounds[0])/dx)*l.scale':'const ox=l.left+(0-bounds[0])/dx*l.scale,oy=l.top+(NY-(0-bounds[2])/dy)*l.scale',
        'const hx=l.left+(NY-1-hoverCell.y+.5)*l.scale,hy=l.top+(NX-1-hoverCell.x+.5)*l.scale':'const hx=l.left+(hoverCell.x+.5)*l.scale,hy=l.top+(NY-1-hoverCell.y+.5)*l.scale',
        'ctx.lineTo(hx,l.top+NX*l.scale)':'ctx.lineTo(hx,l.top+NY*l.scale)',
        'ctx.lineTo(l.left+NY*l.scale,hy)':'ctx.lineTo(l.left+NX*l.scale,hy)',
        'const x=NX-1-sy,y=NY-1-sx':'const x=sx,y=NY-1-sy',
        ' · +X ↑ / +Y ←':' · +Y ↑ (front) / +X →',
    }
    for old,new in changes.items():
        if old not in text: raise ValueError('Missing expected original text: '+old[:120])
        text=text.replace(old,new)
    text=text.replace("getState:()=>({...state,", "getState:()=>({...state,displayAxes:{up:'+Y',right:'+X',front:'+Y'},")
    # Add an explicit native-cell-to-screen pixel mapping for asymmetric validation.
    text=text.replace('selectScene,selectFrame,setClass,setThreshold,setMode,resetView\n',
                      'selectScene,selectFrame,setClass,setThreshold,setMode,resetView,\n nativeCellToDisplay:(x,y)=>({x:x+.5,y:NY-1-y+.5})\n')
    template_text,count=re.subn(r'(<script id="bev-manifest" type="application/json">).*?(</script>)',
                               lambda m:m[1]+'__BEV_MANIFEST_JSON__'+m[2],text,flags=re.S)
    if count!=1: raise ValueError('Expected one embedded manifest')
    page.write_text(text,encoding='utf-8')
    template.write_text(template_text,encoding='utf-8')
    print('Updated viewer and future-build template: +Y front/up; +X right. Predictions unchanged.')


if __name__=='__main__':
    main()
