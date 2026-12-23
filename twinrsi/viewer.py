"""Write an offline, interactive preview of a reconstructed cloud. No CDN."""

import base64
from pathlib import Path
import numpy as np

PAGE = """<!DOCTYPE html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TwinRSI · 双顶摄重建</title>
<style>
*{box-sizing:border-box}body{background:#0d1722;color:#d5e1ec;font:16px system-ui;margin:0}
main{max-width:1250px;margin:auto;padding:2.5vw}small{color:#70ddd3;letter-spacing:2px}h1{font-size:26px;margin:8px 0}
p{color:#a5bacd}button,select{border:1px solid #507683;border-radius:6px;color:white;padding:8px 14px;background:#172c3c;margin:0 6px 6px 0}
canvas{width:100%;height:62vh;display:block;touch-action:none;background:#080f18;border-radius:12px;cursor:grab}
</style><main><small>TWINRSI · VGGT + SAM 2</small><h1>双顶摄三维点云</h1>
<p id="count"></p><select id="view" aria-label="视角"><option value="-1">全部视角</option></select>
<select id="mode" aria-label="颜色"><option value="0">原色</option><option value="1">分割提案</option><option value="2">按视角着色</option></select>
<button id="home">复位</button><button id="top">俯视</button><canvas></canvas>
<p>拖动旋转，滚轮缩放。分割编号只在单个视角内有效。点云按相机间距估计尺度，仅用于检查可见表面。</p></main>
<script>
const buf=Uint8Array.from(atob('PAYLOAD'),c=>c.charCodeAt(0)).buffer, f=new Float32Array(buf), u=new Uint8Array(buf), N=u.length/20;
const cvs=document.querySelector('canvas'),ctx=cvs.getContext('2d'),view=document.querySelector('#view'),mode=document.querySelector('#mode');
let yaw=0,pitch=.65,zoom=1,drag=null,scheduled=false;
const colors=Array.from({length:256},(_,j)=>'hsl('+(j*137.51%360)+' 68% 57%)');
const views=new Set(),rgb=[];for(let i=0;i<N;i++){let j=i*20;views.add(u[j+15]);rgb.push('rgb('+u[j+12]+','+u[j+13]+','+u[j+14]+')')}
for(let v of views)view.add(new Option('相机 '+(v+1),v));
document.querySelector('#count').textContent=N.toLocaleString()+' 个观测点 · '+views.size+' 个视角';
function draw(){
scheduled=false;let W=cvs.width=cvs.clientWidth,H=cvs.height=cvs.clientHeight,scale=Math.min(W,H)*zoom;
let a=Math.cos(yaw),b=Math.sin(yaw),c=Math.cos(pitch),d=Math.sin(pitch),v=+view.value,m=+mode.value;
let xy=new Float32Array(2*N),buckets=Array.from({length:256},()=>[]);
for(let i=0;i<N;i+=(drag?4:1)){
 if(v>=0&&u[i*20+15]!=v)continue;
 let j=i*5,x=f[j]*a-f[j+1]*b,y=f[j]*b+f[j+1]*a,z=f[j+2],X=W/2+x*scale,Y=H/2-(y*c+z*d)*scale;
 if(X<0||X>W||Y<0||Y>H)continue;
 xy[2*i]=X;xy[2*i+1]=Y;buckets[Math.max(0,Math.min(255,Math.floor(128+(z*c-y*d)*130)))].push(i)
}
for(let bin of buckets)for(let i of bin){let k=f[i*5+4],cam=u[i*20+15];ctx.fillStyle=m==0?rgb[i]:m==2?colors[cam+4]:k<0?'#343f50':colors[(k+cam*73)%256];let r=drag?3:2;ctx.fillRect(xy[2*i],xy[2*i+1],r,r)}
}
function refresh(){if(!scheduled){scheduled=true;requestAnimationFrame(draw)}}
cvs.onpointerdown=e=>{drag=[e.clientX,e.clientY];cvs.setPointerCapture(e.pointerId)};
cvs.onpointermove=e=>{if(drag){yaw+=(e.clientX-drag[0])*.009;pitch+=(e.clientY-drag[1])*.009;drag=[e.clientX,e.clientY];refresh()}};
cvs.onpointerup=cvs.onpointercancel=()=>{drag=null;refresh()};
cvs.onwheel=e=>{e.preventDefault();zoom=Math.max(.1,Math.min(12,zoom*Math.exp(-e.deltaY*.002)));refresh()};
document.querySelector('#home').onclick=()=>{yaw=0;pitch=.65;zoom=1;refresh()};
document.querySelector('#top').onclick=()=>{yaw=0;pitch=0;refresh()};
view.onchange=mode.onchange=window.onresize=refresh;refresh();
</script></html>"""


def write(folder):
    with np.load(folder / "points.npz", allow_pickle=False) as data:
        xyz = data["xyz_m"]
        center = np.median(xyz, axis=0)
        width = max(1e-6, 2 * np.percentile(np.linalg.norm(xyz - center, axis=1), 98))
        packed = np.zeros((len(xyz), 5), dtype="<f4")
        packed[:, :3] = (xyz - center) / width
        packed[:, 4] = data.get("instance_in_view", -1)
        raw = packed.view(np.uint8)
        raw[:, 12:15] = data["rgb"]
        raw[:, 15] = data["source_view"]
        blob = base64.b64encode(packed.tobytes()).decode()
    (folder / "review.html").write_text(PAGE.replace("PAYLOAD", blob), encoding="utf8")
