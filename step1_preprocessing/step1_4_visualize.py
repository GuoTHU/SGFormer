"""Step 1.4. Build the offline gallery automatically after Step 1.3 or refresh it separately."""
import base64
import json
import os
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from jerman.config import cli, read_json
from jerman.inputs import input_pairs
from step1_1_preprocess import read_gray


def crossings(path):
    # Browsers often display 16-bit PNGs at 8 bits. Store the highest passing threshold per pixel in hundredths
    # so each 0.01 slider increment reproduces the mask computed from the original 16-bit data.
    levels = (read_gray(path).astype(np.uint32)*100//65535).astype(np.uint8)
    ok, png = cv2.imencode(".png", levels)
    if not ok:
        raise RuntimeError(path)
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def gallery(groups):
    for g in groups:
        root = g.preview
        root.mkdir(parents=True, exist_ok=True)

        def url(path):
            return quote(Path(os.path.relpath(path, root)).as_posix())

        config = read_json(g.heatmap / "config.json")
        originals = input_pairs(g.source)
        bases = (g.cache, g.jerman, g.jerman/"binary",
                 g.heatmap, g.heatmap/"binary_05")
        images = []
        for stem, row in config["images"].items():
            files = [originals[stem][0]] + [base / (stem+".png") for base in bases]
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(path)
            urls = [url(p) for p in files]
            images.append(dict(name=stem, profile=row["profile"], urls=urls,
                               roi=row["roi_pixels"], levels=[crossings(files[i]) for i in (2, 4)]))
        pages = {other.name: url(other.preview / "index.html") for other in groups}
        data = dict(name=g.name, images=images, pages=pages)
        target = root / "index.html"
        payload = json.dumps(data).replace("<", r"\u003c")
        target.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
        print(target)


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jerman results</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f2f6f7;color:#15364a;font:15px/1.5 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1560px;margin:auto;padding:16px 24px}
header,nav,section,figcaption,label{display:flex;align-items:center;gap:10px}
header,section,figcaption{justify-content:space-between}
header,nav,section{flex-wrap:wrap}
h1{font-size:22px;margin:0}section{padding:10px 0;color:#466476;font-size:14px}
button,select{font:inherit;padding:5px 12px;border-radius:6px;border:1px solid #bdced7;color:inherit;background:white;cursor:pointer}
button:hover{background:#e0eeef}
.grid{display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr));grid-template-rows:repeat(2,auto);grid-auto-flow:column}
figure{margin:0;background:#133548;color:white;border-radius:8px;overflow:hidden}
figcaption{min-height:39px;padding:6px 12px;flex-wrap:wrap;gap:4px}
figcaption small{color:#bde0e6;font-size:13px}
label{padding:7px 12px;gap:8px;background:#e0eef1;color:#15364a;font-weight:600}
input{min-width:65px;flex:1;accent-color:#08786e;cursor:pointer}output{color:#00665e}
img,canvas{display:block;background:black;object-fit:contain;width:100%;height:clamp(185px,calc(50vh - 122px),540px);cursor:zoom-in}
.zoom{display:block;width:100%;background:black;padding:0;border:0}
dialog{padding:0;border:none;background:none}dialog::backdrop{background:#071b28da}
dialog img{width:auto;height:auto;max-width:92vw;max-height:90vh;cursor:zoom-out}
@media(max-width:960px){.grid{grid-auto-flow:row;grid-template-columns:repeat(2,minmax(0,1fr))}img,canvas{height:auto}main{padding:10px}}
@media(max-width:630px){.grid{grid-template-columns:1fr}nav{gap:5px}button,select{padding:5px 8px}}
</style>
<main>
<header><h1>Jerman results</h1>
<nav><select id="group" aria-label="Dataset"></select>
<button id="prev">Previous</button><select id="item" aria-label="Image ID"></select><button id="next">Next</button></nav></header>
<section><strong id="status"></strong>Adjust the thresholds to preview the masks. Click an image to zoom in. Previews do not change saved results.<button id="reset">Reset thresholds</button></section>
<div class="grid">
<figure><figcaption>Original image</figcaption></figure>
<figure><figcaption>1.1 Preprocessed image</figcaption></figure>
<figure><figcaption>1.2 High Dice · Jerman response</figcaption></figure>
<figure><figcaption>Jerman mask<small></small></figcaption>
<label>Jerman threshold<input type="range" id="dice" min="1" max="99" value="14"><output for="dice">0.14</output></label></figure>
<figure><figcaption>1.3 High Recall · Grayscale heatmap</figcaption></figure>
<figure><figcaption>Heatmap mask<small></small></figcaption>
<label>Heatmap threshold<input type="range" id="cut" min="1" max="99" value="50"><output for="cut">0.50</output></label></figure>
</div></main>
<dialog id="zoom" aria-label="Mask preview. Click or press Esc to close."><img alt="Mask at the current threshold"></dialog>
<script>
const data=__DATA__, get=id=>document.getElementById(id);
const group=get('group'),item=get('item'),figures=document.querySelectorAll('figure');
const zoom=get('zoom');
zoom.onclick=()=>zoom.close();
const photos=[0,1,2,4].map(i=>{
 const a=document.createElement('a'),img=new Image();
 a.target='_blank';a.rel='noopener';img.alt=figures[i].textContent;
 a.append(img);figures[i].append(a);return {a,img,i};
});
function maskPanel(figure){
 const cut=figure.querySelector('input'),value=figure.querySelector('output'),area=figure.querySelector('small');
 const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true});
 const button=document.createElement('button');
 button.className='zoom';button.setAttribute('aria-label','Enlarge '+figure.querySelector('figcaption').textContent);
 button.append(canvas);figure.append(button);
 button.onclick=()=>{zoom.firstElementChild.src=canvas.toDataURL();zoom.showModal()};
 let source,pixels,mask,roi;
 function draw(){
  const threshold=Number(cut.value);
  value.value=(threshold/100).toFixed(2);
  if(!pixels)return;
  let count=0;
  for(let i=0;i<pixels.length;i+=4){
   const on=pixels[i]>=threshold;
   if(on)count++;
   mask.data[i]=mask.data[i+1]=mask.data[i+2]=on?255:0;
   mask.data[i+3]=255;
  }
  ctx.putImageData(mask,0,0);
  area.textContent=(100*count/roi).toFixed(2)+'% of RoI';
 }
 cut.oninput=draw;
 return {
  reset(){cut.value=cut.defaultValue;draw()},
  load(url,size){
   pixels=null;button.disabled=true;area.textContent='Loading…';
   ctx.clearRect(0,0,canvas.width,canvas.height);
   const img=source=new Image();
   img.onload=()=>{
    if(img!==source)return;
    canvas.width=img.width;canvas.height=img.height;
    ctx.drawImage(img,0,0);
    pixels=ctx.getImageData(0,0,img.width,img.height).data;
    mask=ctx.createImageData(img.width,img.height);
    roi=size;button.disabled=false;draw();
   };
   img.onerror=()=>{if(img===source)area.textContent='Failed to load image'};
   img.src=url;
  }
 };
}
const masks=[maskPanel(figures[3]),maskPanel(figures[5])];
get('reset').onclick=()=>masks.forEach(m=>m.reset());
function show(){
 const row=data.images[item.selectedIndex];
 get('status').textContent=(row.profile==='fundus'?'Fundus':'Coronary')+' '+row.name+' · '+(item.selectedIndex+1)+' / '+data.images.length;
 photos.forEach(({a,img,i})=>{a.href=img.src=row.urls[i]});
 masks.forEach((m,i)=>m.load(row.levels[i],row.roi));
}
Object.keys(data.pages).forEach(name=>group.add(new Option(name,name)));
group.value=data.name;
group.onchange=()=>location.href=data.pages[group.value];
data.images.forEach(x=>item.add(new Option(x.name)));
item.onchange=show;
function move(n){item.selectedIndex=(item.selectedIndex+n+item.length)%item.length;show()}
get('prev').onclick=()=>move(-1);get('next').onclick=()=>move(1);
show();
</script></html>"""


if __name__ == "__main__":
    _, datasets, _ = cli(__doc__)
    gallery(datasets)
