"""
CBG Plant Layout Planner · v10.0 (CAD Import + Process-Flow Optimizer)
────────────────────────────────────────────────────────────────────────
Upload a biogas/CBG plant DXF → site boundary + already-built equipment
(digesters, gas holder, etc.) auto-load and auto-classify → configure the
process equipment you still need to place, the process-flow connections
between stages, and hard safety clearances → click Generate Layouts →
CP-SAT solves a facility-layout problem (not bin-packing): it first
maximizes how much equipment fits, then produces several genuinely
different named layouts (flow-optimized, compact, balanced-pipe-run),
each guaranteed to respect every hard safety clearance.

NOTE: default equipment footprints, flow weights, and safety clearance
distances are engineering-judgment starting points, not verified
regulatory values. Review them against the codes that apply in your
jurisdiction (e.g. OISD/PESO in India, NFPA 30/58 elsewhere) before using
any generated layout for actual construction.

Run:   streamlit run app.py
Deps:  pip install streamlit ezdxf shapely ortools Pillow numpy pandas
"""

import json
import copy
import uuid

import numpy as np
import streamlit as st
import pandas as pd
from shapely.geometry import Polygon

from engine import rasterize, generate_layouts, BuildingSpec, FlowEdge, SafetyRule, Placement, LayoutResult
from dxf_import import import_dxf, DxfImportError, EquipmentZone
import biogas_config as bc

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CBG Plant Layout Planner · CAD + Flow Optimizer",
    page_icon="⛽",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────
# CANVAS COMPONENT  (inline HTML / CSS / JS)
# ─────────────────────────────────────────────────────────────
# The SVG canvas renders boundary, obstacles, and buildings.
# All coordinates are in metres. It syncs state back to Python
# via Streamlit's component API on every user interaction.

_CANVAS_HTML = """
  <div id="toolbar">
    <div class="group">
      <label>Add shape:</label>
      <button class="shape-btn" draggable="true" data-shape="rectangle"><span class="shape-icon">&#9646;</span>Rect</button>
      <button class="shape-btn" draggable="true" data-shape="circle"><span class="shape-icon">&#9679;</span>Circle</button>
      <button class="shape-btn" draggable="true" data-shape="triangle"><span class="shape-icon">&#9650;</span>Tri</button>
      <button class="shape-btn" draggable="true" data-shape="l_shape"><span class="shape-icon">&#8990;</span>L</button>
    </div>
    <div class="group" style="margin-left:10px;padding-left:10px;border-left:1px solid #D4DFEA;">
      <label><input type="checkbox" id="snapGrid"> Grid Snap</label>
      <button class="shape-btn" id="clearBtn" style="color:#C0392B;">Clear All</button>
    </div>
    <div class="group" style="margin-left:auto;">
      <label>Boundary:</label>
      <select id="boundarySelect">
        <option value="custom">— from CAD —</option>
        <option value="rectangle">Rectangle</option>
        <option value="l_shape">L-Shape</option>
        <option value="pentagon">Pentagon</option>
        <option value="hexagon">Hexagon</option>
        <option value="trapezoid">Trapezoid</option>
      </select>
      <label>Sides:</label>
      <input type="number" id="boundarySides" min="3" max="20" step="1" style="width:48px" />
    </div>
  </div>
  <div class="hint">
    💡 <b>Pan:</b> drag background &nbsp;·&nbsp; <b>Zoom:</b> scroll &nbsp;·&nbsp;
    <b>Move:</b> drag building &nbsp;·&nbsp; <b>Resize:</b> corner handles &nbsp;·&nbsp;
    <b>Rotate:</b> blue circle handle
  </div>
  <div id="main">
    <div id="canvasWrap">
      <svg id="canvas" viewBox="0 0 200 130" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
    <div id="side">
      <h4>Site stats</h4>
      <div class="stats-row" id="statsRow"></div>
      <h4>Buildings</h4>
      <div id="bldList"></div>
    </div>
  </div>
"""

_CANVAS_CSS = """
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; }
  body { padding: 10px; background: #F7F9FC; color: #1F2D3D; }

  #toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 8px; }
  .group { display: flex; align-items: center; gap: 6px; }
  .group label { font-size: 12px; font-weight: 600; color: #4A5A6A; cursor: pointer; }

  .shape-btn {
    display: flex; align-items: center; gap: 4px;
    border: 1px solid #C7D4E2; background: #fff; border-radius: 6px;
    padding: 6px 10px; font-size: 12.5px; cursor: pointer; user-select: none;
    transition: box-shadow .15s, transform .15s;
  }
  .shape-btn:hover { box-shadow: 0 2px 6px rgba(0,0,0,.12); transform: translateY(-1px); }
  .shape-btn:active { transform: translateY(0); }
  .shape-icon { font-size: 13px; }

  select, input[type="text"], input[type="number"] {
    border: 1px solid #C7D4E2; border-radius: 6px; padding: 5px 8px; font-size: 12.5px;
  }

  .hint { font-size: 12px; color: #607182; margin-bottom: 10px; background: #EBF2FA;
          padding: 6px 10px; border-radius: 6px; display: inline-block; }

  #main { display: flex; gap: 14px; align-items: flex-start; height: 680px; }
  #canvasWrap {
    flex: 1 1 auto; height: 100%; border: 1px solid #C7D4E2; border-radius: 10px;
    background: #fff; min-width: 0; position: relative; overflow: hidden;
    box-shadow: inset 0 2px 8px rgba(0,0,0,.04);
  }
  svg#canvas { width: 100%; height: 100%; display: block; touch-action: none; background: #FAFBFC; }

  #side {
    flex: 0 0 300px; max-width: 300px; height: 100%;
    border: 1px solid #D4DFEA; border-radius: 10px; background: #fff; padding: 12px;
    overflow-y: auto; display: flex; flex-direction: column;
  }
  #side h4 { margin: 0 0 8px; font-size: 12px; color: #4A5A6A; text-transform: uppercase; letter-spacing: .5px; }

  .stats-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .stat { background: #F0F4FA; border-left: 3px solid #4A90D9; border-radius: 6px;
          padding: 6px 8px; font-size: 11px; flex: 1 1 75px; }
  .stat b { display: block; font-size: 14px; color: #1F2D3D; }

  #bldList { flex: 1 1 auto; overflow-y: auto; }
  .bld-row { border: 1px solid #E3EAF2; border-radius: 8px; padding: 8px; margin-bottom: 8px; background: #FFF; }
  .bld-row.selected { border-color: #4A90D9; background: #F3F8FE; box-shadow: 0 2px 6px rgba(74,144,217,.15); }
  .bld-row .top { display: flex; align-items: center; gap: 6px; margin-bottom: 5px; }
  .color-picker { width: 24px; height: 26px; padding: 0; border: 1px solid #C7D4E2; border-radius: 4px;
                  cursor: pointer; flex: none; background: none; }
  .bld-row input[type="text"] { flex: 1 1 auto; min-width: 0; font-size: 12.5px; padding: 3px 6px; }
  .icon-btn { border: none; background: #F0F4FA; color: #4A5A6A; border-radius: 4px;
              width: 26px; height: 26px; cursor: pointer; font-size: 13px; flex: none;
              display: flex; align-items: center; justify-content: center; }
  .icon-btn:hover { background: #E3EAF2; }
  .icon-btn.del { background: #FCEAEA; color: #C0392B; }
  .icon-btn.del:hover { background: #FAD4D4; }
  .bld-row .meta { font-size: 11px; color: #8094A8; margin-bottom: 4px; padding-left: 2px; }
  .dims-row { display: flex; align-items: center; gap: 4px; font-size: 11px; color: #4A5A6A; margin-top: 4px; }
  .dims-row input[type="number"] { width: 48px; padding: 3px 4px; font-size: 11.5px;
                                    border: 1px solid #C7D4E2; border-radius: 4px; text-align: center; }
  .dims-row input[type="number"]:focus { outline: none; border-color: #4A90D9; }
  .dims-row .unit { color: #8094A8; margin-right: 4px; font-size: 10px; }
  .empty-list { font-size: 13px; color: #95A5B5; text-align: center; padding: 30px 4px; }
  .warn-badge { color: #E74C3C; font-weight: 600; }
  .obstacle-badge { background: #FFF3E0; color: #E65100; border-left: 3px solid #E65100;
                    border-radius: 5px; font-size: 11px; padding: 4px 8px; margin-bottom: 10px; }
"""

_CANVAS_JS = """
export default function(component) {
const { data, parentElement, setStateValue } = component;

const svg = parentElement.querySelector("#canvas");
if (!svg) return;
svg.__setStateValue = setStateValue;
if (svg.dataset.initialized === "true") return;
svg.dataset.initialized = "true";

// ── Constants ────────────────────────────────────────────────
const WORLD_W = 200, WORLD_H = 130;
const MIN_SIZE = 0.5;
const MAX_AREA = 2000000;
let SNAP = 1;

let viewX = 0, viewY = 0, viewW = WORLD_W, viewH = WORLD_H;
let STATE = { boundary: null, obstacles: [], buildings: [] };
let nextId = 1, selected = null, drag = null;

const bSel   = parentElement.querySelector("#boundarySelect");
const bSides = parentElement.querySelector("#boundarySides");
const bldListEl  = parentElement.querySelector("#bldList");
const statsRowEl = parentElement.querySelector("#statsRow");

// ── Helpers ──────────────────────────────────────────────────
function snap(v) { return Math.round(v / SNAP) * SNAP; }
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function updateViewBox() {
  svg.setAttribute("viewBox", `${viewX} ${viewY} ${viewW} ${viewH}`);
}

function fitViewToState() {
  if (!STATE.boundary || !STATE.boundary.points || STATE.boundary.points.length < 3) return;
  const bb = getBBox(STATE.boundary.points);
  const siteW = bb.maxX - bb.minX, siteH = bb.maxY - bb.minY;
  if (siteW < 0.01 || siteH < 0.01) return;
  const pad = Math.max(siteW, siteH) * 0.08;
  const fitW = siteW + 2 * pad, fitH = siteH + 2 * pad;
  const aspect = svg.clientWidth > 0 ? svg.clientWidth / svg.clientHeight : WORLD_W / WORLD_H;
  if (fitW / fitH > aspect) {
    viewW = fitW; viewH = fitW / aspect;
  } else {
    viewH = fitH; viewW = fitH * aspect;
  }
  viewX = bb.minX - pad - (viewW - fitW) / 2;
  viewY = bb.minY - pad - (viewH - fitH) / 2;
  updateViewBox();
}

function screenToWorld(clientX, clientY) {
  const pt = svg.createSVGPoint();
  pt.x = clientX; pt.y = clientY;
  const ctm = svg.getScreenCTM();
  if (!ctm) return [clientX, clientY];
  const p = pt.matrixTransform(ctm.inverse());
  return [p.x, p.y];
}

function getBBox(pts) {
  let minX=Infinity, minY=Infinity, maxX=-Infinity, maxY=-Infinity;
  for (const [x,y] of pts) {
    if(x<minX)minX=x; if(x>maxX)maxX=x;
    if(y<minY)minY=y; if(y>maxY)maxY=y;
  }
  return {minX,minY,maxX,maxY};
}

function rotatePt([px,py], cx, cy, deg) {
  if (!deg) return [px,py];
  const rad = deg*Math.PI/180, cos=Math.cos(rad), sin=Math.sin(rad);
  const dx=px-cx, dy=py-cy;
  return [cx+dx*cos-dy*sin, cy+dx*sin+dy*cos];
}

function shoelaceArea(pts) {
  let s=0;
  for(let i=0;i<pts.length;i++){
    const[x1,y1]=pts[i],[x2,y2]=pts[(i+1)%pts.length];
    s+=x1*y2-x2*y1;
  }
  return Math.abs(s)/2;
}

function pointInPolygon(px,py,pts){
  let inside=false;
  for(let i=0,j=pts.length-1;i<pts.length;j=i++){
    const[xi,yi]=pts[i],[xj,yj]=pts[j];
    if((yi>py)!==(yj>py)&&px<((xj-xi)*(py-yi))/(yj-yi)+xi)inside=!inside;
  }
  return inside;
}

function segmentsIntersect(p1,p2,p3,p4){
  const ccw=(a,b,c)=>(c[1]-a[1])*(b[0]-a[0])>(b[1]-a[1])*(c[0]-a[0]);
  return ccw(p1,p3,p4)!==ccw(p2,p3,p4)&&ccw(p1,p2,p3)!==ccw(p1,p2,p4);
}

function polysOverlap(ptsA,ptsB){
  const bbA=getBBox(ptsA),bbB=getBBox(ptsB);
  if(bbA.maxX<bbB.minX||bbA.minX>bbB.maxX||bbA.maxY<bbB.minY||bbA.minY>bbB.maxY)return false;
  for(const p of ptsA)if(pointInPolygon(p[0],p[1],ptsB))return true;
  for(const p of ptsB)if(pointInPolygon(p[0],p[1],ptsA))return true;
  for(let i=0;i<ptsA.length;i++)for(let j=0;j<ptsB.length;j++)
    if(segmentsIntersect(ptsA[i],ptsA[(i+1)%ptsA.length],ptsB[j],ptsB[(j+1)%ptsB.length]))return true;
  return false;
}

// ── Boundary presets ─────────────────────────────────────────
const BOUNDARY_DEFAULT_CX=90, BOUNDARY_DEFAULT_CY=65, BOUNDARY_DEFAULT_R=55;
function genNGon(n,cx,cy,r){
  const pts=[];
  for(let i=0;i<n;i++){
    const a=-Math.PI/2+(2*Math.PI*i)/n;
    pts.push([snap(cx+r*Math.cos(a)),snap(cy+r*Math.sin(a))]);
  }
  return pts;
}
const BOUNDARY_PRESETS={
  rectangle:[[15,15],[165,15],[165,110],[15,110]],
  l_shape:  [[15,15],[165,15],[165,62],[90,62],[90,110],[15,110]],
  pentagon: genNGon(5,BOUNDARY_DEFAULT_CX,BOUNDARY_DEFAULT_CY,BOUNDARY_DEFAULT_R),
  hexagon:  genNGon(6,BOUNDARY_DEFAULT_CX,BOUNDARY_DEFAULT_CY,BOUNDARY_DEFAULT_R),
  trapezoid:[[51,15],[149,15],[165,110],[35,110]],
};

// ── Building shapes ──────────────────────────────────────────
const BUILDING_SHAPES={
  rectangle:{norm:[[0,0],[1,0],[1,1],[0,1]],            defW:24,defH:16,label:"Rectangle"},
  triangle: {norm:[[.5,0],[1,1],[0,1]],                 defW:20,defH:16,label:"Triangle" },
  l_shape:  {norm:[[0,0],[1,0],[1,.5],[.5,.5],[.5,1],[0,1]],defW:22,defH:18,label:"L-Shape"},
  circle:   {norm:null,                                 defW:16,defH:16,label:"Circle"   },
};
const COLORS=["#4A90D9","#E07B39","#6BBF59","#9B59B6","#16A085","#D4AC0D","#C0392B","#7F8C8D"];

function scalePoints(norm,x,y,w,h){return norm.map(([nx,ny])=>[x+nx*w,y+ny*h]);}
function shapePoints(b){
  let pts;
  if(b.shape==="circle"){
    const cx=b.x+b.w/2,cy=b.y+b.h/2,r=b.w/2;
    pts=[];
    for(let i=0;i<24;i++){const a=(2*Math.PI*i)/24;pts.push([cx+r*Math.cos(a),cy+r*Math.sin(a)]);}
  } else {
    pts=scalePoints(BUILDING_SHAPES[b.shape].norm,b.x,b.y,b.w,b.h);
  }
  if(b.r){const cx=b.x+b.w/2,cy=b.y+b.h/2;pts=pts.map(p=>rotatePt(p,cx,cy,b.r));}
  return pts;
}

// ── SVG helpers ──────────────────────────────────────────────
const NS="http://www.w3.org/2000/svg";
function el(tag,attrs){
  const e=document.createElementNS(NS,tag);
  for(const k in attrs)e.setAttribute(k,attrs[k]);
  return e;
}
function pointsToAttr(pts){return pts.map(p=>p.join(",")).join(" ");}

function makeHandles(b){
  const cx=b.x+b.w/2,cy=b.y+b.h/2;
  const group=el("g",{});
  if(b.r)group.setAttribute("transform",`rotate(${b.r},${cx},${cy})`);
  const corners=[["nw",b.x,b.y],["ne",b.x+b.w,b.y],["sw",b.x,b.y+b.h],["se",b.x+b.w,b.y+b.h]];
  for(const[corner,px,py] of corners){
    if(b.shape==="circle"&&corner!=="se")continue;
    group.appendChild(el("rect",{
      x:px-2.5,y:py-2.5,width:5,height:5,
      fill:"#fff",stroke:"#4A90D9","stroke-width":1,
      "data-role":"handle","data-target":"resize","data-id":b.id,style:`cursor:${corner}-resize`,
    }));
  }
  group.appendChild(el("line",{x1:cx,y1:b.y,x2:cx,y2:b.y-14,stroke:"#4A90D9","stroke-width":1,"stroke-dasharray":"2,2"}));
  group.appendChild(el("circle",{
    cx,cy:b.y-14,r:3.5,fill:"#4A90D9",stroke:"#fff","stroke-width":1,
    "data-role":"handle","data-target":"rotate","data-id":b.id,style:"cursor:crosshair",
  }));
  return group;
}

// ── Render ───────────────────────────────────────────────────
function render(){
  svg.innerHTML="";

  // Defs: grid pattern + obstacle hatch
  const defs=el("defs",{});
  const pattern=el("pattern",{id:"grid",width:10,height:10,patternUnits:"userSpaceOnUse"});
  pattern.appendChild(el("path",{d:"M 10 0 L 0 0 0 10",fill:"none",stroke:"#E9EFF5","stroke-width":0.5}));
  defs.appendChild(pattern);

  // Obstacle hatch pattern
  const hatch=el("pattern",{id:"obstacleHatch",width:6,height:6,patternUnits:"userSpaceOnUse",patternTransform:"rotate(45)"});
  hatch.appendChild(el("line",{x1:0,y1:0,x2:0,y2:6,stroke:"#E67E22","stroke-width":1.5,opacity:0.5}));
  defs.appendChild(hatch);
  svg.appendChild(defs);

  // Background grid
  svg.appendChild(el("rect",{x:-5000,y:-5000,width:10000,height:10000,fill:"url(#grid)","data-role":"bg"}));

  // Obstacles (hatched, drawn before boundary outline so boundary sits on top)
  for(const obsPts of (STATE.obstacles||[])){
    if(obsPts.length<3)continue;
    const g=el("g",{});
    g.appendChild(el("polygon",{
      points:pointsToAttr(obsPts),
      fill:"url(#obstacleHatch)","fill-opacity":0.7,
      stroke:"#E67E22","stroke-width":1.2,"stroke-dasharray":"4,2",
    }));
    svg.appendChild(g);
  }

  // Boundary
  const bPts=STATE.boundary.points;
  const isBndSel=selected&&selected.type==="boundary";
  svg.appendChild(el("polygon",{
    points:pointsToAttr(bPts),fill:"rgba(74,144,217,0.04)",
    stroke:isBndSel?"#4A90D9":"#9FB4CC","stroke-width":isBndSel?2:1.4,
    "stroke-dasharray":"5,3","data-role":"boundary",
  }));
  if(isBndSel){
    const vg=el("g",{});
    bPts.forEach(([x,y],i)=>{
      vg.appendChild(el("circle",{
        cx:x,cy:y,r:3.5,fill:"#fff",stroke:"#4A90D9","stroke-width":1.5,
        "data-role":"handle","data-target":"boundary-vertex","data-index":i,style:"cursor:move",
      }));
    });
    svg.appendChild(vg);
  }

  // Buildings
  STATE.buildings.forEach((b,idx)=>{
    const pts=shapePoints(b);
    const inside=pts.every(p=>pointInPolygon(p[0],p[1],bPts));
    const overlapping=STATE.buildings.some((o,j)=>j!==idx&&polysOverlap(pts,shapePoints(o)));
    const isSel=selected&&selected.type==="building"&&selected.id===b.id;

    const g=el("g",{"data-role":"building","data-id":b.id,style:"cursor:move"});
    g.appendChild(el("polygon",{
      points:pointsToAttr(pts),
      fill:b.color,"fill-opacity":isSel?0.9:0.65,
      stroke:(!inside||overlapping)?"#E74C3C":b.color,
      "stroke-width":isSel?2.5:1.5,
      "stroke-dasharray":(!inside||overlapping)?"4,2":"none",
    }));
    const cx=b.x+b.w/2,cy=b.y+b.h/2;
    const bboxH=getBBox(pts);
    const fsize=Math.max(1.8,Math.min(5,Math.min(b.w,b.h)*0.28));
    const label=el("text",{x:cx,y:cy,"text-anchor":"middle","dominant-baseline":"middle",
      "font-size":fsize,fill:"#1F2D3D","pointer-events":"none","font-weight":"600"});
    if(b.r)label.setAttribute("transform",`rotate(${b.r},${cx},${cy})`);
    label.textContent=b.name;
    g.appendChild(label);
    if(!inside||overlapping){
      const warn=el("text",{x:bboxH.minX,y:bboxH.minY-2,"font-size":7,"pointer-events":"none"});
      warn.textContent="⚠️"; g.appendChild(warn);
    }
    svg.appendChild(g);
    if(isSel)svg.appendChild(makeHandles(b));
  });

  renderSidePanel();
}

// ── Side panel ───────────────────────────────────────────────
function renderSidePanel(){
  const siteArea=shoelaceArea(STATE.boundary.points);
  const builtArea=STATE.buildings.reduce((s,b)=>s+(b.shape==="circle"?Math.PI*(b.w/2)*(b.w/2):shoelaceArea(shapePoints(b))),0);
  statsRowEl.innerHTML=`
    <div class="stat">Site area<b>${siteArea.toFixed(0)} m&sup2;</b></div>
    <div class="stat">Built area<b>${builtArea.toFixed(0)} m&sup2;</b></div>
    <div class="stat">Utilisation<b>${siteArea>0?((builtArea/siteArea)*100).toFixed(1):0}%</b></div>
    <div class="stat">Buildings<b>${STATE.buildings.length}</b></div>
  `;

  bldListEl.innerHTML="";
  if(STATE.obstacles&&STATE.obstacles.length>0){
    bldListEl.innerHTML+=`<div class="obstacle-badge">🚧 ${STATE.obstacles.length} obstacle zone${STATE.obstacles.length>1?"s":""} (from CAD)</div>`;
  }
  if(STATE.buildings.length===0){
    bldListEl.innerHTML+='<div class="empty-list">No buildings yet.<br>Add shapes above or use Auto-Arrange.</div>';
    return;
  }

  STATE.buildings.forEach(b=>{
    const pts=shapePoints(b);
    const inside=pts.every(p=>pointInPolygon(p[0],p[1],STATE.boundary.points));
    const row=document.createElement("div");
    row.className="bld-row"+(selected&&selected.type==="building"&&selected.id===b.id?" selected":"");
    row.addEventListener("pointerdown",()=>{
      STATE.buildings=STATE.buildings.filter(x=>x.id!==b.id); STATE.buildings.push(b);
      selected={type:"building",id:b.id}; render();
    });
    const top=document.createElement("div"); top.className="top";
    const cp=document.createElement("input"); cp.type="color"; cp.className="color-picker"; cp.value=b.color;
    cp.addEventListener("input",e=>{b.color=e.target.value;render();});
    cp.addEventListener("change",()=>syncToPython());
    const ni=document.createElement("input"); ni.type="text"; ni.value=b.name;
    ni.addEventListener("input",e=>b.name=e.target.value);
    ni.addEventListener("change",()=>{render();syncToPython();});
    const dupBtn=document.createElement("button"); dupBtn.className="icon-btn"; dupBtn.title="Duplicate"; dupBtn.innerHTML="⧉";
    dupBtn.addEventListener("click",e=>{
      e.stopPropagation();
      const clone=JSON.parse(JSON.stringify(b));
      clone.id=nextId++; clone.x+=5; clone.y+=5; clone.name+=" (Copy)";
      STATE.buildings.push(clone); selected={type:"building",id:clone.id};
      render(); syncToPython();
    });
    const delBtn=document.createElement("button"); delBtn.className="icon-btn del"; delBtn.title="Delete"; delBtn.innerHTML="&#10005;";
    delBtn.addEventListener("click",e=>{
      e.stopPropagation(); STATE.buildings=STATE.buildings.filter(x=>x.id!==b.id);
      if(selected&&selected.id===b.id)selected=null;
      render(); syncToPython();
    });
    top.appendChild(cp); top.appendChild(ni); top.appendChild(dupBtn); top.appendChild(delBtn);
    const meta=document.createElement("div"); meta.className="meta";
    meta.innerHTML=`<b>${BUILDING_SHAPES[b.shape].label}</b>`+(inside?"":'&nbsp;·&nbsp;<span class="warn-badge">outside boundary</span>');
    const dimsRow=document.createElement("div"); dimsRow.className="dims-row";
    let dimHTML=b.shape==="circle"
      ?`<span>Ø:</span><input type="number" data-prop="w" value="${Math.round(b.w)}" min="1" step="1"><span class="unit">m</span>`
      :`<span>W:</span><input type="number" data-prop="w" value="${Math.round(b.w)}" min="1" step="1">&nbsp;<span>H:</span><input type="number" data-prop="h" value="${Math.round(b.h)}" min="1" step="1"><span class="unit">m</span>`;
    dimHTML+=`<span style="margin-left:6px">R:</span><input type="number" data-prop="r" value="${b.r||0}" step="1" style="width:40px"><span class="unit">&deg;</span>`;
    dimsRow.innerHTML=dimHTML;
    dimsRow.querySelectorAll("input").forEach(inp=>{
      inp.addEventListener("change",e=>{
        const prop=e.target.getAttribute("data-prop");
        let val=Number(e.target.value);
        if(prop==="r"){b.r=(val%360+360)%360;}
        else{val=Math.max(1,val);b[prop]=val;if(b.shape==="circle"&&prop==="w")b.h=val;}
        render(); syncToPython();
      });
    });
    row.appendChild(top); row.appendChild(meta); row.appendChild(dimsRow);
    bldListEl.appendChild(row);
  });
}

// ── syncToPython ─────────────────────────────────────────────
function syncToPython(){
  const siteArea=shoelaceArea(STATE.boundary.points);
  const builtArea=STATE.buildings.reduce((s,b)=>s+(b.shape==="circle"?Math.PI*(b.w/2)*(b.w/2):shoelaceArea(shapePoints(b))),0);
  if(svg.__setStateValue){
    svg.__setStateValue("layout",{
      boundary:STATE.boundary, obstacles:STATE.obstacles||[],
      buildings:STATE.buildings,
      site_area:siteArea, built_area:builtArea,
      utilization_pct:siteArea>0?(builtArea/siteArea)*100:0,
    });
  }
}

// ── Controls ─────────────────────────────────────────────────
parentElement.querySelector("#snapGrid").addEventListener("change",e=>{SNAP=e.target.checked?5:1;});
parentElement.querySelector("#clearBtn").addEventListener("click",()=>{
  if(confirm("Clear all buildings from canvas?")){ STATE.buildings=[]; selected=null; render(); syncToPython(); }
});

svg.addEventListener("wheel",e=>{
  e.preventDefault();
  const zf=e.deltaY>0?1.08:0.92;
  const pt=svg.createSVGPoint(); pt.x=e.clientX; pt.y=e.clientY;
  const ctm=svg.getScreenCTM(); if(!ctm)return;
  const p=pt.matrixTransform(ctm.inverse());
  const targetW=clamp(viewW*zf,1,5000);
  const targetH=targetW*(viewH/viewW);
  viewX=p.x-(p.x-viewX)*(targetW/viewW);
  viewY=p.y-(p.y-viewY)*(targetH/viewH);
  viewW=targetW; viewH=targetH; updateViewBox();
},{passive:false});

function addBuilding(shape,worldX,worldY){
  const def=BUILDING_SHAPES[shape];
  const x=worldX!==undefined?snap(worldX-def.defW/2):snap(viewX+viewW/3);
  const y=worldY!==undefined?snap(worldY-def.defH/2):snap(viewY+viewH/3);
  const b={
    id:nextId++, shape, x, y, w:def.defW, h:def.defH, r:0,
    name:`${def.label} ${STATE.buildings.length+1}`,
    color:COLORS[STATE.buildings.length%COLORS.length],
  };
  STATE.buildings.push(b); selected={type:"building",id:b.id};
  render(); syncToPython();
}

parentElement.querySelectorAll(".shape-btn[data-shape]").forEach(btn=>{
  btn.addEventListener("click",()=>addBuilding(btn.dataset.shape));
  btn.addEventListener("dragstart",e=>e.dataTransfer.setData("text",btn.dataset.shape));
});
svg.addEventListener("dragover",e=>e.preventDefault());
svg.addEventListener("drop",e=>{
  e.preventDefault(); const shape=e.dataTransfer.getData("text"); if(!BUILDING_SHAPES[shape])return;
  const[wx,wy]=screenToWorld(e.clientX,e.clientY);
  addBuilding(shape,wx,wy);
});

bSel.addEventListener("change",()=>{
  const p=bSel.value;
  if(p==="custom")return; // don't overwrite CAD-imported boundary with "custom" placeholder
  STATE.boundary={preset:p,sides:BOUNDARY_PRESETS[p].length,points:BOUNDARY_PRESETS[p].map(x=>[...x])};
  STATE.obstacles=[];
  bSides.value=STATE.boundary.sides; fitViewToState(); render(); syncToPython();
});
bSides.addEventListener("change",()=>{
  let n=clamp(Math.round(Number(bSides.value))||4,3,20); bSides.value=n;
  let sx=0,sy=0; STATE.boundary.points.forEach(p=>{sx+=p[0];sy+=p[1];});
  STATE.boundary={preset:"custom",sides:n,points:genNGon(n,sx/STATE.boundary.points.length,sy/STATE.boundary.points.length,BOUNDARY_DEFAULT_R)};
  fitViewToState(); render(); syncToPython();
});

// ── Pointer events ───────────────────────────────────────────
svg.addEventListener("pointerdown",e=>{
  const target=e.target.closest("[data-role]");
  const[wx,wy]=screenToWorld(e.clientX,e.clientY);
  if(!target||target.getAttribute("data-role")==="bg"){
    selected=null;
    drag={mode:"pan",startClientX:e.clientX,startClientY:e.clientY,startViewX:viewX,startViewY:viewY};
    svg.setPointerCapture(e.pointerId); render(); return;
  }
  const role=target.getAttribute("data-role");
  if(role==="handle"){
    const tType=target.getAttribute("data-target");
    if(tType==="boundary-vertex"){
      selected={type:"boundary"}; drag={mode:"vertex",index:Number(target.getAttribute("data-index"))};
    } else {
      const obj=STATE.buildings.find(b=>String(b.id)===target.getAttribute("data-id")); if(!obj)return;
      if(tType==="rotate")drag={mode:"rotate",obj};
      else {
        const ctm=target.closest("g")?target.closest("g").getScreenCTM():svg.getScreenCTM();
        drag={mode:"resize",obj,isCircle:obj.shape==="circle",ctm:ctm?ctm.inverse():null};
      }
    }
    svg.setPointerCapture(e.pointerId); return;
  }
  if(role==="building"){
    const id=Number(target.getAttribute("data-id")); const b=STATE.buildings.find(x=>x.id===id); if(!b)return;
    STATE.buildings=STATE.buildings.filter(x=>x.id!==id); STATE.buildings.push(b);
    selected={type:"building",id};
    drag={mode:"move",obj:b,offX:wx-b.x,offY:wy-b.y};
    svg.setPointerCapture(e.pointerId); render(); return;
  }
  if(role==="boundary"){selected={type:"boundary"};render();}
});

svg.addEventListener("pointermove",e=>{
  if(!drag)return;
  if(drag.mode==="pan"){
    const fx=viewW/svg.clientWidth, fy=viewH/svg.clientHeight;
    viewX=drag.startViewX-(e.clientX-drag.startClientX)*fx;
    viewY=drag.startViewY-(e.clientY-drag.startClientY)*fy;
    updateViewBox(); return;
  }
  const[wx,wy]=screenToWorld(e.clientX,e.clientY);
  const obj=drag.obj;
  if(drag.mode==="vertex"){
    const old=STATE.boundary.points[drag.index];
    STATE.boundary.points[drag.index]=[snap(wx),snap(wy)];
    if(shoelaceArea(STATE.boundary.points)>MAX_AREA)STATE.boundary.points[drag.index]=old;
  } else if(drag.mode==="move"){
    obj.x=snap(wx-drag.offX); obj.y=snap(wy-drag.offY);
  } else if(drag.mode==="rotate"){
    const cx=obj.x+obj.w/2,cy=obj.y+obj.h/2;
    let deg=(Math.atan2(wy-cy,wx-cx)*180/Math.PI)+90;
    deg=e.shiftKey?Math.round(deg/15)*15:Math.round(deg/5)*5;
    obj.r=(deg%360+360)%360;
  } else if(drag.mode==="resize"&&drag.ctm){
    const pt=svg.createSVGPoint(); pt.x=e.clientX; pt.y=e.clientY;
    const lp=pt.matrixTransform(drag.ctm);
    const cx=obj.x+obj.w/2,cy=obj.y+obj.h/2;
    if(drag.isCircle){
      const r=Math.max(MIN_SIZE/2,Math.hypot(lp.x-cx,lp.y-cy));
      obj.w=obj.h=snap(r*2);
    } else {
      obj.w=snap(Math.max(MIN_SIZE,Math.abs(lp.x-cx)*2));
      obj.h=snap(Math.max(MIN_SIZE,Math.abs(lp.y-cy)*2));
    }
    obj.x=cx-obj.w/2; obj.y=cy-obj.h/2;
  }
  render();
});

function endDrag(e){
  if(!drag)return; const bm=drag.mode; drag=null;
  try{svg.releasePointerCapture(e.pointerId);}catch(err){}
  if(bm!=="pan")syncToPython();
}
svg.addEventListener("pointerup",endDrag);
svg.addEventListener("pointercancel",endDrag);

// ── Load state ───────────────────────────────────────────────
function loadState(raw){
  let s=raw?JSON.parse(JSON.stringify(raw)):{};
  if(!s.boundary)s.boundary={preset:"rectangle",sides:4,points:BOUNDARY_PRESETS.rectangle.map(p=>[...p])};
  if(!s.obstacles)s.obstacles=[];
  if(!s.buildings)s.buildings=[];
  STATE=s;
  nextId=STATE.buildings.reduce((m,b)=>Math.max(m,b.id+1),1); selected=null;
}

loadState(data);
bSel.value=STATE.boundary.preset||"custom";
bSides.value=STATE.boundary.sides||STATE.boundary.points.length;
fitViewToState(); render();
if(!data||data.site_area===undefined)syncToPython();
}
"""

# Register the custom canvas component
_site_canvas = st.components.v2.component(
    "site_canvas_v9",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
)

def site_canvas(initial_state: dict, version: int):
    return _site_canvas(
        data=initial_state,
        default={"layout": initial_state},
        key=f"canvas-v9-{version}",
        height=790,
        on_layout_change=lambda: None,
    )
